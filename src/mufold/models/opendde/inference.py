from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Unpack

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.convert import load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Job
from mufold.models.opendde._inference_features import (
    FoldOptions as FoldOptions,
)
from mufold.models.opendde._inference_features import (
    _cut,
    _distogram_distribution,
    _prepare,
    _resolve_job,
)
from mufold.models.opendde._inference_features import (
    _template_block as _template_block,
)
from mufold.models.opendde._inference_features import (
    _template_slots as _template_slots,
)
from mufold.models.opendde._inference_stages import (
    BF16_CONFIDENCE_ABOVE as BF16_CONFIDENCE_ABOVE,
)
from mufold.models.opendde._inference_stages import (
    BF16_SAMPLER_ABOVE as BF16_SAMPLER_ABOVE,
)
from mufold.models.opendde._inference_stages import (
    OFFLOAD_DISTOGRAM_ABOVE,
    _executables,
    _split_expand,
    _stream_confidence,
    compilation_cache,
)
from mufold.models.opendde._inference_stages import (
    SPLIT_EXPAND_ABOVE as SPLIT_EXPAND_ABOVE,
)
from mufold.models.opendde._inference_stages import (
    STREAM_CONFIDENCE_ABOVE as STREAM_CONFIDENCE_ABOVE,
)
from mufold.models.opendde._inference_stages import (
    _bind_stages as _bind_stages,
)
from mufold.models.opendde._inference_stages import (
    _confidence_stage as _confidence_stage,
)
from mufold.models.opendde.catalog import CATALOG, DEFAULT_WEIGHTS
from mufold.models.opendde.config import ModelConfig, opendde_v1
from mufold.models.opendde.data.pipeline import JobFeatures
from mufold.models.opendde.model.opendde import OpenDDE, TrunkOutputs
from mufold.models.opendde.summary import (
    CONTACT_THRESHOLD,
    DISTOGRAM_BINS,
    SummaryConfidence,
    rank_samples,
    summarize_sample,
)
from mufold.nn.alphafold3.confidence import (
    ReducedAf3Confidence,
    build_af3_confidence_outputs,
    concat_af3_confidence,
    cut_af3_confidence,
    prepare_af3_summary_inputs,
)
from mufold.nn.alphafold3.heads import ConfidencePredictions
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, default_precision, env_threshold
from mufold.nn.stages import partition_params, to_host_numpy, to_jax_arrays
from mufold.options import RandomKey
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.progress import run_stage, stage_scope
from mufold.soft import RoundedResidue, rounded_metadata
from mufold.steering import (
    DEFAULT_STEERING_CONFIG,
    SteeringConfig,
    SteeringReport,
    bypass_report,
    sampled_report,
    steer,
)
from mufold.weights import checkpoint_path

__all__ = [
    "CATALOG",
    "DEFAULT_WEIGHTS",
    "FoldOptions",
    "PadTo",
    "Prediction",
    "compilation_cache",
    "default_precision",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]


def load_model(
    weights: str | Path | None = None,
    *,
    config: ModelConfig | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
    dtype: Any = None,
) -> Pending[OpenDDE]:
    """Start loading a converted checkpoint. The default catalog entry is `opendde-v1`."""
    entry = CATALOG.get(DEFAULT_WEIGHTS if weights is None else str(weights))
    if entry is not None:
        config = config or entry.config()
    resolved = checkpoint_path(
        None if entry is not None else weights,
        "opendde",
        (entry or CATALOG[DEFAULT_WEIGHTS]).file,
    )
    shape = eqx.filter_eval_shape(OpenDDE, config or opendde_v1(), key=jax.random.key(0))
    prep = load_prepare(prepare, stacked=stacked, precision=precision, cast=dtype is None)
    return load_weights_async(
        shape,
        resolved,
        dtype=dtype,
        prepare=prep,
        cache=cache,
    )


def prepare(model: OpenDDE, *, dtype: Any = None) -> OpenDDE:
    """Hold each pairformer block list, and the diffusion transformer's, as one stacked runtime view."""
    return prepare_model(
        model,
        lambda m: (
            m.pairformer_stack.blocks,
            m.template_embedder.pairformer_stack.blocks,
            m.structural_token_refiner.blocks,
            m.confidence_head.pairformer_stack.blocks,
            m.diffusion_module.diffusion_transformer.blocks,
        ),
        dtype=dtype,
    )


@dataclass(frozen=True, slots=True)
class Prediction(RankedPrediction):
    name: str
    coords: Float[Array, "n_sample n_atom 3"]
    confidence: ConfidenceOutputs
    distogram_logits: Float[Array, "n_token n_token K"]
    summaries: tuple[SummaryConfidence, ...]
    job: JobFeatures | None = None
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(self.rounded_residues)

    @property
    def distogram_distribution(self) -> DistanceDistribution:
        if self.job is None:
            return _distogram_distribution(self.distogram_logits)
        return _distogram_distribution(
            self.distogram_logits,
            token_mask=self.job.token_mask[self.job.token_mask],
            token_index=self.job.token_index,
            atom_token=self.job.atom_token[self.job.atom_mask],
            asym_id=self.job.asym_id,
        )

    @property
    def ranking(self) -> np.ndarray:
        """Sample indices from best to worst ranking score."""
        return rank_samples(list(self.summaries))

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        from mufold.models.opendde.postprocess import repair_terminal_oxt

        if self.job is None:
            raise ValueError("this prediction carries no job: samples() needs the one `predict` was given")
        if self.confidence.plddt_atom is None and self.confidence.plddt_token is None:
            raise ValueError("samples() needs pLDDT, which this prediction did not compute")
        atoms, coords = self.job.atom_array.copy(), []
        for sample in np.asarray(self.coords, np.float32):
            atoms.coord = sample.copy()
            repair_terminal_oxt(atoms)
            coords.append(atoms.coord)
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=coords[i],
                atom_token=self.job.atom_token[self.job.atom_mask],
                token_mol_type=self.job.token_mol_type,
                plddt_token=(
                    None
                    if self.confidence.plddt_token is None
                    else np.asarray(self.confidence.plddt_token[i], np.float32)
                ),
                plddt_atom=(
                    None
                    if self.confidence.plddt_atom is None
                    else np.asarray(self.confidence.plddt_atom[i], np.float32)
                ),
                pae=None if self.confidence.pae is None else np.asarray(self.confidence.pae[i], np.float32),
                ptm=summary.ptm,
                iptm=summary.iptm,
                pde=None if self.confidence.pde is None else np.asarray(self.confidence.pde[i], np.float32),
                ranking_score=summary.ranking_score,
                summary=summary.to_json(),
                components=self.job.components,
            )
            for i, summary in enumerate(self.summaries)
        ]


def predict(
    model: OpenDDE | Pending[OpenDDE],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> Prediction:
    """The trunk uses residue tokens. Diffusion uses a separate structural-token layout."""
    prepared, run_key, rounded, probs_by_pos = _resolve_job(
        job, key, options.get("soft_inputs"), options.get("distance_constraint")
    )
    return _predict(model, prepared, key=run_key, options=options, rounded=rounded, probs_by_pos=probs_by_pos)[0]


def steered_predict(
    model: OpenDDE | Pending[OpenDDE],
    job: Job | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    **options: Unpack[FoldOptions],
) -> tuple[Prediction, SteeringReport]:
    """Steer residue-level pairs before expansion, then use the normal sampling and scoring precision."""
    prepared, run_key, rounded, probs_by_pos = _resolve_job(
        job, key, options.get("soft_inputs"), options.get("distance_constraint")
    )
    if config.steps == 0:
        result = _predict(model, prepared, key=run_key, options=options, rounded=rounded, probs_by_pos=probs_by_pos)[0]
        return result, sampled_report(result, bypass_report(objective, result.distogram_distribution))
    result, report = _predict(
        model,
        prepared,
        key=run_key,
        options=options,
        objective=objective,
        config=config,
        rounded=rounded,
        probs_by_pos=probs_by_pos,
    )
    assert report is not None
    return result, sampled_report(result, report)


def _predict(
    model: OpenDDE | Pending[OpenDDE],
    job: JobFeatures,
    *,
    key: RandomKey,
    options: FoldOptions,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    rounded: tuple[RoundedResidue, ...] = (),
    probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
) -> tuple[Prediction, SteeringReport | None]:
    loading = isinstance(model, Pending)
    shape = model.shape if loading else model
    arrays, statics = _prepare(shape, job, key, probs_by_pos=probs_by_pos, **options)
    autotune_gemms = options.get("autotune_gemms", False)
    if loading:
        _executables(shape, arrays, statics, autotune_gemms)  # while the weights arrive
    network = model.result() if loading else model
    coords, confidence, distogram_logits, report = _forward(
        network,
        *arrays,
        **statics,
        n_real_token=job.n_token,
        n_real_atom=job.n_atom,
        autotune_gemms=autotune_gemms,
        objective=objective,
        config=config,
    )
    coords, confidence, distogram_logits = _cut(coords, confidence, distogram_logits, job.n_token, job.n_atom)
    summaries = _summarize(job, coords, confidence, distogram_logits, statics["n_cycle"])
    return Prediction(
        name=job.name,
        coords=coords,
        confidence=build_af3_confidence_outputs(summaries, job.atom_token[job.atom_mask], job.n_token, confidence),
        distogram_logits=distogram_logits,
        summaries=summaries,
        job=job,
        rounded_residues=rounded,
    ), report


def precompile(
    model: OpenDDE | Pending[OpenDDE],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile everything `predict` will need for `job`, without running it."""
    prepared, run_key, _, probs_by_pos = _resolve_job(
        job, key, options.get("soft_inputs"), options.get("distance_constraint")
    )
    shape = model.shape if isinstance(model, Pending) else model
    arrays, statics = _prepare(shape, prepared, run_key, probs_by_pos=probs_by_pos, abstract=True, **options)
    _executables(shape, arrays, statics, options.get("autotune_gemms", False))


def _summarize(
    job: JobFeatures,
    coords: Float[Array, "n_sample n_atom 3"],
    confidence: ConfidencePredictions | ReducedAf3Confidence,
    distogram_logits: Float[Array, "n_token n_token K"],
    n_cycle: int,
) -> tuple[SummaryConfidence, ...]:
    """Score each sample on the host, where the chain layout is plain data."""
    f = job.features
    asym_id = job.asym_id
    atom_token = job.atom_token[job.atom_mask]
    has_frame = np.asarray(f["has_frame"])[job.token_mask]
    is_ligand = np.asarray(f["is_ligand"])[job.atom_mask]
    breaks = np.linspace(DISTOGRAM_BINS.min_bin, DISTOGRAM_BINS.max_bin, DISTOGRAM_BINS.no_bins - 1, dtype=np.float32)
    contact_mask = np.concatenate([breaks, np.array([np.inf], np.float32)]) <= CONTACT_THRESHOLD
    contact, coords_host, sample_scores = prepare_af3_summary_inputs(
        distogram=distogram_logits,
        confidence=confidence,
        coords=coords,
        asym_id=asym_id,
        contact_mask=contact_mask,
    )
    return tuple(
        summarize_sample(
            **sample_scores[i],
            contact_probs=contact,
            coords=coords_host[i],
            asym_id=asym_id,
            has_frame=has_frame,
            atom_to_token_idx=atom_token,
            is_ligand=is_ligand,
            num_recycles=n_cycle,
        )
        for i in range(coords_host.shape[0])
    )


def _forward(
    model: OpenDDE,
    residue_batch: dict[str, Any],
    structural: dict[str, Any],
    structural_batch: dict[str, Any],
    msa: dict[str, Any] | None,
    template_features: tuple[Any, Array] | None,
    rep_atoms: Int[Array, " n_token"],
    atom_to_tokatom_idx: Int[Array, " n_atom"],
    key: PRNGKeyArray,
    *,
    n_token: int,
    n_cycle: int | None,
    sampler: SamplerConfig,
    role_pairs: tuple[int, ...],
    trimul_kernel: TriangleKernel,
    triattn_kernel: TriangleKernel,
    precision: Precision = "fp32",
    msa_sampling: bool = True,
    msa_depth: int | None = None,
    keep_logits: bool = True,
    n_real_token: int | None = None,
    n_real_atom: int | None = None,
    autotune_gemms: bool = False,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[
    Float[Array, "n_sample n_atom 3"],
    ConfidencePredictions | ReducedAf3Confidence,
    Float[Array, "n_token n_token n_bins"],
    SteeringReport | None,
]:
    arrays = (
        residue_batch,
        structural,
        structural_batch,
        msa,
        template_features,
        rep_atoms,
        atom_to_tokatom_idx,
        key,
    )
    statics = {
        "n_token": n_token,
        "n_cycle": n_cycle,
        "sampler": sampler,
        "role_pairs": role_pairs,
        "trimul_kernel": trimul_kernel,
        "triattn_kernel": triattn_kernel,
        "precision": precision,
        "msa_sampling": msa_sampling,
        "msa_depth": msa_depth,
        "keep_logits": keep_logits,
    }
    params, _ = partition_params(model)
    split_expand = _split_expand(n_token)
    stages = _executables(model, arrays, statics, autotune_gemms)
    trunk_stage = stages[0]
    confidence_stage = stages[-1]
    trunk, distogram = run_stage(
        "trunk",
        trunk_stage,
        params,
        residue_batch,
        msa,
        template_features,
        key,
        total=n_cycle,
        unit="passes",
    )
    conf_trunk = trunk
    report = None
    if objective is not None:
        from mufold.models.opendde.steering import SteeringAdapter, embed_inputs

        trunk, distogram = to_jax_arrays((trunk, distogram))
        embedded = embed_inputs(model, residue_batch, n_token)
        adapter = SteeringAdapter(
            model,
            residue_batch,
            msa,
            template_features,
            _distogram_distribution(
                distogram,
                token_mask=residue_batch.get("token_mask"),
                token_index=residue_batch.get("token_index"),
                asym_id=structural["asym_id"],
            ),
            trimul_kernel,
            triattn_kernel,
            precision,
            msa_sampling=msa_sampling,
            msa_depth=msa_depth,
            embedded=embedded,
        )
        released, report = steer(adapter, adapter.state(trunk, distogram), objective, key=key, config=config)
        trunk, distogram = released.sampling_output_like(trunk), jnp.asarray(released.distribution.logits)
        if config.confidence_trunk == "steered":
            conf_trunk = trunk
        del adapter, embedded, released
    # Template and MSA inputs are dead past the trunk; drop references so BFC can reuse their VRAM.
    del msa, template_features, arrays
    # Distogram is unused by expand/sample/confidence; offload at large N so it does not sit in GPU RAM.
    if n_token > env_threshold("MUFOLD_OFFLOAD_DISTOGRAM_ABOVE", OFFLOAD_DISTOGRAM_ABOVE):
        cpus = jax.devices("cpu")
        disto_host = np.asarray(to_host_numpy(distogram))
        if n_real_token is not None and disto_host.shape[0] != n_real_token:
            disto_host = disto_host[:n_real_token, :n_real_token]
        distogram = jax.device_put(disto_host, cpus[0]) if cpus else jnp.asarray(disto_host)

    struct_ref: Any = structural
    s_batch_ref: Any = structural_batch
    del structural, structural_batch
    if split_expand:
        expand_init_stage, refine_cond_stage, sample_stage = stages[1], stages[2], stages[3]
        # Host-offload conf_trunk.z and drop GPU trunk before structural expansion allocates [2N, 2N, C] pairs.
        conf_z_host = np.asarray(to_host_numpy(conf_trunk.z))
        conf_s_inputs, conf_s = conf_trunk.s_inputs, conf_trunk.s
        conf_trunk = None
        consume_expand = getattr(expand_init_stage, "call_consuming", None)
        if consume_expand is not None:
            expand_args = [params, trunk, struct_ref]
            trunk = None
            expanded_init, attn_bias_init = consume_expand(expand_args)
        else:
            expanded_init, attn_bias_init = expand_init_stage(params, trunk, struct_ref)
            trunk = None

        def _run_split_diffusion() -> Array:
            nonlocal expanded_init, attn_bias_init, struct_ref, s_batch_ref
            consume_refine = getattr(refine_cond_stage, "call_consuming", None)
            if consume_refine is not None:
                refine_args = [params, expanded_init, attn_bias_init, struct_ref, s_batch_ref]
                expanded_init = attn_bias_init = struct_ref = None
                refined_no_z, pair_z, attn_bias = consume_refine(refine_args)
            else:
                refined_no_z, pair_z, attn_bias = refine_cond_stage(
                    params, expanded_init, attn_bias_init, struct_ref, s_batch_ref
                )
                expanded_init = attn_bias_init = struct_ref = None
            consume_sample = getattr(sample_stage, "call_consuming", None)
            if consume_sample is not None:
                sample_args = [params, s_batch_ref, refined_no_z, pair_z, attn_bias, key]
                s_batch_ref = refined_no_z = pair_z = attn_bias = None
                return consume_sample(sample_args)
            out_coords = sample_stage(params, s_batch_ref, refined_no_z, pair_z, attn_bias, key)
            s_batch_ref = refined_no_z = pair_z = attn_bias = None
            return out_coords

        coords = run_stage("diffusion", _run_split_diffusion, total=sampler.num_steps, unit="steps")
        struct_ref = s_batch_ref = None
        conf_trunk = TrunkOutputs(s_inputs=conf_s_inputs, s=conf_s, z=jnp.asarray(conf_z_host))
        del conf_z_host, conf_s_inputs, conf_s
    else:
        expand_stage, sample_stage = stages[1], stages[2]

        def _run_diffusion() -> Array:
            nonlocal struct_ref, s_batch_ref
            expanded, attn_bias = expand_stage(params, trunk, struct_ref)
            struct_ref = None
            consume_sample = getattr(sample_stage, "call_consuming", None)
            if consume_sample is not None:
                sample_args = [params, s_batch_ref, expanded, attn_bias, key]
                s_batch_ref = expanded = attn_bias = None
                return consume_sample(sample_args)
            out_coords = sample_stage(params, s_batch_ref, expanded, attn_bias, key)
            s_batch_ref = expanded = attn_bias = None
            return out_coords

        coords = run_stage("diffusion", _run_diffusion, total=sampler.num_steps, unit="steps")
        # The structural representations are dead past the rollout; the confidence
        # head reads the residue-level trunk instead.
        trunk = struct_ref = s_batch_ref = None
    token_mask = residue_batch.get("token_mask")
    atom_to_token_idx = residue_batch["atom_to_token_idx"]
    asym_id = residue_batch["asym_id"]
    del residue_batch
    n_out = int(coords.shape[0])
    if _stream_confidence(n_token, n_out):
        parts = []
        with stage_scope("confidence", total=n_out, unit="samples") as step:
            for i in range(n_out):
                coords_i = coords[i : i + 1]
                consume_conf = getattr(confidence_stage, "call_consuming", None)
                if i == n_out - 1 and consume_conf is not None:
                    conf_args = [
                        params,
                        conf_trunk,
                        coords_i,
                        rep_atoms,
                        atom_to_token_idx,
                        atom_to_tokatom_idx,
                        token_mask,
                        asym_id,
                    ]
                    conf_trunk = None
                    part = consume_conf(conf_args)
                else:
                    part = confidence_stage(
                        params,
                        conf_trunk,
                        coords_i,
                        rep_atoms,
                        atom_to_token_idx,
                        atom_to_tokatom_idx,
                        token_mask,
                        asym_id,
                    )
                if n_real_token is not None and n_real_atom is not None:
                    part = cut_af3_confidence(part, n_real_token, n_real_atom)
                parts.append(to_host_numpy(part))
                step(i + 1)
        confidence = concat_af3_confidence(parts)
    else:

        def _run_confidence() -> ConfidencePredictions | ReducedAf3Confidence:
            nonlocal conf_trunk
            consume_conf = getattr(confidence_stage, "call_consuming", None)
            if consume_conf is not None:
                conf_args = [
                    params,
                    conf_trunk,
                    coords,
                    rep_atoms,
                    atom_to_token_idx,
                    atom_to_tokatom_idx,
                    token_mask,
                    asym_id,
                ]
                conf_trunk = None
                return consume_conf(conf_args)
            return confidence_stage(
                params, conf_trunk, coords, rep_atoms, atom_to_token_idx, atom_to_tokatom_idx, token_mask, asym_id
            )

        confidence = run_stage(
            "confidence",
            _run_confidence,
            total=n_out,
            unit="samples",
        )
    return coords, confidence, distogram, report
