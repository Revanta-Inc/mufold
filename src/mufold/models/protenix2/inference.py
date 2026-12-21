from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Unpack

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float, PRNGKeyArray
from tensorferry import Pending, exists
from tensorferry.cache import CacheLike

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Assembly
from mufold.models.protenix2.catalog import CATALOG, DEFAULT_WEIGHTS
from mufold.models.protenix2.config import ModelConfig, protenix_v2
from mufold.models.protenix2.data.constants import PROTEIN_ONE_TO_CCD, STD_RESIDUES
from mufold.models.protenix2.data.features import pad_features
from mufold.models.protenix2.data.pipeline import JobFeatures, features_for_job
from mufold.models.protenix2.inputs import model_inputs
from mufold.models.protenix2.model.protenix import Protenix, TrunkOutputs, draw_trunk
from mufold.models.protenix2.summary import (
    CONTACT_THRESHOLD,
    DISTOGRAM_BINS,
    BinSpec,
    SummaryConfidence,
    rank_samples,
    summarize_sample,
)
from mufold.nn.alphafold3.confidence import (
    ReducedAf3Confidence,
    build_af3_confidence_outputs,
    compact_af3_outputs,
    contiguous_chain_ids,
    cut_af3_confidence,
    prepare_af3_summary_inputs,
)
from mufold.nn.alphafold3.heads import ConfidencePredictions
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.precision import (
    Precision,
    autocast,
    bf16_pair_carry,
    large_n_above,
    precision_dtype,
    resolve_precision,
)
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import (
    StageArgs,
    StageCache,
    call_consuming,
    offload_distogram,
    partition_params,
    run_confidence_samples,
    stage_compiler_options,
    staged_executables,
    streamed_coords_spec,
    widen_float32,
)
from mufold.options import (
    PredictionOptions,
    RandomKey,
    random_key,
    random_seed,
    resolve_triangle_kernels,
    sampling_config,
    should_keep_confidence_logits,
    validate_fold_options,
)
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.prepared import is_prefix_mask
from mufold.progress import run_stage
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    apply_af3_soft_msa,
    encode_soft_channels,
    prepare_soft_inputs,
    resolve_soft_rows,
    rounded_metadata,
)
from mufold.steering import (
    DEFAULT_STEERING_CONFIG,
    SteeringConfig,
    SteeringReport,
    bypass_report,
    sampled_report,
    steer,
)
from mufold.weights import DEFAULT_ROOT, checkpoint_path, resolve_catalog_checkpoint, root

__all__ = [
    "FoldOptions",
    "PadTo",
    "Prediction",
    "SamplerConfig",
    "compilation_cache",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]


def load_model(
    weights: str | Path | None = DEFAULT_WEIGHTS,
    *,
    config: ModelConfig | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Protenix]:
    """Start loading a converted checkpoint. The default catalog entry is `protenix-v2`."""
    entry, resolved = resolve_catalog_checkpoint(weights, family="protenix2", catalog=CATALOG, default=DEFAULT_WEIGHTS)
    if entry is not None:
        if root().rstrip("/") in {DEFAULT_ROOT.rstrip("/"), "s3://mu-fold/v1/weights"}:
            raise ValueError("Protenix-v2 requires a private MUFOLD_WEIGHTS root or an explicit checkpoint path")
        config = config or entry.config()
    filename = (entry or CATALOG[DEFAULT_WEIGHTS]).file
    if (entry is not None or str(weights) != str(resolved)) and not exists(resolved):
        resolved = checkpoint_path(
            None if entry is not None else weights, "protenix2", filename.removesuffix(".index.json")
        )
    shape = eqx.filter_eval_shape(Protenix, config or protenix_v2(), key=jax.random.key(0))
    prep = load_prepare(prepare, stacked=stacked, precision=precision)
    return load_weights_async(shape, resolved, prepare=prep, cache=cache)


def prepare(model: Protenix, *, dtype: Any = None) -> Protenix:
    """Hold each pairformer block list, and the diffusion transformer's, as one stacked runtime view."""
    return prepare_model(
        model,
        lambda m: (
            m.pairformer_stack.blocks,
            m.template_embedder.pairformer_stack.blocks,
            m.confidence_head.pairformer_stack.blocks,
            m.diffusion_module.diffusion_transformer.blocks,
        ),
        dtype=dtype,
    )


@dataclass(frozen=True, slots=True)
class Prediction(RankedPrediction):
    coords: np.ndarray | Float[Array, "n_sample n_atom 3"]
    confidence: ConfidenceOutputs
    distogram_logits: np.ndarray | Float[Array, "n_token n_token 64"]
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
            atom_token=self.job.compact_atom_token,
            asym_id=self.job.asym_id,
        )

    @property
    def ranking(self) -> np.ndarray:
        """Sample indices from best to worst ranking score."""
        return rank_samples(list(self.summaries))

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        from mufold.models.protenix2.postprocess import fix_cterminal_carboxyl_oxygens

        if self.job is None:
            raise ValueError("this prediction carries no job: samples() needs the one `predict` was given")
        if self.confidence.plddt_atom is None and self.confidence.plddt_token is None:
            raise ValueError("samples() needs the pLDDT head, which this prediction did not compute")
        coords = fix_cterminal_carboxyl_oxygens(np.asarray(self.coords, np.float32), self.job.atom_array)
        token_chain_index = contiguous_chain_ids(self.job.asym_id)
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=coords[i],
                atom_token=self.job.compact_atom_token,
                token_mol_type=self.job.token_mol_type,
                plddt_atom=None if self.confidence.plddt_atom is None else np.asarray(self.confidence.plddt_atom[i]),
                plddt_token=None if self.confidence.plddt_token is None else np.asarray(self.confidence.plddt_token[i]),
                pae=None if self.confidence.pae is None else np.asarray(self.confidence.pae[i]),
                ptm=summary.ptm,
                iptm=summary.iptm,
                pde=None if self.confidence.pde is None else np.asarray(self.confidence.pde[i]),
                ranking_score=summary.ranking_score,
                summary=summary.to_json(),
                components=self.job.components,
                chain_ptm=summary.chain_ptm,
                chain_pair_iptm=summary.chain_pair_iptm,
                token_chain_index=token_chain_index,
            )
            for i, summary in enumerate(self.summaries)
        ]


def _distogram_distribution(values: Any, **metadata: Any) -> DistanceDistribution:
    spec = BinSpec(DISTOGRAM_BINS.min_bin, DISTOGRAM_BINS.max_bin, values.shape[-1])
    return DistanceDistribution(
        values,
        bins=spec.centers(),
        boundaries=np.linspace(spec.min_bin, spec.max_bin, spec.no_bins - 1, dtype=np.float32),
        **metadata,
    )


_AA_COLUMNS = tuple(STD_RESIDUES[PROTEIN_ONE_TO_CCD[a]] for a in AMINO_ACIDS)
_MSA_GAP = 31
_NUM_RESTYPES = 32


class FoldOptions(PredictionOptions, total=False):
    """The keyword options `predict` and `precompile` share; an absent one takes the default `predict` documents."""

    sampler: SamplerConfig | None
    mc_dropout: bool | None
    msa_sampling: bool
    autotune_gemms: bool


def _resolve_job(
    job: Assembly | JobFeatures,
    key: RandomKey,
    soft_inputs: SoftInputs | None = None,
    *,
    featurize: Callable[..., JobFeatures] = features_for_job,
) -> tuple[JobFeatures, PRNGKeyArray, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray] | None]:
    resolved = random_key(key)
    if soft_inputs is not None:
        if isinstance(job, Assembly):
            k_feat, k_run = jax.random.split(resolved)
            rng = np.random.default_rng(random_seed(k_feat))
            prepared, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, lambda j: featurize(j, rng=rng))
            return prepared, k_run, rounded, probs_by_pos
        prepared, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, featurize)
        return prepared, resolved, rounded, probs_by_pos
    if isinstance(job, Assembly):
        k_feat, k_run = jax.random.split(resolved)
        return featurize(job, rng=np.random.default_rng(random_seed(k_feat))), k_run, (), None
    return job, resolved, (), None


def _apply_soft_batch(
    job: JobFeatures,
    batch: dict[str, Any],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
    *,
    abstract: bool = False,
) -> dict[str, Any]:
    rows, probs = resolve_soft_rows(job, probs_by_pos)
    out = dict(batch)
    if abstract:
        out["msa"] = jax.ShapeDtypeStruct((*out["msa"].shape, _NUM_RESTYPES), jnp.float32)
        return out
    res_enc, aln_enc, prof_enc = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, _NUM_RESTYPES)
    rows_idx = jnp.asarray(rows, dtype=jnp.int32)
    msa_oh, profile = apply_af3_soft_msa(
        job,
        out["msa"],
        out["profile"],
        rows,
        aln_enc,
        prof_enc,
        n_real_msa=max(int(job.features["msa"].shape[0]), 1),
        gap_token=_MSA_GAP,
        vocab_size=_NUM_RESTYPES,
    )
    out["restype"] = jnp.asarray(out["restype"], dtype=jnp.float32).at[rows_idx].set(res_enc)
    out["msa"] = msa_oh
    out["profile"] = profile
    return out


def predict[M: Protenix](
    model: M | Pending[M], job: Assembly | JobFeatures, *, key: RandomKey = 0, **options: Unpack[FoldOptions]
) -> Prediction:
    """Input preparation and stage compilation can overlap a pending model load."""
    return _run_predict(model, job, key=key, options=options)


def _run_predict[M: Protenix](
    model: M | Pending[M],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey,
    options: FoldOptions,
    featurize: Callable[..., JobFeatures] = features_for_job,
) -> Prediction:
    prepared, run_key, rounded, probs_by_pos = _resolve_job(job, key, options.get("soft_inputs"), featurize=featurize)
    return _predict(model, prepared, key=run_key, options=options, rounded=rounded, probs_by_pos=probs_by_pos)[0]


def _run_steered_predict[M: Protenix](
    model: M | Pending[M],
    job: Assembly | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey,
    config: SteeringConfig,
    options: FoldOptions,
    featurize: Callable[..., JobFeatures] = features_for_job,
) -> tuple[Prediction, SteeringReport]:
    prepared, run_key, rounded, probs_by_pos = _resolve_job(job, key, options.get("soft_inputs"), featurize=featurize)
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


def _run_precompile[M: Protenix](
    model: M | Pending[M],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey,
    options: FoldOptions,
    featurize: Callable[..., JobFeatures] = features_for_job,
) -> None:
    prepared, run_key, _, probs_by_pos = _resolve_job(job, key, options.get("soft_inputs"), featurize=featurize)
    shape = model.shape if isinstance(model, Pending) else model
    arrays, statics = _prepare(shape, prepared, run_key, options, abstract=True, probs_by_pos=probs_by_pos)
    _executables(shape, arrays, statics)


def steered_predict[M: Protenix](
    model: M | Pending[M],
    job: Assembly | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    **options: Unpack[FoldOptions],
) -> tuple[Prediction, SteeringReport]:
    return _run_steered_predict(model, job, objective=objective, key=key, config=config, options=options)


def _predict[M: Protenix](
    model: M | Pending[M],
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
    arrays, statics = _prepare(shape, job, key, options, probs_by_pos=probs_by_pos)
    if loading:
        _executables(shape, arrays, statics)  # while the weights arrive
    network = model.result() if loading else model
    token_mask, atom_mask = job.token_mask, job.atom_mask
    prefix = is_prefix_mask(token_mask) and is_prefix_mask(atom_mask)
    coords, raw_conf, distogram, report = _forward(
        network,
        arrays,
        statics,
        n_token=job.n_token if prefix else None,
        n_atom=job.n_atom if prefix else None,
        objective=objective,
        config=config,
    )
    coords, raw_conf, distogram = hpf_jax.to_numpy(
        compact_af3_outputs(coords, raw_conf, distogram, token_mask, atom_mask)
    )
    summaries = _summarize(job, coords, raw_conf, distogram, statics["n_cycle"])
    return Prediction(
        coords=coords,
        confidence=build_af3_confidence_outputs(summaries, job.compact_atom_token, job.n_token, raw_conf),
        distogram_logits=distogram,
        summaries=summaries,
        job=job,
        rounded_residues=rounded,
    ), report


def precompile[M: Protenix](
    model: M | Pending[M],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile everything `predict` will need for `job`, without running it."""
    _run_precompile(model, job, key=key, options=options)


def _prepare(
    model: Protenix,
    job: JobFeatures,
    key: RandomKey,
    options: FoldOptions,
    *,
    abstract: bool = False,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The stages' array arguments and static arguments for one job (shared by `predict` and `precompile`)."""
    validate_fold_options(options, FoldOptions)
    key = random_key(key)
    sampler = sampling_config(
        options.get("sampler") or SamplerConfig(),
        sampling_steps=options.get("sampling_steps"),
        num_samples=options.get("num_samples"),
    )
    trimul_kernel, triattn_kernel = resolve_triangle_kernels(options)
    keep_logits = should_keep_confidence_logits(options)
    recycling_steps = resolve_recycling_steps(options.get("recycling_steps"), default=model.config.n_cycle - 1)
    features = job.features
    pad_to = options.get("pad_to")
    pre_padded = any(
        k in features and not bool(np.asarray(features[k], dtype=bool).all())
        for k in ("token_mask", "atom_mask", "msa_row_mask")
    )
    padded = pad_to is not None or pre_padded
    if pad_to is not None:
        features = pad_features(features, tokens=pad_to.tokens, atoms=pad_to.atoms, msa_rows=pad_to.msa_rows)
    # Identical template slots are folded into one, except under PadTo: how many remain depends on the job.
    config = model.config
    batch = model_inputs(
        features,
        n_queries=config.n_queries,
        n_keys=config.n_keys,
        fold_templates=not padded,
        token_atom_width=config.max_atoms_per_token if padded else None,
        abstract=abstract,
    )
    soft_inputs = options.get("soft_inputs")
    if soft_inputs is not None and probs_by_pos is not None:
        batch = _apply_soft_batch(job, batch, soft_inputs, probs_by_pos, abstract=abstract)
    precision = resolve_precision(options.get("precision"))
    k_trunk, k_sample = jax.random.split(key)
    statics = {
        "n_cycle": recycling_steps + 1,
        "mc_dropout": options.get("mc_dropout"),
        "msa_sampling": options.get("msa_sampling", True),
        "sampler": sampler,
        "trimul_kernel": trimul_kernel,
        "triattn_kernel": triattn_kernel,
        "precision": precision,
        "autotune_gemms": options.get("autotune_gemms", False),
        "padded": padded,
        "keep_logits": keep_logits,
    }
    return (batch, k_trunk, k_sample), statics


def _summarize(
    job: JobFeatures,
    coords: Any,
    raw_conf: ConfidencePredictions | ReducedAf3Confidence,
    distogram: Any,
    n_cycle: int,
) -> tuple[SummaryConfidence, ...]:
    """Score each sample on the host, where the chain layout is plain data."""
    f = job.features
    asym_id = job.asym_id
    has_frame = np.asarray(f["has_frame"], bool)[job.token_mask]
    atom_token = job.compact_atom_token
    is_ligand = np.asarray(f["is_ligand"])[job.atom_mask]
    contact, coords_h, sample_scores = prepare_af3_summary_inputs(
        distogram=distogram,
        confidence=raw_conf,
        coords=coords,
        asym_id=asym_id,
        contact_mask=DISTOGRAM_BINS.centers() < CONTACT_THRESHOLD,
    )
    return tuple(
        summarize_sample(
            **sample_scores[i],
            contact_probs=contact,
            coords=coords_h[i],
            asym_id=asym_id,
            has_frame=has_frame,
            atom_to_token_idx=atom_token,
            is_ligand=is_ligand,
            num_recycles=n_cycle,
        )
        for i in range(coords_h.shape[0])
    )


def _forward(
    model: Protenix,
    arrays: tuple[Any, ...],
    statics: dict[str, Any],
    *,
    n_token: int | None = None,
    n_atom: int | None = None,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[Any, Any, Any, SteeringReport | None]:
    """Trunk, sampler and confidence, as three compiled graphs run in order."""
    batch, k_trunk, k_sample = arrays
    params, _ = partition_params(model)
    trunk_stage, sample_stage, confidence_stage = _executables(model, arrays, statics)
    trunk, distogram = run_stage(
        "trunk", lambda: trunk_stage(params, batch, k_trunk), total=statics["n_cycle"], unit="passes"
    )
    conf_trunk = trunk
    report = None
    if objective is not None:
        from mufold.models.protenix2.steering import SteeringAdapter, embed_inputs

        trunk, distogram = hpf_jax.to_jax((trunk, distogram))
        distribution = _distogram_distribution(distogram, token_mask=batch["token_mask"], asym_id=batch["asym_id"])
        embedded = embed_inputs(model, batch)
        adapter = SteeringAdapter(
            model,
            batch,
            distribution,
            statics["trimul_kernel"],
            statics["triattn_kernel"],
            statics["mc_dropout"],
            statics["msa_sampling"],
            statics["precision"],
            statics["padded"],
            embedded=embedded,
        )
        released, report = steer(adapter, adapter.state(trunk, distogram), objective, key=k_trunk, config=config)
        trunk, distogram = released.sampling_output_like(trunk), released.distribution.logits
        if config.confidence_trunk == "steered":
            conf_trunk = trunk
        del adapter, embedded, released, distribution
    n_tokens = int(batch["asym_id"].shape[0])
    distogram = offload_distogram(distogram, n_tokens, n_token)
    conf_offloaded: tuple[Any, Any, np.ndarray] | None = None
    if n_tokens > large_n_above():
        conf_offloaded = (conf_trunk.s_inputs, conf_trunk.s, np.asarray(hpf_jax.to_numpy(conf_trunk.z)))
        conf_trunk = None

    def _run_diffusion() -> Any:
        nonlocal trunk
        if conf_offloaded is not None or conf_trunk is not trunk:
            sample_args = [params, batch, trunk, k_sample]
            trunk = None
            return call_consuming(sample_stage, sample_args)
        return sample_stage(params, batch, trunk, k_sample)

    coords = run_stage("diffusion", _run_diffusion, total=statics["sampler"].num_steps, unit="steps")
    trunk = None

    def _run_conf_chunk(coords_slice: Any, is_last: bool) -> ConfidencePredictions | ReducedAf3Confidence:
        nonlocal conf_trunk, conf_offloaded
        consume = is_last or conf_offloaded is not None
        if conf_offloaded is not None:
            s_inputs, s, z_host = conf_offloaded
            args = [params, batch, TrunkOutputs(s_inputs=s_inputs, s=s, z=jnp.asarray(z_host)), coords_slice]
            if is_last:
                conf_offloaded = None
        else:
            args = [params, batch, conf_trunk, coords_slice]
            if is_last:
                conf_trunk = None
        return call_consuming(confidence_stage, args) if consume else confidence_stage(*args)

    confidence: ConfidencePredictions | ReducedAf3Confidence
    confidence, _ = run_confidence_samples(
        coords,
        _run_conf_chunk,
        n_tokens=n_tokens,
        single_sample=True,
        trim=None if (n_token is None or n_atom is None) else (lambda part: cut_af3_confidence(part, n_token, n_atom)),
    )
    conf_trunk = conf_offloaded = None
    return coords, confidence, distogram, report


# Compiled stages by input signature. Shapes are job-specific, so a new job compiles; a repeat reuses these.
compilation_cache = StageCache()


def _executables(model: Protenix, arrays: tuple[Any, ...], statics: dict[str, Any]) -> tuple[Any, ...]:
    """The three stages for these inputs, compiled once per signature (the bound bodies under a trace)."""
    check_weight_precision(model, statics["precision"])
    return staged_executables(
        compilation_cache,
        model,
        arrays,
        statics,
        bind=_bind_stages,
        options=stage_compiler_options(3, autotune_all=statics["autotune_gemms"]),
        plan=_stage_args,
        token_count=arrays[0]["asym_id"].shape[0],
    )


def _stage_args(params: Any, arrays: tuple[Any, ...]) -> tuple[StageArgs, ...]:
    """Each stage's arguments from the output shapes of the stages before it."""
    batch, k_trunk, k_sample = arrays
    n_tokens = int(batch["asym_id"].shape[0])

    def conf_args(outs: Sequence[Any]) -> tuple[Any, ...]:
        return (params, batch, outs[0][0], streamed_coords_spec(outs[1], n_tokens, single_sample=True))

    return (
        lambda outs: (params, batch, k_trunk),
        lambda outs: (params, batch, outs[0][0], k_sample),
        conf_args,
    )


def _bind_stages(static: Protenix, statics: Mapping[str, Any]) -> tuple[Callable[..., Any], ...]:
    sampler: SamplerConfig = statics["sampler"]
    kernels = {"trimul_kernel": statics["trimul_kernel"], "triattn_kernel": statics["triattn_kernel"]}
    dtype = precision_dtype(statics["precision"])

    padded: bool = statics["padded"]
    keep_logits: bool = statics["keep_logits"]

    def trunk(params: Any, batch: Any, key: Any) -> tuple[TrunkOutputs, Array]:
        model = eqx.combine(params, static)
        draws = draw_trunk(
            key,
            model.config,
            batch["msa_row_mask"],
            n_cycle=statics["n_cycle"],
            mc_dropout=statics["mc_dropout"],
            msa_sampling=statics["msa_sampling"],
        )
        n_tokens = int(batch["asym_id"].shape[0])
        keep_bf16_z = bf16_pair_carry(n_tokens, precision=statics["precision"])
        with autocast(dtype):
            out = model.embed_trunk(
                batch,
                draws,
                n_cycle=statics["n_cycle"],
                padded=padded,
                **kernels,
            )
            disto = model.distogram(out)
        # Return bfloat16 logits as float32 at normal N, avoiding a 20 GiB fp32 spike at large N.
        return out, (disto if keep_bf16_z else disto.astype(jnp.float32))

    def sample(params: Any, batch: Any, trunk: TrunkOutputs, key: Any) -> Array:
        model = eqx.combine(params, static)
        n_tokens = int(batch["asym_id"].shape[0])
        if bf16_pair_carry(n_tokens, precision=statics["precision"]):
            trunk = TrunkOutputs(s_inputs=widen_float32(trunk.s_inputs), s=widen_float32(trunk.s), z=trunk.z)
        else:
            trunk = widen_float32(trunk)
        with autocast(dtype):
            return model.sample_coordinates(batch, trunk, key=key, config=sampler, padded=padded)

    def confidence(
        params: Any, batch: Any, trunk: TrunkOutputs, coords: Array
    ) -> ConfidencePredictions | ReducedAf3Confidence:
        model = eqx.combine(params, static)
        with autocast(dtype):
            return model.confidence(batch, trunk, coords, padded=padded, keep_logits=keep_logits, **kernels)

    return trunk, sample, confidence
