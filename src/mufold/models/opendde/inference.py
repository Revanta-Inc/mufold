from collections.abc import Callable, Mapping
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

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Job
from mufold.models.opendde.catalog import CATALOG, DEFAULT_WEIGHTS
from mufold.models.opendde.config import ModelConfig, opendde_v1
from mufold.models.opendde.data.constants import GAP_RESTYPE, PROTEIN_ONE_TO_CCD, STD_RESIDUES
from mufold.models.opendde.data.constraints import DistanceConstraintLike, resolve_distance_constraint
from mufold.models.opendde.data.features import pad_features
from mufold.models.opendde.data.pipeline import JobFeatures, features_for_job
from mufold.models.opendde.model.opendde import OpenDDE, TrunkOutputs
from mufold.models.opendde.model.structural import present_role_pairs
from mufold.models.opendde.summary import (
    CONTACT_THRESHOLD,
    DISTOGRAM_BINS,
    BinSpec,
    SummaryConfidence,
    rank_samples,
    summarize_sample,
)
from mufold.nn.alphafold3.confidence import prepare_summary_inputs
from mufold.nn.alphafold3.heads import ConfidencePredictions
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.alphafold3.template import fold_template_slots, template_pair_features
from mufold.nn.atoms import token_atom_table
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, default_precision, precision_dtype, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import StageArgs, StageCache, partition_params, stage_compiler_options, staged_executables
from mufold.options import PredictionOptions, RandomKey, random_key, random_seed, sampling_config
from mufold.padding import PadTo
from mufold.prediction import RankedPrediction, Sample, make_sample
from mufold.progress import run_stage, stage_scope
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
    # Logits with a leading sample axis, on the residue token axis.
    confidence: ConfidencePredictions
    distogram: Float[Array, "n_token n_token n_bins"]
    summaries: tuple[SummaryConfidence, ...]
    job: JobFeatures | None = None
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(self.rounded_residues)

    @property
    def distogram_distribution(self) -> DistanceDistribution:
        if self.job is None:
            return _distogram_distribution(self.distogram)
        n_tok = self.job.n_token
        return _distogram_distribution(
            self.distogram,
            token_mask=self.job.token_mask[:n_tok],
            token_index=self.job.features["token_index"][:n_tok],
            atom_token=self.job.atom_token[self.job.atom_mask],
            asym_id=self.job.features["asym_id"][:n_tok],
        )

    @property
    def ranking(self) -> np.ndarray:
        """Sample indices from best to worst ranking score."""
        return rank_samples(list(self.summaries))

    def plddt(self) -> Float[Array, "n_sample n_atom"]:
        """Per-atom pLDDT of every sample, on the usual 0-100 scale."""
        if self.confidence.plddt is None:
            raise ValueError("this prediction did not compute pLDDT")
        n_bins = self.confidence.plddt.shape[-1]
        centers = (jnp.arange(n_bins) + 0.5) * (100.0 / n_bins)
        return jax.nn.softmax(self.confidence.plddt, axis=-1) @ centers

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        from mufold.models.opendde.postprocess import repair_terminal_oxt

        if self.job is None:
            raise ValueError("this prediction carries no job: samples() needs the one `predict` was given")
        if self.confidence.plddt is None:
            raise ValueError("samples() needs the pLDDT head, which this prediction did not compute")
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
                atom_plddt=100 * summary.plddt_per_atom,
                pae=None if self.confidence.pae is None else summary.pae,
                ptm=summary.ptm,
                iptm=summary.iptm,
                pde=None if self.confidence.pde is None else summary.pde,
                ranking_score=summary.ranking_score,
                summary=summary.to_json(),
                components=self.job.components,
            )
            for i, summary in enumerate(self.summaries)
        ]


def _to_stage_array(value: Any, dtype: Any = None, *, abstract: bool = False) -> Any:
    """Place ``value`` on device, or return its abstract ``ShapeDtypeStruct`` for shape-only precompile."""
    if not abstract:
        return jnp.asarray(value) if dtype is None else jnp.asarray(value, dtype)
    arr = np.asarray(value)
    target = arr.dtype if dtype is None else jnp.dtype(dtype)
    return jax.ShapeDtypeStruct(arr.shape, jax.dtypes.canonicalize_dtype(target))


def _as_jax(features: dict[str, np.ndarray], keys: tuple[str, ...], *, abstract: bool = False) -> dict[str, Any]:
    return {key: _to_stage_array(features[key], abstract=abstract) for key in keys if key in features}


# Atom-level features the diffusion branch reads, under the names it expects.
_ATOM_KEYS = (
    "ref_pos",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
    "d_lm",
    "v_lm",
)


def _msa_block(f: dict[str, np.ndarray], *, padded: bool = False, abstract: bool = False) -> dict[str, Any] | None:
    """The alignment features the trunk reads, or None when there is no MSA."""
    if "msa" not in f:
        return None
    msa = np.asarray(f["msa"])
    if msa.ndim == 3 and msa.shape[-1] == 32:
        msa_dev = (
            jax.ShapeDtypeStruct(msa.shape[:2], jnp.int8)
            if abstract
            else jnp.asarray(msa.argmax(axis=-1).astype(np.int8))
        )
    elif np.issubdtype(msa.dtype, np.integer):
        msa_dev = _to_stage_array(msa, np.int8, abstract=abstract)
    else:
        msa_dev = _to_stage_array(msa, jnp.float32, abstract=abstract)
    out: dict[str, Any] = {"msa": msa_dev}
    for key in ("has_deletion", "deletion_value"):
        if key in f:
            out[key] = _to_stage_array(f[key], jnp.float32, abstract=abstract)
    if padded and "msa_mask" in f:
        out["msa_mask"] = _to_stage_array(f["msa_mask"], np.uint8, abstract=abstract)
    return out


def _template_raw_slots(
    f: dict[str, Any], *, fold: bool = True, abstract: bool = False
) -> tuple[tuple[dict[str, Any], Any], Any] | None:
    """Compact raw template tensors ``((raw, valid), multiplicity)`` assembled per slot inside the trunk scan."""
    if "template_distogram" not in f:
        return None
    if fold:
        template_feats = {k: np.asarray(v) for k, v in f.items() if k.startswith("template_")}
        src, multiplicity = fold_template_slots(template_feats)
        mult_dev = _to_stage_array(multiplicity, jnp.float32, abstract=abstract)
    else:
        src = f
        mult_dev = (
            jax.ShapeDtypeStruct((len(f["template_aatype"]),), jnp.float32)
            if abstract
            else jnp.ones(len(f["template_aatype"]), jnp.float32)
        )
    dgram_np = np.asarray(src["template_distogram"])
    if abstract:
        dgram_dev = jax.ShapeDtypeStruct(dgram_np.shape, jnp.uint8)
    else:
        dgram_dev = (
            jnp.zeros(dgram_np.shape, jnp.uint8)
            if not dgram_np.any()
            else jnp.asarray(dgram_np.astype(np.uint8, copy=False))
        )
    pb_dev = _to_stage_array(src["template_pseudo_beta_mask"], jnp.float32, abstract=abstract)
    raw = {
        "template_distogram": dgram_dev,
        "template_pseudo_beta_mask": pb_dev,
        "template_aatype": _to_stage_array(src["template_aatype"], jnp.int32, abstract=abstract),
        "template_unit_vector": _to_stage_array(src["template_unit_vector"], jnp.float32, abstract=abstract),
        "template_backbone_frame_mask": _to_stage_array(
            src["template_backbone_frame_mask"], jnp.float32, abstract=abstract
        ),
    }
    if abstract:
        valid = jax.ShapeDtypeStruct(pb_dev.shape, jnp.float32)
    elif "token_mask" in f:
        tm = jnp.asarray(f["token_mask"], bool)
        pair_mask = (tm[:, None] & tm[None, :]).astype(jnp.float32)
        valid = pb_dev * pair_mask[None]
    else:
        valid = pb_dev
    return (raw, valid), mult_dev


def _template_slots(f: dict[str, Any], *, fold: bool = True) -> tuple[Array, Array] | None:
    """The template block (optionally folding identical slots) and each block's slot count."""
    if "template_distogram" not in f:
        return None
    token_mask = None if "token_mask" not in f else jnp.asarray(f["token_mask"], bool)
    if fold:
        template_feats = {k: np.asarray(v) for k, v in f.items() if k.startswith("template_")}
        folded, multiplicity = fold_template_slots(template_feats)
        block = _template_block(folded, token_mask=token_mask)
        assert block is not None
        return block, jnp.asarray(multiplicity)
    block = _template_block(f, token_mask=token_mask)
    assert block is not None
    return block, jnp.ones(block.shape[0], jnp.float32)


def _template_block(f: dict[str, Any], *, token_mask: Array | None = None) -> Float[Array, "n_templ n n 108"] | None:
    """Assemble per-template arrays into the embedder's concatenated block."""
    if "template_distogram" not in f:
        return None
    pair_mask = None if token_mask is None else (token_mask[:, None] & token_mask[None, :]).astype(jnp.float32)
    blocks = []
    for i in range(len(f["template_aatype"])):
        pb = jnp.asarray(f["template_pseudo_beta_mask"][i])
        valid = pb if pair_mask is None else pb * pair_mask
        blocks.append(
            template_pair_features(
                distogram=jnp.asarray(f["template_distogram"][i]),
                pseudo_beta_mask=pb,
                aatype=jnp.asarray(f["template_aatype"][i]),
                unit_vector=jnp.asarray(f["template_unit_vector"][i]),
                backbone_frame_mask=jnp.asarray(f["template_backbone_frame_mask"][i]),
                valid=valid,
            )
        )
    return jnp.stack(blocks)


# Under ``precision="bf16"``, all four stages autocast (use ``precision="fp32"`` for full float32).
BF16_CONFIDENCE_ABOVE = 0
BF16_SAMPLER_ABOVE = 0


def _float32(tree: Any) -> Any:
    """Every floating array of `tree` as float32."""
    return jax.tree.map(lambda a: a.astype(jnp.float32) if jnp.issubdtype(a.dtype, jnp.floating) else a, tree)


def _distogram_distribution(values: Any, **metadata: Any) -> DistanceDistribution:
    spec = BinSpec(DISTOGRAM_BINS.min_bin, DISTOGRAM_BINS.max_bin, values.shape[-1])
    return DistanceDistribution(
        values,
        representation="logits",
        bins=spec.centers(),
        boundaries=np.linspace(spec.min_bin, spec.max_bin, spec.no_bins - 1, dtype=np.float32),
        **metadata,
    )


_AA_COLUMNS = tuple(STD_RESIDUES[PROTEIN_ONE_TO_CCD[a]] for a in AMINO_ACIDS)
_NUM_RESTYPES = 32


class FoldOptions(PredictionOptions, total=False):
    """Common prediction controls plus the native sampler, padding, constraint, and compiler settings."""

    sampler: SamplerConfig | None
    trimul_kernel: TriangleKernel | None
    triatt_kernel: TriangleKernel | None
    autotune_gemms: bool
    pad_to: PadTo | None
    soft_inputs: SoftInputs | None
    distance_constraint: DistanceConstraintLike | None
    msa_sampling: bool
    msa_depth: int | None


def _resolve_job(
    job: Job | JobFeatures,
    key: RandomKey,
    soft_inputs: SoftInputs | None = None,
    distance_constraint: DistanceConstraintLike | None = None,
) -> tuple[JobFeatures, PRNGKeyArray, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray] | None]:
    resolved = random_key(key)
    if soft_inputs is not None:
        if isinstance(job, Job):
            k_feat, k_run = jax.random.split(resolved)
            rng = np.random.default_rng(random_seed(k_feat))
            prepared, rounded, probs_by_pos = prepare_soft_inputs(
                job,
                soft_inputs,
                lambda j: features_for_job(j, rng=rng, distance_constraint=distance_constraint),
            )
            return prepared, k_run, rounded, probs_by_pos
        prepared, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, features_for_job)
        if distance_constraint is not None:
            prepared = _attach_distance_constraint(prepared, distance_constraint)
        return prepared, resolved, rounded, probs_by_pos
    if isinstance(job, Job):
        k_feat, k_run = jax.random.split(resolved)
        prepared = features_for_job(
            job,
            rng=np.random.default_rng(random_seed(k_feat)),
            distance_constraint=distance_constraint,
        )
        return prepared, k_run, (), None
    if distance_constraint is not None:
        job = _attach_distance_constraint(job, distance_constraint)
    return job, resolved, (), None


def _attach_distance_constraint(job: JobFeatures, distance_constraint: DistanceConstraintLike) -> JobFeatures:
    tensor = resolve_distance_constraint(
        distance_constraint,
        job.atom_array,
        job.features["atom_to_token_idx"],
        job.n_token,
    )
    return JobFeatures(
        name=job.name,
        features={**job.features, "distance_constraint": tensor},
        atom_array=job.atom_array,
        components=job.components,
    )


def _apply_soft_inputs(
    job: JobFeatures,
    residue_batch: dict[str, Any],
    msa_block: dict[str, Any] | None,
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    rows, probs = resolve_soft_rows(job, probs_by_pos)
    res_enc, aln_enc, prof_enc = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, _NUM_RESTYPES)

    res_out = dict(residue_batch)
    restype = np.asarray(res_out["restype"], dtype=np.float32).copy()
    restype[rows] = res_enc
    res_out["restype"] = jnp.asarray(restype)

    if msa_block is None:
        # Native OpenDDE keeps profile all-zero when no MSA is supplied (matches OpenDDEDesignFeatures).
        return res_out, None

    msa_out = dict(msa_block)
    msa_oh, profile = apply_af3_soft_msa(
        job,
        np.asarray(msa_out["msa"], dtype=np.int32),
        np.asarray(res_out["profile"], dtype=np.float32),
        rows,
        aln_enc,
        prof_enc,
        n_real_msa=max(int(job.features["msa"].shape[0]), 1),
        gap_token=GAP_RESTYPE,
        vocab_size=_NUM_RESTYPES,
    )
    msa_out["msa"] = jnp.asarray(msa_oh)
    res_out["profile"] = jnp.asarray(profile)
    return res_out, msa_out


def _cut_confidence(confidence: ConfidencePredictions, n_token: int, n_atom: int) -> ConfidencePredictions:
    """Trim padded confidence outputs back to ``(n_token, n_atom)``, skipping already-trimmed arrays."""

    def pairs(x: Array | None) -> Array | None:
        if x is None or (x.shape[1] == n_token and x.shape[2] == n_token):
            return x
        return x[:, :n_token, :n_token]

    def atoms(x: Array | None) -> Array | None:
        if x is None or x.shape[1] == n_atom:
            return x
        return x[:, :n_atom]

    return ConfidencePredictions(
        plddt=atoms(confidence.plddt),
        pae=pairs(confidence.pae),
        pde=pairs(confidence.pde),
        resolved=atoms(confidence.resolved),
    )


def _cut(
    coords: Array, confidence: ConfidencePredictions, distogram: Array, n_token: int, n_atom: int
) -> tuple[Array, ConfidencePredictions, Array]:
    """Trim padded outputs back to the job's real tokens and atoms (a no-op when unpadded)."""
    return (
        coords if coords.shape[1] == n_atom else coords[:, :n_atom],
        _cut_confidence(confidence, n_token, n_atom),
        distogram
        if (distogram.shape[0] == n_token and distogram.shape[1] == n_token)
        else distogram[:n_token, :n_token],
    )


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
    coords, confidence, distogram, report = _forward(
        network,
        *arrays,
        **statics,
        n_real_token=job.n_token,
        n_real_atom=job.n_atom,
        autotune_gemms=autotune_gemms,
        objective=objective,
        config=config,
    )
    coords, confidence, distogram = _cut(coords, confidence, distogram, job.n_token, job.n_atom)
    return Prediction(
        name=job.name,
        coords=coords,
        confidence=confidence,
        distogram=distogram,
        summaries=_summarize(job, coords, confidence, distogram, statics["n_cycle"]),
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


def _prepare(
    model: OpenDDE,
    job: JobFeatures,
    key: RandomKey,
    *,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
    abstract: bool = False,
    **options: Unpack[FoldOptions],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    unknown = options.keys() - FoldOptions.__annotations__.keys()
    if unknown:
        raise TypeError(f"unexpected prediction options: {', '.join(sorted(unknown))}")
    n_cycle = resolve_recycling_steps(options.get("recycling_steps"), default=model.config.n_cycle - 1) + 1
    key_arr = random_key(key)
    sampler = sampling_config(
        options.get("sampler") or SamplerConfig(),
        sampling_steps=options.get("sampling_steps"),
        num_samples=options.get("num_samples"),
    )
    kernel = check_kernel(options.get("kernel", "auto"))
    trimul_kernel = options.get("trimul_kernel")
    triatt_kernel = options.get("triatt_kernel")
    trimul_kernel = check_kernel(kernel if trimul_kernel is None else trimul_kernel)
    triatt_kernel = check_kernel(kernel if triatt_kernel is None else triatt_kernel)
    precision = resolve_precision(options.get("precision"))
    pad_to = options.get("pad_to")
    f = job.features
    pre_padded = any(
        k in f and not bool(np.asarray(f[k], dtype=bool).all())
        for k in ("token_mask", "structural_token_mask", "atom_mask", "msa_row_mask", "msa_mask")
    )
    padded = pad_to is not None or pre_padded
    if pad_to is not None:
        # Compact 3D one-hot [S, N, 32] msa to 2D int8 before padding (128x smaller host & GPU buffers).
        if "msa" in f and np.asarray(f["msa"]).ndim == 3 and np.asarray(f["msa"]).shape[-1] == 32:
            f = {**f, "msa": np.asarray(f["msa"]).argmax(axis=-1).astype(np.int8)}
        structural_tokens = 2 * pad_to.tokens if pad_to.structural_tokens is None else pad_to.structural_tokens
        f = pad_features(
            f,
            tokens=pad_to.tokens,
            atoms=pad_to.atoms,
            structural_tokens=structural_tokens,
            msa_rows=pad_to.msa_rows,
            n_queries=model.config.n_queries,
            n_keys=model.config.n_keys,
        )
    n_token = len(f["token_index"])
    n_atom = len(f["ref_pos"])
    n_structural = len(f["structural_token_index"])
    asym_id = _to_stage_array(f["asym_id"], abstract=abstract)
    residue_index = _to_stage_array(f["residue_index"], abstract=abstract)
    entity_id = _to_stage_array(f["entity_id"], abstract=abstract)
    sym_id = _to_stage_array(f["sym_id"], abstract=abstract)
    cyclic_period = (
        _to_stage_array(f["cyclic_period"], jnp.int32, abstract=abstract) if "cyclic_period" in f else None
    )
    parent_idx = _to_stage_array(f["parent_residue_idx"], abstract=abstract)
    atom_mask = np.asarray(f["atom_mask"], dtype=bool) if "atom_mask" in f else np.ones(n_atom, dtype=bool)
    width = model.config.max_atoms_per_token if padded else None
    residue_batch: dict[str, Any] = {
        **_as_jax(f, _ATOM_KEYS, abstract=abstract),
        "atom_to_token_idx": _to_stage_array(f["atom_to_token_idx"], abstract=abstract),
        "restype": _to_stage_array(f["restype"], jnp.float32, abstract=abstract),
        "profile": _to_stage_array(f["profile"], abstract=abstract),
        "deletion_mean": _to_stage_array(f["deletion_mean"], abstract=abstract),
        "token_bonds": _to_stage_array(f["token_bonds"], abstract=abstract),
        "asym_id": asym_id,
        "residue_index": residue_index,
        "entity_id": entity_id,
        "token_index": _to_stage_array(f["token_index"], abstract=abstract),
        "sym_id": sym_id,
    }
    if cyclic_period is not None:
        residue_batch["cyclic_period"] = cyclic_period
    if "distance_constraint" in f:
        if model.constraint_embedder is None:
            raise ValueError("distance_constraint needs a model with the constraint embedder (opendde_v2)")
        residue_batch["distance_constraint"] = _to_stage_array(f["distance_constraint"], jnp.float32, abstract=abstract)
    if padded:
        residue_batch["token_mask"] = (
            _to_stage_array(f["token_mask"], bool, abstract=abstract)
            if "token_mask" in f
            else (jax.ShapeDtypeStruct((n_token,), jnp.bool_) if abstract else jnp.ones(n_token, bool))
        )
        residue_batch["atom_mask"] = _to_stage_array(atom_mask, bool, abstract=abstract)
    structural = {
        "parent_residue_idx": parent_idx,
        "subtoken_role_id": _to_stage_array(f["subtoken_role_id"], abstract=abstract),
        "asym_id": asym_id,
        "structural_polymer_type": _to_stage_array(f["structural_polymer_type"], abstract=abstract),
        "prev_parent_residue_idx": _to_stage_array(f["prev_parent_residue_idx"], abstract=abstract),
        "next_parent_residue_idx": _to_stage_array(f["next_parent_residue_idx"], abstract=abstract),
    }
    if padded:
        structural["token_mask"] = (
            _to_stage_array(f["structural_token_mask"], bool, abstract=abstract)
            if "structural_token_mask" in f
            else (jax.ShapeDtypeStruct((n_structural,), jnp.bool_) if abstract else jnp.ones(n_structural, bool))
        )
    # On the structural axis the relative position encoding is indexed by each
    # subtoken's parent residue, so twins of one residue stay adjacent.
    structural_batch: dict[str, Any] = {
        **_as_jax(f, _ATOM_KEYS, abstract=abstract),
        "atom_to_token_idx": _to_stage_array(f["atom_to_structural_token_idx"], abstract=abstract),
        "asym_id": jax.ShapeDtypeStruct((n_structural,), asym_id.dtype) if abstract else asym_id[parent_idx],
        "residue_index": (
            jax.ShapeDtypeStruct((n_structural,), residue_index.dtype) if abstract else residue_index[parent_idx]
        ),
        "entity_id": jax.ShapeDtypeStruct((n_structural,), entity_id.dtype) if abstract else entity_id[parent_idx],
        "token_index": _to_stage_array(f["structural_token_index"], abstract=abstract),
        "sym_id": jax.ShapeDtypeStruct((n_structural,), sym_id.dtype) if abstract else sym_id[parent_idx],
    }
    if cyclic_period is not None:
        structural_batch["cyclic_period"] = (
            jax.ShapeDtypeStruct((n_structural,), cyclic_period.dtype) if abstract else cyclic_period[parent_idx]
        )
    if padded:
        structural_batch["atom_mask"] = _to_stage_array(atom_mask, bool, abstract=abstract)
    try:
        s_idx, s_mask = token_atom_table(
            np.asarray(f["atom_to_structural_token_idx"]), atom_mask, n_structural, width=width
        )
    except ValueError:
        pass
    else:
        structural_batch["token_atom_index"] = _to_stage_array(s_idx, abstract=abstract)
        structural_batch["token_atom_mask"] = _to_stage_array(s_mask, abstract=abstract)
    rep_atoms = np.flatnonzero(f["distogram_rep_atom_mask"])
    if len(rep_atoms) < n_token:
        rep_atoms = np.pad(rep_atoms, (0, n_token - len(rep_atoms)), constant_values=n_atom - 1)
    n_roles = model.structural_token_expander.n_roles
    role_pairs = tuple(range(n_roles * n_roles)) if padded else present_role_pairs(f["subtoken_role_id"], n_roles)
    msa_block = _msa_block(f, padded=padded, abstract=abstract)
    soft_inputs = options.get("soft_inputs")
    if soft_inputs is not None and probs_by_pos is not None:
        if abstract:
            if msa_block is not None:
                msa_block = {
                    **msa_block,
                    "msa": jax.ShapeDtypeStruct((*msa_block["msa"].shape[:2], _NUM_RESTYPES), jnp.float32),
                }
        else:
            residue_batch, msa_block = _apply_soft_inputs(job, residue_batch, msa_block, soft_inputs, probs_by_pos)
    arrays = (
        residue_batch,
        structural,
        structural_batch,
        msa_block,
        _template_raw_slots(f, fold=not padded, abstract=abstract),
        _to_stage_array(rep_atoms, abstract=abstract),
        _to_stage_array(f["atom_to_tokatom_idx"], abstract=abstract),
        jax.ShapeDtypeStruct(key_arr.shape, key_arr.dtype) if abstract else key_arr,
    )
    msa_depth = options.get("msa_depth")
    if msa_depth is not None and (not isinstance(msa_depth, int) or isinstance(msa_depth, bool) or msa_depth < 1):
        raise ValueError("msa_depth must be a positive integer")
    statics = {
        "n_token": n_token,
        "n_cycle": n_cycle,
        "sampler": sampler,
        "role_pairs": role_pairs,
        "trimul_kernel": trimul_kernel,
        "triatt_kernel": triatt_kernel,
        "precision": precision,
        "msa_sampling": options.get("msa_sampling", True),
        "msa_depth": msa_depth,
    }
    return arrays, statics


def _summarize(
    job: JobFeatures,
    coords: Float[Array, "n_sample n_atom 3"],
    confidence: ConfidencePredictions,
    distogram: Float[Array, "n_token n_token n_bins"],
    n_cycle: int,
) -> tuple[SummaryConfidence, ...]:
    """Score each sample on the host, where the chain layout is plain data."""
    if confidence.plddt is None or confidence.pae is None or confidence.pde is None:
        raise ValueError("summaries need the pLDDT, PAE and PDE heads")
    f = job.features
    n_tok, n_atom = job.n_token, job.n_atom
    breaks = np.linspace(DISTOGRAM_BINS.min_bin, DISTOGRAM_BINS.max_bin, DISTOGRAM_BINS.no_bins - 1, dtype=np.float32)
    contact, coords_host, sample_scores = prepare_summary_inputs(
        distogram=distogram,
        plddt=confidence.plddt,
        pae=confidence.pae,
        pde=confidence.pde,
        coords=coords,
        asym_id=f["asym_id"][:n_tok],
        contact_mask=np.concatenate([breaks, np.array([np.inf], np.float32)]) <= CONTACT_THRESHOLD,
    )
    return tuple(
        summarize_sample(
            **sample_scores[i],
            contact_probs=contact,
            coords=coords_host[i],
            asym_id=f["asym_id"][:n_tok],
            has_frame=f["has_frame"][:n_tok],
            atom_to_token_idx=f["atom_to_token_idx"][:n_atom],
            is_ligand=f["is_ligand"][:n_atom],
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
    triatt_kernel: TriangleKernel,
    precision: Precision = "fp32",
    msa_sampling: bool = True,
    msa_depth: int | None = None,
    n_real_token: int | None = None,
    n_real_atom: int | None = None,
    autotune_gemms: bool = False,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[
    Float[Array, "n_sample n_atom 3"],
    ConfidencePredictions,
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
        "triatt_kernel": triatt_kernel,
        "precision": precision,
        "msa_sampling": msa_sampling,
        "msa_depth": msa_depth,
    }
    params, _ = partition_params(model)
    trunk_stage, expand_stage, sample_stage, confidence_stage = _executables(model, arrays, statics, autotune_gemms)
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

        embedded = embed_inputs(model, residue_batch, n_token)
        adapter = SteeringAdapter(
            model,
            residue_batch,
            msa,
            template_features,
            _distogram_distribution(
                distogram, token_mask=residue_batch.get("token_mask"), asym_id=structural["asym_id"]
            ),
            trimul_kernel,
            triatt_kernel,
            precision,
            msa_sampling=msa_sampling,
            msa_depth=msa_depth,
            embedded=embedded,
        )
        released, report = steer(adapter, adapter.state(trunk, distogram), objective, key=key, config=config)
        trunk, distogram = released.sampling_output_like(trunk), jnp.asarray(released.distribution.values)
        if config.confidence_trunk == "steered":
            conf_trunk = trunk
        del adapter, embedded, released
    # Template and MSA inputs are dead past the trunk; drop references so BFC can reuse their VRAM.
    del msa, template_features, arrays

    def _run_diffusion(s_batch: Any, struct: Any) -> Array:
        expanded, attn_bias = expand_stage(params, trunk, struct)
        return sample_stage(params, s_batch, expanded, attn_bias, key)

    coords = run_stage("diffusion", _run_diffusion, structural_batch, structural, total=sampler.num_steps, unit="steps")
    # The structural representations are dead past the rollout; the confidence
    # head reads the residue-level trunk instead.
    del structural, structural_batch
    token_mask = residue_batch.get("token_mask")
    atom_to_token_idx = residue_batch["atom_to_token_idx"]
    del residue_batch
    n_out = int(coords.shape[0])
    if _stream_confidence(n_token, n_out):
        parts = []
        with stage_scope("confidence", total=n_out, unit="samples") as step:
            for i in range(n_out):
                part = confidence_stage(
                    params, conf_trunk, coords[i : i + 1], rep_atoms, atom_to_token_idx, atom_to_tokatom_idx, token_mask
                )
                if n_real_token is not None and n_real_atom is not None:
                    part = _cut_confidence(part, n_real_token, n_real_atom)
                parts.append(jax.device_get(part))
                step(i + 1)

        def _cat_host(name: str) -> Array | None:
            vals = [getattr(p, name) for p in parts]
            if vals[0] is None:
                return None
            cat = np.concatenate([np.asarray(v) for v in vals], axis=0)
            cpus = jax.devices("cpu")
            return jax.device_put(cat, cpus[0]) if cpus else jnp.asarray(cat)

        confidence = ConfidencePredictions(
            plddt=_cat_host("plddt"),
            pae=_cat_host("pae"),
            pde=_cat_host("pde"),
            resolved=_cat_host("resolved"),
        )
    else:
        confidence = run_stage(
            "confidence",
            lambda: confidence_stage(
                params, conf_trunk, coords, rep_atoms, atom_to_token_idx, atom_to_tokatom_idx, token_mask
            ),
            total=n_out,
            unit="samples",
        )
    return coords, confidence, distogram, report


# Above this token count, score multi-sample confidence one sample per call and move each sample's
# [N, N, 64] PAE/PDE logits off GPU before scoring the next sample.
STREAM_CONFIDENCE_ABOVE = 1536


def _stream_confidence(n_tokens: int, num_samples: int) -> bool:
    return num_samples > 1 and n_tokens > STREAM_CONFIDENCE_ABOVE


compilation_cache = StageCache()


def _executables(
    model: OpenDDE,
    arrays: tuple[Any, ...],
    statics: dict[str, Any],
    autotune_gemms: bool,
) -> tuple[Callable[..., Any], ...]:
    check_weight_precision(model, statics["precision"])
    return staged_executables(
        compilation_cache,
        model,
        arrays,
        statics,
        bind=_bind_stages,
        options=stage_compiler_options(4, autotune_all=autotune_gemms),
        plan=lambda params, arrs: _stage_args(params, arrs, n_token=statics["n_token"]),
        token_count=statics["n_token"],
    )


def _stage_args(params: Any, arrays: tuple[Any, ...], *, n_token: int) -> tuple[StageArgs, ...]:
    batch, structural, structural_batch, msa, templates, rep_atoms, tokatom, key = arrays
    token_mask = batch.get("token_mask")

    def conf_coords(coords_out: Any) -> Any:
        if _stream_confidence(n_token, coords_out.shape[0]):
            return jax.ShapeDtypeStruct((1, *coords_out.shape[1:]), coords_out.dtype)
        return coords_out

    return (
        lambda outs: (params, batch, msa, templates, key),
        lambda outs: (params, outs[0][0], structural),
        lambda outs: (params, structural_batch, *outs[1], key),
        lambda outs: (
            params,
            outs[0][0],
            conf_coords(outs[2]),
            rep_atoms,
            batch["atom_to_token_idx"],
            tokatom,
            token_mask,
        ),
    )


def _bind_stages(static: OpenDDE, statics: Mapping[str, Any]) -> tuple[Callable[..., Any], ...]:
    kernels = {"trimul_kernel": statics["trimul_kernel"], "triatt_kernel": statics["triatt_kernel"]}
    dtype = precision_dtype(statics.get("precision", "fp32"))
    n_token = statics["n_token"]
    sampler_dtype = dtype if n_token > BF16_SAMPLER_ABOVE else None
    confidence_dtype = dtype if n_token > BF16_CONFIDENCE_ABOVE else None
    msa_sampling: bool = statics.get("msa_sampling", True)
    msa_depth: int | None = statics.get("msa_depth")

    def trunk(params: Any, batch: Any, msa: Any, templates: Any, key: Any = None) -> Any:
        model = eqx.combine(params, static)
        msa_key = jax.random.fold_in(key, 1) if msa_sampling and key is not None else None
        return _trunk_stage(
            model,
            batch,
            msa,
            templates,
            n_token=n_token,
            n_cycle=statics["n_cycle"],
            msa_key=msa_key,
            msa_depth=msa_depth,
            dtype=dtype,
            **kernels,
        )

    def expand(params: Any, trunk: Any, structural: Any) -> Any:
        with autocast(dtype):
            return _expand_stage(
                eqx.combine(params, static),
                trunk,
                structural,
                role_pairs=statics["role_pairs"],
                **kernels,
            )

    def sample(params: Any, batch: Any, expanded: Any, attn_bias: Any, key: Any) -> Any:
        # Use float32 inputs for sampling without autocast.
        if sampler_dtype is None:
            expanded, attn_bias = _float32((expanded, attn_bias))
        with autocast(sampler_dtype):
            return _sample_stage(
                eqx.combine(params, static), batch, expanded, attn_bias, key, sampler=statics["sampler"]
            )

    def confidence(params: Any, trunk: Any, coords: Any, *atom_maps: Any) -> Any:
        if confidence_dtype is None:
            trunk = _float32(trunk)
        with autocast(confidence_dtype):
            return _confidence_stage(eqx.combine(params, static), trunk, coords, *atom_maps, **kernels)

    return trunk, expand, sample, confidence


def _trunk_stage(
    model: OpenDDE,
    residue_batch: dict[str, Any],
    msa: dict[str, Any] | None,
    templates: tuple[Any, Array] | None,
    *,
    n_token: int,
    n_cycle: int | None,
    trimul_kernel: TriangleKernel,
    triatt_kernel: TriangleKernel,
    msa_key: PRNGKeyArray | None = None,
    msa_depth: int | None = None,
    dtype: Any = None,
) -> tuple[TrunkOutputs, Float[Array, "n_token n_token n_bins"]]:
    """`templates` is `_template_slots`: the folded block and each block's slot count."""
    features, multiplicity = (None, None) if templates is None else templates
    with autocast(dtype):
        trunk = model.embed_trunk(
            residue_batch,
            n_token=n_token,
            n_cycle=n_cycle,
            template_features=features,
            template_multiplicity=multiplicity,
            msa=msa,
            msa_key=msa_key,
            msa_depth=msa_depth,
            trimul_kernel=trimul_kernel,
            triatt_kernel=triatt_kernel,
        )
    return trunk, model.distogram_head(trunk.z.astype(jnp.float32))


def _expand_stage(
    model: OpenDDE,
    trunk: TrunkOutputs,
    structural: dict[str, Any],
    *,
    role_pairs: tuple[int, ...],
    trimul_kernel: TriangleKernel,
    triatt_kernel: TriangleKernel,
) -> tuple[TrunkOutputs, Float[Array, "n n"]]:
    return model.expand_structural_tokens(
        trunk,
        structural,
        role_pairs=role_pairs,
        trimul_kernel=trimul_kernel,
        triatt_kernel=triatt_kernel,
    )


def _sample_stage(
    model: OpenDDE,
    structural_batch: dict[str, Any],
    expanded: TrunkOutputs,
    attn_bias: Float[Array, "n n"],
    key: PRNGKeyArray,
    *,
    sampler: SamplerConfig,
) -> Float[Array, "n_sample n_atom 3"]:
    return model.sample_coordinates(structural_batch, expanded, key=key, config=sampler, extra_attn_bias=attn_bias)


def _confidence_stage(
    model: OpenDDE,
    trunk: TrunkOutputs,
    coords: Float[Array, "n_sample n_atom 3"],
    rep_atoms: Int[Array, " n_token"],
    atom_to_token_idx: Int[Array, " n_atom"],
    atom_to_tokatom_idx: Int[Array, " n_atom"],
    token_mask: Array | None = None,
    *,
    trimul_kernel: TriangleKernel,
    triatt_kernel: TriangleKernel,
) -> ConfidencePredictions:
    head = model.confidence_head
    s, z = head.condition(trunk.s_inputs, trunk.s, trunk.z)
    pair_mask = None if token_mask is None else (token_mask[:, None] & token_mask[None, :]).astype(z.dtype)
    extra_attn_bias = (
        None
        if token_mask is None
        else jnp.broadcast_to(jnp.where(token_mask, 0.0, -1e9)[None, :], (token_mask.shape[0],) * 2)
    )

    def score(sample: Float[Array, "n_atom 3"]) -> ConfidencePredictions:
        return head.score(
            s,
            z,
            sample[rep_atoms],
            atom_to_token_idx,
            atom_to_tokatom_idx,
            pair_mask,
            extra_attn_bias=extra_attn_bias,
            trimul_kernel=trimul_kernel,
            triatt_kernel=triatt_kernel,
        )

    return jax.lax.map(score, coords)
