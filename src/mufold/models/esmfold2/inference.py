from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Unpack

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Job
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.catalog import CATALOG
from mufold.models.esmfold2.config import ModelConfig, esmfold2
from mufold.models.esmfold2.data.features import pad_features
from mufold.models.esmfold2.data.lm import lm_inputs
from mufold.models.esmfold2.data.pipeline import JobFeatures, features_for_job
from mufold.models.esmfold2.design_features import AA_RES_TYPES, soft_lm_tokens
from mufold.models.esmfold2.model.common import NUM_RES_TYPES, atoms_of, profile_from_msa, res_type_one_hot
from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
from mufold.models.esmfold2.model.heads import PAE_RANGE, distogram_bin_centers, distogram_boundaries, intra_token_index
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.esmfold2.model.release import ESMFold2
from mufold.models.esmfold2.model.sampler import draw_sampler_noise
from mufold.models.esmfold2.model.structure_head import resolve_sample_batch_size
from mufold.models.esmfold2.summary import (
    EPS_EXPERIMENTAL,
    EPS_RELEASE,
    ConfidenceSummary,
    rank_samples,
    summarize_confidence,
)
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import StageArgs, StageCache, partition_params, stage_compiler_options, staged_executables
from mufold.options import (
    PredictionOptions,
    RandomKey,
    random_key,
    resolve_triangle_kernels,
    sampling_config,
    should_keep_confidence_logits,
    validate_fold_options,
)
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.progress import run_stage, stage_scope
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    encode_soft_channels,
    inject_soft_sequence,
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
    "DEFAULT_WEIGHTS",
    "FOLD_DEFAULTS",
    "FoldOptions",
    "PadTo",
    "Prediction",
    "SamplerConfig",
    "compilation_cache",
    "embed",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]

type Model = ESMFold2 | ESMFold2Experimental

DEFAULT_WEIGHTS = "esmfold2"

# Folding defaults differ from the checkpoint settings of 14 steps, 32 samples, and dropout 0.25.
FOLD_DEFAULTS: dict[str, Any] = {
    "recycling_steps": 10,
    "num_steps": 200,
    "num_samples": 1,
    "lm_dropout": 0.3,
}
# ESM-C input lengths are padded to a multiple of this, so a handful of jitted shapes serve many sequences.
LM_BUCKET = 64


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    """The diffusion sampler's settings. `None` noise and step scales mean the checkpoint's own (1.003, 1.5)."""

    num_steps: int = FOLD_DEFAULTS["num_steps"]
    num_samples: int = FOLD_DEFAULTS["num_samples"]
    noise_scale: float | None = None
    step_scale: float | None = None
    max_inference_sigma: float | None = 256.0
    batch_size: int | None = None


def _lm_bucket(length: int) -> int:
    return -(-length // LM_BUCKET) * LM_BUCKET


def load_model(
    weights: str | Path = DEFAULT_WEIGHTS,
    *,
    esmc: Pending[EsmcModel] | EsmcModel | None = None,
    config: ModelConfig | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Model]:
    entry = CATALOG.get(str(weights))
    if entry is not None:
        config = config or entry.config()
    weights = checkpoint_path(
        None if entry is not None else weights, "esmfold2", (entry or CATALOG[DEFAULT_WEIGHTS]).file
    )
    config = config or esmfold2()
    backbone_shape: EsmcModel | None = None
    if esmc is not None:
        backbone_shape = esmc.shape if isinstance(esmc, Pending) else esmc
        if not isinstance(backbone_shape, EsmcModel):
            raise TypeError("esmc must be an EsmcModel, Pending[EsmcModel], or None")
        if backbone_shape.config.hidden_size != config.lm_d_model:
            raise ValueError("ESM-C hidden_size must match the fold config's lm_d_model")
        if backbone_shape.config.num_hidden_layers != config.lm_num_layers:
            raise ValueError("ESM-C num_hidden_layers must match the fold config's lm_num_layers")

    cls = ESMFold2 if config.type == "release" else ESMFold2Experimental
    shape = eqx.filter_eval_shape(lambda: cls(config, key=jax.random.key(0)))
    prep = load_prepare(prepare, stacked=stacked, precision=precision)
    fold = load_weights_async(shape, weights, prepare=prep, cache=cache)
    if esmc is None:
        return fold

    def attach(_: Pending[Model]) -> Model:
        encoder = esmc.result() if isinstance(esmc, Pending) else esmc
        return eqx.tree_at(lambda m: m.esmc, fold.result(), encoder, is_leaf=lambda x: x is None)

    return Pending(attach, shape=eqx.tree_at(lambda m: m.esmc, fold.shape, backbone_shape, is_leaf=lambda x: x is None))


def prepare(model: Model, *, dtype: Any = None) -> Model:
    """Hold each block list as one stacked runtime view, so the scans do not re-stack the weights."""
    if model.esmc is not None:
        model = eqx.tree_at(lambda m: m.esmc, model, model.esmc.prestacked(), is_leaf=lambda x: x is None)

    def blocks(m: Model) -> tuple[Any, ...]:
        module = m.structure_head.diffusion_module
        lists = [
            m.folding_trunk.blocks,
            module.token_transformer.attn_blocks,
            module.token_transformer.transition_blocks,
            m.inputs_embedder.atom_attention_encoder.atom_transformer.blocks,
            module.atom_encoder.atom_transformer.blocks,
            module.atom_decoder.atom_transformer.blocks,
        ]
        if m.confidence_head is not None:
            lists.append(m.confidence_head.folding_trunk.blocks)
        if isinstance(m, ESMFold2):
            lists.append(m.parcae_coda.blocks)
            if m.lm_encoder is not None:
                lists.append(m.lm_encoder.blocks)
        elif m.msa_encoder is not None:
            lists.append(m.msa_encoder.blocks)
        return tuple(lists)

    return prepare_model(model, blocks, dtype=dtype)


def _compact_atom_token(job: JobFeatures) -> np.ndarray:
    owners = job.atom_token[job.atom_mask]
    if bool(job.token_mask.all()):
        return owners
    remap = np.cumsum(job.token_mask, dtype=np.int64) - 1
    return remap[owners]


@dataclass(frozen=True, slots=True)
class Prediction(RankedPrediction):
    name: str
    coords: Float[Array, "num_samples n_atom 3"]
    confidence: ConfidenceOutputs
    distogram_logits: Float[Array, "n_token n_token n_bins"]
    summaries: tuple[ConfidenceSummary, ...]
    job: JobFeatures | None = None
    distogram_bins: np.ndarray | None = None
    distogram_boundaries: np.ndarray | None = None
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(self.rounded_residues)

    @property
    def distogram_distribution(self) -> DistanceDistribution:
        return DistanceDistribution(
            self.distogram_logits,
            bins=self.distogram_bins,
            boundaries=self.distogram_boundaries,
            token_mask=None if self.job is None else self.job.token_mask[self.job.token_mask],
            token_index=None if self.job is None else self.job.token_index,
            atom_token=None if self.job is None else _compact_atom_token(self.job),
            asym_id=None if self.job is None else self.job.asym_id,
        )

    @property
    def ranking(self) -> np.ndarray:
        """Sample indices from best to worst ranking score."""
        return rank_samples(list(self.summaries))

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        if self.job is None:
            raise ValueError("this prediction carries no job: samples() needs the one `predict` was given")
        real = self.job.atom_mask
        coords = np.asarray(self.coords)[:, real]
        atom_token = _compact_atom_token(self.job)
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=coords[i],
                atom_token=atom_token,
                token_mol_type=self.job.token_mol_type,
                plddt_atom=self.confidence.plddt_atom[i],
                plddt_token=self.confidence.plddt_token[i],
                pae=summary.pae,
                ptm=summary.ptm,
                iptm=summary.iptm,
                pde=summary.pde,
                ranking_score=summary.ranking_score,
                summary={
                    field.name: getattr(summary, field.name)
                    for field in fields(summary)
                    if field.name not in {"plddt", "plddt_per_atom", "pae", "pde"}
                },
                components=self.job.components,
            )
            for i, summary in enumerate(self.summaries)
        ]


# The features the model reads (the feature dict also carries ids used only on the host).
_MODEL_KEYS = (
    "token_index",
    "residue_index",
    "asym_id",
    "sym_id",
    "entity_id",
    "res_type",
    "token_bonds",
    "token_attention_mask",
    "ref_pos",
    "ref_element",
    "ref_charge",
    "ref_atom_name_chars",
    "ref_space_uid",
    "atom_attention_mask",
    "atom_to_token",
    "distogram_atom_idx",
    "msa",
    "has_deletion",
    "deletion_value",
    "msa_attention_mask",
    "deletion_mean",
)


class FoldOptions(PredictionOptions, total=False):
    """The keyword options `predict` and `precompile` share; an absent one takes the default `predict` documents."""

    sampler: SamplerConfig | None
    lm_dropout: float | None
    msa_max_depth: int | None
    msa_column_mask_rate: float | None
    lm_hidden_states: Float[Array, "n_token layers d_model"] | None
    autotune_gemms: bool


def _resolve_job(
    job: Job | JobFeatures, soft_inputs: SoftInputs | None = None
) -> tuple[JobFeatures, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray] | None]:
    if soft_inputs is not None:
        return prepare_soft_inputs(job, soft_inputs, features_for_job)
    return (features_for_job(job) if isinstance(job, Job) else job), (), None


def _apply_soft_features(
    job: JobFeatures,
    f: dict[str, Any],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Mutate device dict `f` with pure-JAX soft ``res_type``, ``profile`` and (when present) 3D ``msa``."""
    rows, probs = resolve_soft_rows(job, probs_by_pos)
    channels = encode_soft_channels(probs, soft_inputs, AA_RES_TYPES, NUM_RES_TYPES)
    res_oh = res_type_one_hot(f["res_type"], f["token_attention_mask"])
    msa = f.get("msa")
    if msa is not None:
        msa_mask = f.get("msa_attention_mask")
        base_profile = profile_from_msa(msa, msa_mask)
        denom_all = (
            jnp.full((msa.shape[1],), msa.shape[0], dtype=jnp.float32)
            if msa_mask is None
            else jnp.maximum(msa_mask.astype(jnp.float32).sum(axis=0), 1.0)
        )
        denom: Any = denom_all[jnp.asarray(rows, dtype=jnp.int32)]
    else:
        base_profile = res_oh
        denom = 1.0
    res_type, msa_oh, profile = inject_soft_sequence(res_oh, msa, base_profile, rows, channels, denom=denom)
    f["res_type"] = res_type
    f["profile"] = profile
    if msa_oh is not None:
        f["msa"] = msa_oh
    return rows, probs


def predict(
    model: Model | Pending[Model], job: Job | JobFeatures, *, key: RandomKey = 0, **options: Unpack[FoldOptions]
) -> Prediction:
    """Input preparation and compilation can overlap pending weights. Zero recycling steps runs one trunk pass."""
    prepared, rounded, probs_by_pos = _resolve_job(job, options.get("soft_inputs"))
    return _predict(model, prepared, key=key, options=options, rounded=rounded, probs_by_pos=probs_by_pos)[0]


def _bypass_distribution(prediction: Prediction, job: JobFeatures) -> DistanceDistribution:
    if bool(job.token_mask.all()):
        return prediction.distogram_distribution
    n_alloc = job.n_allocated_token
    logits = np.asarray(prediction.distogram_logits)
    full = np.zeros((n_alloc, n_alloc, logits.shape[-1]), dtype=logits.dtype)
    real = np.flatnonzero(job.token_mask)
    full[np.ix_(real, real)] = logits
    return DistanceDistribution(
        full,
        bins=prediction.distogram_bins,
        boundaries=prediction.distogram_boundaries,
        token_mask=job.token_mask,
        token_index=np.asarray(job.features["token_index"]),
        atom_token=job.atom_token[job.atom_mask],
        asym_id=np.asarray(job.features["asym_id"]),
    )


def steered_predict(
    model: Model | Pending[Model],
    job: Job | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    **options: Unpack[FoldOptions],
) -> tuple[Prediction, SteeringReport]:
    prepared, rounded, probs_by_pos = _resolve_job(job, options.get("soft_inputs"))
    if config.steps == 0:
        result = _predict(model, prepared, key=key, options=options, rounded=rounded, probs_by_pos=probs_by_pos)[0]
        return result, sampled_report(result, bypass_report(objective, _bypass_distribution(result, prepared)))
    result, report = _predict(
        model,
        prepared,
        key=key,
        options=options,
        objective=objective,
        config=config,
        rounded=rounded,
        probs_by_pos=probs_by_pos,
    )
    assert report is not None
    return result, sampled_report(result, report)


def _slice_token_pair(x: Array | None, real_tokens: np.ndarray) -> Array | None:
    if x is None or bool(real_tokens.all()):
        return x
    idx = jnp.asarray(np.flatnonzero(real_tokens))
    return x[:, idx][:, :, idx]


def _confidence_outputs(
    job: JobFeatures,
    confidence: Mapping[str, Array],
    summaries: tuple[ConfidenceSummary, ...],
) -> ConfidenceOutputs:
    real_tokens = np.asarray(job.token_mask, dtype=bool)
    real_atoms = np.asarray(job.atom_mask, dtype=bool)
    chain_pair_iptm = np.stack([s.pair_chains_iptm for s in summaries])
    chain_ptm = np.diagonal(chain_pair_iptm, axis1=-2, axis2=-1).copy()
    plddt_logits = confidence.get("plddt_logits")
    resolved_logits = confidence.get("resolved_logits")
    return ConfidenceOutputs(
        plddt_token=np.stack([s.plddt for s in summaries]),
        plddt_atom=np.stack([s.plddt_per_atom[real_atoms] for s in summaries]),
        plddt_logits=None if plddt_logits is None else plddt_logits[:, real_atoms],
        pae=np.stack([s.pae for s in summaries]),
        pae_logits=_slice_token_pair(confidence.get("pae_logits"), real_tokens),
        pde=None if summaries[0].pde is None else np.stack([s.pde for s in summaries if s.pde is not None]),
        pde_logits=_slice_token_pair(confidence.get("pde_logits"), real_tokens),
        resolved_logits=None if resolved_logits is None else resolved_logits[:, real_atoms],
        ptm=np.array([s.ptm for s in summaries], dtype=np.float32),
        iptm=np.array([s.iptm for s in summaries], dtype=np.float32),
        ranking_score=np.array([s.ranking_score for s in summaries], dtype=np.float32),
        chain_ptm=chain_ptm,
        chain_pair_iptm=chain_pair_iptm,
        has_clash=np.array([s.has_clash for s in summaries], dtype=bool),
        extra={
            "complex_plddt": np.array([s.complex_plddt for s in summaries], dtype=np.float32),
            "complex_iplddt": np.array([s.complex_iplddt for s in summaries], dtype=np.float32),
        },
    )


def _predict(
    model: Model | Pending[Model],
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
    pad_to = options.get("pad_to")
    coords, confidence, distogram, report = _forward(
        network,
        arrays,
        statics,
        n_real_token=None if pad_to is None else job.n_allocated_token,
        n_real_atom=None if pad_to is None else job.n_allocated_atom,
        objective=objective,
        config=config,
    )
    if pad_to is not None:
        coords, confidence, distogram = _cut(coords, confidence, distogram, job.n_allocated_token, job.n_allocated_atom)
    summaries = _summarize(shape, job, coords, confidence)
    if not bool(job.token_mask.all()):
        idx = jnp.asarray(np.flatnonzero(job.token_mask))
        distogram = distogram[idx][:, idx]
    return Prediction(
        name=job.name,
        coords=coords,
        confidence=_confidence_outputs(job, confidence, summaries),
        distogram_logits=distogram,
        summaries=summaries,
        job=job,
        distogram_bins=distogram_bin_centers(shape.config.type, distogram.shape[-1]),
        distogram_boundaries=distogram_boundaries(shape.config.type, distogram.shape[-1]),
        rounded_residues=rounded,
    ), report


def precompile(
    model: Model | Pending[Model],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile everything `predict` will need for `job`, without running it."""
    shape = model.shape if isinstance(model, Pending) else model
    prepared, _, probs_by_pos = _resolve_job(job, options.get("soft_inputs"))
    arrays, statics = _prepare(shape, prepared, key, options, probs_by_pos=probs_by_pos)
    _executables(shape, arrays, statics)


def _without_esmc(tree: Any) -> Any:
    return eqx.tree_at(lambda m: m.esmc, tree, None, is_leaf=lambda x: x is None)


def _prepare_lm_args(
    job: JobFeatures,
    *,
    lm_length: int | None = None,
    pad_tokens: int | None = None,
    soft_inputs: SoftInputs | None = None,
    soft_rows: np.ndarray | None = None,
    soft_probs: np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    natural = lm_inputs(job.features)
    size = _lm_bucket(natural.length) if lm_length is None else lm_length
    padded = lm_inputs(job.features, pad_to=size)  # raises when the job's ESM-C input is longer
    token_lm_index = padded.token_lm_index
    if pad_tokens is not None:  # the padded tokens have no ESM-C position
        token_lm_index = np.concatenate([token_lm_index, np.full(pad_tokens - job.n_allocated_token, -1, np.int64)])
    lm_ids = jnp.asarray(padded.lm_input_ids, dtype=jnp.int32)
    soft_tokens: jax.Array | None = None
    if soft_inputs is not None and soft_rows is not None and soft_probs is not None:
        lm_pos = padded.token_lm_index[soft_rows]
        if np.any(lm_pos < 0):
            raise ValueError("every soft sequence position must correspond to an ESM-C residue position")
        probs_jnp = jnp.asarray(soft_probs, dtype=jnp.float32)
        if soft_inputs.lm_input == "soft":
            soft_tokens = soft_lm_tokens(lm_ids, lm_pos, probs_jnp, soft=True)
        else:
            lm_ids = soft_lm_tokens(lm_ids, lm_pos, probs_jnp, soft=False)
    return (lm_ids, jnp.asarray(padded.lm_sequence_id), jnp.asarray(token_lm_index), soft_tokens)


def embed(
    esmc: Pending[EsmcModel] | EsmcModel,
    job: Job | JobFeatures,
    *,
    pad_to: PadTo | None = None,
    precision: Precision | None = None,
    soft_inputs: SoftInputs | None = None,
) -> Float[Array, "n_token n_layers_plus_1 d_model"]:
    """Compute ESM-C hidden states for ``job`` so ``esmc`` can be unloaded before folding.

    Accepts a loaded :class:`EsmcModel` or a :class:`Pending` (e.g. ``with esmc.load_model(...) as lm:``),
    overlapping compilation with weight streaming and returning an array ready for
    ``predict(model, job, lm_hidden_states=...)``.
    """
    resolved_job, _, probs_by_pos = _resolve_job(job, soft_inputs)
    resolved_precision = resolve_precision(precision)
    soft_rows, soft_probs = (
        resolve_soft_rows(resolved_job, probs_by_pos)
        if soft_inputs is not None and probs_by_pos is not None
        else (None, None)
    )
    lm_args = _prepare_lm_args(
        resolved_job,
        lm_length=None if pad_to is None else pad_to.lm_length,
        soft_inputs=soft_inputs,
        soft_rows=soft_rows,
        soft_probs=soft_probs,
    )
    loading = isinstance(esmc, Pending)
    target = esmc.shape if loading else esmc
    if not isinstance(target, EsmcModel):
        raise TypeError("esmc must be an EsmcModel or a Pending[EsmcModel]")

    def bind_lm(static: EsmcModel, _: Mapping[str, Any]) -> tuple[Callable[..., Any]]:
        def esmc_stage(params: Any, ids: Any, seq_id: Any, tok_idx: Any, soft: Any) -> Any:
            return lm_hidden_states(
                eqx.combine(params, static), ids, seq_id, tok_idx, soft_tokens=soft, precision=resolved_precision
            )

        return (esmc_stage,)

    (lm_fn,) = staged_executables(
        compilation_cache,
        target,
        lm_args,
        {"precision": resolved_precision},
        bind=bind_lm,
        options=stage_compiler_options(1, tuned=None),
        plan=lambda params, arrs: (lambda _: (params, *arrs),),
        token_count=resolved_job.n_allocated_token,
    )
    loaded_esmc = esmc.result() if loading else esmc
    params, _ = partition_params(loaded_esmc)
    return run_stage("esmc", lm_fn, params, *lm_args)


def _prepare(
    model: Model,
    job: JobFeatures,
    key: RandomKey,
    options: FoldOptions,
    *,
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
    trimul_kernel, _ = resolve_triangle_kernels(options)
    precision = resolve_precision(options.get("precision"))
    recycling_steps = resolve_recycling_steps(options.get("recycling_steps"), default=FOLD_DEFAULTS["recycling_steps"])
    pad_to = options.get("pad_to")
    features = job.features
    n_token, n_atom = job.n_allocated_token, job.n_allocated_atom
    if pad_to is not None:
        features = pad_features(
            features, tokens=pad_to.tokens, atoms=pad_to.atoms, msa_rows=pad_to.msa_rows if "msa" in features else None
        )
    f: dict[str, Any] = {k: jnp.asarray(features[k]) for k in _MODEL_KEYS if k in features}
    soft_inputs = options.get("soft_inputs")
    soft_rows: np.ndarray | None = None
    soft_probs: np.ndarray | None = None
    if soft_inputs is not None and probs_by_pos is not None:
        soft_rows, soft_probs = _apply_soft_features(job, f, soft_inputs, probs_by_pos)
    lm_given = options.get("lm_hidden_states")
    if lm_given is None:
        if model.esmc is None:
            raise ValueError("this model has no ESM-C: load one (`load_model(esmc=...)`) or pass `lm_hidden_states`")
        lm = _prepare_lm_args(
            job,
            lm_length=None if pad_to is None else pad_to.lm_length,
            pad_tokens=None if pad_to is None else pad_to.tokens,
            soft_inputs=soft_inputs,
            soft_rows=soft_rows,
            soft_probs=soft_probs,
        )
    else:
        lm = None
        lm_given = jnp.asarray(lm_given)
        expected = (n_token, model.config.lm_num_layers + 1, model.config.lm_d_model)
        if lm_given.shape != expected:
            raise ValueError(f"lm_hidden_states must have shape {expected}, got {lm_given.shape}")
        if not jnp.issubdtype(lm_given.dtype, jnp.floating):
            raise ValueError(f"lm_hidden_states must have a floating-point dtype, got {lm_given.dtype}")
        if pad_to is not None:
            lm_given = jnp.pad(lm_given, ((0, pad_to.tokens - n_token), (0, 0), (0, 0)))
    intra = intra_token_index(np.asarray(job.features["atom_to_token"]))
    if pad_to is not None:
        intra = np.concatenate([intra, np.zeros(pad_to.atoms - n_atom, intra.dtype)])
    intra = jnp.asarray(intra)
    k_trunk, k_sample = jax.random.split(key)
    pre_padded_msa = "msa_attention_mask" in job.features and not bool(
        np.asarray(job.features["msa_attention_mask"], dtype=bool).any(axis=-1).all()
    )
    statics = {
        "recycling_steps": recycling_steps,
        "lm_dropout": options.get("lm_dropout", FOLD_DEFAULTS["lm_dropout"]),
        "msa_max_depth": options.get("msa_max_depth"),
        "msa_column_mask_rate": options.get("msa_column_mask_rate"),
        "sampler": sampler,
        "trimul_kernel": trimul_kernel,
        "precision": precision,
        "autotune_gemms": options.get("autotune_gemms", False),
        "keep_confidence_logits": should_keep_confidence_logits(options),
        "padded_msa": pad_to is not None or pre_padded_msa,
    }
    return (lm, lm_given, f, intra, k_trunk, k_sample), statics


# The confidence outputs by the axes that follow the sample axis: atoms, or a pair of tokens.
_ATOM_OUTPUTS = ("plddt_logits", "plddt_per_atom", "resolved_logits")
_PAIR_OUTPUTS = ("pae", "pae_logits", "pde", "pde_logits", "tm_expected")
_SUMMARY_KEYS = ("plddt_per_atom", "pae", "pde", "tm_expected")


def _tm_expected_jax(pae_logits: Array, token_mask: Array) -> Array:
    """Device-side expected TM-score term per residue pair, matching ``summary._tm_expected``."""
    n_bins = pae_logits.shape[-1]
    bin_width = np.float32(PAE_RANGE[1] / n_bins)
    centers = jnp.asarray((np.arange(n_bins, dtype=np.float32) + np.float32(0.5)) * bin_width)
    n_res = jnp.sum(token_mask.astype(jnp.float32))
    d0 = jnp.float32(1.24) * jnp.power(
        jnp.maximum(n_res, jnp.float32(19.0)) - jnp.float32(15.0), jnp.float32(1.0 / 3.0)
    ) - jnp.float32(1.8)
    per_bin = jnp.float32(1.0) / (jnp.float32(1.0) + jnp.square(centers / d0))
    return jnp.sum(jax.nn.softmax(pae_logits.astype(jnp.float32), axis=-1) * per_bin, axis=-1)


def _cut_confidence(confidence: Mapping[str, Array], n_token: int, n_atom: int) -> dict[str, Array]:
    """Trim padded confidence outputs to ``(n_token, n_atom)``, skipping already-trimmed arrays."""

    def one(name: str, value: Array) -> Array:
        if name in _ATOM_OUTPUTS:
            return value if value.shape[1] == n_atom else value[:, :n_atom]
        if name in _PAIR_OUTPUTS:
            return value if (value.shape[1] == n_token and value.shape[2] == n_token) else value[:, :n_token, :n_token]
        return value

    return {name: one(name, value) for name, value in confidence.items()}


def _cut(
    coords: Array, confidence: Mapping[str, Array], distogram: Array, n_token: int, n_atom: int
) -> tuple[Array, dict[str, Array], Array]:
    """The outputs of a padded run at the job's own sizes (a no-op when already trimmed)."""
    return (
        coords if coords.shape[1] == n_atom else coords[:, :n_atom],
        _cut_confidence(confidence, n_token, n_atom),
        distogram
        if (distogram.shape[0] == n_token and distogram.shape[1] == n_token)
        else distogram[:n_token, :n_token],
    )


def _summarize(
    model: Model, job: JobFeatures, coords: Array, confidence: Mapping[str, Array]
) -> tuple[ConfidenceSummary, ...]:
    f = job.features
    eps = EPS_RELEASE if isinstance(model, ESMFold2) else EPS_EXPERIMENTAL
    host = {k: np.asarray(confidence[k]) for k in _SUMMARY_KEYS if k in confidence}
    coords_host = np.asarray(coords)
    real_tokens = np.asarray(job.token_mask, dtype=bool)
    all_real = bool(real_tokens.all())
    atom_mask = np.asarray(f["atom_attention_mask"], dtype=bool)
    if all_real:
        atom_to_token = f["atom_to_token"]
        dist_atom_idx, tok_mask, mol_type = f["distogram_atom_idx"], real_tokens, f["mol_type"]
    else:
        remap = np.cumsum(real_tokens, dtype=np.int64) - 1
        atom_to_token = np.where(atom_mask, remap[np.asarray(f["atom_to_token"], dtype=np.int64)], 0)
        dist_atom_idx = np.asarray(f["distogram_atom_idx"])[real_tokens]
        tok_mask = real_tokens[real_tokens]
        mol_type = np.asarray(f["mol_type"])[real_tokens]
        for k in ("pae", "pde", "tm_expected"):
            if k in host:
                host[k] = host[k][:, real_tokens][:, :, real_tokens]
    return tuple(
        summarize_confidence(
            plddt_per_atom=host["plddt_per_atom"][i],
            pae=host["pae"][i],
            pde=host["pde"][i] if "pde" in host else None,
            tm_expected=host["tm_expected"][i],
            x_pred=coords_host[i],
            distogram_atom_idx=dist_atom_idx,
            token_attention_mask=tok_mask,
            atom_to_token=atom_to_token,
            atom_attention_mask=atom_mask,
            asym_id=job.asym_id,
            mol_type=mol_type,
            eps=eps,
        )
        for i in range(coords.shape[0])
    )


# MSA arrays are consumed only by the trunk; strip them before sample/confidence so they don't hold GPU RAM.
_TRUNK_ONLY_KEYS = frozenset({"msa", "msa_attention_mask", "has_deletion", "deletion_value"})


def _post_trunk_features(f: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in f.items() if k not in _TRUNK_ONLY_KEYS}


def _forward(
    model: Model,
    arrays: tuple[Any, ...],
    statics: dict[str, Any],
    *,
    n_real_token: int | None = None,
    n_real_atom: int | None = None,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[Array, dict[str, Array], Array, SteeringReport | None]:
    """ESM-C, trunk, sampler and confidence, as four compiled graphs run in order."""
    lm, lm_given, f, intra, k_trunk, k_sample = arrays
    params, _ = partition_params(model)
    fold_params = _without_esmc(params)
    lm_stage, trunk_stage, sample_stage, confidence_stage = _executables(model, arrays, statics)
    report = None
    if objective is None:

        def _run_trunk(lm_in: Any, lm_pre: Any, feats_in: Any) -> Any:
            states = lm_pre if lm_in is None else lm_stage(params.esmc, *lm_in)
            return trunk_stage(fold_params, feats_in, states, k_trunk)

        x_inputs, token_mask, z, distogram = run_stage(
            "trunk", _run_trunk, lm, lm_given, f, total=statics["recycling_steps"] + 1, unit="passes"
        )
        conf_z = z
    else:
        from mufold.models.esmfold2.steering import SteeringAdapter, initial_state
        from mufold.models.esmfold2.steering import embed as steer_embed

        states = lm_given if lm is None else lm_stage(params.esmc, *lm)
        inputs = steer_embed(model, f)
        assert inputs.token_mask is not None
        n, bins = inputs.token_mask.shape[0], model.config.structure_head.distogram_bins
        distribution = DistanceDistribution(
            jnp.zeros((n, n, bins)),
            bins=distogram_bin_centers(model.config.type, bins),
            boundaries=distogram_boundaries(model.config.type, bins),
            token_mask=inputs.token_mask,
            token_index=f["token_index"],
            asym_id=f["asym_id"],
        )
        adapter = SteeringAdapter(
            model,
            f,
            inputs,
            states,
            distribution,
            statics["trimul_kernel"],
            statics["lm_dropout"],
            statics["msa_max_depth"],
            statics["msa_column_mask_rate"],
            statics["precision"],
            statics["padded_msa"],
        )
        initial = initial_state(adapter, k_trunk, statics["recycling_steps"] + 1)
        released, report = steer(adapter, initial, objective, key=k_trunk, config=config)
        z, distogram = released.output, jnp.asarray(released.distribution.logits)
        conf_z = initial.output if config.confidence_trunk == "unsteered" else z
        x_inputs, token_mask = inputs.s_inputs, inputs.token_mask
        del adapter, initial, released, distribution, inputs, states
    f_post = _post_trunk_features(f)
    n_tokens = int(f_post["token_index"].shape[0])
    del lm, lm_given, f, arrays
    # Distogram is unused by sample/confidence; offload at large N so it doesn't sit in GPU RAM.
    if n_tokens > STREAM_CONFIDENCE_ABOVE:
        cpus = jax.devices("cpu")
        disto_host = np.asarray(jax.device_get(distogram))
        if n_real_token is not None and disto_host.shape[0] != n_real_token:
            disto_host = disto_host[:n_real_token, :n_real_token]
        distogram = jax.device_put(disto_host, cpus[0]) if cpus else jnp.asarray(disto_host)
    sampler = statics["sampler"]
    eff_steps = model.structure_head.schedule(
        sampler.num_steps,
        noise_scale=sampler.noise_scale,
        step_scale=sampler.step_scale,
        max_inference_sigma=sampler.max_inference_sigma,
    ).num_steps
    batch_size = resolve_sample_batch_size(n_tokens, sampler.num_samples, sampler.batch_size)
    n_batches = 1 if batch_size is None else -(-sampler.num_samples // batch_size)
    coords = run_stage(
        "diffusion",
        lambda: sample_stage(fold_params, f_post, x_inputs, token_mask, z, k_sample),
        total=eff_steps * n_batches,
        unit="steps",
    )
    n_out = int(coords.shape[0])
    if _stream_confidence(n_tokens, n_out):
        parts = []
        with stage_scope("confidence", total=n_out, unit="samples") as step:
            for i in range(n_out):
                part = confidence_stage(fold_params, f_post, x_inputs, token_mask, conf_z, coords[i : i + 1], intra)
                if n_real_token is not None and n_real_atom is not None:
                    part = _cut_confidence(part, n_real_token, n_real_atom)
                parts.append(jax.device_get(part))
                step(i + 1)
        cpus = jax.devices("cpu")
        confidence = {}
        for name in parts[0]:
            cat = np.concatenate([np.asarray(p[name]) for p in parts], axis=0)
            confidence[name] = jax.device_put(cat, cpus[0]) if cpus else jnp.asarray(cat)
    else:
        confidence = run_stage(
            "confidence",
            lambda: confidence_stage(fold_params, f_post, x_inputs, token_mask, conf_z, coords, intra),
            total=n_out,
            unit="samples",
        )
    return coords, confidence, distogram, report


# Above this token count, score multi-sample confidence one sample per call and move each sample's
# [N, N, 64] PAE/PDE logits off GPU before scoring the next sample.
STREAM_CONFIDENCE_ABOVE = 1536


def _stream_confidence(n_tokens: int, num_samples: int) -> bool:
    return num_samples > 1 and (
        n_tokens > STREAM_CONFIDENCE_ABOVE
        or num_samples * n_tokens * n_tokens > 5 * STREAM_CONFIDENCE_ABOVE * STREAM_CONFIDENCE_ABOVE
    )


# Compiled stages by input signature. Shapes are job-specific, so a new job compiles; a repeat reuses these.
compilation_cache = StageCache()


def _executables(model: Model, arrays: tuple[Any, ...], statics: dict[str, Any]) -> tuple[Any, ...]:
    """The four stages (ESM-C, trunk, sampler, confidence) for these inputs, compiled once per signature."""
    check_weight_precision(model.folding_trunk, statics["precision"])
    return staged_executables(
        compilation_cache,
        model,
        arrays,
        statics,
        bind=_bind_stages,
        options=stage_compiler_options(4, autotune_all=statics["autotune_gemms"]),
        plan=_stage_args,
        token_count=arrays[2]["token_index"].shape[0],
    )


def _stage_args(params: Any, arrays: tuple[Any, ...]) -> tuple[StageArgs, ...]:
    """Each stage's arguments from the output shapes of the stages before it (``mufold.nn.stages.compile_stages``)."""
    lm, lm_given, f, intra, k_trunk, k_sample = arrays
    f_post = _post_trunk_features(f)
    n_tokens = int(f_post["token_index"].shape[0])

    def trunk_outputs(outs: Sequence[Any]) -> tuple[Any, Any, Any]:
        x_inputs, token_mask, z, _ = outs[1]
        return x_inputs, token_mask, z

    def conf_coords(coords_out: Any) -> Any:
        if _stream_confidence(n_tokens, coords_out.shape[0]):
            return jax.ShapeDtypeStruct((1, *coords_out.shape[1:]), coords_out.dtype)
        return coords_out

    fold_params = _without_esmc(params)
    return (
        lambda outs: None if lm is None else (params.esmc, *lm),
        lambda outs: (fold_params, f, jax.eval_shape(lambda x: x, lm_given) if lm is None else outs[0], k_trunk),
        lambda outs: (fold_params, f_post, *trunk_outputs(outs), k_sample),
        lambda outs: (fold_params, f_post, *trunk_outputs(outs), conf_coords(outs[2]), intra),
    )


def _bind_stages(static: Model, statics: Mapping[str, Any]) -> tuple[Callable[..., Any], ...]:
    sampler: SamplerConfig = statics["sampler"]
    kernel = statics["trimul_kernel"]
    trunk_dtype = precision_dtype(statics["precision"])
    fold_static = _without_esmc(static)

    def lm(esmc_params: Any, ids: Any, sequence_id: Any, token_index: Any, soft_tokens: Any) -> Any:
        assert static.esmc is not None
        esmc = eqx.combine(esmc_params, static.esmc)
        return lm_hidden_states(
            esmc, ids, sequence_id, token_index, soft_tokens=soft_tokens, precision=statics["precision"]
        )

    def trunk(params: Any, f: Any, states: Any, key: Any) -> Any:
        model = eqx.combine(params, fold_static)
        inputs = model.embed_inputs(f)
        assert inputs.token_mask is not None
        n_tokens = inputs.token_mask.shape[0]
        msa_valid_rows = (
            f["msa_attention_mask"].any(axis=-1) if statics["padded_msa"] and "msa_attention_mask" in f else None
        )
        draws = model.draw_trunk(
            key,
            n_tokens,
            msa_depth=f["msa"].shape[0] if "msa" in f else None,
            msa_valid_rows=msa_valid_rows,
            num_loops=statics["recycling_steps"],
            msa_max_depth=statics["msa_max_depth"],
            msa_column_mask_rate=statics["msa_column_mask_rate"],
            lm_dropout=statics["lm_dropout"],
            init_dtype=trunk_dtype,
        )
        z = model.trunk(
            f,
            inputs,
            states,
            draws,
            num_loops=statics["recycling_steps"],
            lm_dropout=statics["lm_dropout"],
            kernel=kernel,
            precision=statics["precision"],
        )
        return inputs.s_inputs, inputs.token_mask, z, model.distogram(z)

    def sample(params: Any, f: Any, x_inputs: Any, token_mask: Any, z: Any, key: Any) -> Any:
        model = eqx.combine(params, fold_static)
        schedule = model.structure_head.schedule(
            sampler.num_steps,
            noise_scale=sampler.noise_scale,
            step_scale=sampler.step_scale,
            max_inference_sigma=sampler.max_inference_sigma,
        )
        n_atoms = f["ref_pos"].shape[0]
        draws = draw_sampler_noise(key, schedule.num_steps, n_atoms, sampler.num_samples)
        rel = model.rel_pos_encoding(f)
        with autocast(trunk_dtype):
            return model.structure_head.sample(
                z.astype(jnp.float32),
                x_inputs,
                rel,
                atoms_of(f),
                token_mask,
                schedule,
                draws,
                batch_size=sampler.batch_size,
            )

    def confidence(params: Any, f: Any, x_inputs: Any, token_mask: Any, z: Any, coords: Any, intra: Any) -> Any:
        model = eqx.combine(params, fold_static)
        head = model.confidence_head
        if head is None:
            raise ValueError("this model has no confidence head: it samples structures but cannot score them")
        z32 = z.astype(jnp.float32)
        rel = model.rel_pos_encoding(f)
        bonds = model.token_bonds_encoding(f)
        atom_to_token = atoms_of(f).atom_to_token
        base_pair = head.initial_pair(x_inputs, z32, rel, bonds)

        def one(x_pred: Array) -> dict[str, Array]:
            return head(
                x_inputs,
                z32,
                x_pred,
                jnp.asarray(f["distogram_atom_idx"]),
                token_mask,
                atom_to_token,
                intra,
                rel,
                bonds,
                initial_pair=base_pair,
                kernel=kernel,
                trunk_dtype=trunk_dtype,
            )

        out = jax.lax.map(one, coords)
        result = {**out, "tm_expected": _tm_expected_jax(out["pae_logits"], token_mask)}
        if not statics["keep_confidence_logits"]:
            return {k: result[k] for k in _SUMMARY_KEYS if k in result}
        return result

    return lm, trunk, sample, confidence
