from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Unpack

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.convert import load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Assembly
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2._inference_stages import (
    _SUMMARY_KEYS,
    Model,
    _cut,
    _cut_confidence,
    _executables,
    _post_trunk_features,
    _without_esmc,
    compilation_cache,
)
from mufold.models.esmfold2._inference_stages import (
    _bind_stages as _bind_stages,
)
from mufold.models.esmfold2._inference_stages import (
    _stage_args as _stage_args,
)
from mufold.models.esmfold2.catalog import CATALOG, DEFAULT_ESMC
from mufold.models.esmfold2.config import ModelConfig, esmfold2
from mufold.models.esmfold2.data.features import pad_features
from mufold.models.esmfold2.data.lm import lm_inputs
from mufold.models.esmfold2.data.pipeline import JobFeatures, features_for_job
from mufold.models.esmfold2.design_features import AA_RES_TYPES, soft_lm_tokens
from mufold.models.esmfold2.model.common import NUM_RES_TYPES, profile_from_msa, res_type_one_hot
from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
from mufold.models.esmfold2.model.heads import distogram_bin_centers, distogram_boundaries, intra_token_index
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.esmfold2.model.release import ESMFold2
from mufold.models.esmfold2.model.structure_head import resolve_sample_batch_size
from mufold.models.esmfold2.summary import (
    EPS_EXPERIMENTAL,
    EPS_RELEASE,
    ConfidenceSummary,
    rank_samples,
    summarize_confidence,
)
from mufold.nn.atoms import token_atom_table
from mufold.nn.precision import Precision, bf16_pair_carry, large_n_above, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import (
    StageCache,
    call_consuming,
    offload_distogram,
    partition_params,
    release_device_weights,
    run_confidence_samples,
    stage_compiler_options,
    staged_executables,
)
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
from mufold.progress import run_stage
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
from mufold.weights import AUTO, Auto, combine_pending, resolve_catalog_checkpoint, resolve_model
from mufold.weights import path as weights_path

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

DEFAULT_WEIGHTS = "esmfold2"

# Folding defaults differ from the checkpoint settings of 14 steps and 32 samples.
FOLD_DEFAULTS: dict[str, Any] = {
    "recycling_steps": 10,
    "num_steps": 200,
    "num_samples": 1,
    "lm_dropout": 0.25,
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


def _validate_esmc(esmc: Pending[EsmcModel] | EsmcModel, config: ModelConfig) -> EsmcModel:
    backbone_shape = esmc.shape if isinstance(esmc, Pending) else esmc
    if not isinstance(backbone_shape, EsmcModel):
        raise TypeError("esmc must be an EsmcModel, Pending[EsmcModel], or None")
    if backbone_shape.config.hidden_size != config.lm_d_model:
        raise ValueError("ESM-C hidden_size must match the fold config's lm_d_model")
    if backbone_shape.config.num_hidden_layers != config.lm_num_layers:
        raise ValueError("ESM-C num_hidden_layers must match the fold config's lm_num_layers")
    return backbone_shape


def load_model(
    weights: str | Path | None = DEFAULT_WEIGHTS,
    *,
    esmc: Pending[EsmcModel] | EsmcModel | Auto | None = AUTO,
    config: ModelConfig | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Model]:
    """Stream an ESMFold2 checkpoint (auto-loads ESM-C unless passed explicitly or ``None``)."""
    entry, resolved = resolve_catalog_checkpoint(weights, family="esmfold2", catalog=CATALOG, default=DEFAULT_WEIGHTS)
    config = config or (entry.config() if entry is not None else esmfold2())
    backbone_shape = None if isinstance(esmc, Auto) or esmc is None else _validate_esmc(esmc, config)

    cls = ESMFold2 if config.type == "release" else ESMFold2Experimental
    shape = eqx.filter_eval_shape(lambda: cls(config, key=jax.random.key(0)))
    prep = load_prepare(prepare, stacked=stacked, precision=precision)
    with ExitStack() as stack:
        fold = stack.enter_context(load_weights_async(shape, resolved, prepare=prep, cache=cache))
        owned: list[Pending[Any]] = [fold]
        if isinstance(esmc, Auto):
            from mufold.models.esmc.loading import load_model as load_esmc

            esmc_name = entry.esmc if entry is not None else DEFAULT_ESMC
            esmc_handle: Pending[EsmcModel] | EsmcModel | None = stack.enter_context(
                load_esmc(weights_path("esmc", esmc_name), stacked=True, cache=cache)
            )
            owned.append(esmc_handle)
            backbone_shape = _validate_esmc(esmc_handle, config)
        else:
            esmc_handle = esmc
        stack.pop_all()

    if esmc_handle is None:
        return fold
    return combine_pending(
        lambda _: eqx.tree_at(lambda m: m.esmc, fold.result(), resolve_model(esmc_handle), is_leaf=lambda x: x is None),
        shape=eqx.tree_at(lambda m: m.esmc, fold.shape, backbone_shape, is_leaf=lambda x: x is None),
        owned=owned,
    )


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


@dataclass(frozen=True, slots=True)
class Prediction(RankedPrediction):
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
            atom_token=None if self.job is None else self.job.compact_atom_token,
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
        atom_token = self.job.compact_atom_token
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
                chain_ptm=self.confidence.chain_ptm[i],
                chain_pair_iptm=self.confidence.chain_pair_iptm[i],
                token_chain_index=self.job.asym_id,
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
    job: Assembly | JobFeatures, soft_inputs: SoftInputs | None = None
) -> tuple[JobFeatures, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray] | None]:
    if soft_inputs is not None:
        return prepare_soft_inputs(job, soft_inputs, features_for_job)
    return (features_for_job(job) if isinstance(job, Assembly) else job), (), None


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
    model: Model | Pending[Model], job: Assembly | JobFeatures, *, key: RandomKey = 0, **options: Unpack[FoldOptions]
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
    job: Assembly | JobFeatures,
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
    idx = np.flatnonzero(real_tokens)
    return x[:, idx][:, :, idx]


def _confidence_outputs(
    job: JobFeatures,
    confidence: Mapping[str, Array],
    summaries: tuple[ConfidenceSummary, ...],
) -> ConfidenceOutputs:
    real_tokens = np.asarray(job.token_mask, dtype=bool)
    real_atoms = np.asarray(job.atom_mask, dtype=bool)
    chain_pair_iptm = np.stack([s.pair_chains_iptm.T for s in summaries])  # [aligned][scored]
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
    summaries = _summarize(shape, job, coords, confidence)
    if not bool(job.token_mask.all()):
        idx = np.flatnonzero(job.token_mask)
        distogram = distogram[idx][:, idx]
    return Prediction(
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
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile everything `predict` will need for `job`, without running it."""
    shape = model.shape if isinstance(model, Pending) else model
    prepared, _, probs_by_pos = _resolve_job(job, options.get("soft_inputs"))
    arrays, statics = _prepare(shape, prepared, key, options, probs_by_pos=probs_by_pos)
    _executables(shape, arrays, statics)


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


def _run_esmc(
    esmc: Pending[EsmcModel] | EsmcModel,
    lm_args: tuple[Any, ...],
    precision: Precision,
    *,
    cache: StageCache,
    token_count: int,
) -> np.ndarray:
    """Hidden states for one job's ESM-C arguments, on the host. Compiles while a pending `esmc` still streams."""
    target = esmc.shape if isinstance(esmc, Pending) else esmc
    if not isinstance(target, EsmcModel):
        raise TypeError("esmc must be an EsmcModel or a Pending[EsmcModel]")

    def bind_lm(static: EsmcModel, _: Mapping[str, Any]) -> tuple[Callable[..., Any]]:
        def esmc_stage(params: Any, ids: Any, seq_id: Any, tok_idx: Any, soft: Any) -> Any:
            return lm_hidden_states(
                eqx.combine(params, static), ids, seq_id, tok_idx, soft_tokens=soft, precision=precision
            )

        return (esmc_stage,)

    (lm_fn,) = staged_executables(
        cache,
        target,
        lm_args,
        {"precision": precision},
        bind=bind_lm,
        options=stage_compiler_options(1, tuned=None),
        plan=lambda params, arrs: (lambda _: (params, *arrs),),
        token_count=token_count,
        materialize_jax=False,
    )
    params, _ = partition_params(esmc.result() if isinstance(esmc, Pending) else esmc)
    states = hpf_jax.to_numpy(run_stage("esmc", lm_fn, params, *lm_args))
    release_device_weights(params, n_tokens=token_count)
    return states


def embed(
    esmc: Pending[EsmcModel] | EsmcModel,
    job: Assembly | JobFeatures,
    *,
    pad_to: PadTo | None = None,
    precision: Precision | None = None,
    soft_inputs: SoftInputs | None = None,
) -> np.ndarray:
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
    return _run_esmc(
        esmc, lm_args, resolved_precision, cache=compilation_cache, token_count=resolved_job.n_allocated_token
    )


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
    ta_idx, ta_mask = token_atom_table(
        features["atom_to_token"],
        features["atom_attention_mask"],
        len(features["token_index"]),
        width=None if pad_to is None else pad_to.token_atoms,
    )
    f["token_atom_index"] = jnp.asarray(ta_idx)
    f["token_atom_mask"] = jnp.asarray(ta_mask)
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
        lm_given = jnp.asarray(hpf_jax.to_jax(lm_given))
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


def _forward(
    model: Model,
    arrays: tuple[Any, ...],
    statics: dict[str, Any],
    *,
    n_real_token: int | None = None,
    n_real_atom: int | None = None,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[Any, dict[str, Any], Any, SteeringReport | None]:
    """ESM-C, trunk, sampler and confidence, as four compiled graphs run in order."""
    lm, lm_given, f, intra, k_trunk, k_sample = arrays
    params, _ = partition_params(model)
    fold_params = _without_esmc(params)
    lm_stage, trunk_stage, sample_stage, confidence_stage = _executables(model, arrays, statics)
    n_tokens_in = int(f["token_index"].shape[0])
    large_n = n_tokens_in > large_n_above()
    report = None
    conf_z_host: np.ndarray | None = None
    conf_z: Any = None
    if objective is None:

        def _run_trunk(lm_in: Any, lm_pre: Any, feats_in: Any) -> Any:
            if lm_in is None:
                states = lm_pre
            else:
                states = lm_stage(params.esmc, *lm_in)
                release_device_weights(params.esmc, n_tokens=n_tokens_in)
            if large_n and lm_in is not None:
                trunk_args = [fold_params, feats_in, states, k_trunk]
                del states
                return call_consuming(trunk_stage, trunk_args)
            return trunk_stage(fold_params, feats_in, states, k_trunk)

        x_inputs, token_mask, z, distogram = run_stage(
            "trunk", _run_trunk, lm, lm_given, f, total=statics["recycling_steps"] + 1, unit="passes"
        )
        conf_z = z
    else:
        from mufold.models.esmfold2.steering import SteeringAdapter, initial_state
        from mufold.models.esmfold2.steering import embed as steer_embed

        if lm is None:
            states = lm_given
        else:
            states = lm_stage(params.esmc, *lm)
            release_device_weights(params.esmc, n_tokens=n_tokens_in)
        states = hpf_jax.to_jax(states)
        inputs = steer_embed(model, f, precision=statics["precision"])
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
        if bf16_pair_carry(n_tokens_in, precision=statics["precision"]):
            z = z.astype(jnp.bfloat16)
            conf_z = conf_z.astype(jnp.bfloat16)
        x_inputs, token_mask = inputs.s_inputs, inputs.token_mask
        del adapter, initial, released, distribution, inputs, states
    if large_n:
        conf_z_host = np.asarray(hpf_jax.to_numpy(conf_z))
        conf_z = None
    f_post = _post_trunk_features(f)
    n_tokens = int(f_post["token_index"].shape[0])
    del lm, lm_given, f, arrays
    # Distogram is unused by sample/confidence; offload at large N so it doesn't sit in GPU RAM.
    distogram = offload_distogram(distogram, n_tokens, n_real_token)
    sampler = statics["sampler"]
    eff_steps = model.structure_head.schedule(
        sampler.num_steps,
        noise_scale=sampler.noise_scale,
        step_scale=sampler.step_scale,
        max_inference_sigma=sampler.max_inference_sigma,
    ).num_steps
    batch_size = resolve_sample_batch_size(n_tokens, sampler.num_samples, sampler.batch_size)
    n_batches = 1 if batch_size is None else -(-sampler.num_samples // batch_size)
    if large_n:
        sample_args = [fold_params, f_post, x_inputs, token_mask, z, k_sample]
        del z
        coords = run_stage(
            "diffusion",
            lambda: call_consuming(sample_stage, sample_args),
            total=eff_steps * n_batches,
            unit="steps",
        )
    else:
        coords = run_stage(
            "diffusion",
            sample_stage,
            fold_params,
            f_post,
            x_inputs,
            token_mask,
            z,
            k_sample,
            total=eff_steps * n_batches,
            unit="steps",
        )
        del z

    def _run_conf_chunk(coords_slice: Any, is_last: bool) -> dict[str, Any]:
        nonlocal conf_z, conf_z_host
        if conf_z_host is not None:
            z_for_conf: Any = jnp.asarray(conf_z_host)
            if is_last:
                conf_z_host = None
        else:
            z_for_conf = conf_z
            if is_last:
                conf_z = None
        conf_args = [fold_params, f_post, x_inputs, token_mask, z_for_conf, coords_slice, intra]
        del z_for_conf
        return call_consuming(confidence_stage, conf_args)

    confidence, _ = run_confidence_samples(
        coords,
        _run_conf_chunk,
        n_tokens=n_tokens,
        single_sample=True,
        trim=(
            None
            if (n_real_token is None or n_real_atom is None)
            else (lambda part: _cut_confidence(part, n_real_token, n_real_atom))
        ),
        to_cpu=False,
    )
    conf_z = conf_z_host = None
    if n_real_token is not None and n_real_atom is not None:
        coords, confidence, distogram = _cut(coords, confidence, distogram, n_real_token, n_real_atom)
    coords, confidence, distogram = hpf_jax.to_numpy((coords, confidence, distogram))
    return coords, confidence, distogram, report
