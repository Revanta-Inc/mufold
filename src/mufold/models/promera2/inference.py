from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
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

from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Assembly
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.design_features import soft_lm_tokens
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.promera.design_features import AA_COLUMNS as _AA_COLUMNS
from mufold.models.promera.inference import _both_directions, _distogram_distribution
from mufold.models.promera2.catalog import CATALOG, DEFAULT_ESMC, DEFAULT_WEIGHTS
from mufold.models.promera2.config import NUM_TOKENS, InferenceConfig, Promera2Config, promera2_config
from mufold.models.promera2.data import DistanceConditioning, Taxonomy
from mufold.models.promera2.data.features import (
    LM_BUCKET,
    JobFeatures,
    features_for_job,
    lm_bucket,
    lm_inputs,
    pad_features,
)
from mufold.models.promera2.metrics import Summary, rank_samples, summarize_sample
from mufold.models.promera2.model import Promera2Model, TrunkOutputs
from mufold.models.promera2.sampler import sample_diffusion
from mufold.nn.alphafold3.confidence import pae_tm_matrices
from mufold.nn.atoms import token_atom_table
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.precision import Precision, autocast, check_precision, precision_dtype, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import (
    StageArgs,
    StageCache,
    partition_params,
    release_device_weights,
    stage_compiler_options,
    staged_executables,
    widen_float32,
)
from mufold.options import (
    PredictionOptions,
    RandomKey,
    pack_triangle_kernel,
    random_key,
    sampling_config,
    should_keep_confidence_logits,
    validate_fold_options,
)
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.prepared import compact_token_pair, is_prefix_mask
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
    "LM_BUCKET",
    "FoldOptions",
    "PadTo",
    "Prediction",
    "compilation_cache",
    "embed",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]

_ESMC_KEYS = frozenset({"esmc_input_ids", "esmc_sequence_id", "esmc_crop_to_input"})


def _without_esmc(tree: Any) -> Any:
    return eqx.tree_at(lambda m: m.esmc, tree, None, is_leaf=lambda x: x is None)


def _validate_esmc(esmc: Pending[EsmcModel] | EsmcModel, config: Promera2Config) -> EsmcModel:
    backbone_shape = esmc.shape if isinstance(esmc, Pending) else esmc
    if not isinstance(backbone_shape, EsmcModel):
        raise TypeError("esmc must be an EsmcModel, Pending[EsmcModel], or None")
    if backbone_shape.config.hidden_size != config.esmc.lm_dim:
        raise ValueError("ESM-C hidden_size must match the fold config's lm_dim")
    if backbone_shape.config.num_hidden_layers != config.esmc.num_layers:
        raise ValueError("ESM-C num_hidden_layers must match the fold config's num_layers")
    return backbone_shape


class FoldOptions(PredictionOptions, total=False):
    """The keyword options `predict`, `steered_predict`, and `precompile` share."""

    cfg: InferenceConfig | None
    taxonomy: Taxonomy | None
    epitopes: Mapping[str, Sequence[int]] | None
    anti_epitopes: Mapping[str, Sequence[int]] | None
    conditioning: DistanceConditioning | None
    lm_dropout: float
    lm_hidden_states: Float[Array, "n_token layers d_model"] | None
    sampler_precision: Precision | None


@dataclass
class Prediction(RankedPrediction):
    coords: np.ndarray  # [samples, n_atoms, 3], unpadded
    confidence: ConfidenceOutputs
    summaries: tuple[Summary, ...]
    job: JobFeatures
    distogram_logits: np.ndarray  # [n_tokens, n_tokens, 64], float32
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(self.rounded_residues)

    @property
    def distogram_distribution(self) -> DistanceDistribution:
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
        return rank_samples(self.summaries)

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=self.coords[i],
                atom_token=self.job.compact_atom_token,
                token_mol_type=self.job.token_mol_type,
                plddt_token=None,
                plddt_atom=None,
                pae=self.confidence.pae[i],
                pde=None,
                ptm=summary.ptm,
                iptm=summary.iptm,
                ranking_score=summary.ranking_score,
                summary=summary.to_json(),
                components=self.job.components,
                chain_ptm=summary.chain_ptm,
                chain_pair_iptm=_both_directions(summary.chain_pair_iptm),
            )
            for i, summary in enumerate(self.summaries)
        ]


def load_model(
    weights: str | Path | None = DEFAULT_WEIGHTS,
    *,
    esmc: Pending[EsmcModel] | EsmcModel | Auto | None = AUTO,
    config: Promera2Config | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    sampler_precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Promera2Model]:
    """Stream a Promera-2 checkpoint (auto-loads ESM-C 6B unless passed explicitly or ``None``)."""
    entry, resolved = resolve_catalog_checkpoint(weights, family="promera2", catalog=CATALOG, default=DEFAULT_WEIGHTS)
    config = config or (entry.config() if entry is not None else promera2_config())
    backbone_shape = None if isinstance(esmc, Auto) or esmc is None else _validate_esmc(esmc, config)

    shape = eqx.filter_eval_shape(Promera2Model, config, key=jax.random.key(0))
    # Upstream Promera-2 runs its score model in fp32 even when the trunk runs in bf16; keep structure_module in fp32
    # unless the caller explicitly asks for sampler_precision="bf16".
    sampler_fp32 = sampler_precision is None or resolve_precision(sampler_precision) != "bf16"
    skip = (lambda node: isinstance(node, type(shape.structure_module))) if sampler_fp32 else None
    prep = load_prepare(prepare, stacked=stacked, precision=precision, skip=skip)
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


def prepare(
    model: Promera2Model,
    *,
    dtype: Any = None,
    skip: Callable[[Any], bool] | None = None,
) -> Promera2Model:
    """The runtime form: scanned block lists stacked, unpacked transitions packed, projections optionally cast."""
    esmc = model.esmc
    if esmc is not None:
        esmc = esmc.prestacked()
        model = _without_esmc(model)

    def blocks(m: Promera2Model) -> tuple[Any, ...]:
        score = m.structure_module.score_model
        assert score.atom_attention_encoder.atom_encoder is not None
        return (
            m.pairformer_module.layers,
            m.msa_module.layers,
            score.token_transformer.layers,
            score.atom_attention_encoder.atom_encoder.diffusion_transformer.layers,
            score.atom_attention_decoder.atom_decoder.diffusion_transformer.layers,
            m.sm_confidence_module.pairformer_stack.layers,
            m.trunk_confidence_module.pairformer_stack.layers,
        )

    prepared = prepare_model(model, blocks, pack=True, dtype=dtype, skip=skip)
    if esmc is not None:
        prepared = eqx.tree_at(lambda m: m.esmc, prepared, esmc, is_leaf=lambda x: x is None)
    return prepared


def _stages(static: Promera2Model, statics: Mapping[str, Any]) -> tuple:
    cfg = statics["cfg"]
    kernel = statics["kernel"]
    precision: Precision = statics["precision"]
    network_dtype = precision_dtype(precision)
    sampler_dtype = precision_dtype(statics["sampler_precision"])
    masked_centering: bool = statics["masked_centering"]
    keep_logits: bool = statics["keep_confidence_logits"]
    lm_dropout: float = statics["lm_dropout"]
    fold_static = _without_esmc(static)

    def lm(esmc_params: Any, ids: Any, sequence_id: Any, token_index: Any, soft_tokens: Any) -> Any:
        assert static.esmc is not None
        esmc = eqx.combine(esmc_params, static.esmc)
        return lm_hidden_states(esmc, ids, sequence_id, token_index, soft_tokens=soft_tokens, precision=precision)

    def trunk(params: Any, feats: dict, hidden_states: jax.Array, key: jax.Array) -> TrunkOutputs:
        model = eqx.combine(params, fold_static)
        with autocast(network_dtype):
            out = model.pairformer_forward(
                feats,
                cfg.recycling_steps + 1,
                key=key,
                hidden_states=hidden_states,
                lm_dropout=lm_dropout,
                kernel=kernel,
            )
        return widen_float32(out)

    def sample(params: Any, feats: dict, trunk_out: TrunkOutputs, key: jax.Array) -> jax.Array:
        model = eqx.combine(params, fold_static)
        score = model.structure_module.score_model
        with autocast(sampler_dtype):
            ctx = score.context(feats, trunk_out.s_inputs, trunk_out.z, trunk_out.relpos, cfg.diffusion_samples)
            return sample_diffusion(
                model.structure_module,
                feats,
                ctx,
                cfg.diffusion,
                num_samples=cfg.diffusion_samples,
                num_steps=cfg.diffusion_steps,
                key=key,
                masked_centering=masked_centering,
            )

    def score(params: Any, feats: dict, trunk_out: TrunkOutputs, coords: jax.Array) -> dict:
        model = eqx.combine(params, fold_static)
        tok_mask = feats["token_pad_mask"]
        aid = feats["asym_id"]
        with autocast(network_dtype):
            conf_prepared = model.sm_confidence_module.pairformer_stack.prepare_pair(trunk_out.z, kernel)

            def one(x: jax.Array) -> dict:
                conf = model.sm_confidence_module(feats, trunk_out, x, kernel=kernel, prepared_stack=conf_prepared)
                pae_probs = jax.nn.softmax(conf["pae_logits"].astype(jnp.float32), axis=-1)
                conf["ptm_arr"], conf["pair_ptm_arr"] = pae_tm_matrices(pae_probs, aid, tok_mask)
                if not keep_logits:
                    conf = {k: v for k, v in conf.items() if k != "pae_logits"}
                return conf

            return widen_float32(jax.lax.map(one, coords))

    return lm, trunk, sample, score


compilation_cache = StageCache()


def _stage_args(params: Any, arrays: tuple[Any, ...]) -> tuple[StageArgs, ...]:
    lm_in, lm_given, feats, key = arrays
    fold_params = _without_esmc(params)
    return (
        lambda outs: None if lm_in is None else (params.esmc, *lm_in),
        lambda outs: (fold_params, feats, jax.eval_shape(lambda x: x, lm_given) if lm_in is None else outs[0], key),
        lambda outs: (fold_params, feats, outs[1], key),
        lambda outs: (fold_params, feats, outs[1], outs[2]),
    )


def _compiled(
    model: Promera2Model,
    arrays: tuple[Any, ...],
    cfg: InferenceConfig,
    kernel: TriangleKernelSpec,
    precision: Precision = "fp32",
    sampler_precision: Precision | None = None,
    *,
    lm_dropout: float = 0.0,
    keep_confidence_logits: bool,
    masked_centering: bool = False,
) -> tuple[Any, tuple]:
    effective_sampler: Precision = "fp32" if sampler_precision is None else sampler_precision
    check_weight_precision(model.pairformer_module, precision)
    check_weight_precision(model.structure_module, effective_sampler)
    statics = {
        "cfg": cfg,
        "kernel": kernel,
        "precision": precision,
        "sampler_precision": effective_sampler,
        "lm_dropout": lm_dropout,
        "masked_centering": masked_centering,
        "keep_confidence_logits": keep_confidence_logits,
    }
    stages = staged_executables(
        compilation_cache,
        model,
        arrays,
        statics,
        bind=_stages,
        options=stage_compiler_options(4),
        plan=_stage_args,
        token_count=arrays[2]["token_pad_mask"].shape[0],
    )
    return partition_params(model)[0], stages


def _apply_soft_features(
    built: JobFeatures,
    features: Mapping[str, Any],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
) -> tuple[dict[str, jax.Array], np.ndarray, np.ndarray]:
    rows, probs = resolve_soft_rows(built, probs_by_pos)
    channels = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, NUM_TOKENS)
    msa_arr = jnp.asarray(features["msa"], dtype=jnp.int32)
    denom = np.asarray([built.host["msa_depth"][chain_id] for chain_id, _ in probs_by_pos])
    restype_probs, msa_probs, profile = inject_soft_sequence(
        features["restype"], msa_arr, features["profile"], rows, channels, denom=denom
    )
    assert msa_probs is not None
    assert profile is not None
    out = {k: jnp.asarray(v) for k, v in features.items()}
    out["restype_probabilities"] = restype_probs
    out["msa_probabilities"] = msa_probs
    out["profile"] = profile
    return out, rows, probs


def _prepare_lm_args(
    built: JobFeatures,
    *,
    lm_length: int | None = None,
    pad_tokens: int | None = None,
    soft_inputs: SoftInputs | None = None,
    soft_rows: np.ndarray | None = None,
    soft_probs: np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    lm = lm_inputs(built.features)
    lm = lm.pad(lm_bucket(lm.length) if lm_length is None else lm_length)
    tok_idx = lm.token_lm_index
    if pad_tokens is not None and pad_tokens > len(tok_idx):
        tok_idx = np.concatenate([tok_idx, np.full(pad_tokens - len(tok_idx), -1, tok_idx.dtype)])
    ids = jnp.asarray(lm.lm_input_ids, dtype=jnp.int32)
    seq_id = jnp.asarray(lm.lm_sequence_id, dtype=jnp.int32)
    tok_idx_j = jnp.asarray(tok_idx, dtype=jnp.int32)
    soft_tokens: jax.Array | None = None
    if soft_inputs is not None and soft_rows is not None and soft_probs is not None:
        positions = tok_idx[soft_rows]
        valid = positions >= 0
        if valid.any():
            pos, probs = positions[valid], soft_probs[valid]
            if soft_inputs.lm_input == "hard":
                ids = soft_lm_tokens(ids, pos, probs, soft=False)
            else:
                soft_tokens = soft_lm_tokens(
                    ids,
                    pos,
                    probs,
                    soft=True,
                    straight_through=(soft_inputs.lm_input == "straight_through"),
                )
    return ids, seq_id, tok_idx_j, soft_tokens


def embed(
    esmc: EsmcModel | Pending[EsmcModel],
    job: Assembly | JobFeatures,
    *,
    pad_to: PadTo | None = None,
    precision: Precision | None = None,
    soft_inputs: SoftInputs | None = None,
) -> np.ndarray:
    """Compute ESM-C hidden states `[n_token, layers + 1, d_model]` once so ESM-C can be unloaded before folding."""
    resolved_precision = resolve_precision(precision)
    if soft_inputs is not None:
        resolved_job, _, probs_by_pos = prepare_soft_inputs(job, soft_inputs, features_for_job)
        soft_rows, soft_probs = resolve_soft_rows(resolved_job, probs_by_pos)
    else:
        resolved_job = features_for_job(job) if isinstance(job, Assembly) else job
        soft_rows = soft_probs = None

    lm_args = _prepare_lm_args(
        resolved_job,
        lm_length=None if pad_to is None else pad_to.lm_length,
        pad_tokens=None,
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
    states = hpf_jax.to_numpy(run_stage("esmc", lm_fn, params, *lm_args))
    release_device_weights(params, n_tokens=resolved_job.n_allocated_token)
    return np.asarray(states)


def _prepare_job(
    job: Assembly | JobFeatures,
    *,
    k_feat: jax.Array,
    taxonomy: Taxonomy | None,
    epitopes: Mapping[str, Sequence[int]] | None,
    anti_epitopes: Mapping[str, Sequence[int]] | None,
    conditioning: DistanceConditioning | None,
    pad_to: PadTo | None,
    soft_inputs: SoftInputs | None = None,
) -> tuple[JobFeatures, dict[str, jax.Array], tuple[RoundedResidue, ...], np.ndarray | None, np.ndarray | None]:
    if isinstance(job, JobFeatures) and (
        taxonomy is not None or epitopes is not None or anti_epitopes is not None or conditioning is not None
    ):
        raise TypeError(
            "featurization options (taxonomy, epitopes, anti_epitopes, conditioning) cannot be passed "
            "alongside a pre-featurized JobFeatures"
        )

    def _featurize(j: Assembly) -> JobFeatures:
        rng = np.random.RandomState(np.asarray(jax.random.key_data(k_feat), np.uint32).ravel())
        return features_for_job(
            j,
            rng=rng,
            taxonomy=taxonomy,
            epitopes=epitopes,
            anti_epitopes=anti_epitopes,
            conditioning=conditioning,
        )

    rounded: tuple[RoundedResidue, ...] = ()
    probs_by_pos: dict[tuple[str, int], np.ndarray] | None = None
    if soft_inputs is not None:
        built, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, _featurize)
    elif isinstance(job, JobFeatures):
        built = job
    else:
        built = _featurize(job)

    features: Mapping[str, Any] = built.features
    if pad_to is not None:
        features = pad_features(
            features,
            tokens=pad_to.tokens,
            atoms=pad_to.atoms,
            msa_rows=pad_to.msa_rows,
            lm_length=pad_to.lm_length,
        )
    ta_idx, ta_mask = token_atom_table(
        features["atom_to_token"],
        features["atom_pad_mask"],
        len(features["restype"]),
        width=None if pad_to is None else pad_to.token_atoms,
    )
    features = {k: v for k, v in features.items() if k not in _ESMC_KEYS} | {
        "token_atom_index": ta_idx,
        "token_atom_mask": ta_mask,
    }
    if soft_inputs is not None and probs_by_pos is not None:
        feats_dev, soft_rows, soft_probs = _apply_soft_features(built, features, soft_inputs, probs_by_pos)
        return built, feats_dev, rounded, soft_rows, soft_probs
    return built, {k: jnp.asarray(v) for k, v in features.items()}, rounded, None, None


def _parse_options(options: FoldOptions) -> dict[str, Any]:
    validate_fold_options(options, FoldOptions)
    cfg = sampling_config(
        options.get("cfg") or InferenceConfig(),
        sampling_steps=options.get("sampling_steps"),
        num_samples=options.get("num_samples"),
        steps="diffusion_steps",
        samples="diffusion_samples",
    )
    cfg = replace(
        cfg,
        recycling_steps=resolve_recycling_steps(options.get("recycling_steps"), default=cfg.recycling_steps),
    )
    precision = resolve_precision(options.get("precision"))
    sampler_precision = options.get("sampler_precision")
    if sampler_precision is not None:
        check_precision(sampler_precision)
    lm_dropout = float(options.get("lm_dropout", 0.0))
    if not 0.0 <= lm_dropout < 1.0:
        raise ValueError(f"lm_dropout must be in [0, 1), got {lm_dropout}")
    return {
        "cfg": cfg,
        "kernel": pack_triangle_kernel(options),
        "precision": precision,
        "sampler_precision": sampler_precision,
        "lm_dropout": lm_dropout,
        "lm_hidden_states": options.get("lm_hidden_states"),
        "keep_confidence_logits": should_keep_confidence_logits(options),
        "taxonomy": options.get("taxonomy"),
        "epitopes": options.get("epitopes"),
        "anti_epitopes": options.get("anti_epitopes"),
        "conditioning": options.get("conditioning"),
        "pad_to": options.get("pad_to"),
        "soft_inputs": options.get("soft_inputs"),
    }


def _resolve_lm_inputs(
    shape: Promera2Model,
    built: JobFeatures,
    *,
    pad_to: PadTo | None,
    lm_given: Any,
    soft_inputs: SoftInputs | None,
    soft_rows: np.ndarray | None,
    soft_probs: np.ndarray | None,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array | None] | None, jax.Array | None]:
    if lm_given is None:
        if shape.esmc is None:
            raise ValueError("this model has no ESM-C: load one (`load_model(esmc=...)`) or pass `lm_hidden_states`")
        return (
            _prepare_lm_args(
                built,
                lm_length=None if pad_to is None else pad_to.lm_length,
                pad_tokens=None if pad_to is None else pad_to.tokens,
                soft_inputs=soft_inputs,
                soft_rows=soft_rows,
                soft_probs=soft_probs,
            ),
            None,
        )
    arr = jnp.asarray(hpf_jax.to_jax(lm_given))
    n_tok = built.n_allocated_token
    expected = (n_tok, shape.config.esmc.num_layers + 1, shape.config.esmc.lm_dim)
    if arr.shape != expected:
        raise ValueError(f"lm_hidden_states must have shape {expected}, got {arr.shape}")
    if not jnp.issubdtype(arr.dtype, jnp.floating):
        raise ValueError(f"lm_hidden_states must have a floating-point dtype, got {arr.dtype}")
    if pad_to is not None and pad_to.tokens > n_tok:
        arr = jnp.pad(arr, ((0, pad_to.tokens - n_tok), (0, 0), (0, 0)))
    return None, arr


def _prepare_stages(
    model: Promera2Model | Pending[Promera2Model],
    job: Assembly | JobFeatures,
    key: RandomKey,
    options: FoldOptions,
) -> tuple[
    dict[str, Any], JobFeatures, dict[str, jax.Array], tuple[RoundedResidue, ...], Any, Any, jax.Array, jax.Array, tuple
]:
    opts = _parse_options(options)
    k_feat, k_trunk, k_sample = jax.random.split(random_key(key), 3)
    pad_to: PadTo | None = opts["pad_to"]
    built, feats, rounded, soft_rows, soft_probs = _prepare_job(
        job,
        k_feat=k_feat,
        taxonomy=opts["taxonomy"],
        epitopes=opts["epitopes"],
        anti_epitopes=opts["anti_epitopes"],
        conditioning=opts["conditioning"],
        pad_to=pad_to,
        soft_inputs=opts["soft_inputs"],
    )
    shape = model.shape if isinstance(model, Pending) else model
    lm_in, lm_given = _resolve_lm_inputs(
        shape,
        built,
        pad_to=pad_to,
        lm_given=opts["lm_hidden_states"],
        soft_inputs=opts["soft_inputs"],
        soft_rows=soft_rows,
        soft_probs=soft_probs,
    )
    _, stages = _compiled(
        shape,
        (lm_in, lm_given, feats, k_trunk),
        opts["cfg"],
        opts["kernel"],
        opts["precision"],
        opts["sampler_precision"],
        lm_dropout=opts["lm_dropout"],
        keep_confidence_logits=opts["keep_confidence_logits"],
        masked_centering=pad_to is not None and pad_to.masked_centering,
    )
    return opts, built, feats, rounded, lm_in, lm_given, k_trunk, k_sample, stages


def precompile(
    model: Promera2Model | Pending[Promera2Model],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile the stages :func:`predict` will need for `job`, without running them."""
    _prepare_stages(model, job, key, options)


def predict(
    model: Promera2Model | Pending[Promera2Model],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> Prediction:
    """Run Promera-2 structure and PAE confidence prediction; compiles overlapping pending weights."""
    return _predict(model, job, key=key, options=options)[0]


def steered_predict(
    model: Promera2Model | Pending[Promera2Model],
    job: Assembly | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    **options: Unpack[FoldOptions],
) -> tuple[Prediction, SteeringReport]:
    if config.steps == 0:
        result = predict(model, job, key=key, **options)
        return result, sampled_report(result, bypass_report(objective, result.distogram_distribution))
    result, report = _predict(model, job, key=key, options=options, objective=objective, config=config)
    assert report is not None
    return result, sampled_report(result, report)


def _predict(
    model: Promera2Model | Pending[Promera2Model],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey,
    options: FoldOptions,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[Prediction, SteeringReport | None]:
    opts, built, feats, rounded, lm_in, lm_given, k_trunk, k_sample, (lm_fn, trunk_fn, sample_fn, score_fn) = (
        _prepare_stages(model, job, key, options)
    )
    cfg: InferenceConfig = opts["cfg"]
    kernel: TriangleKernelSpec = opts["kernel"]
    precision: Precision = opts["precision"]
    keep_logits: bool = opts["keep_confidence_logits"]
    pad_to: PadTo | None = opts["pad_to"]
    host = built.host
    network = model.result() if isinstance(model, Pending) else model
    params, _ = partition_params(network)
    fold_params = _without_esmc(params)
    n_tokens_in = int(feats["token_pad_mask"].shape[0])
    if lm_in is not None:
        states = run_stage("esmc", lambda: lm_fn(params.esmc, *lm_in))
        release_device_weights(params.esmc, n_tokens=n_tokens_in)
    else:
        assert lm_given is not None
        states = lm_given

    trunk: TrunkOutputs = run_stage(
        "trunk",
        lambda s=states: trunk_fn(fold_params, feats, s, k_trunk),
        total=cfg.recycling_steps + 1,
        unit="passes",
    )
    del states
    conf_trunk = trunk
    report = None
    if objective is not None:
        from mufold.models.promera2.steering import SteeringAdapter, embed_from_trunk

        trunk = hpf_jax.to_jax(trunk)
        assert trunk.distogram_logits is not None
        distribution = _distogram_distribution(
            trunk.distogram_logits, token_mask=feats["token_pad_mask"], asym_id=feats["asym_id"]
        )
        embedded = embed_from_trunk(trunk, precision, has_distogram_emb="distogram_emb" in feats)
        adapter = SteeringAdapter(
            _without_esmc(network),
            feats,
            distribution,
            kernel,
            precision,
            pad_to is not None or not bool(built.token_mask.all()),
            embedded=embedded,
        )
        released, report = steer(adapter, adapter.state(trunk), objective, key=k_trunk, config=config)
        trunk = released.sampling_output_like(trunk)
        if config.confidence_trunk == "steered":
            conf_trunk = trunk
        del adapter, embedded, released, distribution
    coords = run_stage(
        "diffusion",
        lambda: sample_fn(fold_params, feats, trunk, k_sample),
        total=cfg.diffusion_steps,
        unit="steps",
    )
    conf_dev = run_stage(
        "confidence",
        lambda: score_fn(fold_params, feats, conf_trunk, coords),
        total=cfg.diffusion_samples,
        unit="samples",
    )

    token_mask, atom_mask = built.token_mask, built.atom_mask
    t_idx = None if is_prefix_mask(token_mask) else np.flatnonzero(token_mask)
    a_idx = None if is_prefix_mask(atom_mask) else np.flatnonzero(atom_mask)
    n_tok = built.n_token
    asym_id = built.token_chain_id
    assert trunk.distogram_logits is not None
    tok_s = slice(0, n_tok if t_idx is None else built.n_allocated_token)
    atom_s = slice(0, built.n_atom if a_idx is None else built.n_allocated_atom)

    def fetch_pair(arr: Any, dtype: Any = None) -> np.ndarray:
        out = np.asarray(hpf_jax.to_numpy(arr[:, tok_s, tok_s]), dtype=dtype)
        return out if t_idx is None else out[:, t_idx[:, None], t_idx[None, :]]

    coords_np = np.asarray(hpf_jax.to_numpy(coords[:, atom_s]))
    if a_idx is not None:
        coords_np = coords_np[:, a_idx]
    pae = fetch_pair(conf_dev["pae"], np.float32)
    ptm_arr = fetch_pair(conf_dev["ptm_arr"], np.float32)
    pair_ptm_arr = fetch_pair(conf_dev["pair_ptm_arr"], np.float32)
    distogram_logits = compact_token_pair(
        np.asarray(hpf_jax.to_numpy(trunk.distogram_logits[tok_s, tok_s]), dtype=np.float32),
        token_mask,
    )
    pae_logits = fetch_pair(conf_dev["pae_logits"]) if keep_logits else None

    raw_frames = np.asarray(built.features.get("frames_mask", host["frames_mask"]), dtype=bool)
    frame_mask = raw_frames[token_mask] if len(raw_frames) == len(token_mask) else raw_frames[:n_tok]
    summaries = tuple(
        summarize_sample(
            pae=pae[i],
            asym_id=asym_id,
            frame_mask=frame_mask,
            msa_depth=host["msa_depth"],
            ptm_arr=ptm_arr[i],
            pair_ptm_arr=pair_ptm_arr[i],
        )
        for i in range(cfg.diffusion_samples)
    )
    chain_ids = tuple(dict.fromkeys(str(c) for c in asym_id))
    chain_ptm = np.asarray(
        [[summary.chain_ptm.get(cid, 0.0) for cid in chain_ids] for summary in summaries],
        dtype=np.float32,
    )
    chain_pair_iptm = np.zeros((len(summaries), len(chain_ids), len(chain_ids)), dtype=np.float32)
    for s_idx, summary in enumerate(summaries):
        for a, ca in enumerate(chain_ids):
            chain_pair_iptm[s_idx, a, a] = summary.chain_ptm.get(ca, 0.0)
            for b in range(a + 1, len(chain_ids)):
                cb = chain_ids[b]
                val = summary.chain_pair_iptm.get((min(ca, cb), max(ca, cb)), 0.0)
                chain_pair_iptm[s_idx, a, b] = chain_pair_iptm[s_idx, b, a] = val

    confidence = ConfidenceOutputs(
        plddt_token=None,
        plddt_atom=None,
        plddt_logits=None,
        pae=pae,
        pae_logits=pae_logits,
        pde=None,
        pde_logits=None,
        ptm=np.asarray([s.ptm for s in summaries], dtype=np.float32),
        iptm=None if summaries[0].iptm is None else np.asarray([s.iptm for s in summaries], dtype=np.float32),
        ranking_score=np.asarray([s.ranking_score for s in summaries], dtype=np.float32),
        chain_ptm=chain_ptm,
        chain_pair_iptm=chain_pair_iptm,
    )
    return Prediction(
        coords=coords_np,
        confidence=confidence,
        summaries=summaries,
        job=built,
        distogram_logits=distogram_logits,
        rounded_residues=rounded,
    ), report
