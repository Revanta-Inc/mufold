from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Unpack

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jax.typing import DTypeLike
from jaxtyping import Array, Float
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Assembly
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.design_features import soft_lm_tokens
from mufold.models.esmfold2.inference import _run_esmc
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.promera import inference as promera
from mufold.models.promera.config import InferenceConfig
from mufold.models.promera.metrics import rank_samples
from mufold.models.promera.sampler import sample_diffusion
from mufold.models.promera2.catalog import CATALOG, DEFAULT_ESMC, DEFAULT_WEIGHTS
from mufold.models.promera2.config import Promera2Config, promera2_config
from mufold.models.promera2.data.features import ESMC_KEYS, JobFeatures, features_for_job, lm_inputs, pad_features
from mufold.models.promera2.metrics import Summary, summarize_sample
from mufold.models.promera2.model import Promera2Model, TrunkOutputs
from mufold.nn.alphafold3.confidence import pae_tm_matrices
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.nn.stages import (
    StageArgs,
    StageCache,
    partition_params,
    release_device_weights,
    stage_compiler_options,
    staged_executables,
    widen_float32,
)
from mufold.options import RandomKey, random_key
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.progress import run_stage
from mufold.soft import RoundedResidue, SoftInputs, prepare_soft_inputs, resolve_soft_rows, rounded_metadata
from mufold.steering import DEFAULT_STEERING_CONFIG, SteeringConfig, SteeringReport, bypass_report, sampled_report
from mufold.weights import AUTO, Auto, combine_pending, resolve_catalog_checkpoint, resolve_model
from mufold.weights import path as weights_path

__all__ = [
    "FoldOptions",
    "PadTo",
    "Prediction",
    "compilation_cache",
    "embed",
    "features_for_job",
    "load_model",
    "pad_features",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]


def _with_esmc[M](model: M, esmc: EsmcModel | None) -> M:
    return eqx.tree_at(lambda m: m.esmc, model, esmc, is_leaf=lambda x: x is None)


def _validate_esmc(esmc: Pending[EsmcModel] | EsmcModel, config: Promera2Config) -> EsmcModel:
    backbone_shape = esmc.shape if isinstance(esmc, Pending) else esmc
    if not isinstance(backbone_shape, EsmcModel):
        raise TypeError("esmc must be an EsmcModel, Pending[EsmcModel], or None")
    if backbone_shape.config.hidden_size != config.esmc.lm_dim:
        raise ValueError("ESM-C hidden_size must match the fold config's lm_dim")
    if backbone_shape.config.num_hidden_layers != config.esmc.num_layers:
        raise ValueError("ESM-C num_hidden_layers must match the fold config's num_layers")
    return backbone_shape


class FoldOptions(promera.FoldOptions, total=False):
    """The keyword options `predict`, `steered_predict`, and `precompile` share."""

    anti_epitopes: Mapping[str, Sequence[int]] | None
    lm_dropout: float
    lm_hidden_states: Float[Array, "n_token layers d_model"] | None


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
        return promera._distogram_distribution(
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
                pae=self.confidence.pae[i],
                ptm=summary.ptm,
                iptm=summary.iptm,
                ranking_score=summary.ranking_score,
                summary=summary.to_json(),
                components=self.job.components,
                chain_ptm=summary.chain_ptm,
                chain_pair_iptm=promera._both_directions(summary.chain_pair_iptm),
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
        lambda _: _with_esmc(fold.result(), resolve_model(esmc_handle)),
        shape=_with_esmc(fold.shape, backbone_shape),
        owned=owned,
    )


def prepare(
    model: Promera2Model,
    *,
    dtype: DTypeLike | None = None,
    skip: Callable[[Any], bool] | None = None,
) -> Promera2Model:
    """The runtime form: every scanned block list held as one stacked view."""

    def blocks(m: Promera2Model) -> tuple[Any, ...]:
        score = m.structure_module.score_model
        return (
            m.pairformer_module.layers,
            m.msa_module.layers,
            score.token_transformer.layers,
            score.atom_attention_encoder.atom_encoder.diffusion_transformer.layers,
            score.atom_attention_decoder.atom_decoder.diffusion_transformer.layers,
            m.sm_confidence_module.pairformer_stack.layers,
            m.trunk_confidence_module.pairformer_stack.layers,
        )

    # `dtype` and `pack` are for the fold model; ESM-C keeps the precision it was loaded with.
    prepared = prepare_model(_with_esmc(model, None), blocks, pack=True, dtype=dtype, skip=skip)
    return prepared if model.esmc is None else _with_esmc(prepared, model.esmc.prestacked())


def _stages(static: Promera2Model, statics: Mapping[str, Any]) -> tuple:
    cfg = statics["cfg"]
    kernel = statics["kernel"]
    precision: Precision = statics["precision"]
    network_dtype = precision_dtype(precision)
    sampler_dtype = precision_dtype(statics["sampler_precision"])
    fold_static = _with_esmc(static, None)

    def lm(params: Any, ids: Any, sequence_id: Any, token_index: Any, soft_tokens: Any) -> jax.Array:
        assert static.esmc is not None
        esmc = eqx.combine(params, static.esmc)
        return lm_hidden_states(esmc, ids, sequence_id, token_index, soft_tokens=soft_tokens, precision=precision)

    def trunk(params: Any, feats: dict, hidden_states: jax.Array, key: jax.Array) -> TrunkOutputs:
        model = eqx.combine(params, fold_static)
        with autocast(network_dtype):
            out = model.pairformer_forward(
                feats,
                cfg.recycling_steps + 1,
                key=key,
                hidden_states=hidden_states,
                lm_dropout=statics["lm_dropout"],
                kernel=kernel,
            )
        return widen_float32(out)

    def sample(params: Any, feats: dict, trunk: TrunkOutputs, key: jax.Array) -> jax.Array:
        diffusion = eqx.combine(params, fold_static).structure_module
        with autocast(sampler_dtype):
            return sample_diffusion(
                diffusion,
                feats,
                diffusion.score_model.context(feats, trunk.s_inputs, trunk.z, trunk.relpos),
                cfg.diffusion,
                num_samples=cfg.diffusion_samples,
                num_steps=cfg.diffusion_steps,
                key=key,
                masked_centering=statics["masked_centering"],
            )

    def score(params: Any, feats: dict, trunk: TrunkOutputs, coords: jax.Array) -> dict:
        head = eqx.combine(params, fold_static).sm_confidence_module
        with autocast(network_dtype):
            prepared = head.pairformer_stack.prepare_pair(trunk.z, kernel)

            # Score samples sequentially to bound peak activation memory.
            def one(x: jax.Array) -> dict:
                conf = head(feats, trunk, x, kernel=kernel, prepared_stack=prepared)
                logits = conf["pae_logits"] if statics["keep_confidence_logits"] else conf.pop("pae_logits")
                conf["ptm_arr"], conf["pair_ptm_arr"] = pae_tm_matrices(
                    jax.nn.softmax(logits, axis=-1), feats["asym_id"], feats["token_pad_mask"]
                )
                return conf

            return widen_float32(jax.lax.map(one, coords))

    return lm, trunk, sample, score


compilation_cache = StageCache()


def _stage_args(params: Any, arrays: tuple[Any, ...]) -> tuple[StageArgs, ...]:
    lm_in, lm_given, feats, key = arrays
    fold = _with_esmc(params, None)
    return (
        lambda outs: None if lm_in is None else (params.esmc, *lm_in),
        lambda outs: (fold, feats, lm_given if lm_in is None else outs[0], key),
        lambda outs: (fold, feats, outs[1], key),
        lambda outs: (fold, feats, outs[1], outs[2]),
    )


def _compiled(model: Promera2Model, arrays: tuple[Any, ...], statics: dict[str, Any]) -> tuple[Any, ...]:
    check_weight_precision(model.pairformer_module, statics["precision"])
    check_weight_precision(model.structure_module, statics["sampler_precision"])
    return staged_executables(
        compilation_cache,
        model,
        arrays,
        statics,
        bind=_stages,
        options=stage_compiler_options(4),
        plan=_stage_args,
        token_count=arrays[2]["token_pad_mask"].shape[0],
        materialize_jax=False,
    )


def _prepare_lm_args(
    built: JobFeatures,
    *,
    lm_length: int | None = None,
    tokens: int | None = None,
    soft_inputs: SoftInputs | None = None,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    lm = lm_inputs(built.features).pad(built.lm_pad_length if lm_length is None else lm_length)
    position = lm.token_lm_index
    ids, soft_tokens = jnp.asarray(lm.lm_input_ids, jnp.int32), None
    if soft_inputs is not None and probs_by_pos is not None:
        rows, probs = resolve_soft_rows(built, probs_by_pos)
        seen = position[rows] >= 0
        if seen.any():
            soft = soft_inputs.lm_input == "soft"
            tokens_in = soft_lm_tokens(ids, position[rows][seen], probs[seen], soft=soft)
            ids, soft_tokens = (ids, tokens_in) if soft else (tokens_in, None)
    if tokens is not None:
        position = np.pad(position, (0, tokens - len(position)), constant_values=-1)
    return ids, jnp.asarray(lm.lm_sequence_id, jnp.int32), jnp.asarray(position, jnp.int32), soft_tokens


def embed(
    esmc: EsmcModel | Pending[EsmcModel],
    job: Assembly | JobFeatures,
    *,
    pad_to: PadTo | None = None,
    precision: Precision | None = None,
    soft_inputs: SoftInputs | None = None,
) -> np.ndarray:
    """ESM-C hidden states `[n_token, layers + 1, d_model]` for `job`, so `esmc` can be unloaded before folding."""
    probs_by_pos = None
    if soft_inputs is not None:
        built, _, probs_by_pos = prepare_soft_inputs(job, soft_inputs, features_for_job)
    else:
        built = features_for_job(job) if isinstance(job, Assembly) else job
    lm_args = _prepare_lm_args(
        built,
        lm_length=None if pad_to is None else pad_to.lm_length,
        soft_inputs=soft_inputs,
        probs_by_pos=probs_by_pos,
    )
    return _run_esmc(
        esmc, lm_args, resolve_precision(precision), cache=compilation_cache, token_count=built.n_allocated_token
    )


def _given_states(states: Any, config: Promera2Config, n_token: int, pad_to: PadTo | None) -> jax.Array:
    states = jnp.asarray(hpf_jax.to_jax(states))
    expected = (n_token, config.esmc.num_layers + 1, config.esmc.lm_dim)
    if states.shape != expected:
        raise ValueError(f"lm_hidden_states must have shape {expected}, got {states.shape}")
    if not jnp.issubdtype(states.dtype, jnp.floating):
        raise ValueError(f"lm_hidden_states must have a floating-point dtype, got {states.dtype}")
    return states if pad_to is None else jnp.pad(states, ((0, pad_to.tokens - n_token), (0, 0), (0, 0)))


def _parse_options(options: FoldOptions) -> dict[str, Any]:
    opts = promera._parse_options(options, FoldOptions)
    lm_dropout = float(options.get("lm_dropout", 0.0))
    if not 0.0 <= lm_dropout < 1.0:
        raise ValueError(f"lm_dropout must be in [0, 1), got {lm_dropout}")
    return opts | {
        # Upstream samples in fp32 whatever the trunk's precision.
        "sampler_precision": opts["sampler_precision"] or "fp32",
        "lm_dropout": lm_dropout,
        "lm_hidden_states": options.get("lm_hidden_states"),
        "anti_epitopes": options.get("anti_epitopes"),
    }


def _prepare_stages(
    model: Promera2Model | Pending[Promera2Model],
    job: Assembly | JobFeatures,
    opts: dict[str, Any],
    k_feat: jax.Array,
    k_trunk: jax.Array,
) -> tuple[JobFeatures, tuple[RoundedResidue, ...], tuple[Any, ...], tuple[Any, ...]]:
    """The featurized job, its rounded residues, the stages' `(lm_in, lm_given, feats, key)`, and the stages."""
    pad_to: PadTo | None = opts["pad_to"]
    soft_inputs: SoftInputs | None = opts["soft_inputs"]
    built, rounded, probs_by_pos = promera._build_job(
        job,
        features_for_job,
        k_feat=k_feat,
        soft_inputs=soft_inputs,
        **{name: opts[name] for name in ("taxonomy", "epitopes", "anti_epitopes", "conditioning")},
    )
    features = {name: value for name, value in built.features.items() if name not in ESMC_KEYS}
    feats = promera._model_inputs(built, features, pad_to, soft_inputs, probs_by_pos)

    shape = model.shape if isinstance(model, Pending) else model
    lm_in = lm_given = None
    if opts["lm_hidden_states"] is not None:
        lm_given = _given_states(opts["lm_hidden_states"], shape.config, built.n_allocated_token, pad_to)
    elif shape.esmc is None:
        raise ValueError("this model has no ESM-C: load one (`load_model(esmc=...)`) or pass `lm_hidden_states`")
    else:
        lm_in = _prepare_lm_args(
            built,
            lm_length=None if pad_to is None else pad_to.lm_length,
            tokens=None if pad_to is None else pad_to.tokens,
            soft_inputs=soft_inputs,
            probs_by_pos=probs_by_pos,
        )
    arrays = (lm_in, lm_given, feats, k_trunk)
    names = ("cfg", "kernel", "precision", "sampler_precision", "lm_dropout", "keep_confidence_logits")
    statics = {name: opts[name] for name in names}
    statics["masked_centering"] = pad_to is not None and pad_to.masked_centering
    return built, rounded, arrays, _compiled(shape, arrays, statics)


def precompile(
    model: Promera2Model | Pending[Promera2Model],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile the stages :func:`predict` will need for `job`, without running them."""
    k_feat, k_trunk, _ = jax.random.split(random_key(key), 3)
    _prepare_stages(model, job, _parse_options(options), k_feat, k_trunk)


def predict(
    model: Promera2Model | Pending[Promera2Model],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> Prediction:
    """The key controls featurization and sampling. Stages can compile against pending model shapes before weights
    arrive.
    """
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
    opts = _parse_options(options)
    cfg: InferenceConfig = opts["cfg"]
    k_feat, k_trunk, k_sample = jax.random.split(random_key(key), 3)
    built, rounded, (lm_in, states, feats, _), (lm_fn, trunk_fn, sample_fn, score_fn) = _prepare_stages(
        model, job, opts, k_feat, k_trunk
    )
    network = model.result() if isinstance(model, Pending) else model
    params, _ = partition_params(network)
    fold = _with_esmc(params, None)
    if lm_in is not None:
        states = run_stage("esmc", lambda: lm_fn(params.esmc, *lm_in))
        release_device_weights(params.esmc, n_tokens=len(feats["token_pad_mask"]))
    trunk: TrunkOutputs = run_stage(
        "trunk",
        lambda states: trunk_fn(fold, feats, states, k_trunk),
        states,
        total=cfg.recycling_steps + 1,
        unit="passes",
    )
    del states
    conf_trunk = trunk
    report = None
    if objective is not None:
        trunk, report = promera._steer(
            _with_esmc(network, None),
            feats,
            trunk,
            objective,
            config,
            key=k_trunk,
            kernel=opts["kernel"],
            precision=opts["precision"],
            padded=opts["pad_to"] is not None or not bool(built.token_mask.all()),
        )
        if config.confidence_trunk == "steered":
            conf_trunk = trunk
    coords = run_stage(
        "diffusion", lambda: sample_fn(fold, feats, trunk, k_sample), total=cfg.diffusion_steps, unit="steps"
    )
    conf = run_stage(
        "confidence", lambda: score_fn(fold, feats, conf_trunk, coords), total=cfg.diffusion_samples, unit="samples"
    )

    token_mask, asym_id, frame_mask = built.token_mask, built.token_chain_id, promera._frame_mask(built)
    fetched = {name: promera._fetch(value, token_mask, axes=2) for name, value in conf.items()}
    summaries = tuple(
        summarize_sample(pae, asym_id, frame_mask, built.host["msa_depth"], ptm_arr=ptm_arr, pair_ptm_arr=pair_ptm_arr)
        for pae, ptm_arr, pair_ptm_arr in zip(fetched["pae"], fetched["ptm_arr"], fetched["pair_ptm_arr"], strict=True)
    )
    confidence = ConfidenceOutputs(
        plddt_token=None,
        pae=fetched["pae"],
        pae_logits=fetched.get("pae_logits"),
        **promera._summary_scores(summaries, asym_id),
    )
    return Prediction(
        coords=promera._fetch(coords, built.atom_mask),
        confidence=confidence,
        summaries=summaries,
        job=built,
        distogram_logits=promera._fetch(trunk.distogram_logits, token_mask, axes=2, batched=False),
        rounded_residues=rounded,
    ), report
