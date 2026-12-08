from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Job
from mufold.models.promera.config import NUM_TOKENS, InferenceConfig, promera_2606
from mufold.models.promera.data.ccd import PROTEIN, TOKEN_INDEX, letter_to_rname
from mufold.models.promera.data.conditioning import DistanceConditioning
from mufold.models.promera.data.features import JobFeatures, features_for_job, pad_features
from mufold.models.promera.data.msa import Taxonomy
from mufold.models.promera.metrics import Summary, rank_samples, summarize_sample
from mufold.models.promera.model import PromeraModel
from mufold.models.promera.sampler import sample_diffusion
from mufold.nn.alphafold3.confidence import reduce_pae_tm_on_device
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, check_precision, precision_dtype, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import StageArgs, StageCache, partition_params, stage_compiler_options, staged_executables
from mufold.options import RandomKey, random_key, sampling_config
from mufold.padding import PadTo
from mufold.prediction import RankedPrediction, Sample, make_sample
from mufold.progress import run_stage
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    encode_soft_channels,
    prepare_soft_inputs,
    resolve_soft_rows,
    rounded_metadata,
    update_profile_query,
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
    "PadTo",
    "Prediction",
    "compilation_cache",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]


@dataclass
class Prediction(RankedPrediction):
    name: str
    coords: np.ndarray  # [samples, n_atoms, 3], unpadded
    summaries: tuple[Summary, ...]
    job: JobFeatures
    distogram: np.ndarray
    token_plddt: np.ndarray  # [samples, n_tokens], fractional confidence
    pae: np.ndarray  # [samples, n_tokens, n_tokens], expected error in A
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(self.rounded_residues)

    @property
    def distogram_distribution(self) -> DistanceDistribution:
        n_tok = self.job.n_token
        return _distogram_distribution(
            self.distogram,
            representation="probabilities",
            token_mask=self.job.token_mask[:n_tok],
            token_index=self.job.features["token_index"][:n_tok],
            atom_token=self.job.atom_token[self.job.atom_mask],
            asym_id=self.job.features["asym_id"][:n_tok],
        )

    @property
    def ranking(self) -> np.ndarray:
        """Sample indices from best to worst ranking score."""
        return rank_samples(self.summaries)

    def plddt(self) -> np.ndarray:
        """Per-atom pLDDT of every sample, on the 0-100 scale: each atom's token."""
        return 100 * self.token_plddt[:, self.job.atom_token[self.job.atom_mask]]

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=self.coords[i],
                atom_token=self.job.atom_token[self.job.atom_mask],
                token_mol_type=self.job.token_mol_type,
                token_plddt=100 * self.token_plddt[i],
                pae=self.pae[i],
                ptm=summary.ptm,
                iptm=summary.iptm,
                ranking_score=summary.ranking_score,
                summary=summary.to_json(),
                components=self.job.components,
            )
            for i, summary in enumerate(self.summaries)
        ]


def load_model(
    weights: str | Path | None = None,
    *,
    stacked: bool = True,
    precision: Precision | None = None,
    sampler_precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[PromeraModel]:
    weights = checkpoint_path(weights, "promera", "promera.safetensors.index.json")
    shape = eqx.filter_eval_shape(PromeraModel, promera_2606(), key=jax.random.key(0))
    sampler_fp32 = sampler_precision is not None and resolve_precision(sampler_precision) != "bf16"
    skip = (lambda node: isinstance(node, type(shape.structure_module))) if sampler_fp32 else None
    prep = load_prepare(prepare, stacked=stacked, precision=precision, skip=skip)
    return load_weights_async(shape, weights, prepare=prep, cache=cache)


def prepare(
    model: PromeraModel,
    *,
    dtype: Any = None,
    skip: Callable[[Any], bool] | None = None,
) -> PromeraModel:
    """The runtime form: every scanned block list held as one stacked view."""
    return prepare_model(
        model,
        lambda m: (
            m.pairformer_module.layers,
            m.msa_module.layers,
            m.structure_module.score_model.token_transformer.layers,
            m.structure_module.score_model.atom_attention_encoder.atom_encoder.diffusion_transformer.layers,
            m.structure_module.score_model.atom_attention_decoder.atom_decoder.diffusion_transformer.layers,
            m.sm_confidence_module.pairformer_stack.layers,
            m.contact_module.pairformer_stack.layers,
            m.inp_confidence_module.pairformer_stack.layers,
            m.trunk_confidence_module.pairformer_stack.layers,
        ),
        pack=True,
        dtype=dtype,
        skip=skip,
    )


def _widen(tree: Any) -> Any:
    return jax.tree.map(lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x, tree)


def _stages(static: PromeraModel, statics: Mapping[str, Any]) -> tuple:
    cfg, kernel = statics["cfg"], statics["kernel"]
    network_dtype = precision_dtype(statics["precision"])
    sampler_dtype = precision_dtype(statics["sampler_precision"])
    masked_centering: bool = statics["masked_centering"]
    broadcast_window_bias: bool = statics["broadcast_window_bias"]

    def trunk(params: Any, feats: dict, key: jax.Array) -> dict:
        model = eqx.combine(params, static)
        with autocast(network_dtype):
            out = model.pairformer_forward(feats, cfg.recycling_steps + 1, key=key, kernel=kernel)
        return _widen(out)

    def sample(params: Any, feats: dict, trunk: dict, key: jax.Array) -> jax.Array:
        model = eqx.combine(params, static)
        score = model.structure_module.score_model
        with autocast(sampler_dtype):
            ctx = score.context(
                feats,
                trunk["s_inputs"],
                trunk["s"],
                trunk["z"],
                trunk["relpos"],
                cfg.diffusion_samples,
                broadcast_window_bias=broadcast_window_bias,
            )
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

    def score(params: Any, feats: dict, trunk: dict, coords: jax.Array) -> tuple[dict, dict]:
        model = eqx.combine(params, static)

        # Score samples sequentially to bound peak activation memory.
        def one(x: jax.Array) -> tuple[dict, dict]:
            return (
                model.sm_confidence_module(feats, trunk, x, kernel=kernel),
                model.contact_module(feats, trunk, x, kernel=kernel),
            )

        with autocast(network_dtype):
            return _widen(jax.lax.map(one, coords))

    return trunk, sample, score


compilation_cache = StageCache()


def _compiled(
    model: PromeraModel,
    feats: dict,
    cfg: InferenceConfig,
    kernel: TriangleKernel,
    key: jax.Array,
    precision: Precision = "fp32",
    sampler_precision: Precision | None = None,
    *,
    masked_centering: bool = False,
    broadcast_window_bias: bool = False,
) -> tuple[Any, tuple]:
    effective_sampler = sampler_precision or precision
    check_weight_precision(model.pairformer_module, precision)
    check_weight_precision(model.structure_module, effective_sampler)
    statics = {
        "cfg": cfg,
        "kernel": kernel,
        "precision": precision,
        "sampler_precision": effective_sampler,
        "masked_centering": masked_centering,
        "broadcast_window_bias": broadcast_window_bias,
    }
    stages = staged_executables(
        compilation_cache,
        model,
        (feats, key),
        statics,
        bind=_stages,
        options=stage_compiler_options(3),
        plan=_stage_args,
        token_count=feats["token_pad_mask"].shape[0],
    )
    return partition_params(model)[0], stages


def _stage_args(params: Any, arrays: tuple[Any, ...]) -> tuple[StageArgs, ...]:
    feats, key = arrays
    return (
        lambda outs: (params, feats, key),
        lambda outs: (params, feats, outs[0], key),
        lambda outs: (params, feats, outs[0], outs[1]),
    )


def _distogram_distribution(
    values: Any, *, representation: Literal["logits", "probabilities"] = "logits", **metadata: Any
) -> DistanceDistribution:
    k = values.shape[-1]
    return DistanceDistribution(
        values,
        representation=representation,
        bins=np.linspace(2.0, 22.0, k, dtype=np.float32),
        boundaries=np.linspace(2.0, 22.0, k - 1, dtype=np.float32),
        **metadata,
    )


_AA_COLUMNS = tuple(TOKEN_INDEX[letter_to_rname(a, PROTEIN)] for a in AMINO_ACIDS)


def _apply_soft_features(
    built: JobFeatures,
    features_np: Mapping[str, np.ndarray],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
) -> dict[str, np.ndarray]:
    rows, probs = resolve_soft_rows(built, probs_by_pos)
    res_enc, aln_enc, prof_enc = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, NUM_TOKENS)

    out = dict(features_np)
    restype_probs = np.eye(NUM_TOKENS, dtype=np.float32)[np.asarray(out["restype"], dtype=np.int32)]
    restype_probs[rows] = res_enc
    msa_int = np.asarray(out["msa"], dtype=np.int32)
    msa_probs = np.eye(NUM_TOKENS, dtype=np.float32)[msa_int]
    old_query = msa_probs[0, rows].copy()
    msa_probs[0, rows] = aln_enc
    n_real_msa = max(int(built.features["msa"].shape[0]), 1)
    # Promera's per-chain profile averages over every non-<pad> (token != 0) row of that chain, including <gap> (1).
    denom = np.sum(msa_int[:n_real_msa, rows] != 0, axis=0)
    out["restype_probabilities"] = restype_probs
    out["msa_probabilities"] = msa_probs
    out["profile"] = update_profile_query(out["profile"], rows, old_query, prof_enc, denom)
    return out


def _prepare_job(
    job: Job | JobFeatures,
    *,
    k_feat: jax.Array,
    taxonomy: Taxonomy | None,
    epitopes: Mapping[str, Sequence[int]] | None,
    conditioning: DistanceConditioning | None,
    pad_to: PadTo | None,
    soft_inputs: SoftInputs | None = None,
) -> tuple[JobFeatures, dict[str, jax.Array], tuple[RoundedResidue, ...]]:
    if isinstance(job, JobFeatures) and (taxonomy is not None or epitopes is not None or conditioning is not None):
        raise TypeError(
            "featurization options (taxonomy, epitopes, conditioning) cannot be passed "
            "alongside a pre-featurized JobFeatures"
        )

    def _featurize(j: Job) -> JobFeatures:
        rng = np.random.RandomState(np.asarray(jax.random.key_data(k_feat), np.uint32).ravel())
        return features_for_job(j, rng=rng, taxonomy=taxonomy, epitopes=epitopes, conditioning=conditioning)

    rounded: tuple[RoundedResidue, ...] = ()
    probs_by_pos: dict[tuple[str, int], np.ndarray] | None = None
    if soft_inputs is not None:
        built, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, _featurize)
    elif isinstance(job, JobFeatures):
        built = job
    else:
        built = _featurize(job)

    features_np: Mapping[str, np.ndarray] = built.features
    if pad_to is not None:
        features_np = pad_features(features_np, tokens=pad_to.tokens, atoms=pad_to.atoms, msa_rows=pad_to.msa_rows)
    if soft_inputs is not None and probs_by_pos is not None:
        features_np = _apply_soft_features(built, features_np, soft_inputs, probs_by_pos)
    return built, {k: jnp.asarray(v) for k, v in features_np.items()}, rounded


def precompile(
    model: PromeraModel | Pending[PromeraModel],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    cfg: InferenceConfig | None = None,
    recycling_steps: int | None = None,
    sampling_steps: int | None = None,
    num_samples: int | None = None,
    taxonomy: Taxonomy | None = None,
    epitopes: Mapping[str, Sequence[int]] | None = None,
    conditioning: DistanceConditioning | None = None,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    sampler_precision: Precision | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
) -> None:
    """Compile the three stages :func:`predict` will need for `job`, without running them."""
    cfg = sampling_config(
        cfg or InferenceConfig(),
        sampling_steps=sampling_steps,
        num_samples=num_samples,
        steps="diffusion_steps",
        samples="diffusion_samples",
    )
    cfg = replace(cfg, recycling_steps=resolve_recycling_steps(recycling_steps, default=cfg.recycling_steps))
    resolved_key = random_key(key)
    kernel = check_kernel(kernel)
    precision = resolve_precision(precision)
    if sampler_precision is not None:
        check_precision(sampler_precision)
    k_feat, k_trunk, _ = jax.random.split(resolved_key, 3)
    built, feats, _ = _prepare_job(
        job,
        k_feat=k_feat,
        taxonomy=taxonomy,
        epitopes=epitopes,
        conditioning=conditioning,
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )
    shape = model.shape if isinstance(model, Pending) else model
    _compiled(
        shape,
        feats,
        cfg,
        kernel,
        k_trunk,
        precision,
        sampler_precision,
        masked_centering=pad_to is not None and pad_to.masked_centering,
        broadcast_window_bias=pad_to is not None or not bool(built.token_mask.all()),
    )


def predict(
    model: PromeraModel | Pending[PromeraModel],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    cfg: InferenceConfig | None = None,
    recycling_steps: int | None = None,
    sampling_steps: int | None = None,
    num_samples: int | None = None,
    taxonomy: Taxonomy | None = None,
    epitopes: Mapping[str, Sequence[int]] | None = None,
    conditioning: DistanceConditioning | None = None,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    sampler_precision: Precision | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
) -> Prediction:
    """The key controls featurization and sampling. Stages can compile against pending model shapes before weights
    arrive.
    """
    return _predict(
        model,
        job,
        key=key,
        cfg=cfg,
        recycling_steps=recycling_steps,
        sampling_steps=sampling_steps,
        num_samples=num_samples,
        taxonomy=taxonomy,
        epitopes=epitopes,
        conditioning=conditioning,
        kernel=kernel,
        precision=precision,
        sampler_precision=sampler_precision,
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )[0]


def steered_predict(
    model: PromeraModel | Pending[PromeraModel],
    job: Job | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    cfg: InferenceConfig | None = None,
    recycling_steps: int | None = None,
    sampling_steps: int | None = None,
    num_samples: int | None = None,
    taxonomy: Taxonomy | None = None,
    epitopes: Mapping[str, Sequence[int]] | None = None,
    conditioning: DistanceConditioning | None = None,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    sampler_precision: Precision | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
) -> tuple[Prediction, SteeringReport]:
    if config.steps == 0:
        result = predict(
            model,
            job,
            key=key,
            cfg=cfg,
            recycling_steps=recycling_steps,
            sampling_steps=sampling_steps,
            num_samples=num_samples,
            taxonomy=taxonomy,
            epitopes=epitopes,
            conditioning=conditioning,
            kernel=kernel,
            precision=precision,
            sampler_precision=sampler_precision,
            pad_to=pad_to,
            soft_inputs=soft_inputs,
        )
        return result, sampled_report(result, bypass_report(objective, result.distogram_distribution))
    result, report = _predict(
        model,
        job,
        key=key,
        cfg=cfg,
        recycling_steps=recycling_steps,
        sampling_steps=sampling_steps,
        num_samples=num_samples,
        taxonomy=taxonomy,
        epitopes=epitopes,
        conditioning=conditioning,
        kernel=kernel,
        precision=precision,
        sampler_precision=sampler_precision,
        pad_to=pad_to,
        soft_inputs=soft_inputs,
        objective=objective,
        config=config,
    )
    assert report is not None
    return result, sampled_report(result, report)


def _predict(
    model: PromeraModel | Pending[PromeraModel],
    job: Job | JobFeatures,
    *,
    key: RandomKey,
    cfg: InferenceConfig | None,
    recycling_steps: int | None,
    sampling_steps: int | None,
    num_samples: int | None,
    taxonomy: Taxonomy | None,
    epitopes: Mapping[str, Sequence[int]] | None,
    conditioning: DistanceConditioning | None,
    kernel: TriangleKernel,
    precision: Precision | None,
    sampler_precision: Precision | None,
    pad_to: PadTo | None,
    soft_inputs: SoftInputs | None = None,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[Prediction, SteeringReport | None]:
    cfg = sampling_config(
        cfg or InferenceConfig(),
        sampling_steps=sampling_steps,
        num_samples=num_samples,
        steps="diffusion_steps",
        samples="diffusion_samples",
    )
    cfg = replace(cfg, recycling_steps=resolve_recycling_steps(recycling_steps, default=cfg.recycling_steps))
    key = random_key(key)
    kernel = check_kernel(kernel)
    precision = resolve_precision(precision)
    if sampler_precision is not None:
        check_precision(sampler_precision)
    k_feat, k_trunk, k_sample = jax.random.split(key, 3)
    built, feats, rounded = _prepare_job(
        job,
        k_feat=k_feat,
        taxonomy=taxonomy,
        epitopes=epitopes,
        conditioning=conditioning,
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )
    host = built.host
    loading = isinstance(model, Pending)
    _, (trunk_fn, sample_fn, score_fn) = _compiled(
        model.shape if loading else model,
        feats,
        cfg,
        kernel,
        k_trunk,
        precision,
        sampler_precision,
        masked_centering=pad_to is not None and pad_to.masked_centering,
        broadcast_window_bias=pad_to is not None or not bool(built.token_mask.all()),
    )
    network = model.result() if loading else model
    params, _ = partition_params(network)
    trunk = run_stage(
        "trunk", lambda: trunk_fn(params, feats, k_trunk), total=cfg.recycling_steps + 1, unit="passes"
    )
    conf_trunk = trunk
    report = None
    if objective is not None:
        from mufold.models.promera.steering import SteeringAdapter, embed_from_trunk

        distribution = _distogram_distribution(
            trunk["pdistogram"], token_mask=feats["token_pad_mask"], asym_id=feats["asym_id"]
        )
        embedded = embed_from_trunk(trunk, precision, has_distogram_emb="distogram_emb" in feats)
        adapter = SteeringAdapter(
            network,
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
        "diffusion", lambda: sample_fn(params, feats, trunk, k_sample), total=cfg.diffusion_steps, unit="steps"
    )
    conf_dev, contact_dev = run_stage(
        "confidence", lambda: score_fn(params, feats, conf_trunk, coords), total=cfg.diffusion_samples, unit="samples"
    )

    n_tok = built.n_token
    asym_id = built.token_chain_id
    tm_tables = reduce_pae_tm_on_device(conf_dev["pae_logits"][:, :n_tok, :n_tok], asym_id)
    coords_np, pae, plddt, contact_logits, pred_dist, distogram = jax.device_get(
        (
            coords[:, : built.n_atom],
            conf_dev["pae"][:, :n_tok, :n_tok],
            conf_dev["plddt"][:, :n_tok],
            contact_dev["contact_logits"][:, :n_tok, :n_tok],
            contact_dev["pred_dist"][:, :n_tok, :n_tok],
            jax.nn.softmax(trunk["pdistogram"][:n_tok, :n_tok], axis=-1),
        )
    )
    pae_logits = (
        None if tm_tables is not None else np.asarray(jax.device_get(conf_dev["pae_logits"][:, :n_tok, :n_tok]))
    )
    coords_np = np.asarray(coords_np)
    pae, plddt = np.asarray(pae), np.asarray(plddt)
    contact_logits, pred_dist, distogram = np.asarray(contact_logits), np.asarray(pred_dist), np.asarray(distogram)

    frame_mask = np.asarray(host["frames_mask"], dtype=bool)[:n_tok]
    summaries = tuple(
        summarize_sample(
            pae=pae[i],
            plddt=plddt[i],
            pae_logits=None if pae_logits is None else pae_logits[i],
            contact_logits=contact_logits[i],
            pred_dist=pred_dist[i],
            asym_id=asym_id,
            frame_mask=frame_mask,
            msa_depth=host["msa_depth"],
            tm_tables=None if tm_tables is None else tm_tables[i],
        )
        for i in range(cfg.diffusion_samples)
    )
    return Prediction(
        name=built.name,
        coords=coords_np,
        summaries=summaries,
        job=built,
        distogram=distogram,
        token_plddt=plddt,
        pae=pae,
        rounded_residues=rounded,
    ), report
