from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Unpack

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
from mufold.job import Assembly
from mufold.models.promera.config import NUM_TOKENS, InferenceConfig, promera_2606
from mufold.models.promera.data.ccd import PROTEIN, TOKEN_INDEX, letter_to_rname
from mufold.models.promera.data.conditioning import DistanceConditioning
from mufold.models.promera.data.features import JobFeatures, features_for_job, pad_features
from mufold.models.promera.data.msa import Taxonomy
from mufold.models.promera.metrics import Summary, rank_samples, summarize_sample
from mufold.models.promera.model import PromeraModel, TrunkOutputs
from mufold.models.promera.sampler import sample_diffusion
from mufold.nn.alphafold3.confidence import pae_tm_matrices
from mufold.nn.atoms import token_atom_table
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.precision import Precision, autocast, check_precision, precision_dtype, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import (
    StageArgs,
    StageCache,
    partition_params,
    slice_stage_array,
    stage_compiler_options,
    staged_executables,
    to_host_numpy,
    to_jax_arrays,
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
from mufold.weights import checkpoint_path

__all__ = [
    "FoldOptions",
    "PadTo",
    "Prediction",
    "compilation_cache",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]


class FoldOptions(PredictionOptions, total=False):
    """The keyword options `predict`, `steered_predict`, and `precompile` share."""

    cfg: InferenceConfig | None
    taxonomy: Taxonomy | None
    epitopes: Mapping[str, Sequence[int]] | None
    conditioning: DistanceConditioning | None
    sampler_precision: Precision | None


@dataclass
class Prediction(RankedPrediction):
    name: str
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
                plddt_token=self.confidence.plddt_token[i],
                pae=self.confidence.pae[i],
                pde=self.confidence.pde[i],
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


def _both_directions(pairs: Mapping[tuple[str, str], float]) -> dict[str, dict[str, float]]:
    """``[aligned][scored]`` pair scores from one score per unordered chain pair."""
    table: dict[str, dict[str, float]] = {}
    for (a, b), value in pairs.items():
        table.setdefault(a, {})[b] = table.setdefault(b, {})[a] = value
    return table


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


def _stages(static: PromeraModel, statics: Mapping[str, Any]) -> tuple:
    cfg = statics["cfg"]
    kernel = statics["kernel"]
    network_dtype = precision_dtype(statics["precision"])
    sampler_dtype = precision_dtype(statics["sampler_precision"])
    masked_centering: bool = statics["masked_centering"]
    keep_logits: bool = statics["keep_confidence_logits"]

    def trunk(params: Any, feats: dict, key: jax.Array) -> TrunkOutputs:
        model = eqx.combine(params, static)
        with autocast(network_dtype):
            out = model.pairformer_forward(feats, cfg.recycling_steps + 1, key=key, kernel=kernel)
        return widen_float32(out)

    def sample(params: Any, feats: dict, trunk: TrunkOutputs, key: jax.Array) -> jax.Array:
        model = eqx.combine(params, static)
        score = model.structure_module.score_model
        with autocast(sampler_dtype):
            ctx = score.context(
                feats,
                trunk.s_inputs,
                trunk.s,
                trunk.z,
                trunk.relpos,
                cfg.diffusion_samples,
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

    def score(params: Any, feats: dict, trunk: TrunkOutputs, coords: jax.Array) -> tuple[dict, dict]:
        model = eqx.combine(params, static)
        tok_mask = feats["token_pad_mask"]
        aid = feats["asym_id"]

        with autocast(network_dtype):
            conf_prepared = model.sm_confidence_module.pairformer_stack.prepare_pair(trunk.z, kernel)
            contact_prepared = model.contact_module.pairformer_stack.prepare_pair(trunk.z, kernel)

            # Score samples sequentially to bound peak activation memory.
            def one(x: jax.Array) -> tuple[dict, dict]:
                conf = model.sm_confidence_module(feats, trunk, x, kernel=kernel, prepared_stack=conf_prepared)
                pae_probs = jax.nn.softmax(conf["pae_logits"].astype(jnp.float32), axis=-1)
                conf["ptm_arr"], conf["pair_ptm_arr"] = pae_tm_matrices(pae_probs, aid, tok_mask)
                if not keep_logits:
                    conf = {k: v for k, v in conf.items() if k not in ("plddt_logits", "pae_logits", "pde_logits")}
                return conf, model.contact_module(feats, trunk, x, kernel=kernel, prepared_stack=contact_prepared)

            return widen_float32(jax.lax.map(one, coords))

    return trunk, sample, score


compilation_cache = StageCache()


def _compiled(
    model: PromeraModel,
    feats: dict,
    cfg: InferenceConfig,
    kernel: TriangleKernelSpec,
    key: jax.Array,
    precision: Precision = "fp32",
    sampler_precision: Precision | None = None,
    *,
    keep_confidence_logits: bool,
    masked_centering: bool = False,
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
        "keep_confidence_logits": keep_confidence_logits,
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


def _distogram_distribution(values: Any, **metadata: Any) -> DistanceDistribution:
    k = values.shape[-1]
    return DistanceDistribution(
        values,
        bins=np.linspace(2.0, 22.0, k, dtype=np.float32),
        boundaries=np.linspace(2.0, 22.0, k - 1, dtype=np.float32),
        **metadata,
    )


_AA_COLUMNS = tuple(TOKEN_INDEX[letter_to_rname(a, PROTEIN)] for a in AMINO_ACIDS)


def _apply_soft_features(
    built: JobFeatures,
    features: Mapping[str, Any],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
) -> dict[str, jax.Array]:
    rows, probs = resolve_soft_rows(built, probs_by_pos)
    channels = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, NUM_TOKENS)
    msa_arr = jnp.asarray(features["msa"], dtype=jnp.int32)
    n_real_msa = max(int(built.features["msa"].shape[0]), 1)
    # Promera's per-chain profile averages over every non-<pad> (token != 0) row of that chain, including <gap> (1).
    denom = jnp.sum(msa_arr[:n_real_msa, rows] != 0, axis=0)
    restype_probs, msa_probs, profile = inject_soft_sequence(
        features["restype"], msa_arr, features["profile"], rows, channels, denom=denom
    )
    assert msa_probs is not None
    assert profile is not None
    out = {k: jnp.asarray(v) for k, v in features.items()}
    out["restype_probabilities"] = restype_probs
    out["msa_probabilities"] = msa_probs
    out["profile"] = profile
    return out


def _prepare_job(
    job: Assembly | JobFeatures,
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

    def _featurize(j: Assembly) -> JobFeatures:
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

    features: Mapping[str, Any] = built.features
    if pad_to is not None:
        features = pad_features(features, tokens=pad_to.tokens, atoms=pad_to.atoms, msa_rows=pad_to.msa_rows)
    ta_idx, ta_mask = token_atom_table(
        features["atom_to_token"],
        features["atom_pad_mask"],
        len(features["restype"]),
        width=None if pad_to is None else pad_to.token_atoms,
    )
    features = dict(features) | {"token_atom_index": ta_idx, "token_atom_mask": ta_mask}
    if soft_inputs is not None and probs_by_pos is not None:
        return built, _apply_soft_features(built, features, soft_inputs, probs_by_pos), rounded
    return built, {k: jnp.asarray(v) for k, v in features.items()}, rounded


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
    return {
        "cfg": cfg,
        "kernel": pack_triangle_kernel(options),
        "precision": precision,
        "sampler_precision": sampler_precision,
        "keep_confidence_logits": should_keep_confidence_logits(options),
        "taxonomy": options.get("taxonomy"),
        "epitopes": options.get("epitopes"),
        "conditioning": options.get("conditioning"),
        "pad_to": options.get("pad_to"),
        "soft_inputs": options.get("soft_inputs"),
    }


def precompile(
    model: PromeraModel | Pending[PromeraModel],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile the three stages :func:`predict` will need for `job`, without running them."""
    opts = _parse_options(options)
    resolved_key = random_key(key)
    k_feat, k_trunk, _ = jax.random.split(resolved_key, 3)
    pad_to = opts["pad_to"]
    _, feats, _ = _prepare_job(
        job,
        k_feat=k_feat,
        taxonomy=opts["taxonomy"],
        epitopes=opts["epitopes"],
        conditioning=opts["conditioning"],
        pad_to=pad_to,
        soft_inputs=opts["soft_inputs"],
    )
    shape = model.shape if isinstance(model, Pending) else model
    _compiled(
        shape,
        feats,
        opts["cfg"],
        opts["kernel"],
        k_trunk,
        opts["precision"],
        opts["sampler_precision"],
        keep_confidence_logits=opts["keep_confidence_logits"],
        masked_centering=pad_to is not None and pad_to.masked_centering,
    )


def predict(
    model: PromeraModel | Pending[PromeraModel],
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
    model: PromeraModel | Pending[PromeraModel],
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
    model: PromeraModel | Pending[PromeraModel],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey,
    options: FoldOptions,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[Prediction, SteeringReport | None]:
    opts = _parse_options(options)
    cfg: InferenceConfig = opts["cfg"]
    kernel: TriangleKernelSpec = opts["kernel"]
    precision: Precision = opts["precision"]
    sampler_precision: Precision | None = opts["sampler_precision"]
    keep_logits: bool = opts["keep_confidence_logits"]
    pad_to: PadTo | None = opts["pad_to"]

    resolved_key = random_key(key)
    k_feat, k_trunk, k_sample = jax.random.split(resolved_key, 3)
    built, feats, rounded = _prepare_job(
        job,
        k_feat=k_feat,
        taxonomy=opts["taxonomy"],
        epitopes=opts["epitopes"],
        conditioning=opts["conditioning"],
        pad_to=pad_to,
        soft_inputs=opts["soft_inputs"],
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
        keep_confidence_logits=keep_logits,
        masked_centering=pad_to is not None and pad_to.masked_centering,
    )
    network = model.result() if loading else model
    params, _ = partition_params(network)
    trunk: TrunkOutputs = run_stage(
        "trunk", lambda: trunk_fn(params, feats, k_trunk), total=cfg.recycling_steps + 1, unit="passes"
    )
    conf_trunk = trunk
    report = None
    if objective is not None:
        from mufold.models.promera.steering import SteeringAdapter, embed_from_trunk

        trunk = to_jax_arrays(trunk)
        assert trunk.distogram_logits is not None
        distribution = _distogram_distribution(
            trunk.distogram_logits, token_mask=feats["token_pad_mask"], asym_id=feats["asym_id"]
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

    token_mask, atom_mask = built.token_mask, built.atom_mask
    t_idx = None if is_prefix_mask(token_mask) else np.flatnonzero(token_mask)
    a_idx = None if is_prefix_mask(atom_mask) else np.flatnonzero(atom_mask)
    n_tok = built.n_token
    asym_id = built.token_chain_id
    assert trunk.distogram_logits is not None
    tok_s = slice(0, n_tok if t_idx is None else built.n_allocated_token)
    atom_s = slice(0, built.n_atom if a_idx is None else built.n_allocated_atom)

    def fetch_tok(arr: Any, dtype: Any = None) -> np.ndarray:
        out = np.asarray(to_host_numpy(slice_stage_array(arr, slice(None), tok_s)), dtype=dtype)
        return out if t_idx is None else out[:, t_idx]

    def fetch_pair(arr: Any, dtype: Any = None) -> np.ndarray:
        out = np.asarray(to_host_numpy(slice_stage_array(arr, slice(None), tok_s, tok_s)), dtype=dtype)
        return out if t_idx is None else out[:, t_idx[:, None], t_idx[None, :]]

    coords_np = np.asarray(to_host_numpy(slice_stage_array(coords, slice(None), atom_s)))
    if a_idx is not None:
        coords_np = coords_np[:, a_idx]
    pae = fetch_pair(conf_dev["pae"], np.float32)
    pde = fetch_pair(conf_dev["pde"], np.float32)
    plddt = fetch_tok(conf_dev["plddt"], np.float32)
    ptm_arr = fetch_pair(conf_dev["ptm_arr"], np.float32)
    pair_ptm_arr = fetch_pair(conf_dev["pair_ptm_arr"], np.float32)
    contact_logits = fetch_pair(contact_dev["contact_logits"])
    pred_dist = fetch_pair(contact_dev["pred_dist"])
    distogram_logits = compact_token_pair(
        np.asarray(to_host_numpy(slice_stage_array(trunk.distogram_logits, tok_s, tok_s)), dtype=np.float32),
        token_mask,
    )
    plddt_logits = fetch_tok(conf_dev["plddt_logits"]) if keep_logits else None
    pae_logits = fetch_pair(conf_dev["pae_logits"]) if keep_logits else None
    pde_logits = fetch_pair(conf_dev["pde_logits"]) if keep_logits else None

    raw_frames = np.asarray(built.features.get("frames_mask", host["frames_mask"]), dtype=bool)
    frame_mask = raw_frames[token_mask] if len(raw_frames) == len(token_mask) else raw_frames[:n_tok]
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
        plddt_token=plddt,
        plddt_atom=None,
        plddt_logits=plddt_logits,
        pae=pae,
        pae_logits=pae_logits,
        pde=pde,
        pde_logits=pde_logits,
        ptm=np.asarray([s.ptm for s in summaries], dtype=np.float32),
        iptm=None if summaries[0].iptm is None else np.asarray([s.iptm for s in summaries], dtype=np.float32),
        ranking_score=np.asarray([s.ranking_score for s in summaries], dtype=np.float32),
        chain_ptm=chain_ptm,
        chain_pair_iptm=chain_pair_iptm,
    )
    return Prediction(
        name=built.name,
        coords=coords_np,
        confidence=confidence,
        summaries=summaries,
        job=built,
        distogram_logits=distogram_logits,
        rounded_residues=rounded,
    ), report
