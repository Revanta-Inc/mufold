from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from tensorferry import Pending, join
from tensorferry.cache import CacheLike

from mufold.alphabet import AMINO_ACIDS
from mufold.convert.load import cast_projections, load_weights_async
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Job
from mufold.models.boltz2.config import (
    AFFINITY_INFERENCE,
    InferenceConfig,
    boltz2_affinity,
    boltz2_conf,
)
from mufold.models.boltz2.data import const
from mufold.models.boltz2.data.constraints import Affinity, Constraint
from mufold.models.boltz2.data.features import JobFeatures, affinity_features, features_for_job, pad_features
from mufold.models.boltz2.data.templates import Template as BoltzTemplate
from mufold.models.boltz2.metrics import confidence_features, confidence_score, confidence_summary, rank_samples
from mufold.models.boltz2.model.affinity import AffinityModule
from mufold.models.boltz2.model.boltz2 import Boltz2, TrunkOutput, block_lists
from mufold.models.boltz2.model.encoders import AtomEncoder, token_atom_features
from mufold.models.boltz2.model.pairformer import PairformerModule
from mufold.models.boltz2.model.trunk import has_templates
from mufold.models.boltz2.potentials.steering import build_steering
from mufold.models.boltz2.sampler import sample
from mufold.nn.conditioning import SingleConditioning
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.scan import Grouped, Stacked, prestack
from mufold.nn.stages import StageArgs, StageCache, partition_params, stage_compiler_options, staged_executables
from mufold.nn.transition import pack_transitions
from mufold.options import RandomKey, random_key, random_seed, sampling_config
from mufold.padding import PadTo
from mufold.prediction import RankedPrediction, Sample, make_sample
from mufold.progress import run_stage, stage_scope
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
from mufold.weights import path as weights_path

if TYPE_CHECKING:
    from mufold.models.boltz2.data.msa import ChainMSA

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
    job: JobFeatures
    coords: np.ndarray  # [samples, n_atoms, 3], padding atoms removed
    confidence: dict[str, np.ndarray]  # per-sample, real tokens only, incl. confidence_score
    ranking: np.ndarray  # sample indices, best first
    pbfactor: np.ndarray | None = None
    affinity: dict[str, float] | None = None
    distogram_distribution: DistanceDistribution | None = None
    rounded_residues: tuple[RoundedResidue, ...] = ()

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        conf = self.confidence
        chain_ids = np.unique(self.job.features["asym_id"][self.job.token_mask])
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=self.coords[i],
                atom_token=self.job.atom_token[self.job.atom_mask],
                token_mol_type=self.job.token_mol_type,
                token_plddt=100 * np.asarray(conf["plddt"][i]),
                pae=conf["pae"][i],
                ptm=conf["ptm"][i],
                iptm=conf["iptm"][i],
                pde=None if "pde" not in conf else conf["pde"][i],
                ranking_score=float(conf["confidence_score"][i]),
                summary=confidence_summary(conf, i, chain_ids),
                components=self.job.components,
            )
            for i in range(len(self.coords))
        ]

    @property
    def metadata(self) -> dict[str, Any]:
        base = None if self.affinity is None else {"affinity": self.affinity}
        return rounded_metadata(self.rounded_residues, base)


def load_model(
    weights: str | Path | None = None,
    *,
    affinity: bool = False,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Boltz2]:
    weights = weights if weights is not None else weights_path("boltz2")
    cfg = boltz2_affinity() if affinity else boltz2_conf()
    shape = eqx.filter_eval_shape(Boltz2, cfg, key=jax.random.key(0))
    source: Any = checkpoint_path(weights, "boltz2", "boltz2_conf.safetensors.index.json")
    ignore: Any = ()
    if affinity:
        source = [source, join(weights, "boltz2_affinity.safetensors")]
        ignore = _unused_by_affinity
    weight_dtype = jnp.bfloat16 if resolve_precision(precision) == "bf16" else None
    prep: Callable[[Boltz2], Boltz2] | None
    if stacked:
        prep = partial(prepare, dtype=weight_dtype)
    elif weight_dtype is not None:
        prep = partial(_cast_boltz2_projections, dtype=weight_dtype)
    else:
        prep = None
    return load_weights_async(shape, source, prepare=prep, ignore=ignore, cache=cache)


def _unused_by_affinity(key: str) -> bool:
    return key.startswith(("template_module.", "bfactor_module."))


def _transform_layers(layers: Any, fn: Callable[[Any], Any]) -> Any:
    if isinstance(layers, Stacked):
        return layers.transform(fn)
    if isinstance(layers, Grouped):
        return Grouped(tuple(group.transform(fn) for group in layers.groups))
    return [fn(layer) for layer in layers]


def _cast_boltz2_projections(model: Boltz2, dtype: Any) -> Boltz2:
    """Pre-cast every Boltz-2 projection weight executed under `autocast(dtype)` while keeping fp32 paths exact."""
    if dtype is None:
        return model

    sm = model.structure_module.score_model
    # Subtrees that run under `autocast(None)` (or outside `autocast`, e.g. affinity's `input_embedder`
    # and steering's `distogram_module`) stay in float32; Pairformer pair tracks and hoisted AtomTransformer
    # attention/FFN projections are cast separately below.
    skip_ids = {
        id(model.distogram_module),
        id(sm.atom_attention_encoder.atom_encoder),
        id(sm.atom_attention_decoder),
    }
    if model.template_module is not None:
        skip_ids.add(id(model.template_module.a_proj))
    if model.affinity_module1 is not None:
        skip_ids.add(id(model.input_embedder))

    def _skip(node: Any) -> bool:
        return isinstance(node, (AtomEncoder, SingleConditioning, AffinityModule, PairformerModule)) or (
            id(node) in skip_ids
        )

    model = cast_projections(model, dtype, skip=_skip)

    def _cast_pair_track(layer: Any) -> Any:
        return eqx.tree_at(
            lambda m: (m.tri_mul_out, m.tri_mul_in, m.tri_att_start, m.tri_att_end, m.transition_z),
            layer,
            replace_fn=lambda x: cast_projections(x, dtype),
        )

    def _cast_atom_layer(layer: Any) -> Any:
        return eqx.tree_at(
            lambda m: (m.pair_bias_attn, m.transition.swish_gate, m.transition.a_to_b, m.transition.b_to_a),
            layer,
            replace_fn=lambda x: cast_projections(x, dtype),
        )

    return eqx.tree_at(
        lambda m: (
            m.pairformer_module.layers,
            m.confidence_module.pairformer_stack.layers,
            m.structure_module.score_model.atom_attention_encoder.atom_encoder.diffusion_transformer.layers,
            m.structure_module.score_model.atom_attention_decoder.atom_decoder.diffusion_transformer.layers,
        ),
        model,
        (
            _transform_layers(model.pairformer_module.layers, _cast_pair_track),
            _transform_layers(model.confidence_module.pairformer_stack.layers, _cast_pair_track),
            _transform_layers(
                model.structure_module.score_model.atom_attention_encoder.atom_encoder.diffusion_transformer.layers,
                _cast_atom_layer,
            ),
            _transform_layers(
                model.structure_module.score_model.atom_attention_decoder.atom_decoder.diffusion_transformer.layers,
                _cast_atom_layer,
            ),
        ),
    )


def prepare(model: Boltz2, *, dtype: Any = None) -> Boltz2:
    """Every scanned block list held as one stacked view, optionally pre-casting bf16 projections."""
    model = pack_transitions(prestack(model, block_lists))
    return _cast_boltz2_projections(model, dtype)


def _widen(tree: Any) -> Any:
    return jax.tree.map(lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x, tree)


@hpf_jax.filter_jit
def _bfactor(model: Boltz2, trunk: TrunkOutput, precision: Precision) -> jax.Array | None:
    with autocast(precision_dtype(precision)):
        return _widen(model.bfactor(trunk))


@dataclass(frozen=True)
class _Plan:
    """Everything static about one pass: part of the executable cache key."""

    recycling_steps: int
    sampling_steps: int
    num_samples: int
    templates: bool
    kernel: TriangleKernel
    precision: Precision
    masked_centering: bool = False
    padded: bool = True


def _stages(bundle: tuple[Boltz2, Any], statics: Mapping[str, Any]) -> tuple:
    static, steering_static = bundle
    plan, cfg = statics["plan"], statics["cfg"]
    network_dtype = precision_dtype(plan.precision)

    def trunk(params: Any, feats: dict) -> tuple[TrunkOutput, Any]:
        model = eqx.combine(params, static)
        with autocast(network_dtype):
            out = model.trunk(
                feats,
                recycling_steps=plan.recycling_steps,
                templates=plan.templates,
                kernel=plan.kernel,
                padded=plan.padded,
            )
            return _widen(out), _bfactor(model, out, plan.precision)

    def sampler(params: Any, feats: dict, trunk: TrunkOutput, key: jax.Array, steering: Any) -> jax.Array:
        model = eqx.combine(params, static)
        steering = eqx.combine(steering, steering_static)
        with autocast(network_dtype):
            ctx = model.score_context(feats, trunk)
            return sample(
                model.structure_module,
                ctx,
                cfg.diffusion,
                num_samples=plan.num_samples,
                num_steps=plan.sampling_steps,
                key=key,
                steering=steering,
                masked_centering=plan.masked_centering,
            )

    def confidence(params: Any, feats: dict, trunk: TrunkOutput, coords: jax.Array) -> dict:
        model = eqx.combine(params, static)
        with autocast(network_dtype):
            return _widen(model.confidence(feats, trunk, coords, kernel=plan.kernel, padded=plan.padded))

    def affinity(params: Any, feats: dict, trunk: TrunkOutput, coords: jax.Array, iptm: jax.Array) -> dict:
        model = eqx.combine(params, static)
        return model.affinity(feats, trunk, coords, iptm, kernel=plan.kernel)

    return trunk, sampler, confidence, affinity


compilation_cache = StageCache()


def _compiled(
    model: Boltz2,
    feats: dict,
    steering: Any,
    plan: _Plan,
    cfg: InferenceConfig,
    key: jax.Array,
    *,
    with_affinity: bool,
) -> tuple[Any, Any, tuple]:
    stages = staged_executables(
        compilation_cache,
        (model, steering),
        (feats, key),
        {"plan": plan, "cfg": cfg, "with_affinity": with_affinity},
        bind=_stages,
        options=stage_compiler_options(4),
        plan=lambda params, arrays: _stage_args(params, arrays, with_affinity=with_affinity),
        token_count=feats["token_pad_mask"].shape[0],
    )
    params, steering_params = partition_params((model, steering))[0]
    return params, steering_params, stages


# Above this token count, score multi-sample confidence one sample per call and move each sample's
# [N, N, 64] PAE/PDE logits off GPU before scoring the next sample (avoids S x 2 x N^2 x 256 B peak).
STREAM_CONFIDENCE_ABOVE = 1536


def _stream_confidence(n_tokens: int, num_samples: int) -> bool:
    return num_samples > 1 and n_tokens > STREAM_CONFIDENCE_ABOVE


def _stage_args(params: Any, arrays: tuple[Any, ...], *, with_affinity: bool) -> tuple[StageArgs, ...]:
    params, steering_params = params
    feats, key = arrays
    n_tokens = int(feats["token_pad_mask"].shape[0])

    def conf_args(outs: Sequence[Any]) -> tuple[Any, ...]:
        coords_s = outs[1]
        if _stream_confidence(n_tokens, int(coords_s.shape[0])):
            coords_s = jax.ShapeDtypeStruct((1, *coords_s.shape[1:]), coords_s.dtype)
        return (params, feats, outs[0][0], coords_s)

    def aff_args(outs: Sequence[Any]) -> tuple[Any, ...] | None:
        if not with_affinity:
            return None
        iptm = outs[2]["iptm"]
        if _stream_confidence(n_tokens, int(outs[1].shape[0])):
            iptm = jax.ShapeDtypeStruct((int(outs[1].shape[0]), *iptm.shape[1:]), iptm.dtype)
        return (params, feats, outs[0][0], outs[1], iptm)

    return (
        lambda outs: (params, feats),
        lambda outs: (params, feats, outs[0][0], key, steering_params),
        conf_args,
        aff_args,
    )


# Feature keys read by the compiled JAX stages (trunk, sampler, confidence, affinity).
# Host-only steering constraint tables (variable length per job) and unused features such as
# ``r_set_to_rep_atom`` stay on the host so ``PadTo`` jobs share one ``StageCache`` signature.
_DEVICE_KEYS: frozenset[str] = frozenset(
    {
        "affinity_mw",
        "affinity_token_mask",
        "asym_id",
        "atom_pad_mask",
        "atom_to_token",
        "conf_chain_ids",
        "conf_frame_atom",
        "conf_frame_index",
        "conf_frame_key",
        "contact_conditioning",
        "contact_threshold",
        "cyclic_period",
        "deletion_mean",
        "deletion_mean_affinity",
        "deletion_value",
        "entity_id",
        "frames_idx",
        "has_deletion",
        "method_feature",
        "modified",
        "mol_type",
        "msa",
        "msa_mask",
        "msa_paired",
        "msa_probabilities",
        "profile",
        "profile_affinity",
        "ref_atom_name_chars",
        "ref_charge",
        "ref_element",
        "ref_pos",
        "ref_space_uid",
        "res_type",
        "residue_index",
        "sym_id",
        "template_ca",
        "template_cb",
        "template_frame_rot",
        "template_frame_t",
        "template_mask",
        "template_mask_cb",
        "template_mask_frame",
        "template_restype",
        "token_atom_index",
        "token_atom_mask",
        "token_bonds",
        "token_index",
        "token_pad_mask",
        "token_to_rep_atom",
        "type_bonds",
        "visibility_ids",
    }
)


_NARROW_DEVICE_DTYPES: dict[str, np.dtype] = {
    "contact_conditioning": np.dtype(np.uint8),
    "msa": np.dtype(np.int8),
    "msa_mask": np.dtype(np.uint8),
    "ref_atom_name_chars": np.dtype(np.uint8),
    "ref_element": np.dtype(np.uint8),
}

# Host-only 2D atom<->token matrices that neither inference nor steering reads.
_UNUSED_INFERENCE_KEYS = frozenset({"r_set_to_rep_atom", "token_to_center_atom"})


def _compact_index_matrices(feats: Mapping[str, Any]) -> dict[str, Any]:
    """Drop unused host-only 2D matrices and compact one-hot atom/token maps to 1D int32 indices."""
    out = {k: v for k, v in feats.items() if k not in _UNUSED_INFERENCE_KEYS}
    a2t = out.get("atom_to_token")
    if a2t is not None:
        arr = np.asarray(a2t)
        if arr.ndim == 2 and "atom_pad_mask" in out:
            pad = np.asarray(out["atom_pad_mask"]) > 0
            if np.array_equal(arr.any(axis=-1), pad):
                out["atom_to_token"] = np.where(pad, arr.argmax(axis=-1), 0).astype(np.int32)
    rep = out.get("token_to_rep_atom")
    if rep is not None:
        arr = np.asarray(rep)
        if arr.ndim == 2 and "token_pad_mask" in out:
            pad = np.asarray(out["token_pad_mask"]) > 0
            if np.array_equal(arr.any(axis=-1), pad):
                out["token_to_rep_atom"] = np.where(pad, arr.argmax(axis=-1), 0).astype(np.int32)
    return out


def _device_feats(feats: Mapping[str, Any], *, abstract: bool = False) -> dict[str, Any]:
    compact = _compact_index_matrices(feats)
    out: dict[str, Any] = {}
    for name, value in compact.items():
        if name not in _DEVICE_KEYS:
            continue
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            continue
        target_dtype = _NARROW_DEVICE_DTYPES.get(name)
        if target_dtype is None:
            if array.dtype == np.int64 and not jax.config.jax_enable_x64:
                target_dtype = np.dtype(np.int32)
            elif array.dtype == np.float64 and not jax.config.jax_enable_x64:
                target_dtype = np.dtype(np.float32)
            else:
                target_dtype = array.dtype
        if abstract:
            out[name] = jax.ShapeDtypeStruct(array.shape, target_dtype)
        else:
            if array.dtype != target_dtype:
                array = array.astype(target_dtype, copy=False)
            out[name] = jnp.asarray(array)
    return out


# The confidence outputs with a token axis (after the leading sample axis); the
# rest are per-sample scalars or the [S, C, C] chain-pair table.
_TOKEN_AXES: dict[str, int] = {
    "pae": 2,
    "pae_logits": 2,
    "pde": 2,
    "pde_logits": 2,
    "plddt": 1,
    "plddt_logits": 1,
    "resolved_logits": 1,
}


def _trim(conf: dict[str, Any], n_tokens: int) -> dict[str, Any]:
    """Drop the padded tokens from the confidence outputs (a no-op without padding)."""
    out = dict(conf)
    for name, axes in _TOKEN_AXES.items():
        value = out.get(name)
        if value is None or all(value.shape[a + 1] == n_tokens for a in range(axes)):
            continue
        out[name] = value[(slice(None), *(slice(0, n_tokens),) * axes)]
    return out


_AA_COLUMNS = tuple(const.token_ids[const.prot_letter_to_token[a]] for a in AMINO_ACIDS)


def _apply_soft_features(
    built: JobFeatures,
    feats_np: dict[str, np.ndarray],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
) -> dict[str, np.ndarray]:
    rows, probs = resolve_soft_rows(built, probs_by_pos)
    res_enc, aln_enc, prof_enc = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, const.num_tokens)

    out = dict(feats_np)
    res_type = np.asarray(out["res_type"], dtype=np.float32).copy()
    res_type[rows] = res_enc
    msa_int = np.asarray(out["msa"], dtype=np.int32)
    msa_probs = np.eye(const.num_tokens, dtype=np.float32)[msa_int]
    old_query = msa_probs[0, rows].copy()
    msa_probs[0, rows] = aln_enc
    n_real_msa = max(int(built.features["msa"].shape[0]), 1)
    out["res_type"] = res_type
    out["msa_probabilities"] = msa_probs
    out["profile"] = update_profile_query(out["profile"], rows, old_query, prof_enc, n_real_msa)
    return out


def _prepare_job(
    job: Job | JobFeatures,
    *,
    constraints: Sequence[Constraint],
    templates: Sequence[BoltzTemplate],
    affinity: Affinity | str | None,
    method: str | None,
    msas: "Mapping[str, ChainMSA] | None",
    seed: int,
    zero_deletions: bool,
    pad_to: PadTo | None,
    soft_inputs: SoftInputs | None = None,
) -> tuple[JobFeatures, dict[str, np.ndarray], tuple[RoundedResidue, ...]]:
    """Return ``(unpadded_job, pass_features, rounded_residues)`` without retaining padded host buffers."""
    if isinstance(job, JobFeatures) and (
        constraints or templates or affinity is not None or method is not None or msas is not None or zero_deletions
    ):
        raise TypeError(
            "featurization options (constraints, templates, affinity, method, msas, zero_deletions) "
            "cannot be passed alongside a pre-featurized JobFeatures"
        )

    def _featurize(j: Job) -> JobFeatures:
        return features_for_job(
            j,
            constraints=constraints,
            templates=templates,
            affinity=affinity,
            method=method,
            msas=msas,
            seed=seed,
            zero_deletions=zero_deletions,
        )

    rounded: tuple[RoundedResidue, ...] = ()
    probs_by_pos: dict[tuple[str, int], np.ndarray] | None = None
    if soft_inputs is not None:
        built, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, _featurize)
    elif isinstance(job, JobFeatures):
        built = job
    else:
        built = _featurize(job)

    if pad_to is None:
        feats_np = built.features
    else:
        compact = _compact_index_matrices(built.features)
        feats_np = pad_features(
            compact,
            max_tokens=pad_to.tokens,
            max_atoms=pad_to.atoms,
            max_msa_rows=pad_to.msa_rows,
        )
    if soft_inputs is not None and probs_by_pos is not None:
        feats_np = _apply_soft_features(built, feats_np, soft_inputs, probs_by_pos)
    return built, feats_np, rounded


def _check_weight_precision(shape: Boltz2, precision: Precision) -> None:
    if precision in ("fp32", "fp16") and str(shape.s_init.weight.dtype).endswith("bfloat16"):
        raise ValueError(
            f"model weights were loaded in bfloat16; pass precision={precision!r} to load_model() to run in {precision}"
        )


def _pass_inputs(
    shape: Boltz2,
    feats_np: dict[str, np.ndarray],
    cfg: InferenceConfig,
    *,
    kernel: TriangleKernel,
    precision: Precision,
    reference_gradients: bool = False,
    masked_centering: bool = False,
    padded: bool = True,
    num_chains: int | None = None,
    token_atom_width: int | None = None,
    abstract: bool = False,
) -> tuple[dict[str, Any], Any, _Plan]:
    _check_weight_precision(shape, precision)
    merged = (
        feats_np
        | confidence_features(feats_np, num_chains=num_chains)
        | token_atom_features(feats_np, width=token_atom_width)
    )
    steering = build_steering(merged, cfg.steering, cfg.sampling_steps, reference_gradients=reference_gradients)
    num_samples = cfg.diffusion_samples * steering.particles_per_sample
    plan = _Plan(
        recycling_steps=cfg.recycling_steps,
        sampling_steps=cfg.sampling_steps,
        num_samples=num_samples,
        templates=shape.template_module is not None and has_templates(merged),
        kernel=kernel,
        precision=precision,
        masked_centering=masked_centering,
        padded=padded,
    )
    return _device_feats(merged, abstract=abstract), steering, plan


def _run_pass(
    model: Boltz2 | Pending[Boltz2],
    feats_np: dict[str, np.ndarray],
    cfg: InferenceConfig,
    *,
    key: jax.Array,
    kernel: TriangleKernel,
    precision: Precision,
    reference_gradients: bool = False,
    with_affinity: bool = False,
    masked_centering: bool = False,
    padded: bool = True,
    num_chains: int | None = None,
    token_atom_width: int | None = None,
    n_token: int | None = None,
    n_atom: int | None = None,
    release_feats: bool = False,
    objective: OutputLoss | None = None,
    steering_config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray | None, dict | None, np.ndarray, SteeringReport | None]:
    loading = isinstance(model, Pending)
    shape = model.shape if loading else model
    feats, steering, plan = _pass_inputs(
        shape,
        feats_np,
        cfg,
        kernel=kernel,
        precision=precision,
        reference_gradients=reference_gradients,
        masked_centering=masked_centering,
        padded=padded,
        num_chains=num_chains,
        token_atom_width=token_atom_width,
    )
    if release_feats:
        feats_np.clear()
    del feats_np
    _, s_params, stages = _compiled(shape, feats, steering, plan, cfg, key, with_affinity=with_affinity)
    network = model.result() if loading else model
    params = partition_params(network)[0]
    trunk_fn, sampler_fn, conf_fn = stages[:3]
    trunk, pbfactor = run_stage(
        "trunk", lambda: trunk_fn(params, feats), total=plan.recycling_steps + 1, unit="passes"
    )
    conf_trunk = trunk
    report = None
    if objective is not None:
        from mufold.models.boltz2.steering import SteeringAdapter

        distribution = _distogram_distribution(
            trunk.pdistogram[:, :, 0], token_mask=feats["token_pad_mask"], asym_id=feats["asym_id"]
        )
        adapter = SteeringAdapter(network, feats, distribution, kernel, plan.templates, precision, plan.padded)
        released, report = steer(adapter, adapter.state(trunk), objective, key=key, config=steering_config)
        trunk = released.sampling_output_like(trunk)
        if steering_config.confidence_trunk == "steered":
            conf_trunk = trunk
        pbfactor = _bfactor(network, trunk, precision)
    coords = run_stage(
        "diffusion",
        lambda: sampler_fn(params, feats, trunk, key, s_params),
        total=plan.sampling_steps,
        unit="steps",
    )
    n_out = int(coords.shape[0])
    # Trim padded axes on-device before D2H so padded host arrays are never allocated or pinned by views.
    if _stream_confidence(int(feats["token_pad_mask"].shape[0]), n_out):
        parts = []
        with stage_scope("confidence", total=n_out, unit="samples") as step:
            for i in range(n_out):
                part = conf_fn(params, feats, conf_trunk, coords[i : i + 1])
                if n_token is not None:
                    part = _trim(part, n_token)
                parts.append(jax.device_get(part))
                step(i + 1)
        conf_np = {k: np.concatenate([np.asarray(p[k]) for p in parts], axis=0) for k in parts[0]}
        conf_iptm = jnp.asarray(conf_np["iptm"])
    else:
        conf = run_stage("confidence", lambda: conf_fn(params, feats, conf_trunk, coords), total=n_out, unit="samples")
        conf_iptm = conf["iptm"]
        if n_token is not None:
            conf = _trim(conf, n_token)
        conf_np = {k: np.asarray(v) for k, v in jax.device_get(conf).items()}
    aff = None
    if with_affinity:
        aff = run_stage("affinity", stages[3], params, feats, trunk, coords, conf_iptm)
        aff = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in jax.device_get(aff).items()}
    coords_out = coords if n_atom is None else coords[:, :n_atom]
    pbfactor_out = pbfactor if (pbfactor is None or n_token is None) else pbfactor[:n_token]
    distogram = trunk.pdistogram[:, :, 0]
    if n_token is not None:
        distogram = distogram[:n_token, :n_token]
    return (
        conf_np,
        np.asarray(jax.device_get(coords_out)),
        None if pbfactor_out is None else np.asarray(jax.device_get(pbfactor_out)),
        aff,
        np.asarray(jax.device_get(distogram)),
        report,
    )


def precompile(
    model: Boltz2 | Pending[Boltz2],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    cfg: InferenceConfig | None = None,
    recycling_steps: int | None = None,
    sampling_steps: int | None = None,
    num_samples: int | None = None,
    constraints: Sequence[Constraint] = (),
    templates: Sequence[BoltzTemplate] = (),
    affinity: Affinity | str | None = None,
    method: str | None = None,
    msas: "Mapping[str, ChainMSA] | None" = None,
    use_potentials: bool = False,
    zero_deletions: bool = False,
    reference_gradients: bool = False,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
) -> None:
    """Compile the structure stages :func:`predict` will need for `job`, without running them."""
    cfg = sampling_config(
        cfg or InferenceConfig(),
        sampling_steps=sampling_steps,
        num_samples=num_samples,
        steps="sampling_steps",
        samples="diffusion_samples",
    )
    cfg = replace(cfg, recycling_steps=resolve_recycling_steps(recycling_steps, default=cfg.recycling_steps))
    if use_potentials:
        cfg = replace(
            cfg,
            steering=replace(cfg.steering, fk_steering=True, physical_guidance_update=True),
        )
    resolved_key = random_key(key)
    kernel = check_kernel(kernel)
    precision = resolve_precision(precision)
    k_feat, k_struct, _, _ = jax.random.split(resolved_key, 4)
    built, feats_np, _ = _prepare_job(
        job,
        constraints=constraints,
        templates=templates,
        affinity=affinity,
        method=method,
        msas=msas,
        seed=random_seed(k_feat),
        zero_deletions=zero_deletions,
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )
    shape = model.shape if isinstance(model, Pending) else model
    feats, steering, plan = _pass_inputs(
        shape,
        feats_np,
        cfg,
        kernel=kernel,
        precision=precision,
        reference_gradients=reference_gradients,
        masked_centering=pad_to is not None and pad_to.masked_centering,
        padded=pad_to is not None or not bool(built.token_mask.all()),
        num_chains=None if pad_to is None else pad_to.chains,
        token_atom_width=None if pad_to is None else pad_to.token_atoms,
        abstract=True,
    )
    del feats_np
    _compiled(shape, feats, steering, plan, cfg, k_struct, with_affinity=False)


def predict(
    model: Boltz2 | Pending[Boltz2],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    cfg: InferenceConfig | None = None,
    recycling_steps: int | None = None,
    sampling_steps: int | None = None,
    num_samples: int | None = None,
    constraints: Sequence[Constraint] = (),
    templates: Sequence[BoltzTemplate] = (),
    affinity: Affinity | str | None = None,
    method: str | None = None,
    msas: "Mapping[str, ChainMSA] | None" = None,
    use_potentials: bool = False,
    affinity_model: Boltz2 | Pending[Boltz2] | None = None,
    affinity_cfg: InferenceConfig | None = None,
    zero_deletions: bool = False,
    reference_gradients: bool = False,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
) -> Prediction:
    """Featurization overlaps pending weight loads. The affinity pass uses its own fixed-size crop."""
    return _predict(
        model,
        job,
        key=key,
        cfg=cfg,
        recycling_steps=recycling_steps,
        sampling_steps=sampling_steps,
        num_samples=num_samples,
        constraints=constraints,
        templates=templates,
        affinity=affinity,
        method=method,
        msas=msas,
        use_potentials=use_potentials,
        affinity_model=affinity_model,
        affinity_cfg=affinity_cfg,
        zero_deletions=zero_deletions,
        reference_gradients=reference_gradients,
        kernel=kernel,
        precision=precision,
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )[0]


def _distogram_distribution(values: Any, **metadata: Any) -> DistanceDistribution:
    k = values.shape[-1]
    return DistanceDistribution(
        values,
        representation="logits",
        bins=np.linspace(2.0, 22.0, k, dtype=np.float32),
        boundaries=np.linspace(2.0, 22.0, k - 1, dtype=np.float32),
        **metadata,
    )


def steered_predict(
    model: Boltz2 | Pending[Boltz2],
    job: Job | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    cfg: InferenceConfig | None = None,
    recycling_steps: int | None = None,
    sampling_steps: int | None = None,
    num_samples: int | None = None,
    constraints: Sequence[Constraint] = (),
    templates: Sequence[BoltzTemplate] = (),
    affinity: Affinity | str | None = None,
    method: str | None = None,
    msas: "Mapping[str, ChainMSA] | None" = None,
    use_potentials: bool = False,
    affinity_model: Boltz2 | Pending[Boltz2] | None = None,
    affinity_cfg: InferenceConfig | None = None,
    zero_deletions: bool = False,
    reference_gradients: bool = False,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
) -> tuple[Prediction, SteeringReport]:
    options = {
        "key": key,
        "cfg": cfg,
        "recycling_steps": recycling_steps,
        "sampling_steps": sampling_steps,
        "num_samples": num_samples,
        "constraints": constraints,
        "templates": templates,
        "affinity": affinity,
        "method": method,
        "msas": msas,
        "use_potentials": use_potentials,
        "affinity_model": affinity_model,
        "affinity_cfg": affinity_cfg,
        "zero_deletions": zero_deletions,
        "reference_gradients": reference_gradients,
        "kernel": kernel,
        "pad_to": pad_to,
        "soft_inputs": soft_inputs,
    }
    if config.steps == 0:
        result = predict(model, job, precision=precision, **options)
        assert result.distogram_distribution is not None
        return result, sampled_report(result, bypass_report(objective, result.distogram_distribution))
    result, report = _predict(model, job, precision=precision, objective=objective, steering_config=config, **options)
    assert report is not None
    return result, sampled_report(result, report)


def _predict(
    model: Boltz2 | Pending[Boltz2],
    job: Job | JobFeatures,
    *,
    key: RandomKey,
    cfg: InferenceConfig | None,
    recycling_steps: int | None,
    sampling_steps: int | None,
    num_samples: int | None,
    constraints: Sequence[Constraint],
    templates: Sequence[BoltzTemplate],
    affinity: Affinity | str | None,
    method: str | None,
    msas: "Mapping[str, ChainMSA] | None",
    use_potentials: bool,
    affinity_model: Boltz2 | Pending[Boltz2] | None,
    affinity_cfg: InferenceConfig | None,
    zero_deletions: bool,
    reference_gradients: bool,
    kernel: TriangleKernel,
    precision: Precision | None,
    pad_to: PadTo | None,
    soft_inputs: SoftInputs | None = None,
    objective: OutputLoss | None = None,
    steering_config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[Prediction, SteeringReport | None]:
    cfg = sampling_config(
        cfg or InferenceConfig(),
        sampling_steps=sampling_steps,
        num_samples=num_samples,
        steps="sampling_steps",
        samples="diffusion_samples",
    )
    cfg = replace(cfg, recycling_steps=resolve_recycling_steps(recycling_steps, default=cfg.recycling_steps))
    key = random_key(key)
    kernel = check_kernel(kernel)
    precision = resolve_precision(precision)
    k_feat, k_struct, k_aff_feat, k_aff = jax.random.split(key, 4)
    seed = random_seed(k_feat)
    built, feats_np, rounded = _prepare_job(
        job,
        constraints=constraints,
        templates=templates,
        affinity=affinity,
        method=method,
        msas=msas,
        seed=seed,
        zero_deletions=zero_deletions,
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )
    target = built.target
    if use_potentials:
        cfg = replace(
            cfg,
            steering=replace(cfg.steering, fk_steering=True, physical_guidance_update=True),
        )
    conf, coords, pbfactor, _, distogram, report = _run_pass(
        model,
        feats_np,
        cfg,
        key=k_struct,
        kernel=kernel,
        precision=precision,
        reference_gradients=reference_gradients,
        masked_centering=pad_to is not None and pad_to.masked_centering,
        padded=pad_to is not None or not bool(built.token_mask.all()),
        num_chains=None if pad_to is None else pad_to.chains,
        token_atom_width=None if pad_to is None else pad_to.token_atoms,
        n_token=built.n_token,
        n_atom=built.n_atom,
        release_feats=feats_np is not built.features,
        objective=objective,
        steering_config=steering_config,
    )
    del feats_np
    conf["confidence_score"] = confidence_score(conf["complex_plddt"], conf["iptm"], conf["ptm"])
    ranking = rank_samples(conf["confidence_score"])
    n_tok = built.n_token
    result = Prediction(
        job=built,
        coords=coords,
        confidence=conf,
        ranking=ranking,
        pbfactor=pbfactor,
        distogram_distribution=_distogram_distribution(
            distogram,
            token_mask=built.token_mask[:n_tok],
            token_index=built.features["token_index"][:n_tok],
            atom_token=built.atom_token,
            asym_id=built.features["asym_id"][:n_tok],
        ),
        rounded_residues=rounded,
    )
    if affinity_model is None or target.affinity is None:
        return result, report

    aff_cfg = affinity_cfg or AFFINITY_INFERENCE
    aff_seed = random_seed(k_aff_feat)
    aff_feats = affinity_features(
        target,
        result.coords[ranking[0]],
        msas=built.msas,
        seed=aff_seed,
        zero_deletions=built.zero_deletions,
    )
    _, _, _, affinity_out, _, _ = _run_pass(
        affinity_model,
        aff_feats,
        aff_cfg,
        key=k_aff,
        kernel=kernel,
        precision=precision,
        with_affinity=True,
    )
    return replace(result, affinity=affinity_out), report
