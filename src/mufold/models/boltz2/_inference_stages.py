from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.models.boltz2.config import InferenceConfig
from mufold.models.boltz2.metrics import distogram_contact_probs
from mufold.models.boltz2.model.boltz2 import Boltz2, TrunkOutput
from mufold.models.boltz2.sampler import sample
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.precision import Precision, autocast, bf16_pair_carry, env_threshold, precision_dtype
from mufold.nn.stages import StageArgs, StageCache, partition_params, stage_compiler_options, staged_executables

# Above this token count, score multi-sample confidence one sample per call and move each sample's
# [N, N, 64] PAE/PDE logits off GPU before scoring the next sample (avoids S x 2 x N^2 x 256 B peak).
STREAM_CONFIDENCE_ABOVE = 1536
STREAM_SINGLE_CONFIDENCE_ABOVE = 4096
OFFLOAD_DISTOGRAM_ABOVE = 1536
OFFLOAD_TRUNK_Z_ABOVE = 4096

compilation_cache = StageCache()


def _widen(tree: Any) -> Any:
    return jax.tree.map(lambda x: x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x, tree)


def _widen_trunk(out: TrunkOutput, *, keep_z_dtype: bool) -> TrunkOutput:
    if not keep_z_dtype:
        return _widen(out)
    return TrunkOutput(
        s_inputs=_widen(out.s_inputs),
        s=_widen(out.s),
        z=out.z,
        relpos=_widen(out.relpos),
        pdistogram=_widen(out.pdistogram),
    )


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
    kernel: TriangleKernelSpec
    precision: Precision
    keep_confidence_logits: bool = False
    masked_centering: bool = False
    padded: bool = True


def _offload_distogram(n_tokens: int) -> bool:
    return n_tokens > env_threshold("MUFOLD_OFFLOAD_DISTOGRAM_ABOVE", OFFLOAD_DISTOGRAM_ABOVE)


def _offload_trunk_z(n_tokens: int) -> bool:
    return n_tokens > env_threshold("MUFOLD_OFFLOAD_TRUNK_Z_ABOVE", OFFLOAD_TRUNK_Z_ABOVE)


def _stream_confidence(n_tokens: int, num_samples: int) -> bool:
    return (
        num_samples > 1 and n_tokens > env_threshold("MUFOLD_STREAM_CONFIDENCE_ABOVE", STREAM_CONFIDENCE_ABOVE)
    ) or n_tokens > env_threshold("MUFOLD_STREAM_SINGLE_CONFIDENCE_ABOVE", STREAM_SINGLE_CONFIDENCE_ABOVE)


def _stages(bundle: tuple[Boltz2, Any], statics: Mapping[str, Any]) -> tuple:
    static, steering_static = bundle
    plan, cfg = statics["plan"], statics["cfg"]
    offload_disto: bool = statics["offload_distogram"]
    network_dtype = precision_dtype(plan.precision)

    def trunk(params: Any, feats: dict) -> tuple[TrunkOutput, Any, Any]:
        model = eqx.combine(params, static)
        n_tokens = int(feats["token_pad_mask"].shape[0])
        keep_z = bf16_pair_carry(n_tokens, precision=plan.precision)
        with autocast(network_dtype):
            out = model.trunk(
                feats,
                recycling_steps=plan.recycling_steps,
                templates=plan.templates,
                kernel=plan.kernel,
                padded=plan.padded,
            )
            widened = _widen_trunk(out, keep_z_dtype=keep_z)
            bfactor = _bfactor(model, out, plan.precision)
            contact_probs = distogram_contact_probs(widened.pdistogram) if offload_disto else None
            return widened, bfactor, contact_probs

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

    def confidence(params: Any, feats: dict, trunk: TrunkOutput, coords: jax.Array, contact_probs: Any) -> dict:
        model = eqx.combine(params, static)
        with autocast(network_dtype):
            out = model.confidence(
                feats,
                trunk,
                coords,
                kernel=plan.kernel,
                padded=plan.padded,
                distogram_contact=contact_probs,
                keep_pair_logits=plan.keep_confidence_logits,
            )
            if not plan.keep_confidence_logits:
                for name in ("plddt_logits", "pae_logits", "pde_logits", "resolved_logits"):
                    out.pop(name, None)
            return _widen(out)

    def affinity(params: Any, feats: dict, trunk: TrunkOutput, coords: jax.Array, iptm: jax.Array) -> dict:
        model = eqx.combine(params, static)
        return model.affinity(feats, trunk, coords, iptm, kernel=plan.kernel)

    return trunk, sampler, confidence, affinity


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
    n_tokens = int(feats["token_pad_mask"].shape[0])
    offload_disto = _offload_distogram(n_tokens)
    stages = staged_executables(
        compilation_cache,
        (model, steering),
        (feats, key),
        {"plan": plan, "cfg": cfg, "with_affinity": with_affinity, "offload_distogram": offload_disto},
        bind=_stages,
        options=stage_compiler_options(4),
        plan=lambda params, arrays: _stage_args(
            params, arrays, with_affinity=with_affinity, offload_distogram=offload_disto
        ),
        token_count=n_tokens,
    )
    params, steering_params = partition_params((model, steering))[0]
    return params, steering_params, stages


def _stage_args(
    params: Any, arrays: tuple[Any, ...], *, with_affinity: bool, offload_distogram: bool
) -> tuple[StageArgs, ...]:
    params, steering_params = params
    feats, key = arrays
    n_tokens = int(feats["token_pad_mask"].shape[0])

    def trunk_post(outs: Sequence[Any]) -> TrunkOutput:
        t = outs[0][0]
        if offload_distogram:
            return t._replace(pdistogram=jax.ShapeDtypeStruct((0,), t.pdistogram.dtype))
        return t

    def conf_args(outs: Sequence[Any]) -> tuple[Any, ...]:
        coords_s = outs[1]
        if _stream_confidence(n_tokens, int(coords_s.shape[0])):
            coords_s = jax.ShapeDtypeStruct((1, *coords_s.shape[1:]), coords_s.dtype)
        return (params, feats, trunk_post(outs), coords_s, outs[0][2])

    def aff_args(outs: Sequence[Any]) -> tuple[Any, ...] | None:
        if not with_affinity:
            return None
        iptm = outs[2]["iptm"]
        if _stream_confidence(n_tokens, int(outs[1].shape[0])):
            iptm = jax.ShapeDtypeStruct((int(outs[1].shape[0]), *iptm.shape[1:]), iptm.dtype)
        return (params, feats, trunk_post(outs), outs[1], iptm)

    return (
        lambda outs: (params, feats),
        lambda outs: (params, feats, trunk_post(outs), key, steering_params),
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
        is_jax = isinstance(value, (jax.Array, jax.ShapeDtypeStruct))
        dtype = np.dtype(value.dtype) if is_jax else np.asarray(value).dtype
        if dtype.kind not in "biuf":
            continue
        target_dtype = _NARROW_DEVICE_DTYPES.get(name)
        if target_dtype is None:
            if dtype == np.int64 and not jax.config.jax_enable_x64:
                target_dtype = np.dtype(np.int32)
            elif dtype == np.float64 and not jax.config.jax_enable_x64:
                target_dtype = np.dtype(np.float32)
            else:
                target_dtype = dtype
        if abstract:
            shape = value.shape if is_jax else np.asarray(value).shape
            out[name] = jax.ShapeDtypeStruct(shape, target_dtype)
        elif is_jax:
            out[name] = value if value.dtype == target_dtype else value.astype(target_dtype)
        else:
            array = np.asarray(value)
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
