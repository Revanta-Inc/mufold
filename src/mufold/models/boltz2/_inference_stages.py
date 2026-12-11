from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.models.boltz2.config import InferenceConfig
from mufold.models.boltz2.data.features import pad_features
from mufold.models.boltz2.metrics import confidence_features, distogram_contact_probs
from mufold.models.boltz2.model.boltz2 import Boltz2, TrunkOutput
from mufold.models.boltz2.model.encoders import token_atom_features
from mufold.models.boltz2.sampler import sample
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.precision import (
    Precision,
    autocast,
    bf16_pair_carry,
    precision_dtype,
    stream_above,
    stream_confidence,
)
from mufold.nn.stages import (
    StageArgs,
    StageCache,
    partition_params,
    stage_compiler_options,
    staged_executables,
    streamed_coords_spec,
    widen_float32,
)
from mufold.padding import PadTo

compilation_cache = StageCache()


def _widen_trunk(out: TrunkOutput, *, keep_z_dtype: bool) -> TrunkOutput:
    if not keep_z_dtype:
        return widen_float32(out)
    return TrunkOutput(
        s_inputs=widen_float32(out.s_inputs),
        s=widen_float32(out.s),
        z=out.z,
        relpos=widen_float32(out.relpos),
        pdistogram=widen_float32(out.pdistogram),
    )


@hpf_jax.filter_jit
def _bfactor(model: Boltz2, trunk: TrunkOutput, precision: Precision) -> jax.Array | None:
    with autocast(precision_dtype(precision)):
        return widen_float32(model.bfactor(trunk))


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
            elif bf16_pair_carry(int(feats["token_pad_mask"].shape[0]), precision=plan.precision):
                return {k: (v if k in ("pae_logits", "pde_logits") else widen_float32(v)) for k, v in out.items()}
            return widen_float32(out)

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
    offload_disto = n_tokens > stream_above()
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
        coords_s = streamed_coords_spec(outs[1], n_tokens, single_sample=True)
        return (params, feats, trunk_post(outs), coords_s, outs[0][2])

    def aff_args(outs: Sequence[Any]) -> tuple[Any, ...] | None:
        if not with_affinity:
            return None
        iptm = outs[2]["iptm"]
        if stream_confidence(n_tokens, int(outs[1].shape[0]), single_sample=True):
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
    for key, mask_key in (("atom_to_token", "atom_pad_mask"), ("token_to_rep_atom", "token_pad_mask")):
        mat = out.get(key)
        if mat is not None and mask_key in out:
            arr = np.asarray(mat)
            if arr.ndim == 2:
                pad = np.asarray(out[mask_key]) > 0
                if np.array_equal(arr.any(axis=-1), pad):
                    out[key] = np.where(pad, arr.argmax(axis=-1), 0).astype(np.int32)
    return out


def _pad_for_bucket(feats: Mapping[str, Any], pad_to: PadTo) -> dict[str, Any]:
    return pad_features(
        _compact_index_matrices(feats),
        max_tokens=pad_to.tokens,
        max_atoms=pad_to.atoms,
        max_msa_rows=pad_to.msa_rows,
    )


def _prepare_stage_features(
    feats: Mapping[str, Any],
    *,
    pad_to: PadTo | None = None,
    num_chains: int | None = None,
    token_atom_width: int | None = None,
) -> dict[str, Any]:
    raw = _pad_for_bucket(feats, pad_to) if pad_to is not None else feats
    chains = pad_to.chains if num_chains is None and pad_to is not None else num_chains
    width = pad_to.token_atoms if token_atom_width is None and pad_to is not None else token_atom_width
    return dict(raw) | confidence_features(raw, num_chains=chains) | token_atom_features(raw, width=width)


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
        out[name] = value[(slice(None),) + (slice(0, n_tokens),) * axes]
    return out
