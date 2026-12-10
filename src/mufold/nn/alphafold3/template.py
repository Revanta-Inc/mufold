from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, bf16_pair_carry, env_threshold

__all__ = ["TemplateEmbedder", "fold_template_slots", "template_pair_features"]

# Widths of the per-template pair features, in concatenation order.
TEMPLATE_FEATURE_WIDTHS = {
    "template_distogram": 39,
    "template_pseudo_beta_mask": 1,
    "template_restype_j": 32,
    "template_restype_i": 32,
    "template_unit_vector": 3,
    "template_backbone_frame_mask": 1,
}
N_RESTYPES = 32


def _template_pair_features_slab(
    distogram: Float[Array, "n n 39"],
    pseudo_beta_mask: Float[Array, "n n"],
    restype: Float[Array, "n 32"],
    unit_vector: Float[Array, "n n 3"],
    backbone_frame_mask: Float[Array, "n n"],
    valid: Float[Array, "n n"],
    i0: Array | int,
    size: int,
) -> Float[Array, "r n 108"]:
    n = distogram.shape[0]
    dgram_i = jax.lax.dynamic_slice_in_dim(distogram, i0, size, axis=0)
    pb_i = jax.lax.dynamic_slice_in_dim(pseudo_beta_mask, i0, size, axis=0)
    restype_i = jax.lax.dynamic_slice_in_dim(restype, i0, size, axis=0)
    unit_i = jax.lax.dynamic_slice_in_dim(unit_vector, i0, size, axis=0)
    bb_i = jax.lax.dynamic_slice_in_dim(backbone_frame_mask, i0, size, axis=0)
    valid_i = jax.lax.dynamic_slice_in_dim(valid, i0, size, axis=0)
    gate = valid_i[..., None]
    return jnp.concatenate(
        [
            dgram_i.astype(gate.dtype) * gate,
            (pb_i * valid_i)[..., None],
            jnp.broadcast_to(restype[None, :, :], (size, n, N_RESTYPES)),
            jnp.broadcast_to(restype_i[:, None, :], (size, n, N_RESTYPES)),
            unit_i * gate,
            (bb_i * valid_i)[..., None],
        ],
        axis=-1,
    )


def template_pair_features(
    distogram: Float[Array, "n n 39"],
    pseudo_beta_mask: Float[Array, "n n"],
    aatype: Int[Array, " n"],
    unit_vector: Float[Array, "n n 3"],
    backbone_frame_mask: Float[Array, "n n"],
    valid: Float[Array, "n n"],
) -> Float[Array, "n n 108"]:
    """Assemble one template's pair feature block."""
    gate = valid[..., None]
    restype = jax.nn.one_hot(aatype, N_RESTYPES)
    n = distogram.shape[0]
    return jnp.concatenate(
        [
            distogram.astype(gate.dtype) * gate,
            (pseudo_beta_mask * valid)[..., None],
            jnp.broadcast_to(restype[None, :, :], (n, n, N_RESTYPES)),
            jnp.broadcast_to(restype[:, None, :], (n, n, N_RESTYPES)),
            unit_vector * gate,
            (backbone_frame_mask * valid)[..., None],
        ],
        axis=-1,
    )


def fold_template_slots(features: Mapping[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    names = sorted(k for k in features if k.startswith("template_") and k != "template_multiplicity")
    groups: list[list[int]] = []
    for slot in range(len(features["template_aatype"])):
        for group in groups:
            if all(np.array_equal(features[k][group[0]], features[k][slot]) for k in names):
                group.append(slot)
                break
        else:
            groups.append([slot])
    keep = [group[0] for group in groups]
    return {k: np.asarray(features[k])[keep] for k in names}, np.array([len(g) for g in groups], np.float32)


class TemplateEmbedder(eqx.Module):
    """AF3 Algorithm 16: average a shared embedding over all supplied templates."""

    linear_no_bias_z: Linear
    layernorm_z: LayerNorm
    linear_no_bias_a: Linear
    pairformer_stack: PairformerStack
    layernorm_v: LayerNorm
    linear_no_bias_u: Linear

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        n_blocks: int = 2,
        c: int = 64,
        c_z: int = 128,
        num_intermediate_factor: int = 2,
        hidden_scale_up: bool = False,
    ) -> None:
        keys = jax.random.split(key, 4)
        self.linear_no_bias_z = Linear(c_z, c, key=keys[0], use_bias=False)
        self.layernorm_z = LayerNorm(c_z)
        self.linear_no_bias_a = Linear(sum(TEMPLATE_FEATURE_WIDTHS.values()), c, key=keys[1], use_bias=False)
        self.pairformer_stack = PairformerStack(
            key=keys[2],
            n_blocks=n_blocks,
            c_z=c,
            c_s=0,
            num_intermediate_factor=num_intermediate_factor,
            hidden_scale_up=hidden_scale_up,
        )
        self.layernorm_v = LayerNorm(c)
        self.linear_no_bias_u = Linear(c, c_z, key=keys[3], use_bias=False)

    def embed_one(
        self,
        features: Float[Array, "n n 108"],
        z_norm: Float[Array, "n n c_z"],
        pair_mask: Float[Array, "n n"] | None,
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        remat: bool = False,
    ) -> Float[Array, "n n c"]:
        v = self.linear_no_bias_z(z_norm) + self.linear_no_bias_a(features)
        _, v = self.pairformer_stack(
            None, v, pair_mask, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel, remat=remat
        )
        return self.layernorm_v(v)

    def __call__(
        self,
        features: Float[Array, "n_templ n n 108"] | tuple[Mapping[str, Array], Float[Array, "... n n"]],
        z: Float[Array, "n n c_z"],
        pair_mask: Float[Array, "n n"] | None = None,
        *,
        multiplicity: Float[Array, " n_templ"] | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        remat: bool = False,
    ) -> Float[Array, "n n c_z"]:
        n_tok = int(z.shape[0])
        c_z = int(z.shape[-1])
        bf16_carry = bf16_pair_carry(n_tok)
        chunk_rows = bf16_carry or n_tok > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)

        if chunk_rows:
            per_row = n_tok * max(c_z, 108) * 4
            raw = max(1, (256 << 20) // max(1, per_row))
            r_chunk = min(n_tok, 256, 1 << (raw.bit_length() - 1))

            def _map_rows(fn: Any) -> Array:
                if n_tok <= r_chunk:
                    return fn(0, n_tok)
                full = (n_tok // r_chunk) * r_chunk
                starts = jnp.arange(0, full, r_chunk, dtype=jnp.int32)
                body = jax.checkpoint(lambda i0: fn(i0, r_chunk), prevent_cse=False)
                out = jax.lax.map(body, starts).reshape(full, n_tok, -1)
                if full != n_tok:
                    out = jnp.concatenate((out, fn(full, n_tok - full)), axis=0)
                return out

            z_proj = _map_rows(
                lambda i0, sz: self.linear_no_bias_z(self.layernorm_z(jax.lax.dynamic_slice_in_dim(z, i0, sz, axis=0)))
            )
            acc_dtype = jnp.bfloat16 if bf16_carry else z_proj.dtype
            if isinstance(features, tuple):
                raw_t, valid = features
                n_templ = raw_t["template_aatype"].shape[0]
                per_slot_valid = valid.ndim == 3
                scan_xs_c: Any = (
                    raw_t["template_distogram"],
                    raw_t["template_pseudo_beta_mask"],
                    raw_t["template_aatype"],
                    raw_t["template_unit_vector"],
                    raw_t["template_backbone_frame_mask"],
                )
                if per_slot_valid:
                    scan_xs_c = (*scan_xs_c, valid)

                def _build_v(slot: Any) -> Array:
                    if per_slot_valid:
                        dgram, pb, aatype, unit, bb, v_slot = slot
                    else:
                        dgram, pb, aatype, unit, bb = slot
                        v_slot = valid
                    restype = jax.nn.one_hot(aatype, N_RESTYPES)

                    def slab(i0: Array | int, sz: int) -> Array:
                        zp = jax.lax.dynamic_slice_in_dim(z_proj, i0, sz, axis=0)
                        feat = _template_pair_features_slab(dgram, pb, restype, unit, bb, v_slot, i0, sz)
                        return (zp + self.linear_no_bias_a(feat)).astype(acc_dtype)

                    return _map_rows(slab)
            else:
                n_templ = features.shape[0]
                scan_xs_c = features

                def _build_v(slot: Any) -> Array:
                    return _map_rows(
                        lambda i0, sz: (
                            jax.lax.dynamic_slice_in_dim(z_proj, i0, sz, axis=0)
                            + self.linear_no_bias_a(jax.lax.dynamic_slice_in_dim(slot, i0, sz, axis=0))
                        ).astype(acc_dtype)
                    )

            init_c = jnp.zeros((*z.shape[:-1], self.linear_no_bias_u.in_features), dtype=acc_dtype)
            if multiplicity is None:

                def accum_plain_c(acc: Array, slot: Any) -> tuple[Array, None]:
                    v = _build_v(slot)
                    _, v = self.pairformer_stack(
                        None, v, pair_mask, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel, remat=remat
                    )
                    return _map_rows(
                        lambda i0, sz: (
                            jax.lax.dynamic_slice_in_dim(acc, i0, sz, axis=0)
                            + self.layernorm_v(jax.lax.dynamic_slice_in_dim(v, i0, sz, axis=0)).astype(acc.dtype)
                        )
                    ), None

                u_sum, _ = jax.lax.scan(accum_plain_c, init_c, scan_xs_c)
                denom: Array | float = jnp.asarray(1e-7 + n_templ, dtype=acc_dtype)
            else:
                weights_c = multiplicity.astype(acc_dtype)

                def accum_weighted_c(acc: Array, xs: tuple[Any, Array]) -> tuple[Array, None]:
                    slot, w = xs
                    v = _build_v(slot)
                    _, v = self.pairformer_stack(
                        None, v, pair_mask, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel, remat=remat
                    )
                    return _map_rows(
                        lambda i0, sz: (
                            jax.lax.dynamic_slice_in_dim(acc, i0, sz, axis=0)
                            + self.layernorm_v(jax.lax.dynamic_slice_in_dim(v, i0, sz, axis=0)).astype(acc.dtype) * w
                        )
                    ), None

                u_sum, _ = jax.lax.scan(accum_weighted_c, init_c, (scan_xs_c, weights_c))
                denom = (jnp.float32(1e-7) + weights_c.astype(jnp.float32).sum()).astype(acc_dtype)
            return _map_rows(
                lambda i0, sz: self.linear_no_bias_u(
                    jax.nn.relu(jax.lax.dynamic_slice_in_dim(u_sum, i0, sz, axis=0) / denom)
                )
            )

        z_norm = self.layernorm_z(z)

        if isinstance(features, tuple):
            raw, valid = features
            n_templ = raw["template_aatype"].shape[0]
            per_slot_valid = valid.ndim == 3
            scan_xs: Any = (
                raw["template_distogram"],
                raw["template_pseudo_beta_mask"],
                raw["template_aatype"],
                raw["template_unit_vector"],
                raw["template_backbone_frame_mask"],
            )
            if per_slot_valid:
                scan_xs = (*scan_xs, valid)

            def to_block(slot: Any) -> Array:
                if per_slot_valid:
                    dgram, pb, aatype, unit, bb, v_slot = slot
                else:
                    dgram, pb, aatype, unit, bb = slot
                    v_slot = valid
                return template_pair_features(
                    distogram=dgram,
                    pseudo_beta_mask=pb,
                    aatype=aatype,
                    unit_vector=unit,
                    backbone_frame_mask=bb,
                    valid=v_slot,
                )
        else:
            n_templ = features.shape[0]
            scan_xs = features

            def to_block(slot: Any) -> Array:
                return slot

        # Scan sequentially over templates instead of vmapping all template slots at once (4x lower peak VRAM).
        init = jnp.zeros((*z_norm.shape[:-1], self.linear_no_bias_u.in_features), dtype=z_norm.dtype)
        if multiplicity is None:

            def accum_plain(acc: Array, slot: Any) -> tuple[Array, None]:
                v = self.embed_one(
                    to_block(slot),
                    z_norm,
                    pair_mask,
                    trimul_kernel=trimul_kernel,
                    triattn_kernel=triattn_kernel,
                    remat=remat,
                )
                return acc + v.astype(acc.dtype), None

            u_sum, _ = jax.lax.scan(accum_plain, init, scan_xs)
            u = u_sum / (1e-7 + n_templ)
        else:
            weights = multiplicity.astype(z_norm.dtype)

            def accum_weighted(acc: Array, xs: tuple[Any, Array]) -> tuple[Array, None]:
                slot, w = xs
                v = self.embed_one(
                    to_block(slot),
                    z_norm,
                    pair_mask,
                    trimul_kernel=trimul_kernel,
                    triattn_kernel=triattn_kernel,
                    remat=remat,
                )
                return acc + v.astype(acc.dtype) * w, None

            u_sum, _ = jax.lax.scan(accum_weighted, init, (scan_xs, weights))
            u = u_sum / (1e-7 + weights.sum())
        return self.linear_no_bias_u(jax.nn.relu(u))
