from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.chunk import map_rows, row_chunk_size
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import bf16_pair_carry, compute_dtype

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

    def _slots(
        self, features: Float[Array, "n_templ n n 108"] | tuple[Mapping[str, Array], Float[Array, "... n n"]]
    ) -> tuple[Any, int, Any]:
        """Return ``(scan_xs, n_templ, for_slot)`` where ``for_slot(slot)(i0, sz)`` projects one row slab."""
        if isinstance(features, tuple):
            raw_t, valid = features
            n_templ = int(raw_t["template_aatype"].shape[0])
            xs: Any = (
                raw_t["template_distogram"],
                raw_t["template_pseudo_beta_mask"],
                raw_t["template_aatype"],
                raw_t["template_unit_vector"],
                raw_t["template_backbone_frame_mask"],
            )
            if valid.ndim == 3:
                xs = (*xs, valid)

            def for_slot(slot: Any) -> Any:
                dgram, pb, aatype, unit, bb, *rest = slot
                v_slot = rest[0] if rest else valid
                restype = jax.nn.one_hot(aatype, N_RESTYPES)
                return lambda i0, sz: self.linear_no_bias_a(
                    _template_pair_features_slab(dgram, pb, restype, unit, bb, v_slot, i0, sz)
                )

            return xs, n_templ, for_slot
        return (
            features,
            int(features.shape[0]),
            lambda slot: lambda i0, sz: self.linear_no_bias_a(jax.lax.dynamic_slice_in_dim(slot, i0, sz, axis=0)),
        )

    def prepare(
        self,
        features: Float[Array, "n_templ n n 108"] | tuple[Mapping[str, Array], Float[Array, "... n n"]],
        z: Float[Array, "... n n c_z"],
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        remat: bool = False,
        precompute: bool = False,
    ) -> tuple[tuple[tuple[Any, Any, Any, Any], ...], Float[Array, "n_templ n n c"] | None]:
        """Hoist template pairformer weights and (within 512 MiB) projected template features outside recycles."""
        n_tok = int(z.shape[-2])
        c_out = self.linear_no_bias_u.in_features
        acc_dtype = (
            jnp.bfloat16
            if bf16_pair_carry(n_tok, remat=remat)
            else (compute_dtype() or jnp.result_type(z.dtype, self.linear_no_bias_z.weight.dtype))
        )
        groups = self.pairformer_stack.prepare_pair(
            jax.ShapeDtypeStruct((*z.shape[:-1], c_out), acc_dtype),
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
        )
        precomputed_a = None
        if precompute and not remat:
            xs, n_templ, for_slot = self._slots(features)
            if n_templ * n_tok * n_tok * c_out * 4 <= (512 << 20):
                r_chunk = row_chunk_size(n_tok, n_tok * max(c_out, 108) * 4)
                precomputed_a = jax.lax.map(lambda slot: map_rows(n_tok, for_slot(slot), chunk_size=r_chunk), xs)
        return groups, precomputed_a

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
        prepared: tuple[tuple[tuple[Any, Any, Any, Any], ...], Float[Array, "n_templ n n c"] | None] | None = None,
    ) -> Float[Array, "n n c_z"]:
        n_tok = int(z.shape[0])
        c_z = int(z.shape[-1])
        bf16_carry = bf16_pair_carry(n_tok, remat=remat)
        r_chunk = row_chunk_size(n_tok, n_tok * max(c_z, 108) * 4)

        def _rows(fn: Any) -> Array:
            return map_rows(n_tok, fn, chunk_size=r_chunk)

        z_proj = _rows(
            lambda i0, sz: self.linear_no_bias_z(self.layernorm_z(jax.lax.dynamic_slice_in_dim(z, i0, sz, axis=0)))
        )
        acc_dtype = jnp.bfloat16 if bf16_carry else z_proj.dtype
        prepared_groups, precomputed_a = (None, None) if prepared is None else prepared
        if prepared_groups is None:
            v_spec = jax.ShapeDtypeStruct((*z.shape[:-1], self.linear_no_bias_u.in_features), acc_dtype)
            prepared_groups = self.pairformer_stack.prepare_pair(
                v_spec, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel
            )
        if precomputed_a is not None:
            scan_xs: Any = precomputed_a
            n_templ = precomputed_a.shape[0]

            def for_slot(slot: Any) -> Any:
                return lambda i0, sz: jax.lax.dynamic_slice_in_dim(slot, i0, sz, axis=0)
        else:
            scan_xs, n_templ, for_slot = self._slots(features)

        def _step(acc: Array, slot: Any, weight: Array | None = None) -> tuple[Array, None]:
            a_slab = for_slot(slot)
            v = _rows(
                lambda i0, sz: (jax.lax.dynamic_slice_in_dim(z_proj, i0, sz, axis=0) + a_slab(i0, sz)).astype(acc_dtype)
            )
            _, v = self.pairformer_stack(
                None,
                v,
                pair_mask,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                remat=remat,
                prepared_groups=prepared_groups,
            )

            def _accum(i0: Any, sz: int) -> Array:
                term = self.layernorm_v(jax.lax.dynamic_slice_in_dim(v, i0, sz, axis=0)).astype(acc.dtype)
                return jax.lax.dynamic_slice_in_dim(acc, i0, sz, axis=0) + (term if weight is None else term * weight)

            return _rows(_accum), None

        # Scan sequentially over templates instead of vmapping all template slots at once (4x lower peak VRAM).
        init = jnp.zeros((*z.shape[:-1], self.linear_no_bias_u.in_features), dtype=acc_dtype)
        if multiplicity is None:
            u_sum, _ = jax.lax.scan(_step, init, scan_xs)
            denom: Array | float = jnp.asarray(1e-7 + n_templ, dtype=acc_dtype)
        else:
            weights = multiplicity.astype(acc_dtype)
            u_sum, _ = jax.lax.scan(lambda acc, xs: _step(acc, *xs), init, (scan_xs, weights))
            denom = (jnp.float32(1e-7) + weights.astype(jnp.float32).sum()).astype(acc_dtype)
        return _rows(
            lambda i0, sz: self.linear_no_bias_u(
                jax.nn.relu(jax.lax.dynamic_slice_in_dim(u_sum, i0, sz, axis=0) / denom)
            )
        )
