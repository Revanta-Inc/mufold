from collections.abc import Collection
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.kernels import TriangleKernel, is_differentiating
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, autocast, compute_dtype, env_threshold

__all__ = ["ConfidenceHead", "ConfidencePredictions", "DistogramHead", "bin_one_hot"]


def bin_one_hot(
    x: Float[Array, "..."],
    lower_bins: Float[Array, " b"],
    upper_bins: Float[Array, " b"],
) -> Float[Array, "... b"]:
    """Indicator of which half-open distance bin each value falls into."""
    return ((x[..., None] > lower_bins) & (x[..., None] < upper_bins)).astype(jnp.float32)


class DistogramHead(eqx.Module):
    """Symmetric per-pair distance logits over `no_bins` bins."""

    fp32_weights: ClassVar[bool] = True
    linear: Linear

    def __init__(self, *, key: PRNGKeyArray, c_z: int = 128, no_bins: int = 64) -> None:
        self.linear = Linear(c_z, no_bins, key=key, initializer="zeros")

    def __call__(
        self, z: Float[Array, "... n n c_z"], *, row_chunk: int | None = None
    ) -> Float[Array, "... n n no_bins"]:
        n = z.shape[-2]
        c_z = z.shape[-1]
        no_bins = self.linear.out_features
        cast_fp32 = compute_dtype() is None and self.linear.weight.dtype == jnp.float32

        def slab(i0: Array | int, size: int) -> Array:
            z_row = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=-3)
            z_col = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=-2)
            if cast_fp32:
                z_row = z_row.astype(jnp.float32)
                z_col = z_col.astype(jnp.float32)
            return self.linear(z_row) + jnp.swapaxes(self.linear(z_col), -2, -3)

        lead = z.shape[:-3]
        lead_size = 1
        for d in lead:
            lead_size *= d
        if row_chunk is None:
            per_row = lead_size * n * (c_z + no_bins) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            z_in = z.astype(jnp.float32) if cast_fp32 else z
            logits = self.linear(z_in)
            # Distances are symmetric, so the head symmetrizes its own output.
            return logits + jnp.swapaxes(logits, -2, -3)

        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False)
        slabs = jax.lax.map(body, starts)
        if lead:
            slabs = jnp.moveaxis(slabs, 0, -4)
        out = slabs.reshape(*lead, full, n, no_bins)
        if full != n:
            out = jnp.concatenate((out, slab(full, n - full)), axis=-3)
        return out


class ConfidencePredictions(eqx.Module):
    plddt: Float[Array, "... n_atom b_plddt"] | None
    pae: Float[Array, "... n n b_pae"] | None
    pde: Float[Array, "... n n b_pde"] | None
    resolved: Float[Array, "... n_atom 2"] | None


class ConfidenceHead(eqx.Module):
    linear_no_bias_s1: Linear
    linear_no_bias_s2: Linear
    lower_bins: Float[Array, " b"]
    upper_bins: Float[Array, " b"]
    linear_no_bias_d: Linear
    linear_no_bias_d_wo_onehot: Linear
    pairformer_stack: PairformerStack
    linear_no_bias_pae: Linear
    linear_no_bias_pde: Linear
    plddt_weight: Float[Array, "a c_s b_plddt"]
    resolved_weight: Float[Array, "a c_s 2"]
    input_strunk_ln: LayerNorm
    pae_ln: LayerNorm
    pde_ln: LayerNorm
    plddt_ln: LayerNorm
    resolved_ln: LayerNorm

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        n_blocks: int = 4,
        c_s: int = 384,
        c_z: int = 128,
        c_s_inputs: int = 449,
        b_pae: int = 64,
        b_pde: int = 64,
        b_plddt: int = 50,
        b_resolved: int = 2,
        max_atoms_per_token: int = 20,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
        hidden_scale_up: bool = False,
    ) -> None:
        keys = jax.random.split(key, 7)
        self.linear_no_bias_s1 = Linear(c_s_inputs, c_z, key=keys[0], use_bias=False)
        self.linear_no_bias_s2 = Linear(c_s_inputs, c_z, key=keys[1], use_bias=False)

        lower = jnp.arange(distance_bin_start, distance_bin_end, distance_bin_step)
        # The last bin is open-ended: everything beyond the final edge lands there.
        self.lower_bins = lower
        self.upper_bins = jnp.concatenate([lower[1:], jnp.array([1e6])])

        n_bins = lower.shape[0]
        self.linear_no_bias_d = Linear(n_bins, c_z, key=keys[2], use_bias=False)
        self.linear_no_bias_d_wo_onehot = Linear(1, c_z, key=keys[3], use_bias=False)
        self.pairformer_stack = PairformerStack(
            key=keys[4], n_blocks=n_blocks, c_z=c_z, c_s=c_s, hidden_scale_up=hidden_scale_up
        )
        self.linear_no_bias_pae = Linear(c_z, b_pae, key=keys[5], use_bias=False)
        self.linear_no_bias_pde = Linear(c_z, b_pde, key=keys[6], use_bias=False)

        # Each atom uses the projection for its position within the token.
        self.plddt_weight = jnp.zeros((max_atoms_per_token, c_s, b_plddt))
        self.resolved_weight = jnp.zeros((max_atoms_per_token, c_s, b_resolved))

        self.input_strunk_ln = LayerNorm(c_s)
        self.pae_ln = LayerNorm(c_z)
        self.pde_ln = LayerNorm(c_z)
        self.plddt_ln = LayerNorm(c_s)
        self.resolved_ln = LayerNorm(c_s)

    def condition(
        self,
        s_inputs: Float[Array, "... n c_s_inputs"],
        s_trunk: Float[Array, "... n c_s"],
        z_trunk: Float[Array, "... n n c_z"],
        *,
        row_chunk: int | None = None,
    ) -> tuple[Float[Array, "... n c_s"], Float[Array, "... n n c_z"]]:
        # Clamp the trunk embedding to the confidence head’s trained range before normalization.
        s = self.input_strunk_ln(jnp.clip(s_trunk, -512, 512))
        s1 = self.linear_no_bias_s1(s_inputs)
        s2 = self.linear_no_bias_s2(s_inputs)
        n = int(z_trunk.shape[-2])
        c_z = int(z_trunk.shape[-1])
        in_place = z_trunk.dtype == jnp.bfloat16 and z_trunk.ndim == 3 and s1.dtype == jnp.bfloat16
        if row_chunk is None and not (in_place and n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)):
            return s, z_trunk + (s1[..., None, :, :] + s2[..., None, :])
        if row_chunk is None:
            per_row = n * c_z * max(z_trunk.dtype.itemsize, 2)
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return s, z_trunk + (s1[..., None, :, :] + s2[..., None, :])

        def slab(z_src: Array, i0: Array | int, size: int) -> Array:
            z_sl = jax.lax.dynamic_slice_in_dim(z_src, i0, size, axis=-3)
            s2_sl = jax.lax.dynamic_slice_in_dim(s2, i0, size, axis=-2)
            return z_sl + (s1[..., None, :, :] + s2_sl[..., :, None, :])

        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        if in_place:

            def step(z_c: Array, i0: Array) -> tuple[Array, None]:
                return jax.lax.dynamic_update_slice_in_dim(z_c, slab(z_c, i0, row_chunk), i0, axis=0), None

            z_out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z_trunk, starts)
            if full != n:
                z_out = jax.lax.dynamic_update_slice_in_dim(z_out, slab(z_out, full, n - full), full, axis=0)
            return s, z_out
        slabs = jax.lax.map(jax.checkpoint(lambda i0: slab(z_trunk, i0, row_chunk), prevent_cse=False), starts)
        lead = z_trunk.shape[:-3]
        if lead:
            slabs = jnp.moveaxis(slabs, 0, -4)
        z_out = slabs.reshape(*lead, full, n, c_z)
        if full != n:
            z_out = jnp.concatenate((z_out, slab(z_trunk, full, n - full)), axis=-3)
        return s, z_out

    def _add_distance_embed(
        self,
        z_pair: Float[Array, "... n n c_z"],
        rep_coords: Float[Array, "... n 3"],
        *,
        row_chunk: int | None = None,
    ) -> Float[Array, "... n n c_z"]:
        coords = rep_coords.astype(jnp.float32)
        n = int(z_pair.shape[-2])
        c_z = int(z_pair.shape[-1])
        in_place = z_pair.dtype == jnp.bfloat16 and z_pair.ndim == 3 and compute_dtype() == jnp.bfloat16
        if row_chunk is None and not (in_place and n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)):
            d2 = jnp.square(coords[..., :, None, :] - coords[..., None, :, :]).sum(-1)
            distance = jnp.where(d2 > 0, jnp.sqrt(jnp.maximum(d2, 1e-20)), 0)
            z_pair = z_pair + self.linear_no_bias_d(bin_one_hot(distance, self.lower_bins, self.upper_bins))
            return z_pair + self.linear_no_bias_d_wo_onehot(distance[..., None])

        if row_chunk is None:
            per_row = n * (c_z + int(self.lower_bins.shape[0])) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))

        def slab(z_src: Array, i0: Array | int, size: int) -> Array:
            z_sl = jax.lax.dynamic_slice_in_dim(z_src, i0, size, axis=-3)
            c_i = jax.lax.dynamic_slice_in_dim(coords, i0, size, axis=-2)
            d2_sl = jnp.square(c_i[..., :, None, :] - coords[..., None, :, :]).sum(-1)
            dist_sl = jnp.where(d2_sl > 0, jnp.sqrt(jnp.maximum(d2_sl, 1e-20)), 0)
            z_sl = z_sl + self.linear_no_bias_d(bin_one_hot(dist_sl, self.lower_bins, self.upper_bins))
            return z_sl + self.linear_no_bias_d_wo_onehot(dist_sl[..., None])

        if n <= row_chunk:
            return slab(z_pair, 0, n)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        if in_place:

            def step(z_c: Array, i0: Array) -> tuple[Array, None]:
                return jax.lax.dynamic_update_slice_in_dim(z_c, slab(z_c, i0, row_chunk), i0, axis=0), None

            z_out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z_pair, starts)
            if full != n:
                z_out = jax.lax.dynamic_update_slice_in_dim(z_out, slab(z_out, full, n - full), full, axis=0)
            return z_out
        slabs = jax.lax.map(jax.checkpoint(lambda i0: slab(z_pair, i0, row_chunk), prevent_cse=False), starts)
        lead = z_pair.shape[:-3]
        if lead:
            slabs = jnp.moveaxis(slabs, 0, -4)
        z_out = slabs.reshape(*lead, full, n, c_z)
        if full != n:
            z_out = jnp.concatenate((z_out, slab(z_pair, full, n - full)), axis=-3)
        return z_out

    def __call__(
        self,
        s_inputs: Float[Array, "... n c_s_inputs"],
        s_trunk: Float[Array, "... n c_s"],
        z_trunk: Float[Array, "... n n c_z"],
        rep_coords: Float[Array, "... n 3"],
        atom_to_token_idx: Int[Array, " n_atom"],
        atom_to_tokatom_idx: Int[Array, " n_atom"],
        pair_mask: Float[Array, "... n n"] | None = None,
        *,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        compute: Collection[str] | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        row_chunk: int | None = None,
    ) -> ConfidencePredictions:
        s, z = self.condition(s_inputs, s_trunk, z_trunk, row_chunk=row_chunk)
        return self.score(
            s,
            z,
            rep_coords,
            atom_to_token_idx,
            atom_to_tokatom_idx,
            pair_mask,
            extra_attn_bias=extra_attn_bias,
            compute=compute,
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
            row_chunk=row_chunk,
        )

    def score(
        self,
        s_trunk: Float[Array, "... n c_s"],
        z_pair: Float[Array, "... n n c_z"],
        rep_coords: Float[Array, "... n 3"],
        atom_to_token_idx: Int[Array, " n_atom"],
        atom_to_tokatom_idx: Int[Array, " n_atom"],
        pair_mask: Float[Array, "... n n"] | None = None,
        *,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        compute: Collection[str] | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        remat: bool = False,
        row_chunk: int | None = None,
    ) -> ConfidencePredictions:
        wanted = {"plddt", "pae", "pde", "resolved"} if compute is None else set(compute)
        z_pair = self._add_distance_embed(z_pair, rep_coords, row_chunk=row_chunk)

        s_single, z_pair = self.pairformer_stack(
            s_trunk,
            z_pair,
            pair_mask,
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
            extra_attn_bias=extra_attn_bias,
            remat=remat,
        )
        assert s_single is not None  # the confidence stack always carries `s`
        s_single = s_single.astype(jnp.float32)
        is_diff = is_differentiating()
        bf16_logits = (
            z_pair.dtype == jnp.bfloat16
            and compute_dtype() == jnp.bfloat16
            and int(z_pair.shape[-2]) > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)
            and not is_diff
        )
        pair_logit_dtype = jnp.bfloat16 if bf16_logits else jnp.float32

        # All four heads compute LN + Linear in float32; large-N bf16 stores PAE/PDE logits in bf16.
        with autocast(None):
            return self._project(
                s_single,
                z_pair,
                atom_to_token_idx,
                atom_to_tokatom_idx,
                wanted,
                pair_logit_dtype=pair_logit_dtype,
                row_chunk=row_chunk,
            )

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.linear_no_bias_pae, self.linear_no_bias_pde)

    def _project_pair_slabs(
        self,
        z_pair: Float[Array, "... n n c_z"],
        *,
        sym: bool,
        ln: LayerNorm,
        head: Linear,
        out_dtype: Any,
        row_chunk: int | None,
    ) -> Array:
        n = int(z_pair.shape[-2])
        c_z = int(z_pair.shape[-1])
        out_bins = head.out_features
        lead = z_pair.shape[:-3]
        lead_size = 1
        for d in lead:
            lead_size *= d
        if row_chunk is None:
            if n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                row_chunk = n
            else:
                per_row = lead_size * n * ((2 if sym else 1) * c_z + out_bins) * 4
                raw = max(1, (64 << 20) // max(1, per_row))
                row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))

        def slab(i0: Array | int, size: int) -> Array:
            z_row = jax.lax.dynamic_slice_in_dim(z_pair, i0, size, axis=-3).astype(jnp.float32)
            if sym:
                z_col = jax.lax.dynamic_slice_in_dim(z_pair, i0, size, axis=-2).astype(jnp.float32)
                z_row = z_row + jnp.swapaxes(z_col, -2, -3)
            return head(ln(z_row)).astype(out_dtype)

        if n <= row_chunk:
            z32 = z_pair.astype(jnp.float32)
            if sym:
                z32 = z32 + jnp.swapaxes(z32, -2, -3)
            return head(ln(z32)).astype(out_dtype)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        slabs = jax.lax.map(jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False), starts)
        if lead:
            slabs = jnp.moveaxis(slabs, 0, -4)
        out = slabs.reshape(*lead, full, n, out_bins)
        if full != n:
            out = jnp.concatenate((out, slab(full, n - full)), axis=-3)
        return out

    def _project(
        self,
        s_single: Float[Array, "... n c_s"],
        z_pair: Float[Array, "... n n c_z"],
        atom_to_token_idx: Int[Array, " n_atom"],
        atom_to_tokatom_idx: Int[Array, " n_atom"],
        wanted: set[str],
        *,
        pair_logit_dtype: Any = jnp.float32,
        row_chunk: int | None = None,
    ) -> ConfidencePredictions:
        pae = (
            self._project_pair_slabs(
                z_pair,
                sym=False,
                ln=self.pae_ln,
                head=self.linear_no_bias_pae,
                out_dtype=pair_logit_dtype,
                row_chunk=row_chunk,
            )
            if "pae" in wanted
            else None
        )
        pde = (
            self._project_pair_slabs(
                z_pair,
                sym=True,
                ln=self.pde_ln,
                head=self.linear_no_bias_pde,
                out_dtype=pair_logit_dtype,
                row_chunk=row_chunk,
            )
            if "pde" in wanted
            else None
        )

        plddt = resolved = None
        if wanted & {"plddt", "resolved"}:
            # Project at token level ([..., n_tok, max_atoms, b]) and gather per atom to avoid
            # materializing [n_atom, c_s, 50] (~1.5-2.2 GiB) via weight indexing.
            if "plddt" in wanted:
                tok_plddt = jnp.einsum("...tc,acb->...tab", self.plddt_ln(s_single), self.plddt_weight)
                plddt = tok_plddt[..., atom_to_token_idx, atom_to_tokatom_idx, :]
            if "resolved" in wanted:
                tok_resolved = jnp.einsum("...tc,acb->...tab", self.resolved_ln(s_single), self.resolved_weight)
                resolved = tok_resolved[..., atom_to_token_idx, atom_to_tokatom_idx, :]
        return ConfidencePredictions(plddt=plddt, pae=pae, pde=pde, resolved=resolved)
