import abc
from collections.abc import Callable
from typing import Any, NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.models.esmfold2.model.pair import (
    Transition,
    TriangleMultiplicativeUpdate,
    plan_pair_block,
    prepare_pair_block,
)
from mufold.nn.kernels import TriangleKernel, cuda_dt, cuda_dt_op, cuda_infer
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, autocast, compute_dtype, env_threshold
from mufold.nn.scan import Stacked, prestack, scan_blocks, stack_blocks

__all__ = [
    "ExperimentalMSAEncoder",
    "ExperimentalMSAEncoderBlock",
    "MSAEncoder",
    "MSAEncoderBlock",
    "MSAInputs",
    "MSAPairWeightedAveraging",
    "OuterProductMean",
    "apply_msa_column_masking",
    "draw_msa_column_keep",
    "draw_msa_row_indices",
    "prepare_msa_inputs",
    "subsample_msa",
]

NUM_RES_TYPES = 33

MASKED_BIAS = -1e5


class OuterProductMean(eqx.Module):
    """MSA -> pair: masked mean over MSA rows of `a_i (x) b_j`, projected by `Wout`."""

    norm: LayerNorm
    W: Linear
    Wout: Linear
    divide_outer_before_proj: bool = eqx.field(static=True)

    def __init__(
        self, d_msa: int, d_hidden: int, d_pair: int, divide_outer_before_proj: bool = False, *, key: PRNGKeyArray
    ) -> None:
        k_in, k_out = jax.random.split(key)
        self.divide_outer_before_proj = divide_outer_before_proj
        self.norm = LayerNorm(d_msa)
        self.W = Linear(d_msa, 2 * d_hidden, key=k_in, use_bias=False)
        self.Wout = Linear(d_hidden * d_hidden, d_pair, key=k_out, use_bias=True)

    def _project(
        self, a: Float[Array, "... m c"], b: Float[Array, "j m d"], n_valid: Float[Array, "... j 1"]
    ) -> Float[Array, "... j p"]:
        if a.ndim == 3 and a.shape[1] == 1:
            # Rank-1 single-row MSA: factor Wout(a (x) b) without materializing [n, n, c * d].
            dt = compute_dtype() or a.dtype
            a0 = a[:, 0, :].astype(dt)
            b0 = b[:, 0, :].astype(dt)
            d_h = a0.shape[-1]
            w = self.Wout.weight.astype(dt).reshape(-1, d_h, d_h)
            out = jnp.einsum("ipd,jd->ijp", jnp.einsum("ic,pcd->ipd", a0, w), b0)
            if self.divide_outer_before_proj:
                out = out / n_valid
                return out if self.Wout.bias is None else out + self.Wout.bias.astype(out.dtype)
            if self.Wout.bias is not None:
                out = out + self.Wout.bias.astype(out.dtype)
            return out / n_valid
        if (
            a.ndim == 3
            and a.shape[-1] == 32
            and a.dtype == jnp.bfloat16
            and b.dtype == jnp.bfloat16
            and self.Wout.precision is None
            and jax.config.jax_default_matmul_precision is None
            and (
                opm_fn := cuda_dt_op(
                    "supports_outer_product_mean",
                    "outer_product_mean",
                    fallback_flag="has_opm_outer_bf16",
                    fallback_op="opm_outer_bf16",
                )
            )
            is not None
        ):
            denom = n_valid[..., 0].astype(jnp.float32)
            flat = opm_fn(jnp.swapaxes(a, 0, 1), jnp.swapaxes(b, 0, 1), denom)
            if self.divide_outer_before_proj:
                return self.Wout(flat)
            out = flat @ self.Wout.weight.astype(flat.dtype).T
            if self.Wout.bias is not None:
                out = out + (self.Wout.bias.astype(jnp.float32) / denom[..., None]).astype(out.dtype)
            return out
        outer = jnp.einsum("...mc,jmd->...jcd", a, b)
        outer = outer.reshape(*outer.shape[:-2], -1)
        if self.divide_outer_before_proj:
            return self.Wout(outer / n_valid)
        return self.Wout(outer) / n_valid

    def _project_opm_sn(
        self, a_sn: Float[Array, "m i c"], b_sn: Float[Array, "m j d"], n_valid: Float[Array, "i j 1"], opm_fn: Any
    ) -> Float[Array, "i j p"]:
        denom = n_valid[..., 0].astype(jnp.float32)
        flat = opm_fn(a_sn, b_sn, denom)
        if self.divide_outer_before_proj:
            return self.Wout(flat)
        out = flat @ self.Wout.weight.astype(flat.dtype).T
        if self.Wout.bias is not None:
            out = out + (self.Wout.bias.astype(jnp.float32) / denom[..., None]).astype(out.dtype)
        return out

    def __call__(
        self,
        m: Float[Array, "n s c"],
        msa_attention_mask: Float[Array, "n s"],
        *,
        chunk_size: int | None = None,
    ) -> Float[Array, "n n p"]:
        """chunk_size bounds the row dimension of the outer-product intermediate."""
        m_norm = self.norm(m)
        mask = msa_attention_mask.astype(m_norm.dtype)
        a, b = jnp.split(self.W(m_norm) * mask[..., None], 2, axis=-1)
        n_valid = jnp.maximum(mask @ mask.T, 1.0)[..., None]
        if chunk_size == 0 or (chunk_size is None and a.shape[1] == 1):
            return self._project(a, b, n_valid)
        n, _, d_h = a.shape
        opm_fn = (
            cuda_dt_op(
                "supports_outer_product_mean",
                "outer_product_mean",
                fallback_flag="has_opm_outer_bf16",
                fallback_op="opm_outer_bf16",
            )
            if (
                a.ndim == 3
                and d_h == 32
                and a.dtype == jnp.bfloat16
                and b.dtype == jnp.bfloat16
                and self.Wout.precision is None
                and jax.config.jax_default_matmul_precision is None
            )
            else None
        )
        if opm_fn is not None:
            # Hoist the [N, S, 32] -> [S, N, 32] transpose once outside the row-chunk loop.
            a_sn = jnp.swapaxes(a, 0, 1)
            b_sn = jnp.swapaxes(b, 0, 1)
            if chunk_size is None:
                per_row = n * d_h * d_h * 2
                raw = max(1, (128 << 20) // max(1, per_row))
                chunk_size = min(n, 1 << (raw.bit_length() - 1))
            if n <= chunk_size:
                return self._project_opm_sn(a_sn, b_sn, n_valid, opm_fn)
            full = (n // chunk_size) * chunk_size
            starts = jnp.arange(0, full, chunk_size, dtype=jnp.int32)
            body = jax.checkpoint(
                lambda i0: self._project_opm_sn(
                    jax.lax.dynamic_slice_in_dim(a_sn, i0, chunk_size, axis=1),
                    b_sn,
                    jax.lax.dynamic_slice_in_dim(n_valid, i0, chunk_size, axis=0),
                    opm_fn,
                ),
                prevent_cse=False,
            )
            out = jax.lax.map(body, starts).reshape(full, n, -1)
            if full != n:
                tail = self._project_opm_sn(a_sn[:, full:, :], b_sn, n_valid[full:], opm_fn)
                out = jnp.concatenate((out, tail), axis=0)
            return out
        if chunk_size is None:
            per_row = n * d_h * d_h * max(a.dtype.itemsize, 4)
            raw = max(1, (64 << 20) // max(1, per_row))
            chunk_size = min(n, 1 << (raw.bit_length() - 1))
        if n <= chunk_size:
            return self._project(a, b, n_valid)
        full = (n // chunk_size) * chunk_size
        starts = jnp.arange(0, full, chunk_size, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: self._project(
                jax.lax.dynamic_slice_in_dim(a, i0, chunk_size, axis=0),
                b,
                jax.lax.dynamic_slice_in_dim(n_valid, i0, chunk_size, axis=0),
            ),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, -1)
        if full != n:
            out = jnp.concatenate((out, self._project(a[full:], b, n_valid[full:])), axis=0)
        return out

    def add_to(
        self,
        pair: Float[Array, "n n p"],
        m: Float[Array, "n s c"],
        msa_attention_mask: Float[Array, "n s"],
        *,
        chunk_size: int | None = None,
        scale: Array | None = None,
    ) -> Float[Array, "n n p"]:
        """Add the outer-product mean into ``pair`` row-slab by row-slab in-place."""
        m_norm = self.norm(m)
        mask = msa_attention_mask.astype(m_norm.dtype)
        a, b = jnp.split(self.W(m_norm) * mask[..., None], 2, axis=-1)
        n, s_rows, d_h = a.shape
        opm_fn = (
            cuda_dt_op(
                "supports_outer_product_mean",
                "outer_product_mean",
                fallback_flag="has_opm_outer_bf16",
                fallback_op="opm_outer_bf16",
            )
            if (
                s_rows > 1
                and a.ndim == 3
                and d_h == 32
                and a.dtype == jnp.bfloat16
                and b.dtype == jnp.bfloat16
                and self.Wout.precision is None
                and jax.config.jax_default_matmul_precision is None
            )
            else None
        )
        a_sn = jnp.swapaxes(a, 0, 1) if opm_fn is not None else None
        b_sn = jnp.swapaxes(b, 0, 1) if opm_fn is not None else None
        if chunk_size is None or chunk_size <= 0:
            if s_rows == 1:
                cs = min(n, 256)
            else:
                item = 2 if (opm_fn is not None or a.dtype == jnp.bfloat16) else max(a.dtype.itemsize, 4)
                budget = (128 << 20) if item == 2 else (64 << 20)
                raw = max(1, budget // max(1, n * d_h * d_h * item))
                cs = min(n, 256, 1 << (raw.bit_length() - 1))
        else:
            cs = min(n, chunk_size)

        def opm_slab(i0: Array | int, size: int) -> Array:
            mask_i = jax.lax.dynamic_slice_in_dim(mask, i0, size, axis=0)
            nv_i = jnp.maximum(mask_i @ mask.T, 1.0)[..., None]
            if opm_fn is not None:
                assert a_sn is not None
                assert b_sn is not None
                sl = self._project_opm_sn(jax.lax.dynamic_slice_in_dim(a_sn, i0, size, axis=1), b_sn, nv_i, opm_fn)
            else:
                sl = self._project(jax.lax.dynamic_slice_in_dim(a, i0, size, axis=0), b, nv_i)
            return sl if scale is None else sl * scale.astype(sl.dtype)

        if n <= cs:
            return pair + opm_slab(0, n).astype(pair.dtype)
        full = (n // cs) * cs
        starts = jnp.arange(0, full, cs, dtype=jnp.int32)

        def step(p_acc: Array, i0: Array) -> tuple[Array, None]:
            p_sl = jax.lax.dynamic_slice_in_dim(p_acc, i0, cs, axis=0)
            upd = p_sl + opm_slab(i0, cs).astype(p_acc.dtype)
            return jax.lax.dynamic_update_slice_in_dim(p_acc, upd, i0, axis=0), None

        out, _ = jax.lax.scan(step, pair, starts)
        if full != n:
            upd_tail = out[full:] + opm_slab(full, n - full).astype(out.dtype)
            out = jax.lax.dynamic_update_slice_in_dim(out, upd_tail, full, axis=0)
        return out


class MSAPairWeightedAveraging(eqx.Module):
    norm_single: LayerNorm
    compute_bias: list[LayerNorm | Linear]
    Wv: Linear
    Wgate: Linear
    Wout: Linear
    n_heads: int = eqx.field(static=True)
    head_width: int = eqx.field(static=True)

    def __init__(self, d_msa: int, d_pair: int, n_heads: int = 8, head_width: int = 32, *, key: PRNGKeyArray) -> None:
        k_bias, k_v, k_gate, k_out = jax.random.split(key, 4)
        self.n_heads = n_heads
        self.head_width = head_width
        self.norm_single = LayerNorm(d_msa)
        self.compute_bias = [LayerNorm(d_pair), Linear(d_pair, n_heads, key=k_bias, use_bias=False)]
        self.Wv = Linear(d_msa, n_heads * head_width, key=k_v, use_bias=False)
        self.Wgate = Linear(d_msa, n_heads * head_width, key=k_gate, use_bias=False)
        self.Wout = Linear(n_heads * head_width, d_msa, key=k_out, use_bias=False)

    def attention_weights(
        self, pair_repr: Float[Array, "n n cp"], pair_attention_mask: Float[Array, "n n"] | Bool[Array, "n n"]
    ) -> Float[Array, "n n h"]:
        """``softmax_j`` of the masked per-head pair bias, ``[i, j, head]``."""
        ln, proj = self.compute_bias
        assert isinstance(ln, LayerNorm)
        assert isinstance(proj, Linear)
        dt = compute_dtype() or jnp.result_type(pair_repr.dtype, proj.weight.dtype)
        if (
            ln.weight is not None
            and proj.bias is None
            and proj.precision is None
            and (dt_mod := cuda_dt()) is not None
            and dt_mod.has_pair_bias_ln(pair_repr.dtype, dt, int(pair_repr.shape[-1]), self.n_heads)
        ):
            bias = jnp.moveaxis(
                dt_mod.pair_bias_ln(pair_repr, ln.weight, ln.bias, proj.weight, eps=ln.eps, out_dtype=dt), -3, -1
            )
        else:
            n = int(pair_repr.shape[0])
            row_chunk = 128
            if n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE) and n > row_chunk:
                mask_bool = pair_attention_mask.astype(bool)

                def attn_slab(i0: Array | int, size: int) -> Array:
                    p_sl = jax.lax.dynamic_slice_in_dim(pair_repr, i0, size, axis=0)
                    m_sl = jax.lax.dynamic_slice_in_dim(mask_bool, i0, size, axis=0)
                    b_sl = jnp.where(m_sl[..., None], proj(ln(p_sl)), MASKED_BIAS)
                    return jax.nn.softmax(b_sl, axis=-2)

                full = (n // row_chunk) * row_chunk
                starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
                body = jax.checkpoint(lambda i0: attn_slab(i0, row_chunk), prevent_cse=False)
                out = jax.lax.map(body, starts).reshape(full, n, self.n_heads)
                if full != n:
                    out = jnp.concatenate((out, attn_slab(full, n - full)), axis=0)
                return out
            bias = proj(ln(pair_repr))
        bias = jnp.where(pair_attention_mask.astype(bool)[..., None], bias, MASKED_BIAS)
        return jax.nn.softmax(bias, axis=-2)

    def __call__(
        self,
        msa_repr: Float[Array, "n s c"],
        pair_repr: Float[Array, "n n cp"],
        pair_attention_mask: Float[Array, "n n"] | Bool[Array, "n n"],
    ) -> Float[Array, "n s c"]:
        n, s, _ = msa_repr.shape
        h, dh = self.n_heads, self.head_width
        attn = self.attention_weights(pair_repr, pair_attention_mask)

        pwa_fn = (
            cuda_dt_op(
                "supports_msa_pair_weighted_averaging",
                "msa_pair_weighted_averaging",
                fallback_flag="has_msa_pwa_bf16",
                fallback_op="msa_pwa_bf16",
            )
            if dh == 32
            else (
                cuda_dt_op(
                    "supports_msa_pair_weighted_averaging",
                    "msa_pair_weighted_averaging",
                    fallback_flag="has_msa_pwa_dh_bf16",
                    fallback_op="msa_pwa_bf16",
                    flag_kwargs={"head_dim": 16},
                )
                if dh == 16
                else None
            )
        )
        use_pwa = (
            pwa_fn is not None
            and attn.dtype == jnp.bfloat16
            and self.Wv.bias is None
            and self.Wgate.bias is None
            and self.Wv.precision is None
            and self.Wgate.precision is None
            and jax.config.jax_default_matmul_precision is None
        )

        def apply_slab(slab: Array) -> Array:
            s_cur = slab.shape[1]
            msa_normed = self.norm_single(slab)
            if use_pwa:
                assert pwa_fn is not None
                # Transpose [N, S, C] -> [S, N, C] so fused msa_pwa_bf16 runs zero-transpose packed [v|g].
                m_sn = jnp.swapaxes(msa_normed, 0, 1).astype(jnp.bfloat16)
                w_vg = jnp.concatenate([self.Wv.weight, self.Wgate.weight], axis=0).astype(jnp.bfloat16)
                vg = (m_sn @ w_vg.T).reshape(s_cur, n, 2, h, dh)
                w_hnn = jnp.moveaxis(attn, -1, 0)
                go = jnp.swapaxes(pwa_fn(vg, w_hnn, None), 0, 1)
                return self.Wout(go)
            v = self.Wv(msa_normed).reshape(n, s_cur, h, dh)
            gate = jax.nn.sigmoid(self.Wgate(msa_normed)).reshape(n, s_cur, h, dh)
            output = jnp.einsum("ijh,jmhd->imhd", attn, v) * gate
            return self.Wout(output.reshape(n, s_cur, h * dh))

        if use_pwa:
            per_seq = n * (3 * h * dh) * 2
            raw = max(1, (128 << 20) // max(1, per_seq))
        else:
            per_seq = n * (3 * h * dh) * max(msa_repr.dtype.itemsize, 4)
            raw = max(1, (64 << 20) // max(1, per_seq))
        s_chunk = min(s, 1 << (raw.bit_length() - 1))
        if s <= s_chunk:
            return apply_slab(msa_repr)
        full = (s // s_chunk) * s_chunk
        starts = jnp.arange(0, full, s_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda s0: apply_slab(jax.lax.dynamic_slice_in_dim(msa_repr, s0, s_chunk, axis=1)),
            prevent_cse=False,
        )
        out = jnp.moveaxis(jax.lax.map(body, starts), 0, 1).reshape(n, full, -1)
        if full != s:
            out = jnp.concatenate((out, apply_slab(msa_repr[:, full:, :])), axis=1)
        return out


def _pair_mask(msa_attention_mask: Float[Array, "n s"], dtype: jnp.dtype) -> Float[Array, "n n"]:
    """Token pair mask from the query row (row 0) of the MSA mask, as both encoders build it."""
    tok = (msa_attention_mask[:, 0] != 0).astype(dtype)
    return tok[:, None] * tok[None, :]


def _gate(msa_track_mask: Bool[Array, ""] | None) -> Callable[[Array], Array]:
    """``x * msa_track_mask`` (a scalar bool), or the identity for ``None`` (always on)."""
    return (lambda x: x) if msa_track_mask is None else (lambda x: x * msa_track_mask.astype(x.dtype))


class _MSABlock(eqx.Module):
    """What both encoders' blocks hold: the OPM, the MSA update, the triangle updates and the pair transition."""

    outer_product_mean: OuterProductMean
    msa_pair_weighted_averaging: MSAPairWeightedAveraging | None
    msa_transition: Transition | None
    tri_mul_out: TriangleMultiplicativeUpdate
    tri_mul_in: TriangleMultiplicativeUpdate
    pair_transition: Transition

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_hidden: int,
        n_heads_msa: int,
        msa_head_width: int,
        *,
        divide_outer_before_proj: bool,
        msa_update: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        k_opm, k_avg, k_msa_tr, k_out, k_in, k_pair_tr = jax.random.split(key, 6)
        self.outer_product_mean = OuterProductMean(d_msa, d_hidden, d_pair, divide_outer_before_proj, key=k_opm)
        if msa_update:
            self.msa_pair_weighted_averaging = MSAPairWeightedAveraging(
                d_msa, d_pair, n_heads_msa, msa_head_width, key=k_avg
            )
            self.msa_transition = Transition(d_msa, 4, residual=False, key=k_msa_tr)
        else:
            self.msa_pair_weighted_averaging = None
            self.msa_transition = None
        self.tri_mul_out = TriangleMultiplicativeUpdate(d_pair, outgoing=True, key=k_out)
        self.tri_mul_in = TriangleMultiplicativeUpdate(d_pair, outgoing=False, key=k_in)
        self.pair_transition = Transition(d_pair, 4, residual=False, key=k_pair_tr)

    def update_pair(
        self,
        pair: Float[Array, "n n cp"],
        pair_attention_mask: Float[Array, "n n"],
        msa_track_mask: Bool[Array, ""] | None = None,
        *,
        kernel: TriangleKernel,
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> Float[Array, "n n cp"]:
        """Both triangle updates, then the pair transition, each added to the pair (scaled by the track mask)."""
        if msa_track_mask is None:
            if pair_plan is not None and prepared_pair is not None:
                return pair_plan.apply(pair, pair_attention_mask, prepared_pair)
            if (plan := plan_pair_block(self, pair, kernel)) is not None:
                infer = cuda_infer(kernel)
                assert infer is not None
                return plan.apply(pair, pair_attention_mask, prepare_pair_block(self, plan, infer))
        gate = _gate(msa_track_mask)
        pair = pair + gate(self.tri_mul_out(pair, pair_attention_mask, kernel=kernel))
        pair = pair + gate(self.tri_mul_in(pair, pair_attention_mask, kernel=kernel))
        return pair + gate(self.pair_transition(pair, kernel=kernel))


class MSAEncoderBlock(_MSABlock):
    """Release block: OPM into pair, then (non-final) MSA averaging + transition, then the pair updates."""

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_hidden: int,
        n_heads_msa: int,
        msa_head_width: int,
        is_final_block: bool = False,
        *,
        key: PRNGKeyArray,
    ) -> None:
        super().__init__(
            d_msa,
            d_pair,
            d_hidden,
            n_heads_msa,
            msa_head_width,
            divide_outer_before_proj=False,
            msa_update=not is_final_block,
            key=key,
        )

    @property
    def is_final_block(self) -> bool:
        return self.msa_pair_weighted_averaging is None

    def __call__(
        self,
        m: Float[Array, "n s c"],
        pair: Float[Array, "n n cp"],
        msa_attention_mask: Float[Array, "n s"],
        pair_attention_mask: Float[Array, "n n"],
        *,
        kernel: TriangleKernel = "auto",
        chunk_size: int | None = None,
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> tuple[Float[Array, "n s c"], Float[Array, "n n cp"]]:
        # The unnormalized outer-product projection and the MSA transition can exceed FP16 range.
        dtype = compute_dtype()
        with autocast(jnp.float32 if dtype == jnp.float16 else dtype):
            if pair.dtype == jnp.bfloat16 and pair.shape[0] > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                pair = self.outer_product_mean.add_to(pair, m, msa_attention_mask, chunk_size=chunk_size)
            else:
                pair = pair + self.outer_product_mean(m, msa_attention_mask, chunk_size=chunk_size)
            if self.msa_pair_weighted_averaging is not None and self.msa_transition is not None:
                m = m + self.msa_pair_weighted_averaging(m, pair, pair_attention_mask)
                m = m + self.msa_transition(m, kernel=kernel)
        return m, self.update_pair(
            pair, pair_attention_mask, kernel=kernel, pair_plan=pair_plan, prepared_pair=prepared_pair
        )


class ExperimentalMSAEncoderBlock(_MSABlock):
    """Experimental block: MSA averaging + transition, then OPM, triangle updates and pair transition."""

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_hidden: int = 32,
        n_heads_msa: int = 8,
        msa_head_width: int = 32,
        *,
        key: PRNGKeyArray,
    ) -> None:
        super().__init__(d_msa, d_pair, d_hidden, n_heads_msa, msa_head_width, divide_outer_before_proj=True, key=key)

    def __call__(
        self,
        msa_repr: Float[Array, "n s c"],
        pair_repr: Float[Array, "n n cp"],
        msa_attention_mask: Float[Array, "n s"],
        pair_attention_mask: Float[Array, "n n"],
        msa_track_mask: Bool[Array, ""] | None = None,
        *,
        kernel: TriangleKernel = "auto",
        chunk_size: int | None = None,
    ) -> tuple[Float[Array, "n s c"], Float[Array, "n n cp"]]:
        assert self.msa_pair_weighted_averaging is not None
        assert self.msa_transition is not None
        gate = _gate(msa_track_mask)
        msa_repr = msa_repr + gate(self.msa_pair_weighted_averaging(msa_repr, pair_repr, pair_attention_mask))
        msa_repr = msa_repr + gate(self.msa_transition(msa_repr))
        if pair_repr.dtype == jnp.bfloat16 and pair_repr.shape[0] > env_threshold(
            "MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE
        ):
            pair_repr = self.outer_product_mean.add_to(
                pair_repr, msa_repr, msa_attention_mask, chunk_size=chunk_size, scale=msa_track_mask
            )
        else:
            pair_repr = pair_repr + gate(self.outer_product_mean(msa_repr, msa_attention_mask, chunk_size=chunk_size))
        return msa_repr, self.update_pair(pair_repr, pair_attention_mask, msa_track_mask, kernel=kernel)


class _MSAEncoder(eqx.Module):
    """What both encoders share: the row embedding and the call, which leaves the block loop to the subclass."""

    embed: Linear
    project_inputs: Linear

    def __init__(self, d_msa: int, d_inputs: int, *, key: PRNGKeyArray) -> None:
        k_embed, k_project = jax.random.split(key)
        self.embed = Linear(NUM_RES_TYPES + 2, d_msa, key=k_embed, use_bias=False)
        self.project_inputs = Linear(d_inputs, d_msa, key=k_project, use_bias=False)

    @abc.abstractmethod
    def _run_blocks(
        self,
        m: Array,
        z: Array,
        msa_mask: Array,
        pair_mask: Array,
        *,
        kernel: TriangleKernel,
        chunk_size: int | None,
        remat: bool = False,
        prepared: Any = None,
    ) -> Array:
        """The blocks over the MSA ``m`` and the pair ``z``; returns the pair."""

    def __call__(
        self,
        x_pair: Float[Array, "n n cp"],
        x_inputs: Float[Array, "n d"],
        msa_oh: Float[Array, "n s 33"] | Int[Array, "n s"],
        has_deletion: Float[Array, "n s"],
        deletion_value: Float[Array, "n s"],
        msa_attention_mask: Float[Array, "n s"],
        *,
        kernel: TriangleKernel = "auto",
        chunk_size: int | None = None,
        remat: bool = False,
        prepared: Any = None,
    ) -> Float[Array, "n n cp"]:
        """``embed([one-hot | has_deletion | deletion_value]) + project_inputs(x_inputs)`` per row, then the blocks."""
        if msa_oh.ndim == 2:
            # Gather integer MSA tokens directly from the weight table, avoiding [n, s, 35] FP32 one-hots.
            w = self.embed.weight
            dt = compute_dtype() or w.dtype
            w_dt = w.astype(dt)
            m = (
                w_dt[:, :NUM_RES_TYPES].T[msa_oh] * msa_attention_mask[..., None].astype(dt)
                + has_deletion[..., None].astype(dt) * w_dt[:, NUM_RES_TYPES]
                + deletion_value[..., None].astype(dt) * w_dt[:, NUM_RES_TYPES + 1]
            ) + self.project_inputs(x_inputs)[:, None, :]
        else:
            m_feat = jnp.concatenate([msa_oh, has_deletion[..., None], deletion_value[..., None]], axis=-1)
            m = self.embed(m_feat) + self.project_inputs(x_inputs)[:, None, :]
        pair_mask = _pair_mask(msa_attention_mask, x_pair.dtype)
        return self._run_blocks(
            m,
            x_pair,
            msa_attention_mask,
            pair_mask,
            kernel=kernel,
            chunk_size=chunk_size,
            remat=remat,
            prepared=prepared,
        )


class MSAEncoder(_MSAEncoder):
    """Release MSA encoder: embed the MSA, run the blocks, return the updated pair."""

    blocks: list[MSAEncoderBlock | Stacked]

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_inputs: int,
        d_hidden: int = 32,
        n_layers: int = 4,
        n_heads_msa: int = 8,
        msa_head_width: int = 16,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k_inputs, k_blocks = jax.random.split(key)
        super().__init__(d_msa, d_inputs, key=k_inputs)
        self.blocks = [
            MSAEncoderBlock(
                d_msa, d_pair, d_hidden, n_heads_msa, msa_head_width, is_final_block=(i == n_layers - 1), key=block_key
            )
            for i, block_key in enumerate(jax.random.split(k_blocks, n_layers))
        ]

    def prestacked(self) -> "MSAEncoder":
        """The runtime form: the leading blocks stacked once (no-op with fewer than two blocks)."""
        if len(self.blocks) < 2 or isinstance(self.blocks[0], Stacked):
            return self
        leading = self.blocks[:-1]
        return eqx.tree_at(lambda e: e.blocks, self, [Stacked(*stack_blocks(leading, "MSAEncoder")), self.blocks[-1]])

    def prepare_weights(self, z: Array, kernel: TriangleKernel) -> tuple[Any, Any] | None:
        """Pre-prepare stacked MSA pair-block weights once outside a recurrence loop."""
        if not self.blocks:
            return None
        first = self.blocks[0]
        leading = first if isinstance(first, Stacked) else self.blocks[:-1]
        leading = cast(Stacked | list[MSAEncoderBlock], leading)
        last = self.blocks[-1]
        assert isinstance(last, MSAEncoderBlock)
        lead_prep = None
        plan = None
        infer = cuda_infer(kernel)
        if leading:
            stacked, static = stack_blocks(leading, "MSAEncoder")
            sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
            plan = plan_pair_block(sample, z, kernel)
            if plan is not None:
                assert infer is not None
                lead_prep = (stacked, static, plan, prepare_pair_block(stacked, plan, infer))
        if plan is None:
            plan = plan_pair_block(last, z, kernel)
        last_prep = None
        if plan is not None:
            assert infer is not None
            last_prep = (plan, prepare_pair_block(last, plan, infer))
        return (lead_prep, last_prep) if (lead_prep is not None or last_prep is not None) else None

    def _run_blocks(
        self,
        m: Array,
        z: Array,
        msa_mask: Array,
        pair_mask: Array,
        *,
        kernel: TriangleKernel,
        chunk_size: int | None,
        remat: bool = False,
        prepared: Any = None,
    ) -> Array:
        first = self.blocks[0]
        if compute_dtype() == jnp.float16:
            m, z = m.astype(jnp.float32), z.astype(jnp.float32)
        leading = first if isinstance(first, Stacked) else self.blocks[:-1]
        leading = cast(Stacked | list[MSAEncoderBlock], leading)
        last = self.blocks[-1]
        assert isinstance(last, MSAEncoderBlock)
        lead_prep, last_prep = (None, None) if prepared is None else prepared
        if leading:
            if lead_prep is not None:
                stacked, static, plan, q_stacked = lead_prep
            else:
                stacked, static = stack_blocks(leading, "MSAEncoder")
                sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
                plan = plan_pair_block(sample, z, kernel)
                if plan is not None:
                    infer = cuda_infer(kernel)
                    assert infer is not None
                    q_stacked = prepare_pair_block(stacked, plan, infer)
                else:
                    q_stacked = None
            if plan is not None and q_stacked is not None:

                def step(
                    carry: tuple[Array, Array], xs: tuple[MSAEncoderBlock, Any]
                ) -> tuple[tuple[Array, Array], None]:
                    params, q_params = xs
                    block = eqx.combine(params, static)
                    out = block(
                        *carry,
                        msa_mask,
                        pair_mask,
                        kernel=kernel,
                        chunk_size=chunk_size,
                        pair_plan=plan,
                        prepared_pair=q_params,
                    )
                    return out, None

                carry, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, (m, z), (stacked, q_stacked))
            else:

                def apply(block: MSAEncoderBlock, carry: tuple[Array, Array]) -> tuple[Array, Array]:
                    return block(*carry, msa_mask, pair_mask, kernel=kernel, chunk_size=chunk_size)

                carry = scan_blocks(
                    leading, (m, z), eqx.filter_checkpoint(apply) if remat else apply, what="MSAEncoder"
                )
        else:
            carry = (m, z)

        last_plan, q_last = (None, None) if last_prep is None else last_prep

        def run_last(block: MSAEncoderBlock, c: tuple[Array, Array]) -> tuple[Array, Array]:
            return block(
                *c, msa_mask, pair_mask, kernel=kernel, chunk_size=chunk_size, pair_plan=last_plan, prepared_pair=q_last
            )

        return (eqx.filter_checkpoint(run_last) if remat else run_last)(last, carry)[1]


class ExperimentalMSAEncoder(_MSAEncoder):
    blocks: list[ExperimentalMSAEncoderBlock] | Stacked

    def __init__(
        self,
        d_msa: int,
        d_pair: int,
        d_inputs: int,
        d_hidden: int = 32,
        n_layers: int = 4,
        n_heads_msa: int = 8,
        msa_head_width: int = 32,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k_inputs, k_blocks = jax.random.split(key)
        super().__init__(d_msa, d_inputs, key=k_inputs)
        self.blocks = [
            ExperimentalMSAEncoderBlock(d_msa, d_pair, d_hidden, n_heads_msa, msa_head_width, key=block_key)
            for block_key in jax.random.split(k_blocks, n_layers)
        ]

    def prestacked(self) -> "ExperimentalMSAEncoder":
        """The runtime form: all blocks stacked once."""
        return prestack(self, lambda e: (e.blocks,))

    def prepare_weights(self, z: Array, kernel: TriangleKernel) -> Any:
        del z, kernel
        return None

    def _run_blocks(
        self,
        m: Array,
        z: Array,
        msa_mask: Array,
        pair_mask: Array,
        *,
        kernel: TriangleKernel,
        chunk_size: int | None,
        remat: bool = False,
        prepared: Any = None,
    ) -> Array:
        del prepared
        track = jnp.any(msa_mask[:, 1:] != 0)  # false for a single row (an empty slice)

        def apply(block: ExperimentalMSAEncoderBlock, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            return block(*carry, msa_mask, pair_mask, track, kernel=kernel, chunk_size=chunk_size)

        _, pair = scan_blocks(
            self.blocks, (m, z), eqx.filter_checkpoint(apply) if remat else apply, what="ExperimentalMSAEncoder"
        )
        return pair * track.astype(pair.dtype)


def draw_msa_column_keep(key: PRNGKeyArray, n_tokens: int, rate: float) -> Bool[Array, " n"]:
    if rate <= 0.0:
        return jnp.ones((n_tokens,), dtype=bool)
    return jax.random.uniform(key, (n_tokens,)) >= rate


def apply_msa_column_masking(
    msa_attention_mask: Float[Array, "s n"], column_keep: Bool[Array, " n"]
) -> Bool[Array, "s n"]:
    """Mask the dropped columns in every non-query row; the query row (0) is never masked."""
    if msa_attention_mask.shape[0] <= 1:
        return msa_attention_mask.astype(bool)
    keep = jnp.broadcast_to(column_keep[None, :], msa_attention_mask.shape).at[0].set(True)
    return msa_attention_mask.astype(bool) & keep


def draw_msa_row_indices(
    key: PRNGKeyArray,
    depth: int,
    max_depth: int | None,
    *,
    valid_rows: Bool[Array, " depth"] | None = None,
) -> Int[Array, " k"]:
    """Sorted row indices of a random subsample to `max_depth` rows that always keeps the query row 0."""
    if max_depth is None or depth <= 1 or depth <= max_depth:
        return jnp.arange(depth)
    if valid_rows is None:
        chosen = jax.random.permutation(key, depth - 1)[: max_depth - 1] + 1
        return jnp.sort(jnp.concatenate([jnp.zeros((1,), chosen.dtype), chosen]))
    # Real non-query rows receive uniform keys in [0, 1); padded rows receive +inf so they are never
    # selected ahead of real rows.
    scores = jnp.where(valid_rows[1:], jax.random.uniform(key, (depth - 1,)), jnp.inf)
    chosen = jnp.argsort(scores)[: max_depth - 1] + 1
    return jnp.sort(jnp.concatenate([jnp.zeros((1,), chosen.dtype), chosen]))


def subsample_msa(indices: Int[Array, " k"], *arrays: Array | None) -> tuple[Array | None, ...]:
    """Gather ``indices`` along the depth axis of each array (``None`` passes through)."""
    return tuple(None if a is None else a[indices] for a in arrays)


class MSAInputs(NamedTuple):
    """The MSA arguments of an encoder call, in the encoder's token-major ``[L, M]`` layout."""

    msa_oh: Float[Array, "n s 33"]
    has_deletion: Float[Array, "n s"]
    deletion_value: Float[Array, "n s"]
    msa_attention_mask: Float[Array, "n s"]


def prepare_msa_inputs(
    msa: Array,
    msa_attention_mask: Array | None,
    has_deletion: Array | None,
    deletion_value: Array | None,
    tok_mask: Float[Array, " n"],
) -> MSAInputs:
    n_rows = msa.shape[0]
    if msa.ndim == 3:
        msa_oh = jnp.swapaxes(msa, 0, 1).astype(jnp.float32)
    else:
        msa_oh = jax.nn.one_hot(msa.T, NUM_RES_TYPES, dtype=jnp.float32)
    if msa_attention_mask is None:
        mask = jnp.broadcast_to(tok_mask.astype(jnp.float32)[:, None], (tok_mask.shape[0], n_rows))
    else:
        mask = msa_attention_mask.T.astype(jnp.float32)
    zeros = jnp.zeros(mask.shape, jnp.float32)
    hd = zeros if has_deletion is None else has_deletion.T.astype(jnp.float32)
    dv = zeros if deletion_value is None else deletion_value.T.astype(jnp.float32)
    return MSAInputs(msa_oh * mask[..., None], hd, dv, mask)
