from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.attention import _pair_bias_row_chunked
from mufold.nn.kernels import TriangleKernel, cuda_dt, cuda_dt_op, cuda_rt_available
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype, dropout_residual

__all__ = ["MSA_INTERMEDIATE_BUDGET", "OuterProductMean", "PairWeightedAveraging", "msa_row_update"]

# Target peak workspace per chunk along sequence or token axes in MSA ops.
MSA_INTERMEDIATE_BUDGET: int = 256 << 20
# Sequence-chunk budget for OuterProductMean's [s_chunk, n_tok, c] projections.
# Keeps peak ab workspace around ~1-1.5 GiB while keeping W_out projection count small.
_OPM_SEQ_BUDGET: int = 2 << 30


def _pow2_chunk(n: int, per_unit_bytes: int, chunk_size: int | None, *, budget: int = MSA_INTERMEDIATE_BUDGET) -> int:
    """Power-of-two chunk size along an axis of length `n`."""
    if chunk_size is not None:
        if chunk_size < 0:
            raise ValueError("chunk_size must be non-negative")
        return n if chunk_size == 0 else chunk_size
    limit = max(1, budget // max(1, per_unit_bytes))
    return 1 << (limit.bit_length() - 1)


def _map_axis0(fn: Callable[..., Array], arrays: tuple[Array, ...], chunk: int) -> Array:
    """Apply `fn` over axis-0 chunks of `arrays` with rematerialization."""
    n = arrays[0].shape[0]
    if n <= chunk:
        return fn(*arrays)
    full = (n // chunk) * chunk
    slabs = tuple(a[:full].reshape(-1, chunk, *a.shape[1:]) for a in arrays)
    body = jax.checkpoint(lambda xs: fn(*xs), prevent_cse=False)
    out = jax.lax.map(body, slabs)
    out = out.reshape(full, *out.shape[2:])
    if full != n:
        tail = body(tuple(a[full:] for a in arrays))
        out = jnp.concatenate((out, tail), axis=0)
    return out


class OuterProductMean(eqx.Module):
    """MSA -> pair: the masked mean over rows of ``a_i (x) b_j``, projected."""

    norm: LayerNorm
    proj_a: Linear
    proj_b: Linear
    proj_o: Linear

    def __init__(self, c_in: int, c_hidden: int, c_out: int, *, key: PRNGKeyArray) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.norm = LayerNorm(c_in)
        self.proj_a = linear(c_in, c_hidden, k1)
        self.proj_b = linear(c_in, c_hidden, k2)
        self.proj_o = linear(c_hidden * c_hidden, c_out, k3, bias=True, init="final")

    def _proj_o_linear(self, x: Array) -> Array:
        """Linear part of `proj_o` (without bias), so sequence chunks can sum before adding bias once."""
        if self.proj_o.precision is None:
            x_c, w_c = cast(x, self.proj_o.weight)
            return x_c @ w_c.T
        out = x.astype(self.proj_o.precision) @ self.proj_o.weight.astype(self.proj_o.precision).T
        return out.astype(x.dtype)

    def __call__(
        self,
        m: Float[Array, "s n c"],
        mask: Float[Array, "s n"],
        *,
        chunk_size: int | None = None,
        num_mask: Float[Array, "n n"] | None = None,
    ) -> Float[Array, "n n c_out"]:
        mask = mask.astype(m.dtype)
        n_seq, n_tok, c_in = m.shape
        c = self.proj_a.out_features
        if num_mask is None:
            num_mask = jnp.maximum(jnp.einsum("si,sj->ij", mask, mask), 1)
        else:
            num_mask = num_mask.astype(m.dtype)

        if n_seq < c:
            ln = self.norm(m)
            a = self.proj_a(ln)
            b = self.proj_b(ln)
            g = mask[..., None].astype(a.dtype)
            a = a * g
            b = b * g
            # For shallow alignments, project first to avoid materializing a [tokens, tokens, channels, channels]
            # intermediate; accumulate in float32 before dividing so FP16 sums stay finite.
            a, b, w = cast(a, b, self.proj_o.weight.reshape(-1, c, c))  # w: [c_out, c, d]
            t = jnp.einsum("sjd,ocd->sjoc", b, w)
            assert self.proj_o.bias is not None
            bias = self.proj_o.bias.astype(t.dtype)

            def shallow_slab(a_i: Array, num_i: Array) -> Array:
                z_i = (
                    jnp.einsum("sic,sjoc->ijo", a_i, t, preferred_element_type=jnp.float32)
                    / num_i[..., None].astype(jnp.float32)
                ).astype(t.dtype)
                return z_i + bias

            # Row-chunk along i so large N never materializes a full [n, n, c_out] fp32 intermediate.
            c_out = self.proj_o.out_features
            i_chunk = _pow2_chunk(n_tok, n_tok * c_out * 4, chunk_size)
            if n_tok <= i_chunk:
                return shallow_slab(a, num_mask)
            full = (n_tok // i_chunk) * i_chunk
            starts = jnp.arange(0, full, i_chunk, dtype=jnp.int32)
            body = jax.checkpoint(
                lambda i0: shallow_slab(
                    jax.lax.dynamic_slice_in_dim(a, i0, i_chunk, axis=1),
                    jax.lax.dynamic_slice_in_dim(num_mask, i0, i_chunk, axis=0),
                ),
                prevent_cse=False,
            )
            out = jax.lax.map(body, starts).reshape(full, n_tok, c_out)
            if full != n_tok:
                out = jnp.concatenate((out, shallow_slab(a[:, full:], num_mask[full:])), axis=0)
            return out

        def outer_for_ab(a_s: Array, b_s: Array, *, with_bias: bool) -> Array:
            proj = self.proj_o if with_bias else self._proj_o_linear
            opm_fn = (
                cuda_dt_op(
                    "supports_outer_product_mean",
                    "outer_product_mean",
                    fallback_flag="has_opm_outer_bf16",
                    fallback_op="opm_outer_bf16",
                )
                if (
                    c == 32
                    and a_s.dtype == jnp.bfloat16
                    and b_s.dtype == jnp.bfloat16
                    and self.proj_o.precision is None
                    and jax.config.jax_default_matmul_precision is None
                )
                else None
            )

            def outer_slab(a_i: Array, num_i: Array) -> Array:
                if opm_fn is not None:
                    z_i = opm_fn(a_i, b_s, num_i)
                    return proj(z_i)
                # Accumulate bfloat16 products in float32 before division.
                z_i = jnp.einsum("sic,sjd->ijcd", a_i, b_s, preferred_element_type=jnp.float32)
                z_i = z_i.reshape(*z_i.shape[:2], -1) / num_i[..., None]
                return proj(z_i)

            elem_bytes = 2 if opm_fn is not None else 4
            i_chunk = _pow2_chunk(n_tok, n_tok * c * c * elem_bytes, chunk_size)
            if n_tok <= i_chunk:
                return outer_slab(a_s, num_mask)
            # Walk left-token slabs without copying [s, n, c] into [n, s, c].
            full = (n_tok // i_chunk) * i_chunk
            starts = jnp.arange(0, full, i_chunk, dtype=jnp.int32)
            body = jax.checkpoint(
                lambda i0: outer_slab(
                    jax.lax.dynamic_slice_in_dim(a_s, i0, i_chunk, axis=1),
                    jax.lax.dynamic_slice_in_dim(num_mask, i0, i_chunk, axis=0),
                ),
                prevent_cse=False,
            )
            out = jax.lax.map(body, starts).reshape(full, n_tok, -1)
            if full != n_tok:
                tail = outer_slab(a_s[:, full:], num_mask[full:])
                out = jnp.concatenate((out, tail), axis=0)
            return out

        ab_dtype = (
            m.dtype
            if self.proj_a.precision is not None
            else (compute_dtype() or jnp.result_type(m.dtype, self.proj_a.weight.dtype))
        )

        def slab_for_seq(m_s: Array, mask_s: Array, *, with_bias: bool) -> Array:
            ln = self.norm(m_s)
            if self.proj_a.precision is None and self.proj_b.precision is None and ln.dtype != ab_dtype:
                ln = ln.astype(ab_dtype)
            a_s = self.proj_a(ln)
            b_s = self.proj_b(ln)
            g = mask_s[..., None].astype(a_s.dtype)
            return outer_for_ab(a_s * g, b_s * g, with_bias=with_bias)

        per_seq = n_tok * (c_in * m.dtype.itemsize + 2 * c * jnp.dtype(ab_dtype).itemsize)
        s_chunk = _pow2_chunk(n_seq, per_seq, chunk_size, budget=_OPM_SEQ_BUDGET)
        if n_seq <= s_chunk:
            return slab_for_seq(m, mask, with_bias=True)

        full_s = (n_seq // s_chunk) * s_chunk
        m_slabs = m[:full_s].reshape(-1, s_chunk, n_tok, c_in)
        mask_slabs = mask[:full_s].reshape(-1, s_chunk, n_tok)
        out_dtype = (
            m.dtype
            if self.proj_o.precision is not None
            else (compute_dtype() or jnp.result_type(m.dtype, self.proj_o.weight.dtype))
        )
        chunk_fn = jax.checkpoint(lambda ms, mks: slab_for_seq(ms, mks, with_bias=False), prevent_cse=False)

        def accum(acc: Array, xs: tuple[Array, Array]) -> tuple[Array, None]:
            return acc + chunk_fn(*xs).astype(jnp.float32), None

        z_acc = jnp.zeros((n_tok, n_tok, self.proj_o.out_features), jnp.float32)
        z_acc, _ = jax.lax.scan(accum, z_acc, (m_slabs, mask_slabs))
        if full_s != n_seq:
            z_acc = z_acc + chunk_fn(m[full_s:], mask[full_s:]).astype(jnp.float32)
        z_out = z_acc.astype(out_dtype)
        return z_out if self.proj_o.bias is None else z_out + self.proj_o.bias.astype(out_dtype)


class PairWeightedAveraging(eqx.Module):
    norm_m: LayerNorm
    norm_z: LayerNorm
    proj_m: Linear
    proj_g: Linear
    proj_z: Linear
    proj_o: Linear
    c_h: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    inf: float = eqx.field(static=True)

    def __init__(self, c_m: int, c_z: int, c_h: int, num_heads: int, *, inf: float = 1e6, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 4)
        self.norm_m = LayerNorm(c_m)
        self.norm_z = LayerNorm(c_z)
        self.proj_m = linear(c_m, c_h * num_heads, keys[0])
        self.proj_g = linear(c_m, c_h * num_heads, keys[1])
        self.proj_z = linear(c_z, num_heads, keys[2])
        self.proj_o = linear(c_h * num_heads, c_m, keys[3], init="final")
        self.c_h = c_h
        self.num_heads = num_heads
        self.inf = inf

    def pair_weights(
        self,
        z: Float[Array, "n n c_z"],
        mask: Float[Array, "n n"] | None = None,
        *,
        m_dtype: Any = jnp.float32,
    ) -> Float[Array, "h n n"]:
        if (
            z.ndim >= 3
            and z.shape[-3] == z.shape[-2]
            and self.norm_z.weight is not None
            and self.proj_z.bias is None
            and self.proj_z.precision is None
            and jax.config.jax_default_matmul_precision is None
            and (dt := cuda_dt()) is not None
            and dt.has_pair_bias_ln(z.dtype, jnp.float32, int(z.shape[-1]), self.num_heads)
        ):
            b = dt.pair_bias_ln(
                z,
                self.norm_z.weight,
                self.norm_z.bias,
                self.proj_z.weight,
                eps=self.norm_z.eps,
                out_dtype=jnp.float32,
            )
        else:
            b = _pair_bias_row_chunked(z, self.norm_z, self.proj_z, heads_first=True)
        if mask is not None:
            b = b + (1 - mask[None]) * -self.inf
        # float32 softmax, as torch autocast does; the average itself runs in
        # the value dtype.
        v_dtype = (
            m_dtype
            if self.proj_m.precision is not None
            else (compute_dtype() or jnp.result_type(m_dtype, self.proj_m.weight.dtype))
        )
        return jax.nn.softmax(b.astype(jnp.float32), axis=-1).astype(v_dtype)

    def apply_with_weights(
        self,
        m_c: Float[Array, "s n c_m"],
        w: Float[Array, "h n n"],
        *,
        w_mg: Array | None = None,
    ) -> Float[Array, "s n c_m"]:
        m_c = self.norm_m(m_c)
        if (
            w_mg is not None
            and m_c.ndim == 3
            and w.ndim == 3
            and self.c_h == 32
            and w.dtype == jnp.bfloat16
            and jax.config.jax_default_matmul_precision is None
            and (
                pwa_fn := cuda_dt_op(
                    "supports_msa_pair_weighted_averaging",
                    "msa_pair_weighted_averaging",
                    fallback_flag="has_msa_pwa_bf16",
                    fallback_op="msa_pwa_bf16",
                )
            )
            is not None
        ):
            m_bf16 = m_c.astype(jnp.bfloat16)
            vg = (m_bf16 @ w_mg.T).reshape(*m_c.shape[:2], 2, self.num_heads, self.c_h)
            go = pwa_fn(vg, w, None)
            return self.proj_o(go)
        if (dt_c := compute_dtype()) is not None and self.proj_m.precision is None and self.proj_g.precision is None:
            m_c = m_c.astype(dt_c)
        v = self.proj_m(m_c).reshape(*m_c.shape[:2], self.num_heads, self.c_h)
        g_logits = self.proj_g(m_c)
        if (
            v.ndim == 4
            and w.ndim == 3
            and self.c_h == 32
            and v.dtype == jnp.bfloat16
            and jax.config.jax_default_matmul_precision is None
            and (
                pwa_fn := cuda_dt_op(
                    "supports_msa_pair_weighted_averaging",
                    "msa_pair_weighted_averaging",
                    fallback_flag="has_msa_pwa_bf16",
                    fallback_op="msa_pwa_bf16",
                )
            )
            is not None
        ):
            go = pwa_fn(v, w.astype(v.dtype), g_logits)
            return self.proj_o(go)
        g = jax.nn.sigmoid(g_logits)
        o = jnp.einsum("hij,sjhd->sihd", w.astype(v.dtype), v).reshape(*m_c.shape[:2], -1)
        return self.proj_o(g * o)

    def _packed_mg_weight(self, w: Array) -> Array | None:
        if (
            w.ndim == 3
            and self.c_h == 32
            and w.dtype == jnp.bfloat16
            and self.proj_m.bias is None
            and self.proj_g.bias is None
            and self.proj_m.precision is None
            and self.proj_g.precision is None
            and jax.config.jax_default_matmul_precision is None
            and cuda_dt_op(
                "supports_msa_pair_weighted_averaging",
                "msa_pair_weighted_averaging",
                fallback_flag="has_msa_pwa_bf16",
                fallback_op="msa_pwa_bf16",
            )
            is not None
        ):
            return jnp.concatenate([self.proj_m.weight, self.proj_g.weight], axis=0).astype(jnp.bfloat16)
        return None

    def __call__(
        self,
        m: Float[Array, "s n c_m"],
        z: Float[Array, "n n c_z"],
        mask: Float[Array, "n n"] | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Float[Array, "s n c_m"]:
        """No ``mask``: no padding tokens."""
        w = self.pair_weights(z, mask, m_dtype=m.dtype)
        w_mg = self._packed_mg_weight(w)
        n_seq, n_tok, c_m = m.shape
        inner = self.num_heads * self.c_h
        per_seq = n_tok * (3 * inner * w.dtype.itemsize + c_m * m.dtype.itemsize)
        s_chunk = _pow2_chunk(n_seq, per_seq, chunk_size)
        return _map_axis0(lambda m_c: self.apply_with_weights(m_c, w, w_mg=w_mg), (m,), s_chunk)


def msa_row_update(
    m: Float[Array, "s n c_m"],
    z: Float[Array, "n n c_z"],
    token_mask: Float[Array, "n n"] | None,
    pwa: PairWeightedAveraging,
    transition: Any,
    *,
    chunk_size: int | None = None,
    kernel: TriangleKernel = "xla",
) -> Float[Array, "s n c_m"]:
    """Fused sequence-chunked `m + dropout_residual(pwa(m, z))` followed by `m + transition(m)`."""
    w = pwa.pair_weights(z, token_mask, m_dtype=m.dtype)
    w_mg = pwa._packed_mg_weight(w)
    keep_bf16_u = kernel != "xla" and cuda_rt_available() and m.dtype == jnp.float32

    def update_chunk(m_c: Array) -> Array:
        raw_upd = pwa.apply_with_weights(m_c, w, w_mg=w_mg)
        if kernel != "xla":
            upd = raw_upd if keep_bf16_u else dropout_residual(raw_upd)
            return transition(m_c, kernel=kernel, residual=True, update=upd, chunk_size=0)
        m_c = m_c + dropout_residual(raw_upd)
        return m_c + transition(m_c, chunk_size=0)

    n_seq, n_tok, c_m = m.shape
    inner = pwa.num_heads * pwa.c_h
    hidden = (
        transition.fc12_weight.shape[-2] // 2 if hasattr(transition, "fc12_weight") else transition.fc1.out_features
    )
    per_seq = n_tok * (max(3 * inner, 2 * hidden) * w.dtype.itemsize + 2 * c_m * m.dtype.itemsize)
    s_chunk = _pow2_chunk(n_seq, per_seq, chunk_size)
    return _map_axis0(update_chunk, (m,), s_chunk)
