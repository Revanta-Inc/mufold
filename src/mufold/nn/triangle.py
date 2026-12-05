from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.attention import Attention
from mufold.nn.kernels import (
    FUSED,
    TriangleKernel,
    load_fused,
    mlx_available,
    resolve_triattn_kernel,
    resolve_trimul_kernel,
)
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype

__all__ = [
    "TriangleAttention",
    "TriangleMultiplication",
    "layer_norm",
    "row_chunk_size",
    "triangle_multiplicative_update",
]

# Chunk independent query rows to keep [rows, heads, tokens, tokens] logits within the memory budget.
ATTENTION_LOGITS_BUDGET = 1 << 29  # 512 MiB
# Fused triangle attention materializes Q, K, V, out and LayerNorm(z) at [N, N, C]; above this
# sequence length, process independent row slabs so peak working memory stays O(R * N * C).
FUSED_ATTENTION_CHUNK_ABOVE = 1536
FUSED_ATTENTION_ROW_CHUNK = 256


def row_chunk_size(
    n_rows: int, n_heads: int, n_seq: int, itemsize: int, budget: int = ATTENTION_LOGITS_BUDGET
) -> int | None:
    """Rows per chunk, or None when the whole thing fits inside `budget`."""
    per_row = n_heads * n_seq * n_seq * itemsize
    if per_row * n_rows <= budget:
        return None
    return max(1, budget // per_row)


def layer_norm(
    x: Float[Array, "... c"],
    weight: Float[Array, " c"] | None,
    bias: Float[Array, " c"] | None,
    eps: float = 1e-5,
    *,
    fast_variance: bool = False,
    axis: int = -1,
) -> Float[Array, "... c"]:
    """Functional form of `LayerNorm`, float32 statistics included."""
    x32 = x.astype(jnp.float32)
    mean = x32.mean(axis=axis, keepdims=True)
    centered = x32 - mean
    if fast_variance:
        variance = jnp.mean(jnp.square(x32), axis, keepdims=True) - jnp.square(mean)
    else:
        variance = jnp.mean(jnp.square(centered), axis, keepdims=True)
    out = centered * jax.lax.rsqrt(variance + eps)
    shape = [1] * x.ndim
    shape[axis] = -1
    if weight is not None:
        out = out * weight.astype(jnp.float32).reshape(shape)
    if bias is not None:
        out = out + bias.astype(jnp.float32).reshape(shape)
    return out.astype(x.dtype)


class TriangleWeights(NamedTuple):
    norm_in_weight: Array
    norm_in_bias: Array
    p_in_weight: Array
    g_in_weight: Array
    norm_out_weight: Array
    norm_out_bias: Array
    p_out_weight: Array
    g_out_weight: Array
    p_in_bias: Array | None
    g_in_bias: Array | None
    p_out_bias: Array | None
    g_out_bias: Array | None


def triangle_multiplicative_update(
    z: Float[Array, "... n n c_z"],
    mask: Float[Array, "... n n"] | None,
    *,
    outgoing: bool,
    norm_in_weight: Float[Array, " c_z"],
    norm_in_bias: Float[Array, " c_z"],
    p_in_weight: Float[Array, "two_h c_z"],
    g_in_weight: Float[Array, "two_h c_z"],
    norm_out_weight: Float[Array, " h"],
    norm_out_bias: Float[Array, " h"],
    p_out_weight: Float[Array, "c_z h"],
    g_out_weight: Float[Array, "c_z c_z"],
    eps: float = 1e-5,
    kernel: TriangleKernel = "auto",
    p_in_bias: Float[Array, " two_h"] | None = None,
    g_in_bias: Float[Array, " two_h"] | None = None,
    p_out_bias: Float[Array, " c_z"] | None = None,
    g_out_bias: Float[Array, " c_z"] | None = None,
    fast_variance: bool = False,
) -> Float[Array, "... n n c_z"]:
    c_hidden = p_in_weight.shape[0] // 2
    # Under autocast the projections run in the compute dtype; the layer
    # norms keep float32 statistics either way.
    z_in, p_in_weight, g_in_weight, p_out_weight, g_out_weight = cast(
        z, p_in_weight, g_in_weight, p_out_weight, g_out_weight
    )
    p_in_bias, g_in_bias, p_out_bias, g_out_bias = cast(p_in_bias, g_in_bias, p_out_bias, g_out_bias)
    # The fused kernel folds both projections into one GEMM, which requires the
    # hidden and pair widths to agree.
    weights = TriangleWeights(
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
        p_in_bias,
        g_in_bias,
        p_out_bias,
        g_out_bias,
    )
    has_bias = any(bias is not None for bias in weights[8:])
    which = resolve_trimul_kernel(kernel, z_in, c_hidden=c_hidden, has_bias=has_bias, fast_variance=fast_variance)
    if which in FUSED:
        if mask is None and which == "cueq":
            mask = jnp.ones(z.shape[:-1], z.dtype)
        return _fused_update(which, z_in, mask, weights, outgoing=outgoing, eps=eps)
    return _xla_update(z_in, mask, weights, outgoing=outgoing, eps=eps, fast_variance=fast_variance)


def _fused_update(which: str, z: Array, mask: Array | None, w: TriangleWeights, *, outgoing: bool, eps: float) -> Array:
    norm_in_weight, norm_in_bias, norm_out_weight, norm_out_bias = (
        (w.norm_in_weight, w.norm_in_bias, w.norm_out_weight, w.norm_out_bias)
        if which == "highpairformer" and mlx_available()
        else cast(w.norm_in_weight, w.norm_in_bias, w.norm_out_weight, w.norm_out_bias)
    )
    return load_fused(which).triangle_multiplicative_update(
        z,
        direction="outgoing" if outgoing else "incoming",
        mask=None if mask is None else mask.astype(z.dtype),
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=w.p_in_weight,
        p_in_bias=w.p_in_bias,
        g_in_weight=w.g_in_weight,
        g_in_bias=w.g_in_bias,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=w.p_out_weight,
        p_out_bias=w.p_out_bias,
        g_out_weight=w.g_out_weight,
        g_out_bias=w.g_out_bias,
        eps=eps,
    )


def _xla_update(
    z: Array, mask: Array | None, w: TriangleWeights, *, outgoing: bool, eps: float, fast_variance: bool
) -> Array:
    if mask is None:
        mask = jnp.ones(z.shape[:-1], z.dtype)
    c_hidden = w.p_in_weight.shape[0] // 2

    def leading(bias: Array | None, width: int) -> Array:
        """A projection's bias laid along the channel-leading axis (zeros when it has none)."""
        bias = jnp.zeros((width,), z.dtype) if bias is None else bias
        return bias[:, None, None]

    z_norm = layer_norm(z, w.norm_in_weight, w.norm_in_bias, eps, fast_variance=fast_variance)
    projected = jnp.einsum("...ijc,oc->...oij", z_norm, jnp.concatenate([w.p_in_weight, w.g_in_weight]))
    signal = projected[..., : 2 * c_hidden, :, :]
    gate = projected[..., 2 * c_hidden :, :, :]
    if w.p_in_bias is not None or w.g_in_bias is not None:
        signal = signal + leading(w.p_in_bias, 2 * c_hidden)
        gate = gate + leading(w.g_in_bias, 2 * c_hidden)
    x = signal * mask[..., None, :, :].astype(signal.dtype) * jax.nn.sigmoid(gate)
    a, b = x[..., :c_hidden, :, :], x[..., c_hidden:, :, :]
    # Outgoing contracts over each pair's shared *target*; incoming over its
    # shared *source*.
    spec = "...cik,...cjk->...cij" if outgoing else "...cki,...ckj->...cij"
    x = jnp.einsum(spec, a, b)
    x = layer_norm(x, w.norm_out_weight, w.norm_out_bias, eps, fast_variance=fast_variance, axis=-3)
    x = jnp.einsum("...hij,ch->...ijc", x, w.p_out_weight)
    if w.p_out_bias is not None:
        x = x + w.p_out_bias
    gate = z_norm @ w.g_out_weight.T
    if w.g_out_bias is not None:
        gate = gate + w.g_out_bias
    return x * jax.nn.sigmoid(gate)


class TriangleMultiplication(eqx.Module):
    """Incoming and outgoing updates use the same fused cuEquivariance weight layout."""

    norm_in: LayerNorm
    p_in: Linear
    g_in: Linear
    norm_out: LayerNorm
    p_out: Linear
    g_out: Linear
    outgoing: bool = eqx.field(static=True)

    def __init__(self, dim: int = 128, *, outgoing: bool, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 4)
        self.norm_in = LayerNorm(dim)
        self.p_in = linear(dim, 2 * dim, keys[0])
        self.g_in = linear(dim, 2 * dim, keys[1], init="gating")
        self.norm_out = LayerNorm(dim)
        self.p_out = linear(dim, dim, keys[2], init="final")
        self.g_out = linear(dim, dim, keys[3], init="gating")
        self.outgoing = outgoing

    def __call__(
        self,
        x: Float[Array, "... n n d"],
        mask: Float[Array, "... n n"] | None,
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "... n n d"]:
        """No ``mask`` (no padding): the fused kernels run unmasked."""
        assert self.norm_in.weight is not None
        assert self.norm_in.bias is not None
        assert self.norm_out.weight is not None
        assert self.norm_out.bias is not None
        return triangle_multiplicative_update(
            x,
            mask,
            outgoing=self.outgoing,
            norm_in_weight=self.norm_in.weight,
            norm_in_bias=self.norm_in.bias,
            p_in_weight=self.p_in.weight,
            g_in_weight=self.g_in.weight,
            norm_out_weight=self.norm_out.weight,
            norm_out_bias=self.norm_out.bias,
            p_out_weight=self.p_out.weight,
            g_out_weight=self.g_out.weight,
            eps=1e-5,
            kernel=kernel,
        )


class TriangleAttention(eqx.Module):
    layer_norm: LayerNorm
    linear: Linear
    mha: Attention
    starting: bool = eqx.field(static=True)
    inf: float = eqx.field(static=True)

    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        num_heads: int,
        *,
        starting: bool = True,
        inf: float = 1e9,
        key: PRNGKeyArray,
    ) -> None:
        key_bias, key_mha = jax.random.split(key)
        self.layer_norm = LayerNorm(c_in)
        self.linear = Linear(c_in, num_heads, key=key_bias, use_bias=False)
        self.mha = Attention(c_in, c_in, c_in, c_hidden, num_heads, key=key_mha, q_linear_bias=False)
        self.starting = starting
        self.inf = inf

    def __call__(
        self,
        x: Float[Array, "... i j c"],
        mask: Float[Array, "... i j"] | None = None,
        *,
        kernel: TriangleKernel = "auto",
        transpose: bool | None = None,
        residual: bool = False,
        fused_row_chunk: int | None = None,
    ) -> Float[Array, "... i j c"]:
        """`transpose` overrides node orientation without changing checkpoint fields; no `mask` attends everywhere."""
        transpose = not self.starting if transpose is None else transpose
        which = resolve_triattn_kernel(
            kernel, x, head_dim=self.mha.c_hidden, masked=mask is not None, inf=self.inf
        )
        fused = which in FUSED
        n_rows = x.shape[-2] if transpose else x.shape[-3]
        if fused and x.ndim == 3 and (fused_row_chunk is not None or n_rows > FUSED_ATTENTION_CHUNK_ABOVE):
            return self._fused_chunked(
                x,
                mask,
                which,
                transpose=transpose,
                residual=residual,
                row_chunk=FUSED_ATTENTION_ROW_CHUNK if fused_row_chunk is None else fused_row_chunk,
            )

        x_in = x
        if transpose:
            x = jnp.swapaxes(x, -2, -3)
            mask = None if mask is None else jnp.swapaxes(mask, -1, -2)

        x = self.layer_norm(x)
        if fused:
            out = self._fused(x, mask, which)
        else:
            if mask is None:
                mask = jnp.ones(x.shape[:-1], x.dtype)
            # Row i of the pair matrix is one attention problem: [..., i] are batch
            # axes, j is the sequence.
            mask_bias = (self.inf * (mask - 1))[..., :, None, None, :]
            # [..., i, j, h] -> [..., 1, h, i, j]: the triangle bias is shared
            # across rows, which is what couples the three edges.
            triangle_bias = jnp.expand_dims(jnp.moveaxis(self.linear(x), -1, -3), axis=-4)
            chunk = (
                row_chunk_size(x.shape[-3], self.mha.num_heads, x.shape[-2], x.dtype.itemsize)
                if x.ndim == 3  # extra batch axes come from vmap, which chunks itself
                else None
            )
            if chunk is None:
                out = self.mha(q_x=x, kv_x=x, attn_bias=mask_bias + triangle_bias)
            else:
                out = self._chunked(x, mask_bias, triangle_bias, chunk)

        out = jnp.swapaxes(out, -2, -3) if transpose else out
        return x_in + out if residual else out

    def _chunked(
        self,
        x: Float[Array, "i j c"],
        mask_bias: Float[Array, "i 1 1 j"],
        triangle_bias: Float[Array, "1 h i j"],
        chunk: int,
    ) -> Float[Array, "i j c"]:
        """Attend a chunk of rows at a time, keeping the logits tensor bounded."""
        n_rows, n_seq, _ = x.shape
        pad = -n_rows % chunk
        mask_bias = jnp.broadcast_to(mask_bias, (n_rows, 1, 1, n_seq))
        if pad:
            x = jnp.pad(x, ((0, pad), (0, 0), (0, 0)))
            # Padded rows attend over nothing real; they are dropped below.
            mask_bias = jnp.pad(mask_bias, ((0, pad), (0, 0), (0, 0), (0, 0)))

        def step(_: None, args: tuple[Array, Array]) -> tuple[None, Array]:
            rows, bias = args
            return None, self.mha(q_x=rows, kv_x=rows, attn_bias=bias + triangle_bias)

        # A plain scan retains every chunk's attention residuals for backward,
        # recreating the full cubic allocation. Recompute each chunk instead.
        _, out = jax.lax.scan(
            jax.checkpoint(step, prevent_cse=False),
            None,
            (
                x.reshape(-1, chunk, n_seq, x.shape[-1]),
                mask_bias.reshape(-1, chunk, 1, 1, n_seq),
            ),
        )
        return out.reshape(-1, n_seq, out.shape[-1])[:n_rows]

    def _fused_slab(
        self,
        x: Float[Array, "... i j c"],
        mask: Float[Array, "... i j"] | None,
        triangle_bias: Float[Array, "... h s s"],
        which: str,
    ) -> Array:
        fused = load_fused(which)
        mha = self.mha
        q, k, v = (mha.split_heads(proj(x)) for proj in (mha.linear_q, mha.linear_k, mha.linear_v))
        n_rows, n_seq, h, d = x.shape[-3], x.shape[-2], mha.num_heads, mha.c_hidden
        # No mask: highpairformer runs its unmasked variants; cuEquivariance is handed all-true.
        if mask is None and which == "cueq":
            mask = jnp.ones(x.shape[:-1], x.dtype)
        # This port carries [..., N, S, H, D]. cuEquivariance wants [B, N, H, S, D];
        # highpairformer also reads the projections as they are (layout="BNSHD").
        native = which == "highpairformer"
        layout = {"layout": "BNSHD"} if native else {}

        def to_kernel(t: Array) -> Array:
            if native:
                return t.reshape(1, -1, n_seq, h, d)
            return jnp.swapaxes(t, -2, -3).reshape(1, -1, h, n_seq, d)

        out, *_ = fused.triangle_attention(
            to_kernel(q),
            to_kernel(k),
            to_kernel(v),
            bias=triangle_bias.reshape(1, 1, h, n_seq, n_seq).astype(jnp.float32),
            mask=None if mask is None else (mask == 1).reshape(1, n_rows, 1, 1, n_seq),
            scale=d**-0.5,
            **layout,
        )
        if native:
            out = out.reshape(n_rows, n_seq, h, d)
        else:
            out = jnp.swapaxes(out.reshape(n_rows, h, n_seq, d), -2, -3)
        if mha.linear_g is not None:
            out = out * mha.split_heads(jax.nn.sigmoid(mha.linear_g(x)))
        return mha.linear_o(out.reshape(*out.shape[:-2], -1))

    def _fused(self, x: Float[Array, "... i j c"], mask: Float[Array, "... i j"] | None, which: str) -> Array:
        # [..., i, j, h] -> [h, i, j]: the triangle bias is shared across rows, which couples the three edges.
        triangle_bias = jnp.moveaxis(self.linear(x), -1, -3)
        return self._fused_slab(x, mask, triangle_bias, which)

    def _fused_chunked(
        self,
        z: Float[Array, "i j c"],
        mask: Float[Array, "i j"] | None,
        which: str,
        *,
        transpose: bool,
        residual: bool,
        row_chunk: int,
    ) -> Float[Array, "i j c"]:
        """Row-chunk fused triangle attention with non-overlapping in-place residual updates."""
        n_rows = z.shape[1] if transpose else z.shape[0]
        n_seq = z.shape[0] if transpose else z.shape[1]
        c = z.shape[2]
        h = self.mha.num_heads
        r = min(row_chunk, n_rows)
        full = (n_rows // r) * r
        starts = jnp.arange(0, full, r, dtype=jnp.int32)

        def slice_z(buf: Array, r0: Array | int, n_sl: int) -> Array:
            if transpose:
                return jnp.swapaxes(jax.lax.dynamic_slice(buf, (0, r0, 0), (n_seq, n_sl, c)), 0, 1)
            return jax.lax.dynamic_slice(buf, (r0, 0, 0), (n_sl, n_seq, c))

        def bias_slab(z_sl: Array) -> Array:
            return jnp.moveaxis(self.linear(self.layer_norm(z_sl)), -1, -3).astype(jnp.float32)

        bias = jnp.zeros((h, n_rows, n_seq), jnp.float32)
        if full > 0:
            bias, _ = jax.lax.scan(
                jax.checkpoint(
                    lambda acc, r0: (jax.lax.dynamic_update_slice(acc, bias_slab(slice_z(z, r0, r)), (0, r0, 0)), None),
                    prevent_cse=False,
                ),
                bias,
                starts,
            )
        if full < n_rows:
            bias = jax.lax.dynamic_update_slice(bias, bias_slab(slice_z(z, full, n_rows - full)), (0, full, 0))

        out_dtype = jnp.dtype(compute_dtype() or jnp.result_type(z.dtype, self.mha.linear_o.weight.dtype))
        in_place = residual and out_dtype == z.dtype

        def run_slab(acc: Array, r0: Array | int, n_sl: int) -> Array:
            z_sl = slice_z(acc if in_place else z, r0, n_sl)
            if mask is None:
                m_sl = None
            elif transpose:
                m_sl = jnp.swapaxes(jax.lax.dynamic_slice(mask, (0, r0), (n_seq, n_sl)), 0, 1)
            else:
                m_sl = jax.lax.dynamic_slice(mask, (r0, 0), (n_sl, n_seq))
            upd = self._fused_slab(self.layer_norm(z_sl), m_sl, bias, which)
            val = (z_sl + upd if residual else upd).astype(out_dtype)
            if transpose:
                return jax.lax.dynamic_update_slice(acc, jnp.swapaxes(val, 0, 1), (0, r0, 0))
            return jax.lax.dynamic_update_slice(acc, val, (r0, 0, 0))

        out = z if in_place else jnp.zeros(z.shape, dtype=out_dtype)
        if full > 0:
            out, _ = jax.lax.scan(
                jax.checkpoint(lambda acc, r0: (run_slab(acc, r0, r), None), prevent_cse=False),
                out,
                starts,
            )
        if full < n_rows:
            out = run_slab(out, full, n_rows - full)
        return out
