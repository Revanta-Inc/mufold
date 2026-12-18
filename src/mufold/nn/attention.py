import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from mufold.nn.chunk import map_rows, row_chunk_size
from mufold.nn.kernels import (
    TriangleKernel,
    cuda_dt,
    resolve_kernel,
    stage_backend_available,
    supports_biased_attention,
    windowed_biased_attention_op,
)
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, cast, compute_dtype

__all__ = [
    "Attention",
    "AttentionPairBias",
    "dot_product_attention",
    "local_attention",
    "project_pair_bias",
    "trunk_indices",
    "trunk_pad_mask",
    "windowed_biased_attention",
]


def windowed_biased_attention(
    q: Array,
    k: Array,
    v: Array,
    bias: Array,
    mask: Array | None,
    *,
    window_queries: int,
    window_keys: int,
    scale: float,
    q_bias: Array | None = None,
    gate: Array | None = None,
    pad_to_window: bool = False,
) -> Array:
    """Run ``hpf_jax.windowed_biased_attention``, optionally padding axis -3 to a multiple of ``window_queries``."""
    wba_fn = windowed_biased_attention_op()
    assert wba_fn is not None
    n = int(q.shape[-3])
    q_pad = (-n) % window_queries if pad_to_window else 0
    if q_pad:
        pad_cfg = [(0, 0)] * q.ndim
        pad_cfg[-3] = (0, q_pad)
        q, k, v = (jnp.pad(t, pad_cfg) for t in (q, k, v))
        if gate is not None:
            gate = jnp.pad(gate, pad_cfg)
    kwargs: dict[str, Any] = {}
    if q_bias is not None:
        kwargs["q_bias"] = q_bias
    if gate is not None:
        kwargs["gate"] = gate
    out = wba_fn(q, k, v, bias, mask, window_queries=window_queries, window_keys=window_keys, scale=scale, **kwargs)
    return out[..., :n, :, :] if q_pad else out


def _window_valid(n: int, n_trunks: int, n_queries: int, n_keys: int, pad_left: int) -> Array:
    """Analytical per-window validity mask `[n_trunks, n_queries, n_keys]` without an `O(n^2)` grid."""
    q_valid = jnp.arange(n_trunks * n_queries).reshape(n_trunks, n_queries) < n
    k_pos = jnp.arange(n_trunks)[:, None] * n_queries + jnp.arange(n_keys)[None, :] - pad_left
    return q_valid[:, :, None] & ((k_pos >= 0) & (k_pos < n))[:, None, :]


def trunk_pad_mask(n: int, n_queries: int, n_keys: int) -> Array:
    """Per-window validity mask, `[n_trunks, n_queries, n_keys]`."""
    q_idx, _, _, pad_left, _ = trunk_indices(n, n_queries, n_keys)
    return _window_valid(n, q_idx.shape[0], n_queries, n_keys, pad_left)


def dot_product_attention(
    q: Float[Array, "... q h d"],
    k: Float[Array, "... k h d"],
    v: Float[Array, "... k h d"],
    bias: Float[Array, "... h q k"] | None = None,
    mask: Bool[Array, "... h q k"] | None = None,
) -> Float[Array, "... q h d"]:
    """Attention with a pre-scaled query, an additive bias and an optional mask."""
    *lead, n_q, n_heads, head_dim = q.shape
    n_kv = k.shape[-3]
    out_dtype = q.dtype
    half = compute_dtype()
    half = half if half is not None and jnp.dtype(half).itemsize == 2 else None
    work = half or jnp.float32

    def flat(x: Array, n: int) -> Array:
        return x.astype(work).reshape(-1, n, n_heads, x.shape[-1])

    bias_flat = None
    if bias is not None:
        bias_lead = bias.shape[:-3]
        if all(d == 1 for d in bias_lead):
            # Shared across every batch row (e.g. one pair bias for all
            # diffusion samples): pass a size-1 batch axis and let the kernel
            # broadcast, rather than materializing one copy per row.
            bias_flat = bias.astype(work).reshape(1, *bias.shape[-3:])
        else:
            bias = jnp.broadcast_to(bias, (*lead, n_heads, n_q, n_kv))
            bias_flat = bias.astype(work).reshape(-1, n_heads, n_q, n_kv)

    mask_flat = None
    if mask is not None:
        mask = jnp.broadcast_to(mask, (*lead, *mask.shape[-3:]))
        mask_flat = mask.reshape(-1, *mask.shape[-3:])

    args = (flat(q, n_q), flat(k, n_kv), flat(v, n_kv))
    out = None
    if (
        bias_flat is not None
        and supports_biased_attention(work, head_dim)
        and (mask_flat is None or (mask_flat.shape[-3] == 1 and mask_flat.shape[-2] == 1))
    ):
        out = hpf_jax.biased_attention(*args, bias_flat, mask_flat, scale=1.0)
    elif half is not None and mask is None and _cudnn_attention_enabled(head_dim):
        fused_args, fused_bias = args, bias_flat
        if bias_flat is not None and (n_q % 2 or n_kv % 2):
            # cuDNN's biased backward requires even Q/K lengths, although its
            # forward accepts odd lengths. Pad before tracing either path.
            # Extra queries attend to real keys (no all-masked softmax row)
            # and are discarded; extra keys are excluded by the additive bias.
            fused_args = tuple(
                jnp.pad(a, ((0, 0), (0, pad), (0, 0), (0, 0)))
                for a, pad in zip(args, (n_q % 2, n_kv % 2, n_kv % 2), strict=True)
            )
            fused_bias = jnp.broadcast_to(bias_flat, (*bias_flat.shape[:-2], n_q, n_kv))
            fused_bias = jnp.pad(fused_bias, ((0, 0), (0, 0), (0, n_q % 2), (0, 0)))
            fused_bias = jnp.pad(fused_bias, ((0, 0), (0, 0), (0, 0), (0, n_kv % 2)), constant_values=-jnp.inf)
        # Try the broadcastable bias first, then a batch-sized one; a shape
        # cuDNN rejects (it validates at trace time) falls through to XLA.
        biases = [fused_bias]
        if fused_bias is not None and fused_bias.shape[0] != args[0].shape[0]:
            biases.append(jnp.broadcast_to(fused_bias, (args[0].shape[0], *fused_bias.shape[1:])))
        for candidate in biases:
            try:
                out = jax.nn.dot_product_attention(*fused_args, bias=candidate, scale=1.0, implementation="cudnn")
                out = out[:, :n_q]
                break
            except (ValueError, NotImplementedError, TypeError, RuntimeError):
                continue
    if out is None:
        out = jax.nn.dot_product_attention(*args, bias=bias_flat, mask=mask_flat, scale=1.0)
    return out.reshape(*lead, n_q, n_heads, head_dim).astype(half or out_dtype)


def _cudnn_attention_enabled(head_dim: int) -> bool:
    """cuDNN fused attention: CUDA only, head width a multiple of 8 up to 128."""
    return jax.default_backend() == "gpu" and head_dim % 8 == 0 and head_dim <= 128


def trunk_indices(n: int, n_queries: int, n_keys: int) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Index arrays that block a length-`n` sequence into local attention windows."""
    if n_keys < n_queries:
        raise ValueError(f"{n_keys=} must be at least {n_queries=}")
    if n_queries % 2 or n_keys % 2:
        raise ValueError(f"{n_queries=} and {n_keys=} must both be even")

    n_trunks = math.ceil(n / n_queries)
    q_pad = n_trunks * n_queries - n
    pad_left = (n_keys - n_queries) // 2
    pad_right = int((n_trunks - 1 / 2) * n_queries + n_keys / 2 - n + 1 / 2)

    # numpy rather than jax: these are static under trace, and the feature
    # pipeline needs the same blocking without pulling in jax.
    q_idx = np.arange(n_trunks * n_queries).reshape(n_trunks, n_queries)
    k_idx = np.arange(n_trunks)[:, None] * n_queries + np.arange(n_keys)[None, :]
    return q_idx, k_idx, q_pad, pad_left, pad_right


def local_attention(
    q: Float[Array, "... n h d"],
    k: Float[Array, "... n h d"],
    v: Float[Array, "... n h d"],
    n_queries: int,
    n_keys: int,
    bias: Float[Array, "... h n n"] | None = None,
    trunked_bias: Float[Array, "... h t q k"] | None = None,
    inf: float = 1e10,
) -> Float[Array, "... n h d"]:
    n = q.shape[-3]
    q_idx, k_idx, q_pad, pad_left, pad_right = trunk_indices(n, n_queries, n_keys)

    # Pad along the sequence axis (-3), leaving heads and channels alone.
    seq_pad = [(0, 0)] * q.ndim
    seq_pad[-3] = (0, q_pad)
    q_trunked = jnp.pad(q, seq_pad)[..., q_idx, :, :]

    seq_pad[-3] = (pad_left, pad_right)
    k_trunked = jnp.pad(k, seq_pad)[..., k_idx, :, :]
    v_trunked = jnp.pad(v, seq_pad)[..., k_idx, :, :]

    # The bias is padded and gathered with an explicit head axis at -3, so the
    # trunk axis the gather introduces lands at -3 and the head axis at -4.
    valid = _window_valid(n, q_idx.shape[0], n_queries, n_keys, pad_left)
    if bias is None:
        bias_trunked = jnp.where(valid, jnp.zeros((), q.dtype), -inf)[None]
    else:
        bias_pad = [(0, 0)] * bias.ndim
        bias_pad[-2] = (0, q_pad)
        bias_pad[-1] = (pad_left, pad_right)
        padded = jnp.pad(bias, bias_pad, constant_values=-inf)
        bias_trunked = jnp.where(valid, padded[..., q_idx[:, :, None], k_idx[:, None, :]], -inf)
    if trunked_bias is not None:
        bias_trunked = bias_trunked + trunked_bias
    # [..., h, n_trunks, q, k] -> [..., n_trunks, h, q, k]: trunks are a batch
    # axis for the attention call, so they must precede heads.
    bias_trunked = jnp.swapaxes(bias_trunked, -4, -3)

    out = dot_product_attention(q_trunked, k_trunked, v_trunked, bias_trunked)
    out = out.reshape(*out.shape[:-4], -1, *out.shape[-2:])
    return out[..., :n, :, :]


class Attention(eqx.Module):
    """Gated multi-head attention over an arbitrary number of batch axes."""

    linear_q: Linear
    linear_k: Linear
    linear_v: Linear
    linear_o: Linear
    linear_g: Linear | None
    num_heads: int = eqx.field(static=True)
    c_hidden: int = eqx.field(static=True)

    def __init__(
        self,
        c_q: int,
        c_k: int,
        c_v: int,
        c_hidden: int,
        num_heads: int,
        *,
        key: PRNGKeyArray,
        gating: bool = True,
        q_linear_bias: bool = True,
        zero_init: bool = True,
    ) -> None:
        keys = jax.random.split(key, 5)
        inner = c_hidden * num_heads
        self.linear_q = Linear(c_q, inner, key=keys[0], use_bias=q_linear_bias)
        self.linear_k = Linear(c_k, inner, key=keys[1], use_bias=False)
        self.linear_v = Linear(c_v, inner, key=keys[2], use_bias=False)
        self.linear_o = Linear(
            inner,
            c_q,
            key=keys[3],
            use_bias=False,
            initializer="zeros" if zero_init else "default",
        )
        self.linear_g = Linear(c_q, inner, key=keys[4], use_bias=False, initializer="zeros") if gating else None
        self.num_heads = num_heads
        self.c_hidden = c_hidden

    def split_heads(self, x: Float[Array, "... n c"]) -> Float[Array, "... n h d"]:
        return x.reshape(*x.shape[:-1], self.num_heads, self.c_hidden)

    def __call__(
        self,
        q_x: Float[Array, "... q c_q"],
        kv_x: Float[Array, "... k c_k"],
        attn_bias: Float[Array, "... h q k"] | None = None,
        trunked_attn_bias: Float[Array, "... h t q k"] | None = None,
        n_queries: int | None = None,
        n_keys: int | None = None,
        inf: float = 1e10,
    ) -> Float[Array, "... q c_q"]:
        """An additive logit bias must include a head axis. Use size one to broadcast across heads."""
        q = self.split_heads(self.linear_q(q_x))
        k = self.split_heads(self.linear_k(kv_x))
        v = self.split_heads(self.linear_v(kv_x))
        work = compute_dtype()
        if (
            n_queries
            and n_keys
            and attn_bias is None
            and trunked_attn_bias is not None
            and self.c_hidden == 32
            and stage_backend_available()
            and (work == jnp.bfloat16 or (work in (None, jnp.float32) and q.dtype == jnp.float32))
            and jax.config.jax_default_matmul_precision is None
            and n_queries % 2 == 0
            and n_keys % 2 == 0
            and n_keys >= n_queries
            and windowed_biased_attention_op() is not None
        ):
            target = work or q.dtype
            n = q_x.shape[-2]
            n_pad = n + ((-n) % n_queries)
            q, k, v = q.astype(target), k.astype(target), v.astype(target)
            g = None if self.linear_g is None else self.split_heads(self.linear_g(q_x)).astype(target)
            bias = jnp.swapaxes(trunked_attn_bias, -4, -3)
            if bias.ndim == 5 and bias.shape[0] == 1 and q.ndim == 4:
                bias = bias[0]
            out = windowed_biased_attention(
                q,
                k,
                v,
                bias,
                jnp.arange(n_pad) < n,
                window_queries=n_queries,
                window_keys=n_keys,
                scale=self.c_hidden**-0.5,
                gate=g,
                pad_to_window=True,
            )
            return self.linear_o(out.reshape(*out.shape[:-2], -1))

        q = q / math.sqrt(self.c_hidden)

        if n_queries and n_keys:
            out = local_attention(q, k, v, n_queries, n_keys, attn_bias, trunked_attn_bias, inf)
        else:
            out = dot_product_attention(q, k, v, attn_bias)

        if self.linear_g is not None:
            out = out * self.split_heads(jax.nn.sigmoid(self.linear_g(q_x)))
        return self.linear_o(out.reshape(*out.shape[:-2], -1))


def _heads_first(x: Array) -> Array:
    """`Rearrange("b ... h -> b h ...")` for an unbatched tensor."""
    return jnp.moveaxis(x, -1, -3)


def project_pair_bias(
    z: Array,
    norm_z: LayerNorm,
    lin_z: Linear,
    *,
    out_dtype: Any | None = None,
    heads_first: bool = True,
    row_chunk: int | None = None,
) -> Array:
    """Compute ``lin_z(norm_z(z))`` (optionally moving heads to axis -3), using fused CUDA or row-chunking."""
    eff_dtype = (
        out_dtype if out_dtype is not None else (compute_dtype() or jnp.result_type(z.dtype, lin_z.weight.dtype))
    )
    num_heads = int(lin_z.weight.shape[0])
    if (
        z.ndim >= 3
        and z.shape[-3] == z.shape[-2]
        and norm_z.weight is not None
        and lin_z.bias is None
        and lin_z.precision is None
        and jax.config.jax_default_matmul_precision is None
        and (dt := cuda_dt()) is not None
    ):
        pred = getattr(dt, "supports_pair_bias_ln", None) or getattr(dt, "has_pair_bias_ln", None)
        op = getattr(dt, "pair_bias_ln", None)
        if callable(pred) and callable(op) and pred(z.dtype, eff_dtype, int(z.shape[-1]), num_heads):
            out = op(z, norm_z.weight, norm_z.bias, lin_z.weight, eps=norm_z.eps, out_dtype=eff_dtype)
            return out if heads_first else jnp.moveaxis(out, -3, -1)
    if z.ndim >= 3:
        n = int(z.shape[-3])
        rc = row_chunk_size(n, int(z.shape[-2]) * int(z.shape[-1]) * 4, budget=512 << 20, chunk_size=row_chunk)
        if rc < n:
            out = map_rows(
                n,
                lambda i0, size: lin_z(norm_z(jax.lax.dynamic_slice_in_dim(z, i0, size, axis=-3))),
                chunk_size=rc,
                axis=-3,
            )
        else:
            out = lin_z(norm_z(z))
    else:
        out = lin_z(norm_z(z))
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.astype(out_dtype)
    return jnp.moveaxis(out, -1, -3) if heads_first else out


class AttentionPairBias(eqx.Module):
    """The pair bias can be computed once and reused across diffusion steps."""

    norm_s: LayerNorm | None
    proj_q: Linear
    proj_k: Linear
    proj_v: Linear
    proj_g: Linear
    # nn.Sequential(LayerNorm, Linear, Rearrange): weights at .0 and .1.
    proj_z: list | None
    proj_o: Linear
    num_heads: int = eqx.field(static=True)
    inf: float = eqx.field(static=True)
    fp32_core: bool = eqx.field(static=True)

    def __init__(
        self,
        c_s: int,
        c_z: int | None,
        num_heads: int,
        *,
        inf: float = 1e6,
        initial_norm: bool = True,
        compute_pair_bias: bool = True,
        fp32_core: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 6)
        self.norm_s = LayerNorm(c_s) if initial_norm else None
        self.proj_q = linear(c_s, c_s, keys[0], bias=True)
        self.proj_k = linear(c_s, c_s, keys[1])
        self.proj_v = linear(c_s, c_s, keys[2])
        self.proj_g = linear(c_s, c_s, keys[3])
        if compute_pair_bias:
            if c_z is None:
                raise ValueError("compute_pair_bias needs the pair width c_z")
            self.proj_z = [
                LayerNorm(c_z),
                linear(c_z, num_heads, keys[4]),
                eqx.nn.Lambda(_heads_first),
            ]
        else:
            self.proj_z = None
        self.proj_o = linear(c_s, c_s, keys[5], init="final")
        self.num_heads = num_heads
        self.inf = inf
        self.fp32_core = fp32_core

    def pair_bias(self, z: Float[Array, "... q k c"]) -> Float[Array, "... h q k"]:
        """The `[..., h, q, k]` bias: projected from `z`, or `z` itself (`[..., q, k, h]`) with its head axis moved when
        the module has no `proj_z`.
        """
        if self.proj_z is None:
            return _heads_first(z)
        return project_pair_bias(z, self.proj_z[0], self.proj_z[1], heads_first=True)

    def __call__(
        self,
        s: Float[Array, "... q c"],
        bias: Float[Array, "... h q k"],
        mask: Float[Array, "... k"] | None = None,
        to_keys=None,  # noqa: ANN001  (a callable mapping queries to key windows)
        *,
        kernel: TriangleKernel = "auto",
        bias_includes_mask: bool = False,
        qkvg_weight: Array | None = None,
    ) -> Float[Array, "... q c"]:
        """`kernel` picks the fp32 core's implementation (self-attention only)."""
        if self.norm_s is not None:
            s = self.norm_s(s)
        if to_keys is not None:
            k_in = to_keys(s)
            if mask is not None and not bias_includes_mask:
                mask = to_keys(mask[..., None])[..., 0]
        else:
            k_in = s

        c_s = s.shape[-1]
        head_dim = c_s // self.num_heads

        def heads(x: Array) -> Array:
            return x.reshape(*x.shape[:-1], self.num_heads, head_dim)

        # The projections run in the autocast dtype either way.
        if qkvg_weight is None or to_keys is not None:
            q = heads(self.proj_q(s))
            k = heads(self.proj_k(k_in))
            v = heads(self.proj_v(k_in))
            g = jax.nn.sigmoid(self.proj_g(s))
        else:
            # Packed only for self-attention, where all four projections share their input.
            (s_proj,) = cast(s)
            q, k, v, g = jnp.split(s_proj @ qkvg_weight.T, 4, axis=-1)
            if self.proj_q.bias is not None:
                q = q + self.proj_q.bias.astype(q.dtype)
            q, k, v, g = heads(q), heads(k), heads(v), jax.nn.sigmoid(g)
        effective_mask = None if bias_includes_mask else mask
        if self.fp32_core and not (
            to_keys is not None
            and compute_dtype() == jnp.bfloat16
            and (
                (_cudnn_attention_enabled(head_dim) and jax.config.jax_default_matmul_precision is None)
                or supports_biased_attention(jnp.bfloat16, head_dim, allow_mlx=False)
            )
        ):
            f32 = jnp.float32
            # The fused kernels take one bias shared by every batch row.
            shared = to_keys is None and all(d == 1 for d in bias.shape[:-3])
            which = resolve_kernel(kernel, supported=shared)
            if which == "highpairformer" and not hpf_jax.supports_triangle_attention(f32, head_dim):
                if kernel == "highpairformer":
                    raise RuntimeError(f"kernel='highpairformer' cannot run fp32 head dim {head_dim}")
                which = "xla"
            with autocast(None):
                if which == "highpairformer":
                    o = _fused_core(q.astype(f32), k.astype(f32), v.astype(f32), bias, effective_mask)
                else:
                    q = q.astype(f32) / math.sqrt(head_dim)
                    attn_bias = bias.astype(f32)
                    if effective_mask is not None:
                        attn_bias = attn_bias + (1 - effective_mask[..., None, None, :].astype(f32)) * -self.inf
                    o = dot_product_attention(q, k.astype(f32), v.astype(f32), attn_bias)
            o = o.astype(v.dtype)
        else:
            attn_bias = bias
            if effective_mask is not None:
                attn_bias = attn_bias + (1 - effective_mask[..., None, None, :].astype(attn_bias.dtype)) * -self.inf
            o = dot_product_attention(q / math.sqrt(head_dim), k, v, attn_bias)
        return self.proj_o(g * o.reshape(*o.shape[:-2], c_s))


def _fused_core(
    q: Float[Array, "... n h d"],
    k: Float[Array, "... n h d"],
    v: Float[Array, "... n h d"],
    bias: Float[Array, "... h n n"],
    mask: Float[Array, "... n"] | None,
) -> Float[Array, "... n h d"]:
    """Float32 pair-bias self-attention on a fused triangle-attention kernel."""
    *lead, n, h, d = q.shape
    rows = int(np.prod(lead, dtype=np.int64)) if lead else 1
    keep = (
        None if mask is None else jnp.broadcast_to(mask.astype(jnp.float32) != 0, (*lead, n)).reshape(1, rows, 1, 1, n)
    )
    out, *_ = hpf_jax.triangle_attention(
        q.reshape(1, -1, n, h, d),
        k.reshape(1, -1, n, h, d),
        v.reshape(1, -1, n, h, d),
        bias=bias.astype(jnp.float32).reshape(1, 1, h, n, n),
        mask=keep,
        scale=d**-0.5,
        layout="BNSHD",
    )
    return out.reshape(*lead, n, h, d)
