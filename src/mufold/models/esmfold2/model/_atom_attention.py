import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Bool, Float, Int

from mufold.nn.attention import _cudnn_attention_enabled
from mufold.nn.kernels import cuda_rt_available
from mufold.nn.precision import compute_dtype

CHAR_VOCAB_SIZE = 64
MAX_CHARS = 4
XYZ_DIMS = 3
MAX_ATOMIC_NUMBER = 128
# 3 coordinates + charge + mask + element one-hot + four character one-hots.
ATOM_FEATURE_DIM = XYZ_DIMS + 1 + 1 + MAX_ATOMIC_NUMBER + CHAR_VOCAB_SIZE * MAX_CHARS

# ``F.rms_norm(eps=None)`` uses the epsilon of the (upcast) computation dtype: float32's, also for bf16 inputs.
RMS_EPS = float(np.finfo(np.float32).eps)


class WindowIndex(NamedTuple):
    """Precomputed index tables for :func:`windowed_band_attention` (independent of coordinates and step)."""

    position: Int[Array, " n"]
    source: Int[Array, " n"]
    window: Int[Array, "blocks width"]
    allowed: Bool[Array, "blocks block width"]
    valid_compacted: Bool[Array, " n"]
    allowed_bias: Float[Array, "blocks 1 block width"] | None = None
    valid_compacted_pad: Bool[Array, " n_padded"] | None = None
    cos_compacted_pad: Float[Array, "n_padded half"] | None = None
    sin_compacted_pad: Float[Array, "n_padded half"] | None = None


class AttentionParams(NamedTuple):
    cos: Float[Array, "n half"]
    sin: Float[Array, "n half"]
    mask: Bool[Array, " n"]
    window_index: WindowIndex | None = None


class AtomBase(NamedTuple):
    c: Float[Array, "n d"]
    params: AttentionParams


class AtomEncoding(NamedTuple):
    a: Float[Array, "l t"]
    q: Float[Array, "n d"]
    c: Float[Array, "n d"]
    params: AttentionParams
    intermediates: Float[Array, "b n d"] | None


# --------------------------------------------------------------------------------------------------------------
# 3D RoPE


def _inv_freq(base: float, n: int) -> np.ndarray:
    exponent = (np.arange(n, dtype=np.float32) / np.float32(n)).astype(np.float64)
    power = np.power(np.float64(base), exponent).astype(np.float32)
    return np.float32(1.0) / power


def rotate_half(x: Float[Array, "... d"]) -> Float[Array, "... d"]:
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([-x2, x1], axis=-1)


def apply_rotary_emb_3d(
    x: Float[Array, "n h d"], cos: Float[Array, "n r"], sin: Float[Array, "n r"]
) -> Float[Array, "n h d"]:
    """NeoX-style RoPE over every channel of every head (`cos`/`sin` `[n, d // 2]` are shared by heads)."""
    x1, x2 = jnp.split(x, 2, axis=-1)
    c = cos[:, None, :]
    s = sin[:, None, :]
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def build_3d_rope(
    ref_pos: Float[Array, "n 3"],
    ref_space_uid: Int[Array, " n"],
    head_dim: int,
    n_spatial_per_axis: int = 4,
    n_uid_pairs: int = 2,
    spatial_base_freq: float = 10000.0,
    uid_base_freq: float = 10.0,
) -> tuple[Float[Array, "n half"], Float[Array, "n half"]]:
    n = ref_pos.shape[0]
    half_dim = head_dim // 2
    n_spatial_total = 3 * n_spatial_per_axis
    n_active = n_spatial_total + n_uid_pairs
    if n_active > half_dim:
        raise ValueError(f"RoPE needs {n_active} frequency pairs but head_dim {head_dim} has {half_dim}")

    spatial = ref_pos.astype(jnp.float32)[:, :, None] * jnp.asarray(_inv_freq(spatial_base_freq, n_spatial_per_axis))
    uid = ref_space_uid.astype(jnp.float32)[:, None] * jnp.asarray(_inv_freq(uid_base_freq, n_uid_pairs))
    freqs = jnp.concatenate([spatial.reshape(n, n_spatial_total), uid], axis=-1)
    if n_active < half_dim:
        freqs = jnp.concatenate([freqs, jnp.zeros((n, half_dim - n_active), jnp.float32)], axis=-1)
    return jnp.cos(freqs).astype(jnp.bfloat16), jnp.sin(freqs).astype(jnp.bfloat16)


def rms_norm(x: Float[Array, "... c"]) -> Float[Array, "... c"]:
    """``F.rms_norm(x, (c,))`` without affine parameters, statistics in float32 with ``eps = finfo(float32).eps``."""
    x32 = x.astype(jnp.float32)
    return (x32 * jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + RMS_EPS)).astype(x.dtype)


# --------------------------------------------------------------------------------------------------------------
# Banded attention


@functools.cache
def _cudnn_windowed_attend(scale: float):  # noqa: ANN202
    def run(q: Array, k: Array, v: Array, allowed: Array) -> Array:
        return jax.nn.dot_product_attention(
            q, k, v, mask=allowed[:, None, :, :], scale=scale, implementation="cudnn"
        ).astype(q.dtype)

    fn = jax.custom_batching.custom_vmap(run)

    @fn.def_vmap
    def _vmap(
        axis_size: int, in_batched: list[bool], q: Array, k: Array, v: Array, allowed: Array
    ) -> tuple[Array, bool]:
        q_b = q if in_batched[0] else jnp.broadcast_to(q, (axis_size, *q.shape))
        k_b = k if in_batched[1] else jnp.broadcast_to(k, (axis_size, *k.shape))
        v_b = v if in_batched[2] else jnp.broadcast_to(v, (axis_size, *v.shape))
        a_b = allowed if in_batched[3] else jnp.broadcast_to(allowed, (axis_size, *allowed.shape))
        lead = q_b.shape[:2]
        flat = lead[0] * lead[1]
        out = fn(
            q_b.reshape(flat, *q_b.shape[2:]),
            k_b.reshape(flat, *k_b.shape[2:]),
            v_b.reshape(flat, *v_b.shape[2:]),
            a_b.reshape(flat, *a_b.shape[2:]),
        )
        return out.reshape(*lead, *out.shape[1:]), True

    return fn


def _attend_reference(
    q: Float[Array, "... q h d"],
    k: Float[Array, "... k h d"],
    v: Float[Array, "... k h d"],
    allowed: Bool[Array, "... q k"],
    scale: float,
) -> Float[Array, "... q h d"]:
    s = jnp.einsum("...qhd,...khd->...hqk", q, k, preferred_element_type=jnp.float32) * jnp.float32(scale)
    s = jnp.where(allowed[..., None, :, :], s, -jnp.inf)
    e = jnp.exp(s - jnp.max(s, axis=-1, keepdims=True))
    total = jnp.sum(e, axis=-1)
    out = jnp.einsum("...hqk,...khd->...qhd", e.astype(q.dtype), v, preferred_element_type=jnp.float32)
    return (out / jnp.swapaxes(total, -1, -2)[..., None]).astype(q.dtype)


@functools.partial(jax.custom_vjp, nondiff_argnums=(4,))
def _attend_cudnn_op(q: Array, k: Array, v: Array, allowed: Array, scale: float) -> Array:
    return _cudnn_windowed_attend(scale)(q, k, v, allowed)


def _attend_cudnn_fwd(q: Array, k: Array, v: Array, allowed: Array, scale: float) -> tuple[Array, tuple[Array, ...]]:
    return _cudnn_windowed_attend(scale)(q, k, v, allowed), (q, k, v, allowed)


def _attend_cudnn_bwd(scale: float, res: tuple[Array, ...], cotangent: Array) -> tuple[Array, Array, Array, None]:
    q, k, v, allowed = res
    _, vjp_fn = jax.vjp(lambda q_, k_, v_: _attend_reference(q_, k_, v_, allowed, scale), q, k, v)
    dq, dk, dv = vjp_fn(cotangent)
    return dq, dk, dv, None


_attend_cudnn_op.defvjp(_attend_cudnn_fwd, _attend_cudnn_bwd)


def _attend(
    q: Float[Array, "... q h d"],
    k: Float[Array, "... k h d"],
    v: Float[Array, "... k h d"],
    allowed: Bool[Array, "... q k"],
    scale: float,
    *,
    allowed_bias: Float[Array, "... 1 q k"] | None = None,
) -> Float[Array, "... q h d"]:
    if (
        compute_dtype() == jnp.bfloat16
        and jax.config.jax_default_matmul_precision is None
        and q.dtype in (jnp.bfloat16, jnp.float16)
        and q.ndim == 4
        and allowed.ndim == 3
        and allowed.shape[0] == q.shape[0]
        and q.shape[-3] % 2 == 0
        and k.shape[-3] % 2 == 0
    ):
        if _cudnn_attention_enabled(int(q.shape[-1])):
            return _attend_cudnn_op(q, k, v, allowed, float(scale))
        if cuda_rt_available() and hpf_jax.supports_triangle_attention(q.dtype, int(q.shape[-1])):
            bias_1 = (
                allowed_bias
                if allowed_bias is not None
                else jnp.where(allowed[:, None, :, :], jnp.float32(0.0), jnp.float32(-1e9))
            )
            bias = jnp.broadcast_to(bias_1, (q.shape[0], q.shape[2], q.shape[1], k.shape[1]))
            return hpf_jax.biased_attention(q, k, v, bias, None, scale=float(scale)).astype(q.dtype)
    return _attend_reference(q, k, v, allowed, scale)


def dense_band_attention(
    q: Float[Array, "n h d"],
    k: Float[Array, "n h d"],
    v: Float[Array, "n h d"],
    valid: Bool[Array, " n"],
    half_window: int,
    scale: float,
) -> Float[Array, "n h d"]:
    """Band attention over the valid atoms: `|rank_i - rank_j| <= half_window` with the full `[n, n]` mask."""
    n = q.shape[0]
    rank = jnp.cumsum(valid) - 1
    within = jnp.abs(rank[:, None] - rank[None, :]) <= half_window
    allowed = (within & valid[:, None] & valid[None, :]) | jnp.eye(n, dtype=bool)
    out = _attend(q, k, v, allowed, scale)
    return jnp.where(valid[:, None, None], out, jnp.zeros((), out.dtype))


def build_window_index(
    valid: Bool[Array, " n"], half_window: int, block: int | None = None, *, n_heads: int | None = None
) -> WindowIndex:
    """Precompute the compaction permutation and banded key-window mask for :func:`windowed_band_attention`."""
    n = valid.shape[0]
    block = block or max(half_window, 1)
    n_valid = jnp.sum(valid, dtype=jnp.int32)
    position = jnp.where(valid, jnp.cumsum(valid) - 1, n_valid + jnp.cumsum(~valid) - 1).astype(jnp.int32)
    source = jnp.zeros(n, jnp.int32).at[position].set(jnp.arange(n, dtype=jnp.int32))

    n_blocks = -(-n // block)
    width = block + 2 * half_window
    window = jnp.arange(n_blocks)[:, None] * block + jnp.arange(width)[None, :]
    q_pos = jnp.arange(n_blocks)[:, None] * block + jnp.arange(block)[None, :]
    k_pos = window - half_window
    allowed = (
        (jnp.abs(q_pos[:, :, None] - k_pos[:, None, :]) <= half_window)
        & (k_pos[:, None, :] >= 0)
        & (k_pos[:, None, :] < n_valid)
        & (q_pos[:, :, None] < n_valid)
    ) | (q_pos[:, :, None] == k_pos[:, None, :])
    valid_compacted = jnp.arange(n) < n_valid
    allowed_bias: Array | None = None
    if cuda_rt_available():
        base_bias = jnp.where(allowed[:, None, :, :], jnp.float32(0.0), jnp.float32(-1e9))
        if n_heads is not None:
            allowed_bias = jnp.broadcast_to(base_bias, (n_blocks, n_heads, block, width))
        else:
            allowed_bias = base_bias
    return WindowIndex(position, source, window, allowed, valid_compacted, allowed_bias)


def windowed_band_attention(
    q: Float[Array, "n h d"],
    k: Float[Array, "n h d"],
    v: Float[Array, "n h d"],
    valid: Bool[Array, " n"],
    half_window: int,
    scale: float,
    block: int | None = None,
    *,
    window_index: WindowIndex | None = None,
) -> Float[Array, "n h d"]:
    n, h, d = q.shape
    block = block or max(half_window, 1)
    n_blocks = -(-n // block)
    n_padded = n_blocks * block
    width = block + 2 * half_window
    if (
        window_index is None
        or window_index.allowed.shape != (n_blocks, block, width)
        or window_index.position.shape != (n,)
    ):
        window_index = build_window_index(valid, half_window, block)

    pad_keys = ((half_window, half_window + n_padded - n), (0, 0), (0, 0))
    q_blocks = jnp.pad(q[window_index.source], ((0, n_padded - n), (0, 0), (0, 0))).reshape(n_blocks, block, h, d)
    k_blocks = jnp.pad(k[window_index.source], pad_keys)[window_index.window]
    v_blocks = jnp.pad(v[window_index.source], pad_keys)[window_index.window]

    out = _attend(
        q_blocks, k_blocks, v_blocks, window_index.allowed, scale, allowed_bias=window_index.allowed_bias
    ).reshape(n_padded, h, d)[:n]
    out = jnp.where(window_index.valid_compacted[:, None, None], out, jnp.zeros((), out.dtype))
    return out[window_index.position]
