from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Bool, Float, Int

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
    valid_compacted_pad: Bool[Array, " n_padded"] | None = None
    cos_compacted_pad: Float[Array, "n_padded half"] | None = None
    sin_compacted_pad: Float[Array, "n_padded half"] | None = None
    allowed_bias: Float[Array, "blocks 1 block width"] | None = None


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


def _attend(
    q: Float[Array, "... q h d"],
    k: Float[Array, "... k h d"],
    v: Float[Array, "... k h d"],
    allowed: Bool[Array, "... q k"],
    scale: float,
) -> Float[Array, "... q h d"]:
    return hpf_jax.biased_attention(q, k, v, None, allowed[..., None, :, :], scale=float(scale)).astype(q.dtype)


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
    valid: Bool[Array, " n"],
    half_window: int,
    block: int | None = None,
    *,
    cos: Float[Array, "n half"] | None = None,
    sin: Float[Array, "n half"] | None = None,
    prepare_bias: bool = False,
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
    if not (prepare_bias and cos is not None and sin is not None):
        return WindowIndex(position, source, window, allowed, valid_compacted)
    pad_n = n_blocks * block - n
    valid_pad = jnp.pad(valid_compacted, ((0, pad_n),)) if pad_n > 0 else valid_compacted
    cos_pad = cos[source]
    sin_pad = sin[source]
    if pad_n > 0:
        cos_pad = jnp.pad(cos_pad, ((0, pad_n), (0, 0)))
        sin_pad = jnp.pad(sin_pad, ((0, pad_n), (0, 0)))
    allowed_bias = hpf_jax.prepare_attention_bias(
        jnp.zeros((n_blocks, 1, block, width), jnp.float32), allowed[:, None, :, :], neg_inf=-1e9
    )
    return WindowIndex(position, source, window, allowed, valid_compacted, valid_pad, cos_pad, sin_pad, allowed_bias)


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

    out = _attend(q_blocks, k_blocks, v_blocks, window_index.allowed, scale).reshape(n_padded, h, d)[:n]
    out = jnp.where(window_index.valid_compacted[:, None, None], out, jnp.zeros((), out.dtype))
    return out[window_index.position]
