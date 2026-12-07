import functools
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.nn.attention import _cudnn_attention_enabled
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, compute_dtype
from mufold.nn.scan import Stacked, stack_blocks

__all__ = [
    "ATOM_FEATURE_DIM",
    "AtomBase",
    "AtomEncoding",
    "AttentionParams",
    "EsmFold2AtomDecoder",
    "EsmFold2AtomEncoder",
    "SWA3DRoPEAttention",
    "SWAAtomBlock",
    "SWAAtomTransformer",
    "SwiGLUFFN",
    "WindowIndex",
    "apply_rotary_emb_3d",
    "atom_features",
    "build_3d_rope",
    "build_window_index",
    "dense_band_attention",
    "rms_norm",
    "scatter_atom_to_token",
    "windowed_band_attention",
]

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
    cos = jnp.tile(cos, (1, 2))[:, None, :]
    sin = jnp.tile(sin, (1, 2))[:, None, :]
    return x * cos + rotate_half(x) * sin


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
        and _cudnn_attention_enabled(int(q.shape[-1]))
    ):
        return _attend_cudnn_op(q, k, v, allowed, float(scale))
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


def build_window_index(valid: Bool[Array, " n"], half_window: int, block: int | None = None) -> WindowIndex:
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
    return WindowIndex(position, source, window, allowed, valid_compacted)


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


class SwiGLUFFN(eqx.Module):
    """``w_down(silu(x1) * x2)`` with ``[x1 | x2] = w_up(x)``; the hidden size is rounded up to a multiple of 256."""

    w_up: Linear
    w_down: Linear

    def __init__(self, d_model: int, expansion_ratio: int = 2, *, key: PRNGKeyArray) -> None:
        k_up, k_down = jax.random.split(key)
        hidden = ((expansion_ratio * (d_model // 3) * 2) + 255) // 256 * 256
        self.w_up = Linear(d_model, 2 * hidden, key=k_up, use_bias=False)
        self.w_down = Linear(hidden, d_model, key=k_down, use_bias=False)

    def __call__(self, x: Float[Array, "... c"]) -> Float[Array, "... c"]:
        x1, x2 = jnp.split(self.w_up(x), 2, axis=-1)
        return self.w_down(jax.nn.silu(x1) * x2)


class SWA3DRoPEAttention(eqx.Module):
    Wqkv: Linear
    out_proj: Linear
    gate_proj: Linear
    n_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    half_window: int = eqx.field(static=True)

    def __init__(self, d_model: int, n_heads: int, half_window: int = 64, *, key: PRNGKeyArray) -> None:
        k_qkv, k_out, k_gate = jax.random.split(key, 3)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.half_window = half_window
        self.Wqkv = Linear(d_model, 3 * d_model, key=k_qkv, use_bias=False)
        self.out_proj = Linear(d_model, d_model, key=k_out, use_bias=False)
        self.gate_proj = Linear(d_model, d_model, key=k_gate, use_bias=False)

    @property
    def scale(self) -> float:
        return self.head_dim**-0.5

    def __call__(
        self, x: Float[Array, "n c"], params: AttentionParams, *, windowed: bool = True
    ) -> Float[Array, "n c"]:
        n = x.shape[0]
        q, k, v = jnp.moveaxis(self.Wqkv(x).reshape(n, 3, self.n_heads, self.head_dim), 1, 0)
        q, k = rms_norm(q), rms_norm(k)
        q = apply_rotary_emb_3d(q, params.cos, params.sin)
        k = apply_rotary_emb_3d(k, params.cos, params.sin)

        input_dtype = q.dtype
        if input_dtype not in (jnp.float16, jnp.bfloat16):
            q, k, v = q.astype(jnp.bfloat16), k.astype(jnp.bfloat16), v.astype(jnp.bfloat16)

        if windowed and n > 3 * self.half_window:
            out = windowed_band_attention(
                q, k, v, params.mask, self.half_window, self.scale, window_index=params.window_index
            )
        else:
            out = dense_band_attention(q, k, v, params.mask, self.half_window, self.scale)

        out = out.astype(input_dtype).reshape(n, -1)
        return self.out_proj(out * jax.nn.sigmoid(self.gate_proj(x)))


class SWAAtomBlock(eqx.Module):
    """adaLN-Zero block: gated SWA attention then gated SwiGLU FFN, modulated by `Linear(SiLU(c))`."""

    adaln_modulation: list[eqx.nn.Lambda | Linear]
    attn: SWA3DRoPEAttention
    ffn: SwiGLUFFN

    def __init__(
        self, d_atom: int, n_heads: int, half_window: int = 64, expansion_ratio: int = 2, *, key: PRNGKeyArray
    ) -> None:
        k_mod, k_attn, k_ffn = jax.random.split(key, 3)
        # nn.Sequential(nn.SiLU(), Linear): the weight sits at index 1 in the checkpoint.
        self.adaln_modulation = [eqx.nn.Lambda(jax.nn.silu), Linear(d_atom, 6 * d_atom, key=k_mod, use_bias=False)]
        self.attn = SWA3DRoPEAttention(d_atom, n_heads, half_window, key=k_attn)
        self.ffn = SwiGLUFFN(d_atom, expansion_ratio, key=k_ffn)

    def __call__(
        self,
        x: Float[Array, "n c"],
        c_l: Float[Array, "n c"],
        params: AttentionParams,
        *,
        windowed: bool = True,
        modulation: Float[Array, "n m"] | None = None,
    ) -> Float[Array, "n c"]:
        if modulation is None:
            silu, projection = self.adaln_modulation
            modulation = projection(silu(c_l))
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = jnp.split(modulation, 6, axis=-1)
        x = x + gate_a * self.attn(rms_norm(x) * (1 + scale_a) + shift_a, params, windowed=windowed)
        return x + gate_f * self.ffn(rms_norm(x) * (1 + scale_f) + shift_f)


class SWAAtomTransformer(eqx.Module):
    """`n_blocks` atom blocks (unrolled for small stacks, scanned otherwise); every block shares `c_l` and RoPE."""

    blocks: list[SWAAtomBlock] | Stacked
    head_dim: int = eqx.field(static=True)
    spatial_rope_base_frequency: float = eqx.field(static=True)
    n_spatial_rope_pairs_per_axis: int = eqx.field(static=True)
    n_uid_rope_pairs: int = eqx.field(static=True)
    uid_rope_base_frequency: float = eqx.field(static=True)

    def __init__(
        self,
        d_atom: int = 128,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.head_dim = d_atom // n_heads
        self.spatial_rope_base_frequency = spatial_rope_base_frequency
        self.n_spatial_rope_pairs_per_axis = n_spatial_rope_pairs_per_axis
        self.n_uid_rope_pairs = n_uid_rope_pairs
        self.uid_rope_base_frequency = uid_rope_base_frequency
        self.blocks = [
            SWAAtomBlock(d_atom, n_heads, swa_window_size // 2, expansion_ratio, key=block_key)
            for block_key in jax.random.split(key, n_blocks)
        ]

    def build_rope(
        self, ref_pos: Float[Array, "n 3"], ref_space_uid: Int[Array, " n"]
    ) -> tuple[Float[Array, "n half"], Float[Array, "n half"]]:
        return build_3d_rope(
            ref_pos,
            ref_space_uid,
            self.head_dim,
            self.n_spatial_rope_pairs_per_axis,
            self.n_uid_rope_pairs,
            self.spatial_rope_base_frequency,
            self.uid_rope_base_frequency,
        )

    @property
    def half_window(self) -> int:
        if not self.blocks:
            return 0
        _, static = stack_blocks(self.blocks, "SWAAtomTransformer")
        return int(static.attn.half_window)

    def precompute_modulations(self, c_l: Float[Array, "n c"]) -> Float[Array, "b n m"] | None:
        """Compute every block's ``adaln_modulation(c_l)`` once across denoising steps."""
        if not self.blocks:
            return None
        blocks = self.blocks
        if not isinstance(blocks, Stacked):
            blocks = Stacked(*stack_blocks(blocks, "SWAAtomTransformer"))
        silu_c = jax.nn.silu(c_l)
        return blocks.map(lambda block: block.adaln_modulation[1](silu_c))

    def __call__(
        self,
        q_l: Float[Array, "n c"],
        c_l: Float[Array, "n c"],
        params: AttentionParams,
        *,
        return_intermediates: bool = False,
        windowed: bool = True,
        modulations: Float[Array, "b n m"] | None = None,
    ) -> tuple[Float[Array, "n c"], Float[Array, "b n c"] | None]:
        if not self.blocks:
            return q_l, None
        n_blocks = len(self.blocks)
        if n_blocks <= 4:
            if isinstance(self.blocks, Stacked):
                stacked, static = self.blocks.params, self.blocks.static
                blocks = [eqx.combine(jax.tree.map(lambda x, idx=i: x[idx], stacked), static) for i in range(n_blocks)]
            else:
                blocks = self.blocks
            outs: list[Array] | None = [] if return_intermediates else None
            for i, block in enumerate(blocks):
                mod = None if modulations is None else modulations[i]
                q_l = block(q_l, c_l, params, windowed=windowed, modulation=mod)
                if outs is not None:
                    outs.append(q_l)
            return q_l, None if outs is None else jnp.stack(outs, axis=0)
        stacked, static = stack_blocks(self.blocks, "SWAAtomTransformer")

        def step(carry: Array, xs: tuple[SWAAtomBlock, Array | None]) -> tuple[Array, Array | None]:
            block_params, mod = xs
            carry = eqx.combine(block_params, static)(carry, c_l, params, windowed=windowed, modulation=mod)
            return carry, carry if return_intermediates else None

        q_l, intermediates = jax.lax.scan(step, q_l, (stacked, modulations))
        return q_l, intermediates


# --------------------------------------------------------------------------------------------------------------
# Atom <-> token maps


def scatter_atom_to_token(
    atom_features: Float[Array, "n c"],
    atom_to_token: Int[Array, " n"],
    n_tokens: int,
    atom_mask: Bool[Array, " n"],
) -> Float[Array, "l c"]:
    """Mean of the valid atoms' features per token; a token without valid atoms is zero."""
    weight = atom_mask.astype(atom_features.dtype)
    total = jax.ops.segment_sum(atom_features * weight[:, None], atom_to_token, num_segments=n_tokens)
    count = jax.ops.segment_sum(weight, atom_to_token, num_segments=n_tokens)
    return jnp.where(count[:, None] > 0, total / jnp.maximum(count, 1)[:, None], 0.0)


# --------------------------------------------------------------------------------------------------------------
# Encoder and decoder


def atom_features(
    ref_pos: Float[Array, "n 3"],
    atom_attention_mask: Array,
    ref_charge: Array,
    ref_element: Int[Array, " n"],
    ref_atom_name_chars: Int[Array, "n 4"],
) -> Float[Array, "n 389"]:
    """The 389-dim atom feature `[pos | charge | mask | element one-hot | 4 name-char one-hots]`."""
    n = ref_pos.shape[0]
    mask = atom_attention_mask.astype(jnp.float32)
    element = jax.nn.one_hot(ref_element, MAX_ATOMIC_NUMBER, dtype=jnp.float32) * mask[:, None]
    chars = jax.nn.one_hot(ref_atom_name_chars, CHAR_VOCAB_SIZE, dtype=jnp.float32) * mask[:, None, None]
    return jnp.concatenate(
        [
            ref_pos.astype(jnp.float32),
            ref_charge.astype(jnp.float32)[:, None],
            mask[:, None],
            element,
            chars.reshape(n, MAX_CHARS * CHAR_VOCAB_SIZE),
        ],
        axis=-1,
    )


class EsmFold2AtomEncoder(eqx.Module):
    """Atom features -> `atom_linear`/`atom_norm` -> SWA blocks -> per-token mean of `relu(atom_to_token_linear)`."""

    atom_linear: Linear
    atom_norm: LayerNorm
    coords_linear: Linear | None
    atom_transformer: SWAAtomTransformer
    atom_to_token_linear: Linear

    def __init__(
        self,
        d_atom: int = 128,
        d_token: int = 768,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        structure_prediction: bool = True,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k_atom, k_coords, k_transformer, k_out = jax.random.split(key, 4)
        self.atom_linear = Linear(ATOM_FEATURE_DIM, d_atom, key=k_atom, use_bias=False)
        self.atom_norm = LayerNorm(d_atom)
        self.coords_linear = (
            Linear(2 * XYZ_DIMS, d_atom, key=k_coords, use_bias=False) if structure_prediction else None
        )
        self.atom_transformer = SWAAtomTransformer(
            d_atom,
            n_blocks,
            n_heads,
            swa_window_size,
            expansion_ratio,
            spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs,
            uid_rope_base_frequency,
            key=k_transformer,
        )
        self.atom_to_token_linear = Linear(
            d_atom, d_token if structure_prediction else d_token // 2, key=k_out, use_bias=False
        )

    def embed_features(
        self,
        ref_pos: Float[Array, "n 3"],
        atom_attention_mask: Array,
        ref_space_uid: Int[Array, " n"],
        ref_charge: Array,
        ref_element: Int[Array, " n"],
        ref_atom_name_chars: Int[Array, "n 4"],
        *,
        windowed: bool = True,
    ) -> AtomBase:
        """The conditioning ``c`` and the RoPE tables: independent of the noisy coordinates and of the step."""
        feats = atom_features(ref_pos, atom_attention_mask, ref_charge, ref_element, ref_atom_name_chars)
        cos, sin = self.atom_transformer.build_rope(ref_pos, ref_space_uid)
        mask = atom_attention_mask.astype(bool)
        hw = self.atom_transformer.half_window
        window_index = build_window_index(mask, hw) if (windowed and hw > 0 and mask.shape[0] > 3 * hw) else None
        return AtomBase(self.atom_norm(self.atom_linear(feats)), AttentionParams(cos, sin, mask, window_index))

    def encode(
        self,
        base: AtomBase,
        atom_to_token: Int[Array, " n"],
        r_l: Float[Array, "n 3"] | None = None,
        pred_r1: Float[Array, "n 3"] | None = None,
        *,
        n_tokens: int,
        return_intermediates: bool = False,
        windowed: bool = True,
        modulations: Float[Array, "b n m"] | None = None,
    ) -> AtomEncoding:
        """Run the blocks and aggregate to tokens. ``r_l`` (noisy coordinates / ``sigma``) needs ``coords_linear``."""
        q = base.c
        if self.coords_linear is not None and r_l is not None:
            if pred_r1 is None:
                pred_r1 = jnp.zeros_like(r_l)
            q = q + self.coords_linear(jnp.concatenate([r_l, pred_r1], axis=-1))

        q, intermediates = self.atom_transformer(
            q,
            base.c,
            base.params,
            return_intermediates=return_intermediates,
            windowed=windowed,
            modulations=modulations,
        )
        a = scatter_atom_to_token(jax.nn.relu(self.atom_to_token_linear(q)), atom_to_token, n_tokens, base.params.mask)
        return AtomEncoding(a, q, base.c, base.params, intermediates)

    def __call__(
        self,
        ref_pos: Float[Array, "n 3"],
        atom_attention_mask: Array,
        ref_space_uid: Int[Array, " n"],
        ref_charge: Array,
        ref_element: Int[Array, " n"],
        ref_atom_name_chars: Int[Array, "n 4"],
        atom_to_token: Int[Array, " n"],
        r_l: Float[Array, "n 3"] | None = None,
        pred_r1: Float[Array, "n 3"] | None = None,
        *,
        n_tokens: int,
        return_intermediates: bool = False,
        windowed: bool = True,
    ) -> AtomEncoding:
        base = self.embed_features(
            ref_pos,
            atom_attention_mask,
            ref_space_uid,
            ref_charge,
            ref_element,
            ref_atom_name_chars,
            windowed=windowed,
        )
        return self.encode(
            base,
            atom_to_token,
            r_l,
            pred_r1,
            n_tokens=n_tokens,
            return_intermediates=return_intermediates,
            windowed=windowed,
        )


class EsmFold2AtomDecoder(eqx.Module):
    """Token activations -> atoms (`token_to_atom_linear`), added to the encoder's stream `q_l`, SWA blocks, `norm` and
    `output_linear` to the coordinate update `r_l`.
    """

    token_to_atom_linear: Linear
    atom_transformer: SWAAtomTransformer
    norm: LayerNorm
    output_linear: Linear

    def __init__(
        self,
        d_atom: int = 128,
        d_token: int = 768,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k_in, k_transformer, k_out = jax.random.split(key, 3)
        self.token_to_atom_linear = Linear(d_token, d_atom, key=k_in, use_bias=False)
        self.atom_transformer = SWAAtomTransformer(
            d_atom,
            n_blocks,
            n_heads,
            swa_window_size,
            expansion_ratio,
            spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs,
            uid_rope_base_frequency,
            key=k_transformer,
        )
        self.norm = LayerNorm(d_atom)
        self.output_linear = Linear(d_atom, XYZ_DIMS, key=k_out, use_bias=False)

    def __call__(
        self,
        a_i: Float[Array, "l t"],
        q_l: Float[Array, "n c"],
        c_l: Float[Array, "n c"],
        p_lm: AttentionParams,
        atom_to_token: Int[Array, " n"],
        *,
        return_intermediates: bool = False,
        windowed: bool = True,
        modulations: Float[Array, "b n m"] | None = None,
    ) -> tuple[Float[Array, "n 3"], Float[Array, "b n c"] | None]:
        """``(r_update, intermediates)``; ``q_l``, ``c_l`` and ``p_lm`` are the encoder's skip outputs."""
        atom_to_token = jnp.where(p_lm.mask, atom_to_token, 0)
        q_l = q_l + self.token_to_atom_linear(a_i)[atom_to_token]
        q_l, intermediates = self.atom_transformer(
            q_l, c_l, p_lm, return_intermediates=return_intermediates, windowed=windowed, modulations=modulations
        )
        with autocast(None):
            r_update = self.output_linear(self.norm(q_l))
        return r_update, intermediates

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.output_linear,)
