import copy
import math
from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from mufold.models.simplefold2.config import FourierConfig, TrunkConfig
from mufold.nn.attention import dot_product_attention
from mufold.nn.kernels import supports_biased_attention
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype
from mufold.nn.scan import Stacked, scan_blocks

__all__ = [
    "AdaLNOutputModule",
    "AdaLNProjector",
    "DiTBlock",
    "EfficientSelfAttentionLayer",
    "FourierEncoding",
    "HomogenTrunk",
    "LinearProjector",
    "NDimRoPE",
    "RMSNorm",
    "SwiGLUFeedForward",
    "TransformerBlock",
    "local_attention",
    "modulate",
]

type RopePair = tuple[Float[Array, "b s 1 half_d"], Float[Array, "b s 1 half_d"]]


def modulate(
    x: Float[Array, "b n c"],
    shift: Float[Array, "b c"],
    scale: Float[Array, "b c"],
) -> Float[Array, "b n c"]:
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


class FourierEncoding(eqx.Module):
    """Sinusoidal Fourier positional encoding with optional learned projection."""

    freqs: Float[Array, " num_freqs"]
    mlp: tuple[Linear, eqx.nn.Lambda, Linear] | tuple[Linear, LayerNorm] | None
    in_dim: int = eqx.field(static=True)
    include_input: bool = eqx.field(static=True)
    embed_dim: int = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        num_freqs: int = 32,
        max_period: float = 10000.0,
        include_input: bool = False,
        embed_mlp: bool = True,
        embed_dim: int | None = None,
        *,
        key: PRNGKeyArray | None = None,
    ) -> None:
        self.in_dim = in_dim
        self.include_input = include_input
        self.freqs = jnp.exp(-math.log(max_period) * jnp.arange(0, num_freqs, dtype=jnp.float32) / num_freqs)
        fourier_dim = in_dim * num_freqs * 2 + (in_dim if include_input else 0)

        if embed_dim is None:
            self.mlp = None
            self.embed_dim = fourier_dim
        else:
            k = jax.random.key(0) if key is None else key
            if embed_mlp:
                k1, k2 = jax.random.split(k)
                self.mlp = (
                    Linear(fourier_dim, embed_dim, key=k1, use_bias=True),
                    eqx.nn.Lambda(jax.nn.silu),
                    Linear(embed_dim, embed_dim, key=k2, use_bias=True),
                )
            else:
                self.mlp = (Linear(fourier_dim, embed_dim, key=k, use_bias=False), LayerNorm(embed_dim))
            self.embed_dim = embed_dim

    @classmethod
    def from_config(cls, cfg: FourierConfig, *, key: PRNGKeyArray) -> "FourierEncoding":
        return cls(cfg.in_dim, cfg.num_freqs, cfg.max_period, cfg.include_input, cfg.embed_mlp, cfg.embed_dim, key=key)

    def __call__(self, pos: Float[Array, "..."]) -> Float[Array, "... embed_dim"]:
        if pos.ndim == 1 and self.in_dim == 1:
            pos = pos[:, None]
        angles = pos[..., None].astype(jnp.float32) * self.freqs.astype(jnp.float32)
        encoded = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1).reshape(*angles.shape[:-2], -1)
        if self.include_input:
            encoded = jnp.concatenate([encoded, pos.astype(encoded.dtype)], axis=-1)
        if self.mlp is not None:
            for layer in self.mlp:
                encoded = layer(encoded)
        return encoded


class NDimRoPE(eqx.Module):
    """N-dimensional rotary position encoding over multi-axis positions."""

    bases: Float[Array, " num_axes"]
    dims_per_axis: int = eqx.field(static=True)

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_axes: int,
        base: float | Sequence[float] = 10000.0,
    ) -> None:
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        head_dim = embed_dim // num_heads
        if head_dim % (2 * num_axes) != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 2 * num_axes ({2 * num_axes})")
        self.dims_per_axis = head_dim // num_axes
        bases = [float(base)] * num_axes if isinstance(base, (int, float)) else [float(b) for b in base]
        if len(bases) != num_axes:
            raise ValueError(f"base must have length num_axes={num_axes}, got {len(bases)}")
        self.bases = jnp.asarray(bases, dtype=jnp.float32)

    def rotation(self, pos: Float[Array, "b s a"]) -> RopePair:
        """Compute ``(cos, sin)`` of shape ``(B, S, 1, head_dim // 2)``, cast once under 16-bit autocast."""
        b_sz, seq_len, _ = pos.shape
        d = self.dims_per_axis
        exponents = jnp.arange(0, d, 2, dtype=jnp.float32) / jnp.float32(d)
        freqs = jnp.float32(1.0) / (self.bases.astype(jnp.float32)[:, None] ** exponents[None, :])
        angles = (pos.astype(jnp.float32)[..., None] * freqs[None, None, :, :]).reshape(b_sz, seq_len, 1, -1)
        cos, sin = jnp.cos(angles), jnp.sin(angles)
        work = compute_dtype()
        if work is not None and jnp.dtype(work).itemsize == 2:
            return cos.astype(work), sin.astype(work)
        return cos, sin

    @staticmethod
    def rotate(x: Float[Array, "b s h d"], rotation: RopePair) -> Float[Array, "b s h d"]:
        """Rotate ``(B, S, H, D)`` queries or keys along head-dim pairs."""
        cos, sin = rotation
        work = compute_dtype()
        is_low = work is not None and jnp.dtype(work).itemsize == 2
        dt = work if is_low else jnp.float32
        xf = x.astype(dt).reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
        c, s = cos.astype(dt), sin.astype(dt)
        even, odd = xf[..., 0], xf[..., 1]
        out = jnp.stack([even * c - odd * s, even * s + odd * c], axis=-1).reshape(x.shape)
        return out if is_low else out.astype(x.dtype)

    def __call__(
        self,
        xq: Float[Array, "b h sq d"],
        xk: Float[Array, "b h sk d"],
        pos_q: Float[Array, "b sq a"],
        pos_k: Float[Array, "b sk a"] | None = None,
    ) -> tuple[Float[Array, "b h sq d"], Float[Array, "b h sk d"]]:
        rot_q = self.rotation(pos_q)
        rot_k = rot_q if pos_k is None else self.rotation(pos_k)
        q_rot = jnp.swapaxes(self.rotate(jnp.swapaxes(xq, 1, 2), rot_q), 1, 2)
        k_rot = jnp.swapaxes(self.rotate(jnp.swapaxes(xk, 1, 2), rot_k), 1, 2)
        return q_rot, k_rot


class RMSNorm(eqx.Module):
    """``scale * x / (rms(x) + eps)`` in fp32; fuses to standard ``rsqrt(mean(x^2) + eps^2)`` under autocast."""

    scale: Float[Array, " d"]
    d: int = eqx.field(static=True)
    eps: float = eqx.field(static=True)

    def __init__(self, d: int, eps: float = 1e-8) -> None:
        self.d = d
        self.eps = eps
        self.scale = jnp.ones((d,), dtype=jnp.float32)

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        x32 = x.astype(jnp.float32)
        if compute_dtype() is not None:
            inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + self.eps * self.eps)
            return (x32 * inv_rms * self.scale.astype(jnp.float32)).astype(x.dtype)
        sq_sum = jnp.sum(jnp.square(x32), axis=-1, keepdims=True)
        norm_x = jnp.where(sq_sum > 0.0, jnp.sqrt(jnp.maximum(sq_sum, 1e-30)), 0.0)
        return (self.scale.astype(jnp.float32) * (x32 / (norm_x * (self.d**-0.5) + self.eps))).astype(x.dtype)


class SwiGLUFeedForward(eqx.Module):
    w1: Linear | None
    w2: Linear
    w3: Linear | None
    # Packed [w1; w3] view populated by prepare() for a single up-projection GEMM (frees w1/w3).
    stacked_w13: Array | None = None
    stacked_b13: Array | None = None

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        *,
        multiple_of: int = 256,
        bias: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        hidden = multiple_of * ((int(2 * hidden_dim / 3) + multiple_of - 1) // multiple_of)
        k1, k2, k3 = jax.random.split(key, 3)
        self.w1 = Linear(dim, hidden, key=k1, use_bias=bias)
        self.w2 = Linear(hidden, dim, key=k2, use_bias=bias)
        self.w3 = Linear(dim, hidden, key=k3, use_bias=bias)

    def with_packed_weights(self) -> "SwiGLUFeedForward":
        """Concatenate ``[w1; w3]`` along the output axis once and drop the separate ``w1``/``w3`` copies."""
        if self.stacked_w13 is not None or self.w1 is None or self.w3 is None:
            return self
        is_mlx = hpf_jax.is_mlx_array(self.w1.weight)
        if is_mlx:
            import mlx.core as mx

            cat: Any = mx.concatenate
        elif isinstance(self.w1.weight, np.ndarray):
            cat = np.concatenate
        else:
            cat = jnp.concatenate
        w13 = cat([self.w1.weight, self.w3.weight], axis=-2)
        b13 = (
            cat([self.w1.bias, self.w3.bias], axis=-1)
            if self.w1.bias is not None and self.w3.bias is not None
            else None
        )
        if is_mlx:
            import mlx.core as mx

            # Materialize on the creating thread so lazy worker-stream nodes never cross threads.
            mx.eval(w13, b13) if b13 is not None else mx.eval(w13)
        new = copy.copy(self)
        object.__setattr__(new, "stacked_w13", w13)
        if b13 is not None:
            object.__setattr__(new, "stacked_b13", b13)
        object.__setattr__(new, "w1", None)
        object.__setattr__(new, "w3", None)
        return new

    def __call__(self, x: Float[Array, "... dim"]) -> Float[Array, "... dim"]:
        if self.stacked_w13 is not None:
            x_c, w13_c, b13_c = cast(x, self.stacked_w13, self.stacked_b13)
            proj = x_c @ w13_c.T
            if b13_c is not None:
                proj = proj + b13_c
            g, u = jnp.split(proj, 2, axis=-1)
            return self.w2(jax.nn.silu(g) * u)
        assert self.w1 is not None
        assert self.w3 is not None
        return self.w2(jax.nn.silu(self.w1(x)) * self.w3(x))


class AdaLNProjector(eqx.Module):
    """Projects conditioning ``c`` to 6 modulation vectors; tuple keeps ``.adaLN_modulation.1.*`` keys."""

    adaLN_modulation: tuple[eqx.nn.Lambda, Linear]  # noqa: N815  (checkpoint key)

    def __init__(self, hidden_size: int, *, key: PRNGKeyArray) -> None:
        self.adaLN_modulation = (
            eqx.nn.Lambda(jax.nn.silu),
            Linear(hidden_size, 6 * hidden_size, key=key, use_bias=True),
        )

    def __call__(self, x: Float[Array, "b c"]) -> Float[Array, "b 6c"]:
        return self.adaLN_modulation[1](self.adaLN_modulation[0](x))


class LinearProjector(eqx.Module):
    proj: Linear
    norm: LayerNorm

    def __init__(self, in_features: int, hidden_size: int, *, bias: bool = True, key: PRNGKeyArray) -> None:
        self.proj = Linear(in_features, hidden_size, key=key, use_bias=bias)
        self.norm = LayerNorm(hidden_size)

    def __call__(self, x: Float[Array, "... in_features"]) -> Float[Array, "... hidden_size"]:
        return self.norm(self.proj(x))


def _can_use_hpf_flash(head_dim: int, *, has_bias: bool) -> bool:
    work = compute_dtype()
    if work is None or jnp.dtype(work).itemsize != 2 or jax.config.jax_default_matmul_precision is not None:
        return False
    if has_bias:
        return supports_biased_attention(work, head_dim)
    return hpf_jax.supports_unbiased_attention() and hpf_jax.supports_triangle_attention(work, head_dim)


def local_attention(
    q: Float[Array, "b n h d"],
    k: Float[Array, "b n h d"],
    v: Float[Array, "b n h d"],
    *,
    n_queries: int,
    n_keys: int,
    key_mask: Bool[Array, "b n"] | None = None,
) -> Float[Array, "b n h d"]:
    """Block-local attention over gathered key windows in native ``(B, N, H, D)`` layout."""
    b_sz, n_seq, n_heads, head_dim = q.shape
    off_lo = (n_keys - n_queries) // 2
    off_hi = (n_queries + n_keys) // 2
    n_blocks = -(-n_seq // n_queries)
    raw_idx = (
        np.arange(n_blocks, dtype=np.int32)[:, None] * n_queries
        - off_lo
        + np.arange(off_lo + off_hi, dtype=np.int32)[None, :]
    )
    valid = jnp.asarray((raw_idx >= 0) & (raw_idx < n_seq))
    idx = jnp.asarray(np.clip(raw_idx, 0, max(n_seq - 1, 0)))

    pad = n_blocks * n_queries - n_seq
    q_padded = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0))) if pad else q
    q_blk = q_padded.reshape(b_sz, n_blocks, n_queries, n_heads, head_dim)
    k_blk, v_blk = k[:, idx], v[:, idx]  # (B, n_blocks, window, H, D)
    q_c, k_c, v_c = cast(q_blk, k_blk, v_blk)

    mask: Array = valid[None, :, None, None, :]  # (1, n_blocks, 1, 1, window)
    if key_mask is not None:
        mask = mask & key_mask[:, idx][:, :, None, None, :]

    if _can_use_hpf_flash(head_dim, has_bias=False):
        out = hpf_jax.biased_attention(q_c, k_c, v_c, None, mask, scale=head_dim**-0.5).astype(q.dtype)
        return out.reshape(b_sz, n_blocks * n_queries, n_heads, head_dim)[:, :n_seq]

    scale = jnp.asarray(head_dim**-0.5, dtype=jnp.float32)
    logits = jnp.einsum("bwqhd,bwkhd->bwhqk", q_c, k_c, preferred_element_type=jnp.float32) * scale
    has_valid = jnp.any(mask, axis=-1, keepdims=True)
    logits = jnp.where(has_valid, jnp.where(mask, logits, -jnp.inf), 0.0)
    probs = jnp.where(has_valid, jax.nn.softmax(logits, axis=-1).astype(v_c.dtype), 0.0)
    out = jnp.einsum("bwhqk,bwkhd->bwqhd", probs, v_c).astype(q.dtype)
    return out.reshape(b_sz, n_blocks * n_queries, n_heads, head_dim)[:, :n_seq]


def _global_attention(
    q: Float[Array, "b n h d"],
    k: Float[Array, "b n h d"],
    v: Float[Array, "b n h d"],
    *,
    attention_bias: Float[Array, "b h n n"] | None = None,
    key_mask: Bool[Array, "b n"] | None = None,
) -> Float[Array, "b n h d"]:
    head_dim = q.shape[-1]
    mask = None if key_mask is None else key_mask[:, None, None, :]
    if _can_use_hpf_flash(head_dim, has_bias=attention_bias is not None):
        q_c, k_c, v_c, b_c = cast(q, k, v, attention_bias)
        return hpf_jax.biased_attention(q_c, k_c, v_c, b_c, mask, scale=head_dim**-0.5).astype(q.dtype)
    out = dot_product_attention(q * jnp.asarray(head_dim**-0.5, dtype=q.dtype), k, v, bias=attention_bias, mask=mask)
    return out.astype(q.dtype)


class EfficientSelfAttentionLayer(eqx.Module):
    """Multi-head self-attention with N-dim RoPE followed by QK RMSNorm (native ``(B, N, H, D)``)."""

    qkv: Linear
    proj: Linear
    q_norm: RMSNorm | None
    k_norm: RMSNorm | None
    pos_embedder: NDimRoPE | None
    num_heads: int = eqx.field(static=True)

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        *,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        qk_norm: bool = True,
        pos_embedder: NDimRoPE | None = None,
        key: PRNGKeyArray,
    ) -> None:
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        k1, k2 = jax.random.split(key)
        self.qkv = Linear(hidden_size, hidden_size * 3, key=k1, use_bias=qkv_bias)
        self.proj = Linear(hidden_size, hidden_size, key=k2, use_bias=proj_bias)
        self.q_norm = RMSNorm(head_dim) if qk_norm else None
        self.k_norm = RMSNorm(head_dim) if qk_norm else None
        self.pos_embedder = pos_embedder

    def __call__(
        self,
        x: Float[Array, "b n c"],
        *,
        pos: Float[Array, "b n a"] | None = None,
        rope: RopePair | None = None,
        attention_bias: Float[Array, "b h n n"] | None = None,
        local_window: tuple[int, int] | None = None,
        key_mask: Bool[Array, "b n"] | None = None,
    ) -> Float[Array, "b n c"]:
        b_sz, n_seq, c_dim = x.shape
        head_dim = c_dim // self.num_heads
        qkv = self.qkv(x).reshape(b_sz, n_seq, 3, self.num_heads, head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

        if self.pos_embedder is not None:
            if rope is None and pos is not None:
                rope = self.pos_embedder.rotation(pos)
            if rope is not None:
                q = self.pos_embedder.rotate(q, rope)
                k = self.pos_embedder.rotate(k, rope)

        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)

        if local_window is not None:
            out = local_attention(q, k, v, n_queries=local_window[0], n_keys=local_window[1], key_mask=key_mask)
        else:
            out = _global_attention(q, k, v, attention_bias=attention_bias, key_mask=key_mask)

        return self.proj(out.reshape(b_sz, n_seq, c_dim))


def _block_parts(
    cfg: TrunkConfig, *, key: PRNGKeyArray
) -> tuple[LayerNorm, EfficientSelfAttentionLayer, LayerNorm, SwiGLUFeedForward]:
    k1, k2 = jax.random.split(key)
    rope = (
        None if cfg.rope is None else NDimRoPE(cfg.rope.embed_dim, cfg.rope.num_heads, cfg.rope.num_axes, cfg.rope.base)
    )
    attn = EfficientSelfAttentionLayer(
        cfg.hidden_size,
        cfg.num_heads,
        qkv_bias=cfg.qkv_bias,
        proj_bias=cfg.proj_bias,
        qk_norm=cfg.qk_norm,
        pos_embedder=rope,
        key=k1,
    )
    mlp = SwiGLUFeedForward(
        cfg.hidden_size, int(cfg.hidden_size * cfg.mlp_ratio), multiple_of=cfg.multiple_of, bias=cfg.ffn_bias, key=k2
    )
    norm1 = LayerNorm(cfg.hidden_size, create_scale=False, create_offset=False, eps=1e-6)
    norm2 = LayerNorm(cfg.hidden_size, create_scale=False, create_offset=False, eps=1e-6)
    return norm1, attn, norm2, mlp


class DiTBlock(eqx.Module):
    """Transformer block with adaptive layer norm zero (adaLN-Zero) conditioning."""

    norm1: LayerNorm
    attn: EfficientSelfAttentionLayer
    norm2: LayerNorm
    mlp: SwiGLUFeedForward
    adaLN_modulation: AdaLNProjector  # noqa: N815  (checkpoint key)

    def __init__(self, cfg: TrunkConfig, *, key: PRNGKeyArray) -> None:
        k1, k2 = jax.random.split(key)
        self.norm1, self.attn, self.norm2, self.mlp = _block_parts(cfg, key=k1)
        self.adaLN_modulation = AdaLNProjector(cfg.hidden_size, key=k2)

    def __call__(
        self,
        latents: Float[Array, "b n c"],
        c: Float[Array, "b c"],
        *,
        pos: Float[Array, "b n a"] | None = None,
        rope: RopePair | None = None,
        attention_bias: Float[Array, "b h n n"] | None = None,
        local_window: tuple[int, int] | None = None,
        key_mask: Bool[Array, "b n"] | None = None,
    ) -> Float[Array, "b n c"]:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(self.adaLN_modulation(c), 6, axis=1)
        attn_out = self.attn(
            modulate(self.norm1(latents), shift_msa, scale_msa),
            pos=pos,
            rope=rope,
            attention_bias=attention_bias,
            local_window=local_window,
            key_mask=key_mask,
        )
        latents = latents + gate_msa[:, None, :] * attn_out
        return latents + gate_mlp[:, None, :] * self.mlp(modulate(self.norm2(latents), shift_mlp, scale_mlp))


class TransformerBlock(eqx.Module):
    """Pre-norm transformer block without conditioning."""

    norm1: LayerNorm
    attn: EfficientSelfAttentionLayer
    norm2: LayerNorm
    mlp: SwiGLUFeedForward

    def __init__(self, cfg: TrunkConfig, *, key: PRNGKeyArray) -> None:
        self.norm1, self.attn, self.norm2, self.mlp = _block_parts(cfg, key=key)

    def __call__(
        self,
        latents: Float[Array, "b n c"],
        *,
        pos: Float[Array, "b n a"] | None = None,
        rope: RopePair | None = None,
        attention_bias: Float[Array, "b h n n"] | None = None,
        local_window: tuple[int, int] | None = None,
        key_mask: Bool[Array, "b n"] | None = None,
    ) -> Float[Array, "b n c"]:
        latents = latents + self.attn(
            self.norm1(latents),
            pos=pos,
            rope=rope,
            attention_bias=attention_bias,
            local_window=local_window,
            key_mask=key_mask,
        )
        return latents + self.mlp(self.norm2(latents))


class HomogenTrunk(eqx.Module):
    """Stack of identical Transformer or DiT blocks, hoisting N-dim RoPE once per call."""

    blocks: tuple[DiTBlock | TransformerBlock, ...] | Stacked
    mask_n_queries: int | None = eqx.field(static=True)
    mask_n_keys: int | None = eqx.field(static=True)

    def __init__(self, cfg: TrunkConfig, *, key: PRNGKeyArray) -> None:
        self.mask_n_queries = cfg.mask_n_queries
        self.mask_n_keys = cfg.mask_n_keys
        cls = DiTBlock if cfg.is_dit else TransformerBlock
        self.blocks = tuple(cls(cfg, key=k) for k in jax.random.split(key, cfg.depth))

    def rope_for(self, pos: Float[Array, "b n a"]) -> RopePair | None:
        """Compute ``(cos, sin)`` once using the trunk's shared ``NDimRoPE``."""
        if isinstance(self.blocks, Stacked):
            first = eqx.combine(jax.tree.map(lambda a: a[0], self.blocks.params), self.blocks.static)
            embedder = first.attn.pos_embedder
        else:
            embedder = self.blocks[0].attn.pos_embedder if self.blocks else None
        return None if embedder is None else embedder.rotation(pos)

    def __call__(
        self,
        latents: Float[Array, "b n c"],
        *,
        c: Float[Array, "b c"] | None = None,
        pos: Float[Array, "b n a"] | None = None,
        rope: RopePair | None = None,
        attention_bias: Float[Array, "b h n n"] | None = None,
        key_mask: Bool[Array, "b n"] | None = None,
        remat: bool = False,
    ) -> Float[Array, "b n c"]:
        local_window = (
            (
                latents.shape[1] if self.mask_n_queries is None else self.mask_n_queries,
                latents.shape[1] if self.mask_n_keys is None else self.mask_n_keys,
            )
            if (self.mask_n_queries is not None or self.mask_n_keys is not None)
            else None
        )
        if rope is None and pos is not None:
            rope = self.rope_for(pos)

        def apply(block: DiTBlock | TransformerBlock, x: Float[Array, "b n c"]) -> Float[Array, "b n c"]:
            if isinstance(block, DiTBlock):
                assert c is not None
                return block(
                    x, c, rope=rope, attention_bias=attention_bias, local_window=local_window, key_mask=key_mask
                )
            return block(x, rope=rope, attention_bias=attention_bias, local_window=local_window, key_mask=key_mask)

        if isinstance(self.blocks, Stacked):
            return scan_blocks(self.blocks, latents, apply, what="HomogenTrunk", remat=remat)
        for block in self.blocks:
            latents = jax.checkpoint(lambda x, b=block: apply(b, x))(latents) if remat else apply(block, latents)
        return latents


class AdaLNOutputModule(eqx.Module):
    """Final adaLN-modulated projection from atom latents to 3-D velocity."""

    norm_final: LayerNorm
    linear: Linear
    adaLN_modulation: tuple[eqx.nn.Lambda, Linear]  # noqa: N815  (checkpoint key)

    def __init__(self, hidden_size: int, out_channels: int, c_dim: int, *, key: PRNGKeyArray) -> None:
        k1, k2 = jax.random.split(key)
        self.norm_final = LayerNorm(hidden_size, create_scale=False, create_offset=False, eps=1e-6)
        self.linear = Linear(hidden_size, out_channels, key=k1, use_bias=True)
        self.adaLN_modulation = (
            eqx.nn.Lambda(jax.nn.silu),
            Linear(c_dim, 2 * hidden_size, key=k2, use_bias=True),
        )

    def __call__(self, x: Float[Array, "b n c"], c: Float[Array, "b c_dim"]) -> Float[Array, "b n out_channels"]:
        shift, scale = jnp.split(self.adaLN_modulation[1](self.adaLN_modulation[0](c)), 2, axis=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))
