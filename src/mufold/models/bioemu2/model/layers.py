from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from mufold.nn.attention import dot_product_attention
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype
from mufold.nn.transition import Transition as Transition


def sequential(layers: Sequence[Callable], x: Array) -> Array:
    for layer in layers:
        x = layer(x)
    return x


def norm_linear(c_in: int, c_out: int, key: Array, *, bias: bool = False) -> list[Any]:
    return [LayerNorm(c_in), Linear(c_in, c_out, key=key, use_bias=bias)]


def conditioning(c_in: int, c_out: int, key: Array) -> list[Any]:
    return [LayerNorm(c_in), eqx.nn.Lambda(jax.nn.silu), Linear(c_in, c_out, key=key)]


def ada_ln(x: Array, alpha: Array, beta: Array) -> Array:
    mean = x.mean(-1, keepdims=True)
    centered = x - mean
    return centered * jax.lax.rsqrt(jnp.mean(centered**2, axis=-1, keepdims=True) + 1e-5) * (1 + alpha) + beta


class FourierEmbedding(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    proj: Linear

    def __init__(self, dim: int, *, key: Array) -> None:
        self.proj = Linear(1, dim, key=key)

    def __call__(self, times: Array) -> Array:
        return jnp.cos(2 * jnp.pi * self.proj(jnp.asarray(times)[..., None]))


class MultiExponentialTimeEmbedding(eqx.Module):
    taus: Array

    def __init__(self, dim: int) -> None:
        self.taus = jnp.logspace(0, 9, dim)

    def __call__(self, times: Array) -> Array:
        return jnp.exp(-jnp.asarray(times)[..., None] / self.taus)


class DampedHarmonicTimeEmbedding(eqx.Module):
    taus: Array
    quality_factors: Array

    def __init__(self, num_timescales: int) -> None:
        self.taus = jnp.logspace(0, 9, num_timescales)
        self.quality_factors = jnp.asarray([0.25, 0.5, 1.0, 2.0])

    def __call__(self, times: Array) -> Array:
        scaled = jnp.asarray(times)[..., None] / self.taus
        envelope = jnp.exp(-scaled)
        phase = 2 * jnp.pi * scaled[..., :, None] * self.quality_factors
        shape = (*scaled.shape[:-1], -1)
        return jnp.concatenate(
            [
                envelope,
                (envelope[..., None] * jnp.sin(phase)).reshape(shape),
                (envelope[..., None] * jnp.cos(phase)).reshape(shape),
            ],
            -1,
        )


class FusedRelativePositionEncoder(eqx.Module):
    embed_rel_pos: Embedding
    embed_rel_token: Embedding
    embed_same_entity: Linear
    embed_rel_chain: Embedding
    r_max: int = eqx.field(static=True)
    s_max: int = eqx.field(static=True)

    def __init__(self, token_z: int, *, key: Array, r_max: int = 32, s_max: int = 2) -> None:
        keys = jax.random.split(key, 4)
        self.r_max, self.s_max = r_max, s_max
        self.embed_rel_pos = Embedding(2 * r_max + 2, token_z, key=keys[0])
        self.embed_rel_token = Embedding(2 * r_max + 2, token_z, key=keys[1])
        self.embed_same_entity = Linear(1, token_z, key=keys[2], use_bias=False)
        self.embed_rel_chain = Embedding(2 * s_max + 2, token_z, key=keys[3])

    def __call__(self, feats: dict[str, Array]) -> Array:
        asym, entity, res, sym = (feats[k] for k in ("asym_id", "entity_id", "residue_index", "sym_id"))
        same_chain = asym[:, None] == asym[None, :]
        same_entity = entity[:, None] == entity[None, :]
        same_res = res[:, None] == res[None, :]

        def diff(x: Array, m: int) -> Array:
            return jnp.clip(x[:, None] - x[None, :] + m, 0, 2 * m)

        token = jnp.arange(len(asym))
        pos = jnp.where(same_chain, diff(res, self.r_max), 2 * self.r_max + 1)
        tok = jnp.where(same_chain & same_res, diff(token, self.r_max), 2 * self.r_max + 1)
        chain = jnp.where(same_entity, diff(sym, self.s_max), 2 * self.s_max + 1)
        return (
            self.embed_rel_pos(pos)
            + self.embed_rel_token(tok)
            + self.embed_same_entity(same_entity[..., None].astype(jnp.float32))
            + self.embed_rel_chain(chain)
        )


def window_indices(n: int, w: int, h: int) -> tuple[Array, Array]:
    idx = jnp.arange(n // w)[:, None] * w + jnp.arange(h)[None] - (h - w) // 2
    return jnp.clip(idx, 0, n - 1), (idx >= 0) & (idx < n)


def window_keys(x: Array, w: int, h: int, *, fill: float | int = 0) -> Array:
    idx, valid = window_indices(len(x), w, h)
    return jnp.where(valid[(...,) + (None,) * (x.ndim - 1)], x[idx], fill)


def broadcast_tokens(x: Array, ids: Array, mask: Array) -> Array:
    return jnp.where(mask[:, None], x[jnp.maximum(ids, 0)], 0)


def broadcast_projection(project: Callable[[Array], Array], x: Array, ids: Array, mask: Array) -> Array:
    """Project token conditioning before gathering repeated copies at atoms."""
    projected = project(jnp.pad(x, ((0, 1), (0, 0))))
    return projected[jnp.where(mask, jnp.maximum(ids, 0), len(x))]


def gather_centers(x: Array, ids: Array, mask: Array) -> Array:
    return jnp.where(mask[:, None], x[jnp.maximum(ids, 0)], 0)


class AttentionPairBias(eqx.Module):
    norm_s: LayerNorm | None
    proj_qkv: Linear
    proj_q_bias: Array
    proj_g: Linear
    norm_z: LayerNorm
    proj_z: Linear
    proj_o: Linear
    num_heads: int = eqx.field(static=True)
    window: tuple[int, int] | None = eqx.field(static=True)

    def __init__(
        self,
        c_s: int,
        c_z: int,
        num_heads: int,
        *,
        key: Array,
        initial_norm: bool = False,
        window: tuple[int, int] | None = None,
    ) -> None:
        keys = jax.random.split(key, 4)
        self.norm_s = LayerNorm(c_s) if initial_norm else None
        self.proj_qkv = Linear(c_s, 3 * c_s, key=keys[0], use_bias=False)
        self.proj_q_bias = jnp.zeros(c_s)
        self.proj_g = Linear(c_s, c_s, key=keys[1], use_bias=False)
        self.norm_z = LayerNorm(c_z, create_offset=False)
        self.proj_z = Linear(c_z, num_heads, key=keys[2], use_bias=False)
        self.proj_o = Linear(c_s, c_s, key=keys[3], use_bias=False)
        self.num_heads, self.window = num_heads, window

    def compute_pair_bias(self, z: Array) -> Array:
        return jnp.moveaxis(self.proj_z(self.norm_z(z)), -1, 0 if self.window is None else 1)

    def __call__(self, s: Array, z: Array, mask: Array, *, pair_bias: Array | None = None) -> Array:
        s = s if self.norm_s is None else self.norm_s(s)
        n, c = s.shape
        q, k, v = jnp.split(self.proj_qkv(s), 3, axis=-1)
        q = q + self.proj_q_bias
        heads, d = self.num_heads, c // self.num_heads
        use_fused = compute_dtype() in (jnp.bfloat16, jnp.float16) and jax.config.jax_default_matmul_precision is None
        if self.window is None:
            q, k, v = (x.reshape(n, heads, d) for x in (q, k, v))
            bias = self.compute_pair_bias(z) if pair_bias is None else pair_bias
            if use_fused:
                k = jnp.where(mask[:, None, None], k, 0.0)
                v = jnp.where(mask[:, None, None], v, 0.0)
                attn_bias = bias.astype(jnp.float32) if bias.dtype == jnp.float16 else bias
                masked_bias = jnp.where(mask[None, None, :], attn_bias, -1e6)
                out = dot_product_attention(q * d**-0.5, k, v, bias=masked_bias).reshape(n, c)
            else:
                attn = jnp.einsum("ihd,jhd->hij", q, k) / d**0.5
                logits = jnp.where(mask[None, None, :], (attn + bias).astype(jnp.float32), -1e6)
                weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
                out = jnp.einsum("hij,jhd->ihd", weights, v).reshape(n, c)
        else:
            w, h = self.window
            q = q.reshape(n // w, w, heads, d)
            k, v = (window_keys(x, w, h).reshape(n // w, h, heads, d) for x in (k, v))
            bias = self.compute_pair_bias(z) if pair_bias is None else pair_bias
            valid = window_keys(mask, w, h)
            if use_fused:
                k = jnp.where(valid[:, :, None, None], k, 0.0)
                v = jnp.where(valid[:, :, None, None], v, 0.0)
                attn_bias = bias.astype(jnp.float32) if bias.dtype == jnp.float16 else bias
                masked_bias = jnp.where(valid[:, None, None, :], attn_bias, -1e6)
                out = dot_product_attention(q * d**-0.5, k, v, bias=masked_bias).reshape(n, c)
            else:
                attn = jnp.einsum("wihd,wjhd->whij", q, k) / d**0.5
                logits = jnp.where(valid[:, None, None, :], (attn + bias).astype(jnp.float32), -1e6)
                weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
                out = jnp.einsum("whij,wjhd->wihd", weights, v).reshape(n, c)
        return self.proj_o(jax.nn.sigmoid(self.proj_g(s)) * out)


class AttentionLayer(eqx.Module):
    pair_bias_attn: AttentionPairBias

    def __init__(
        self, dim: int, dim_pairwise: int, heads: int, *, key: Array, window: tuple[int, int] | None = None
    ) -> None:
        self.pair_bias_attn = AttentionPairBias(dim, dim_pairwise, heads, key=key, window=window)

    def compute_pair_bias(self, pairs: Array) -> Array:
        return self.pair_bias_attn.compute_pair_bias(pairs)

    def __call__(self, x: Array, pairs: Array, mask: Array, *, pair_bias: Array | None = None) -> Array:
        return self.pair_bias_attn(x, pairs, mask, pair_bias=pair_bias)


class SlidingWindowAttentionLayer(eqx.Module):
    attention_layer: AttentionLayer

    def __init__(self, dim: int, dim_pairwise: int, heads: int, window: tuple[int, int], *, key: Array) -> None:
        self.attention_layer = AttentionLayer(dim, dim_pairwise, heads, key=key, window=window)

    def compute_pair_bias(self, pairs: Array) -> Array:
        return self.attention_layer.compute_pair_bias(pairs)

    def __call__(self, x: Array, pairs: Array, mask: Array, *, pair_bias: Array | None = None) -> Array:
        return self.attention_layer(x, pairs, mask, pair_bias=pair_bias)


class ConditionedTransformerLayer(eqx.Module):
    cond: list[Any]
    attention: AttentionLayer | SlidingWindowAttentionLayer
    transition: Transition

    def __init__(
        self,
        dim: int,
        dim_pairwise: int,
        dim_cond: int,
        heads: int,
        transition_hidden: int,
        *,
        key: Array,
        window: tuple[int, int] | None = None,
    ) -> None:
        keys = jax.random.split(key, 3)
        self.cond = conditioning(dim_cond, 6 * dim, keys[0])
        self.attention = (
            AttentionLayer(dim, dim_pairwise, heads, key=keys[1])
            if window is None
            else SlidingWindowAttentionLayer(dim, dim_pairwise, heads, window, key=keys[1])
        )
        self.transition = Transition(dim, transition_hidden, key=keys[2], use_norm=False)

    def compute_pair_bias(self, pairs: Array) -> Array:
        return self.attention.compute_pair_bias(pairs)

    def compute_modulation(self, c: Array) -> Array:
        return sequential(self.cond, c)

    def __call__(
        self,
        x: Array,
        pairs: Array,
        c: Array,
        mask: Array,
        *,
        lns_scale: Array | float = 1.0,
        pair_bias: Array | None = None,
        modulation: Array | None = None,
    ) -> Array:
        aa, ab, ag, ma, mb, mg = jnp.split(self.compute_modulation(c) if modulation is None else modulation, 6, axis=-1)
        x = x + ag * self.attention(lns_scale * ada_ln(x, aa, ab), pairs, mask, pair_bias=pair_bias)
        return x + mg * self.transition(lns_scale * ada_ln(x, ma, mb))


class ConditionedSlidingWindowTransformerLayer(eqx.Module):
    transformer_layer: ConditionedTransformerLayer

    def __init__(
        self,
        dim: int,
        dim_pairwise: int,
        dim_cond: int,
        heads: int,
        transition_hidden: int,
        window: tuple[int, int],
        *,
        key: Array,
    ) -> None:
        self.transformer_layer = ConditionedTransformerLayer(
            dim,
            dim_pairwise,
            dim_cond,
            heads,
            transition_hidden,
            key=key,
            window=window,
        )

    def compute_pair_bias(self, pairs: Array) -> Array:
        return self.transformer_layer.compute_pair_bias(pairs)

    def compute_modulation(self, c: Array) -> Array:
        return self.transformer_layer.compute_modulation(c)

    def __call__(
        self,
        x: Array,
        pairs: Array,
        c: Array,
        mask: Array,
        *,
        lns_scale: Array | float = 1.0,
        pair_bias: Array | None = None,
        modulation: Array | None = None,
    ) -> Array:
        return self.transformer_layer(
            x, pairs, c, mask, lns_scale=lns_scale, pair_bias=pair_bias, modulation=modulation
        )
