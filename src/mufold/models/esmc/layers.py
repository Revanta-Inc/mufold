import math
from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, PRNGKeyArray

from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype
from mufold.nn.scan import Stacked, stack_blocks
from mufold.nn.triangle import layer_norm

from .config import esmc_intermediate_size


class EsmcLayerNormLinear(eqx.Module):
    layer_norm_weight: Array
    layer_norm_bias: Array
    weight: Array

    def __init__(self, d_model: int, out_features: int, *, key: PRNGKeyArray) -> None:
        self.layer_norm_weight = jnp.ones(d_model)
        self.layer_norm_bias = jnp.zeros(d_model)
        self.weight = Linear(d_model, out_features, key=key, use_bias=False).weight

    def __call__(self, x: Array) -> Array:
        x = layer_norm(x, self.layer_norm_weight, self.layer_norm_bias)
        return jnp.matmul(*cast(x, self.weight.T))


class EsmcLayerNormMLP(eqx.Module):
    layer_norm_weight: Array
    layer_norm_bias: Array
    fc1_weight: Array
    fc2_weight: Array

    def __init__(self, d_model: int, intermediate_size: int, *, key: PRNGKeyArray) -> None:
        key1, key2 = jax.random.split(key)
        self.layer_norm_weight = jnp.ones(d_model)
        self.layer_norm_bias = jnp.zeros(d_model)
        self.fc1_weight = Linear(d_model, 2 * intermediate_size, key=key1, use_bias=False).weight
        self.fc2_weight = Linear(intermediate_size, d_model, key=key2, use_bias=False).weight

    def __call__(self, x: Array) -> Array:
        x = layer_norm(x, self.layer_norm_weight, self.layer_norm_bias)
        gate, value = jnp.split(jnp.matmul(*cast(x, self.fc1_weight.T)), 2, axis=-1)
        return jnp.matmul(*cast(jax.nn.silu(gate) * value, self.fc2_weight.T))


class EsmcRotaryEmbedding(eqx.Module):
    dim: int = eqx.field(static=True)
    base: float = eqx.field(static=True)

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        if dim % 2:
            raise ValueError("Rotary dimension must be even")
        self.dim, self.base = dim, base

    def cos_sin(
        self, seq_len: int, dtype: Any, *, seqlen_offset: int = 0, position_ids: Array | None = None
    ) -> tuple[Array, Array]:
        inv_freq = 1.0 / (self.base ** (jnp.arange(0, self.dim, 2, dtype=jnp.float32) / self.dim))
        if position_ids is None:
            positions = jnp.arange(seq_len, dtype=jnp.float32) + seqlen_offset
        else:
            if seqlen_offset:
                raise ValueError("pass either position_ids or seqlen_offset, not both")
            if position_ids.shape != (seq_len,):
                raise ValueError("position_ids must match [length]")
            positions = position_ids.astype(jnp.float32)
        angles = positions[:, None] * inv_freq
        return jnp.cos(angles)[None, :, None, :].astype(dtype), jnp.sin(angles)[None, :, None, :].astype(dtype)

    def __call__(
        self,
        q: Array,
        k: Array,
        *,
        seqlen_offset: int = 0,
        cos_sin: tuple[Array, Array] | None = None,
    ) -> tuple[Array, Array]:
        cos, sin = self.cos_sin(q.shape[1], q.dtype, seqlen_offset=seqlen_offset) if cos_sin is None else cos_sin

        def rotate(x: Array) -> Array:
            first, second = jnp.split(x, 2, axis=-1)
            return jnp.concatenate((first * cos - second * sin, second * cos + first * sin), -1)

        return rotate(q), rotate(k)


def _any_valid(seq_id: Array) -> Array:
    return jnp.swapaxes(jnp.any(seq_id, axis=-1), -1, -2)[..., None]


class EsmcMultiHeadAttention(eqx.Module):
    layernorm_qkv: EsmcLayerNormLinear
    out_proj: Linear
    q_ln: LayerNorm
    k_ln: LayerNorm
    rotary: EsmcRotaryEmbedding
    n_heads: int = eqx.field(static=True)

    def __init__(self, d_model: int, n_heads: int, *, key: PRNGKeyArray) -> None:
        key1, key2 = jax.random.split(key)
        self.layernorm_qkv = EsmcLayerNormLinear(d_model, 3 * d_model, key=key1)
        self.out_proj = Linear(d_model, d_model, key=key2, use_bias=False)
        # Q/K normalization is over the full model width, before splitting heads.
        self.q_ln = LayerNorm(d_model, create_offset=False)
        self.k_ln = LayerNorm(d_model, create_offset=False)
        self.rotary = EsmcRotaryEmbedding(d_model // n_heads)
        self.n_heads = n_heads

    def __call__(
        self,
        x: Array,
        seq_id: Array | None = None,
        *,
        output_attentions: bool = False,
        any_valid: Array | None = None,
        attn_bias: Array | None = None,
        rotary_cos_sin: tuple[Array, Array] | None = None,
    ) -> tuple[Array, Array | None]:
        q, k, v = jnp.split(self.layernorm_qkv(x), 3, axis=-1)
        shape = (*x.shape[:2], self.n_heads, x.shape[-1] // self.n_heads)
        q, k = self.rotary(self.q_ln(q).reshape(shape), self.k_ln(k).reshape(shape), cos_sin=rotary_cos_sin)
        v = v.reshape(shape)
        if not output_attentions:
            bias = attn_bias
            mask = None if bias is not None else seq_id
            if bias is None and seq_id is not None and seq_id.ndim == 4 and seq_id.shape[-2] > 1:
                bias = hpf_jax.prepare_attention_bias(jnp.zeros(seq_id.shape, dtype=q.dtype), seq_id, neg_inf=-1e9)
                mask = None
            context = hpf_jax.biased_attention(q, k, v, bias, mask, scale=shape[-1] ** -0.5).astype(v.dtype)
            if seq_id is not None:
                valid = _any_valid(seq_id) if any_valid is None else any_valid
                context = jnp.where(valid, context, jnp.zeros((), context.dtype))
            return self.out_proj(context.reshape(x.shape)), None
        scores = jnp.einsum("blhd,bshd->bhls", q, k) * shape[-1] ** -0.5
        if seq_id is not None:
            scores = jnp.where(seq_id, scores, -jnp.inf)
        probabilities = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(v.dtype)
        context_heads = jnp.einsum("bhls,bshd->blhd", probabilities, v)
        return self.out_proj(context_heads.reshape(x.shape)), probabilities


class EsmcUnifiedTransformerBlock(eqx.Module):
    attn: EsmcMultiHeadAttention
    ffn: EsmcLayerNormMLP
    residue_scaling_factor: float = eqx.field(static=True)

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        key: PRNGKeyArray,
        residue_scaling_factor: float = 1.0,
    ) -> None:
        key1, key2 = jax.random.split(key)
        self.attn = EsmcMultiHeadAttention(d_model, n_heads, key=key1)
        self.ffn = EsmcLayerNormMLP(d_model, esmc_intermediate_size(d_model), key=key2)
        self.residue_scaling_factor = residue_scaling_factor

    def __call__(
        self,
        x: Array,
        seq_id: Array | None = None,
        *,
        output_attentions: bool = False,
        any_valid: Array | None = None,
        attn_bias: Array | None = None,
        rotary_cos_sin: tuple[Array, Array] | None = None,
    ) -> tuple[Array, Array | None]:
        update, attention = self.attn(
            x,
            seq_id,
            output_attentions=output_attentions,
            any_valid=any_valid,
            attn_bias=attn_bias,
            rotary_cos_sin=rotary_cos_sin,
        )
        x = x + update / self.residue_scaling_factor
        x = x + self.ffn(x) / self.residue_scaling_factor
        return x, attention


class EsmcTransformerStack(eqx.Module):
    """The blocks and the final norm."""

    blocks: tuple[EsmcUnifiedTransformerBlock, ...] | Stacked
    norm: LayerNorm

    def __init__(self, d_model: int, n_heads: int, n_layers: int, *, key: PRNGKeyArray) -> None:
        self.blocks = tuple(
            EsmcUnifiedTransformerBlock(d_model, n_heads, residue_scaling_factor=math.sqrt(n_layers / 36), key=k)
            for k in jax.random.split(key, n_layers)
        )
        self.norm = LayerNorm(d_model, create_offset=False)

    def prestacked(self) -> "EsmcTransformerStack":
        """The blocks held as one stacked parameter view, for the scanned forward (a no-op if they already are)."""
        if isinstance(self.blocks, Stacked):
            return self
        return eqx.tree_at(lambda s: s.blocks, self, Stacked(*stack_blocks(self.blocks, "ESM-C")))

    def __call__(
        self,
        x: Array,
        sequence_id: Array | None = None,
        *,
        layers_to_collect: Sequence[int] = (),
        output_attentions: bool = False,
        remat: bool = False,
        position_ids: Array | None = None,
    ) -> tuple[Array, Array, tuple[Array, ...], tuple[Array, ...]]:
        if (dtype := compute_dtype()) is not None:
            # Start the residual stream in the dtype produced by adding a projected update.
            x = x.astype(jnp.result_type(x.dtype, dtype))
        attn_bias = any_valid = rotary_cos_sin = None
        if self.blocks:
            first_attn = self.blocks.static.attn if isinstance(self.blocks, Stacked) else self.blocks[0].attn
            attn_dtype = compute_dtype() or x.dtype
            rotary_cos_sin = first_attn.rotary.cos_sin(x.shape[1], attn_dtype, position_ids=position_ids)
            if sequence_id is not None and not output_attentions:
                any_valid = _any_valid(sequence_id)
                if sequence_id.ndim == 4 and sequence_id.shape[-2] > 1:
                    attn_bias = hpf_jax.prepare_attention_bias(
                        jnp.zeros(sequence_id.shape, dtype=attn_dtype), sequence_id, neg_inf=-1e9
                    )
        if isinstance(self.blocks, Stacked):
            return self._scanned(
                self.blocks,
                x,
                sequence_id,
                layers_to_collect,
                output_attentions,
                remat,
                any_valid=any_valid,
                attn_bias=attn_bias,
                rotary_cos_sin=rotary_cos_sin,
            )
        states, attentions = [], []
        for i, block in enumerate(self.blocks):
            if i in layers_to_collect:
                states.append(x)
            apply = eqx.filter_checkpoint(block) if remat else block
            x, attn = apply(
                x,
                sequence_id,
                output_attentions=output_attentions,
                any_valid=any_valid,
                attn_bias=attn_bias,
                rotary_cos_sin=rotary_cos_sin,
            )
            if attn is not None:
                attentions.append(attn)
        prenorm = x
        x = self.norm(x)
        if len(self.blocks) in layers_to_collect:
            states.append(x)
        return x, prenorm, tuple(states), tuple(attentions)

    def _scanned(
        self,
        blocks: Stacked,
        x: Array,
        sequence_id: Array | None,
        layers_to_collect: Sequence[int],
        output_attentions: bool,
        remat: bool,
        *,
        any_valid: Array | None,
        attn_bias: Array | None,
        rotary_cos_sin: tuple[Array, Array] | None,
    ) -> tuple[Array, Array, tuple[Array, ...], tuple[Array, ...]]:
        n_layers = len(blocks)
        collect = sorted(i for i in set(layers_to_collect) if i < n_layers)

        def step(carry: Array, params: EsmcUnifiedTransformerBlock) -> tuple[Array, tuple[Array | None, Array | None]]:
            out, attn = eqx.combine(params, blocks.static)(
                carry,
                sequence_id,
                output_attentions=output_attentions,
                any_valid=any_valid,
                attn_bias=attn_bias,
                rotary_cos_sin=rotary_cos_sin,
            )
            return out, (carry if collect else None, attn)

        prenorm, (inputs, attentions) = jax.lax.scan(jax.checkpoint(step) if remat else step, x, blocks.params)
        out = self.norm(prenorm)
        states = [] if inputs is None else [inputs[i] for i in collect]
        if n_layers in layers_to_collect:
            states.append(out)
        return out, prenorm, tuple(states), () if attentions is None else tuple(attentions)


class ExactGELU(eqx.Module):
    def __call__(self, x: Array) -> Array:
        return jax.nn.gelu(x, approximate=False)
