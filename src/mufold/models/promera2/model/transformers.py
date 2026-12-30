"""Promera-2's diffusion transformers: pair-biased attention with 3D RoPE, run through the fused DT kernels."""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera2.model.rope import Rope, hpf_apply_3d_rope
from mufold.nn.atoms import single_to_keys
from mufold.nn.attention import AttentionPairBias, project_pair_bias
from mufold.nn.diffusion_transformer import (
    FOLDED_CONDITION_BYTES,
    AdaLN,
    FoldedConditioning,
    _gate,
    hpf_dt_post_attn_ffn_0,
    hpf_dt_pre_attn,
    run_dt_attention,
)
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm, layer_norm
from mufold.nn.precision import compute_dtype
from mufold.nn.scan import Stacked, stack_blocks

__all__ = ["AtomTransformer", "Conditions", "DiffusionTransformer", "DiffusionTransformerLayer"]

# (scale, shift, gate) logits of the attention, then of the transition, each `[depth, ..., c]`.
type Conditions = tuple[Array, Array, Array, Array, Array, Array]


class PackedAdaLN(eqx.Module):
    """`AdaLN` parameters with scale and shift packed in `s_affine`."""

    s_norm: LayerNorm
    s_affine: Linear
    s_scale_bias: Array

    def __init__(self, dim: int, dim_single_cond: int, *, key: PRNGKeyArray) -> None:
        self.s_norm = LayerNorm(dim_single_cond, create_offset=False)
        self.s_affine = linear(dim_single_cond, 2 * dim, key)
        self.s_scale_bias = jnp.zeros((dim,), jnp.float32)


class PackedAttention(eqx.Module):
    """`AttentionPairBias` parameters with queries, keys, values and gates packed in `proj_qkvg`."""

    proj_qkvg: Linear
    proj_q_bias: Array
    proj_z: list  # [LayerNorm, LinearNoBias]
    proj_o: Linear
    num_heads: int = eqx.field(static=True)

    def __init__(self, c_s: int, c_z: int, num_heads: int, *, key: PRNGKeyArray) -> None:
        k_qkvg, k_z, k_o = jax.random.split(key, 3)
        self.proj_qkvg = linear(c_s, 4 * c_s, k_qkvg)
        self.proj_q_bias = jnp.zeros((c_s,), jnp.float32)
        self.proj_z = [LayerNorm(c_z), linear(c_z, num_heads, k_z)]
        self.proj_o = linear(c_s, c_s, k_o, init="final")
        self.num_heads = num_heads

    def pair_bias(self, z: Float[Array, "... q k c"]) -> Float[Array, "... h q k"]:
        return project_pair_bias(z, self.proj_z[0], self.proj_z[1], heads_first=True)


class ConditionedTransition(eqx.Module):
    """SwiGLU transition parameters: `input_projection` in packed checkpoints, `swish_gate.0` otherwise."""

    adaln: AdaLN | PackedAdaLN
    input_projection: Linear | None
    swish_gate: list[Linear] | None
    b_to_a: Linear
    output_projection: list[Linear]

    def __init__(self, dim: int, dim_single_cond: int, *, packed: bool, key: PRNGKeyArray) -> None:
        k_adaln, k_in, k_out, k_gate = jax.random.split(key, 4)
        self.adaln = (PackedAdaLN if packed else AdaLN)(dim, dim_single_cond, key=k_adaln)
        up = linear(dim, 4 * dim, k_in)
        self.input_projection, self.swish_gate = (up, None) if packed else (None, [up])
        self.b_to_a = linear(2 * dim, dim, k_out)
        self.output_projection = [_gate(dim_single_cond, dim, k_gate)]


class DiffusionTransformerLayer(eqx.Module):
    """The parameters of one block. `DiffusionTransformer` runs them, stacked."""

    adaln: AdaLN | PackedAdaLN
    pair_bias_attn: AttentionPairBias | PackedAttention
    # The checkpoint stores this gate under both names.
    output_projection_linear: Linear
    output_projection: list[Linear]
    transition: ConditionedTransition
    fp32_conditions: bool = eqx.field(static=True)

    def __init__(
        self,
        heads: int,
        dim: int,
        dim_single_cond: int,
        dim_pairwise: int,
        *,
        packed: bool,
        fp32_conditions: bool,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        if packed:
            self.adaln = PackedAdaLN(dim, dim_single_cond, key=k1)
            self.pair_bias_attn = PackedAttention(dim, dim_pairwise, heads, key=k2)
        else:
            self.adaln = AdaLN(dim, dim_single_cond, key=k1)
            self.pair_bias_attn = AttentionPairBias(dim, dim_pairwise, heads, initial_norm=False, key=k2)
        self.output_projection_linear = _gate(dim_single_cond, dim, k3)
        self.output_projection = [self.output_projection_linear]
        self.transition = ConditionedTransition(dim, dim_single_cond, packed=packed, key=k4)
        self.fp32_conditions = fp32_conditions

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        if not self.fp32_conditions:
            return ()
        return (
            self.adaln,
            self.pair_bias_attn.proj_z,
            self.output_projection_linear,
            self.output_projection,
            self.transition.adaln,
            self.transition.output_projection,
        )


def _fold_adaln(adaln: AdaLN | PackedAdaLN) -> tuple[Array, Array]:
    """Stacked `(scale, shift)` projections with the `s_norm` scale folded in, and their bias."""
    if isinstance(adaln, PackedAdaLN):
        weight, bias = adaln.s_affine.weight, adaln.s_scale_bias
    else:
        weight, bias = jnp.concatenate((adaln.s_scale.weight, adaln.s_bias.weight), axis=1), adaln.s_scale.bias
    assert adaln.s_norm.weight is not None
    assert bias is not None
    return weight * adaln.s_norm.weight[:, None, :], jnp.concatenate((bias, jnp.zeros_like(bias)), axis=1)


def _fold_conditioning(layers: DiffusionTransformerLayer) -> FoldedConditioning:
    modulation, modulation_bias = zip(_fold_adaln(layers.adaln), _fold_adaln(layers.transition.adaln), strict=True)
    gates = (layers.output_projection[0], layers.transition.output_projection[0])
    gate_bias = [g.bias for g in gates if g.bias is not None]
    parts = (modulation, modulation_bias, [g.weight for g in gates], gate_bias)
    return FoldedConditioning(*(jnp.concatenate(p, axis=1).astype(jnp.float32) for p in parts))


def _kernel_weights(layers: DiffusionTransformerLayer) -> tuple[Array, ...]:
    """Stacked `(wqkvg, q_bias, wo, wup, wdn)` for `hpf_dt_pre_attn` and `hpf_dt_post_attn_ffn_0`."""
    attn, transition = layers.pair_bias_attn, layers.transition
    if isinstance(attn, PackedAttention):
        wqkvg, q_bias = attn.proj_qkvg.weight, attn.proj_q_bias
    else:
        wqkvg = jnp.concatenate([p.weight for p in (attn.proj_q, attn.proj_k, attn.proj_v, attn.proj_g)], axis=1)
        q_bias = attn.proj_q.bias
    up = transition.input_projection if transition.swish_gate is None else transition.swish_gate[0]
    assert q_bias is not None
    assert up is not None
    # Checkpoints store [value, gate]. The kernel takes [gate, value].
    value, gate = jnp.split(up.weight, 2, axis=1)
    weights = (wqkvg, q_bias, attn.proj_o.weight, jnp.concatenate((gate, value), axis=1), transition.b_to_a.weight)
    dtype = compute_dtype() or wqkvg.dtype
    return tuple(w.astype(dtype) for w in weights)


class DiffusionTransformer(eqx.Module):
    """Stack of `DiffusionTransformerLayer` blocks run as one `lax.scan`."""

    layers: list[DiffusionTransformerLayer] | Stacked
    num_heads: int = eqx.field(static=True)

    def __init__(
        self,
        depth: int,
        heads: int,
        dim: int,
        dim_single_cond: int,
        dim_pairwise: int,
        *,
        packed: bool = False,
        fp32_conditions: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        self.layers = [
            DiffusionTransformerLayer(
                heads, dim, dim_single_cond, dim_pairwise, packed=packed, fp32_conditions=fp32_conditions, key=k
            )
            for k in jax.random.split(key, depth)
        ]
        self.num_heads = heads

    def _stacked(self) -> Stacked:
        return Stacked(*stack_blocks(self.layers, "transformer"))

    def pair_biases(self, z: Float[Array, "... q k c"]) -> Float[Array, "depth ... h q k"]:
        return self._stacked().map(lambda layer: layer.pair_bias_attn.pair_bias(z))

    def conditions(self, s: Array) -> Conditions:
        """Every layer's conditioning on a fixed `s`, for `__call__` to reuse across diffusion steps."""
        layers = self._stacked()
        folded = _fold_conditioning(eqx.combine(layers.params, layers.static))
        return folded.project_stacked(s, layer_norm(s, None, None), apply_sigmoid=False)

    def __call__(
        self,
        a: Array,
        s: Array | None,
        biases: Array,
        rope: Rope,
        conditions: Conditions | None = None,
        *,
        atom_mask: Float[Array, " N"] | None = None,
        atom_window: tuple[int, int] | None = None,
    ) -> Array:
        """`conditions` replaces `s`. With an `atom_window`, `a` is `[S, K, W, D]` and `rope` covers the `K * W` atoms.
        Without one, `biases` must include the mask.
        """
        stacked = self._stacked()
        layers = eqx.combine(stacked.params, stacked.static)
        weights = _kernel_weights(layers)
        xs: Conditions | FoldedConditioning
        if conditions is None:
            assert s is not None
            normed_s = layer_norm(s, None, None)
            xs = _fold_conditioning(layers)
            if xs.nbytes(s) <= FOLDED_CONDITION_BYTES:
                xs = xs.project_stacked(s, normed_s, apply_sigmoid=False)
        else:
            xs = conditions

        def step(a: Array, x: tuple) -> tuple[Array, None]:
            (wqkvg, q_bias, wo, wup, wdn), bias, cond = x
            if isinstance(cond, FoldedConditioning):
                cond = cond.project_one(s, normed_s, apply_sigmoid=False)
            scale1, shift1, gate1, scale2, shift2, gate2 = cond
            q, k, v, g = hpf_dt_pre_attn(a, scale1, shift1, wqkvg, q_bias)
            q, k, v = (y.reshape(*rope[0].shape[:-1], self.num_heads, -1) for y in (q, k, v))
            q, k = hpf_apply_3d_rope(q, *rope), hpf_apply_3d_rope(k, *rope)
            if atom_window is None:
                q, k, v = (y.reshape(a.shape) for y in (q, k, v))
                out = run_dt_attention(q, k, v, bias, None, num_heads=self.num_heads)
            else:
                assert atom_mask is not None
                out = _windowed_attention(q, k, v, bias, atom_mask, *atom_window)
            args = (out.reshape(a.shape), g, a, gate1, scale2, shift2, gate2, wo, wup, wdn)
            return hpf_dt_post_attn_ffn_0(*args), None

        return jax.lax.scan(step, a.astype(jnp.float32), (weights, biases, xs))[0]


def _windowed_attention(
    q: Float[Array, "S N h d"],
    k: Float[Array, "S N h d"],
    v: Float[Array, "S N h d"],
    bias: Float[Array, "K h W H"],
    mask: Float[Array, " N"],
    W: int,
    H: int,
) -> Array:
    *_, heads, head_dim = q.shape
    if hpf_jax.supports_windowed_biased_attention(q.dtype, head_dim):
        return hpf_jax.windowed_biased_attention(
            q, k, v, bias, mask, window_queries=W, window_keys=H, scale=head_dim**-0.5
        )
    q, k, v = (x.reshape(*x.shape[:-2], heads * head_dim) for x in (q, k, v))
    q = q.reshape(q.shape[0], -1, W, q.shape[-1])
    key_mask = single_to_keys(mask[:, None], W, H)[..., 0]
    return run_dt_attention(q, single_to_keys(k, W, H), single_to_keys(v, W, H), bias, key_mask, num_heads=heads)


class AtomTransformer(eqx.Module):
    """Windowed atom attention with 3D RoPE: 32-atom query blocks against 128-atom key windows."""

    diffusion_transformer: DiffusionTransformer
    attn_window_queries: int = eqx.field(static=True)
    attn_window_keys: int = eqx.field(static=True)

    def __init__(
        self,
        attn_window_queries: int,
        attn_window_keys: int,
        *,
        dim: int,
        dim_single_cond: int,
        dim_pairwise: int,
        depth: int,
        heads: int,
        key: PRNGKeyArray,
    ) -> None:
        self.attn_window_queries = attn_window_queries
        self.attn_window_keys = attn_window_keys
        self.diffusion_transformer = DiffusionTransformer(
            depth, heads, dim, dim_single_cond, dim_pairwise, fp32_conditions=True, key=key
        )

    def pair_biases(self, p: Float[Array, "K W H c"]) -> Float[Array, "depth K h W H"]:
        return self.diffusion_transformer.pair_biases(p)

    def conditions(self, c: Float[Array, "N D"]) -> Conditions:
        """Every layer's conditioning on a fixed `c`, `[depth, K, W, D]`, shared by the samples."""
        return self.diffusion_transformer.conditions(c.reshape(-1, self.attn_window_queries, c.shape[-1]))

    def __call__(
        self, q: Float[Array, "S N D"], biases: Array, mask: Float[Array, " N"], rope: Rope, conditions: Conditions
    ) -> Float[Array, "S N D"]:
        W, H = self.attn_window_queries, self.attn_window_keys
        windows = q.reshape(q.shape[0], -1, W, q.shape[-1])
        out = self.diffusion_transformer(
            windows, None, biases, rope, conditions, atom_mask=mask.astype(jnp.float32), atom_window=(W, H)
        )
        return out.reshape(q.shape)
