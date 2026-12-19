from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.attention import dot_product_attention, project_pair_bias
from mufold.nn.chunk import map_flat_rows, map_rows, row_chunk_size, update_rows_inplace
from mufold.nn.diffusion_transformer import (
    FOLDED_CONDITION_BYTES,
    FoldedConditioning,
    hpf_dt_post_attn_ffn_0,
    hpf_dt_pre_attn,
    run_dt_attention,
)
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype
from mufold.nn.scan import Stacked, stack_blocks
from mufold.nn.triangle import layer_norm
from mufold.sampling import edm_denoised as edm_denoised
from mufold.sampling import edm_input as edm_input

__all__ = [
    "AdaptiveLayerNorm",
    "AttentionPairBias",
    "ConditionedTransitionBlock",
    "DiffusionConditioning",
    "DiffusionTransformer",
    "FourierEmbedding",
    "TransitionLayer",
    "edm_denoised",
    "edm_input",
]


class FourierEmbedding(eqx.Module):
    w: Float[Array, " c"]
    b: Float[Array, " c"]

    def __init__(self, c: int, *, key: PRNGKeyArray) -> None:
        k_w, k_b = jax.random.split(key)
        self.w = jax.random.normal(k_w, (c,))
        self.b = jax.random.normal(k_b, (c,))

    def __call__(self, t: Float[Array, "..."]) -> Float[Array, "... c"]:
        t = jnp.asarray(t, self.w.dtype)
        return jnp.cos(2.0 * jnp.pi * (t[..., None] * self.w + self.b))


class TransitionLayer(eqx.Module):
    norm: LayerNorm
    a_proj: Linear
    b_proj: Linear
    out_proj: Linear

    def __init__(self, d_model: int, n: int, *, key: PRNGKeyArray) -> None:
        k_a, k_b, k_out = jax.random.split(key, 3)
        hidden = n * d_model
        self.norm = LayerNorm(d_model)
        self.a_proj = Linear(d_model, hidden, key=k_a, use_bias=False)
        self.b_proj = Linear(d_model, hidden, key=k_b, use_bias=False)
        self.out_proj = Linear(hidden, d_model, key=k_out, use_bias=False)

    def __call__(self, x: Float[Array, "... c"]) -> Float[Array, "... c"]:
        def apply_slab(a: Array) -> Array:
            y = self.norm(a)
            return self.out_proj(jax.nn.silu(self.a_proj(y)) * self.b_proj(y))

        return map_flat_rows(x, apply_slab, bytes_per_row=2 * self.a_proj.out_features * max(x.dtype.itemsize, 4))


class DiffusionConditioning(eqx.Module):
    z_input_norm: LayerNorm
    z_proj: Linear
    z_transitions: list[TransitionLayer]
    s_input_norm: LayerNorm
    s_proj: Linear
    fourier: FourierEmbedding
    noise_norm: LayerNorm
    noise_proj: Linear
    s_transitions: list[TransitionLayer]
    sigma_data: float = eqx.field(static=True)

    def __init__(
        self,
        c_z: int = 256,
        c_s: int = 768,
        c_s_inputs: int = 451,
        sigma_data: float = 16.0,
        fourier_dim: int = 256,
        transition_multiplier: int = 2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 8)
        self.sigma_data = float(sigma_data)
        self.z_input_norm = LayerNorm(2 * c_z)
        self.z_proj = Linear(2 * c_z, c_z, key=keys[0], use_bias=False)
        self.z_transitions = [TransitionLayer(c_z, transition_multiplier, key=k) for k in jax.random.split(keys[1], 2)]
        self.s_input_norm = LayerNorm(c_s_inputs)
        self.s_proj = Linear(c_s_inputs, c_s, key=keys[2], use_bias=False)
        self.fourier = FourierEmbedding(fourier_dim, key=keys[3])
        self.noise_norm = LayerNorm(fourier_dim)
        self.noise_proj = Linear(fourier_dim, c_s, key=keys[4], use_bias=False)
        self.s_transitions = [TransitionLayer(c_s, transition_multiplier, key=k) for k in jax.random.split(keys[5], 2)]

    def pair(
        self,
        z_trunk: Float[Array, "n n c_z"],
        relative_position_encoding: Float[Array, "n n c_z"] | None = None,
        *,
        rel_pos_slice: Callable[[Array | int, int], Array] | None = None,
        row_chunk: int | None = None,
    ) -> Float[Array, "n n c_z"]:
        """``z_proj(norm([z_trunk | rel_pos]))`` followed by two residual transitions (step-invariant)."""
        if relative_position_encoding is None and rel_pos_slice is None:
            raise ValueError("either relative_position_encoding or rel_pos_slice must be provided")

        def slab(z_i: Array, rel_i: Array) -> Array:
            z = jnp.concatenate([z_i.astype(jnp.float32), rel_i.astype(jnp.float32)], axis=-1)
            z = self.z_proj(self.z_input_norm(z))
            for block in self.z_transitions:
                z = z + block(z)
            return z

        n, _, c_z = z_trunk.shape
        target_dtype = compute_dtype() or jnp.float32
        in_place = z_trunk.dtype == jnp.bfloat16 and target_dtype == jnp.bfloat16
        budget = (512 << 20) if in_place else (64 << 20)
        rc = row_chunk if row_chunk is not None else row_chunk_size(n, n * (2 * c_z) * 4, budget=budget)
        if relative_position_encoding is not None:

            def get_rel(i0: Array | int, sz: int) -> Array:
                return jax.lax.dynamic_slice_in_dim(relative_position_encoding, i0, sz, axis=0)
        else:
            assert rel_pos_slice is not None
            get_rel = rel_pos_slice
        if in_place:
            return update_rows_inplace(
                z_trunk, lambda z_sl, i0, sz: slab(z_sl, get_rel(i0, sz)), chunk_size=rc, remat=False
            )
        return map_rows(
            n,
            lambda i0, sz: slab(jax.lax.dynamic_slice_in_dim(z_trunk, i0, sz, axis=0), get_rel(i0, sz)),
            chunk_size=rc,
        )

    def single_base(self, s_inputs: Float[Array, "n c_s_inputs"]) -> Float[Array, "n c_s"]:
        return self.s_proj(self.s_input_norm(s_inputs.astype(jnp.float32)))

    def single(
        self,
        s_inputs: Float[Array, "n c_s_inputs"],
        t_hat: Float[Array, ""],
        *,
        s_base: Float[Array, "n c_s"] | None = None,
    ) -> Float[Array, "n c_s"]:
        s = self.single_base(s_inputs) if s_base is None else s_base
        t = jnp.asarray(t_hat, jnp.float32)
        t_noise = 0.25 * jnp.log(jnp.maximum(t / self.sigma_data, 1e-20))
        s = s + self.noise_proj(self.noise_norm(self.fourier(t_noise)))
        for block in self.s_transitions:
            s = s + block(s)
        return s

    def __call__(
        self,
        t_hat: Float[Array, ""],
        s_inputs: Float[Array, "n c_s_inputs"],
        z_trunk: Float[Array, "n n c_z"],
        relative_position_encoding: Float[Array, "n n c_z"],
    ) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_z"]]:
        return self.single(s_inputs, t_hat), self.pair(z_trunk, relative_position_encoding)


class AdaptiveLayerNorm(eqx.Module):
    s_scale: Float[Array, " d_cond"]
    s_gate: Linear
    s_shift: Linear

    def __init__(self, d_model: int, d_cond: int, *, key: PRNGKeyArray) -> None:
        k_gate, k_shift = jax.random.split(key)
        self.s_scale = jnp.ones((d_cond,))
        self.s_gate = Linear(d_cond, d_model, key=k_gate, use_bias=True)
        self.s_shift = Linear(d_cond, d_model, key=k_shift, use_bias=False)

    def __call__(self, a: Float[Array, "... c"], s: Float[Array, "... d_cond"]) -> Float[Array, "... c"]:
        s_norm = layer_norm(s, self.s_scale, None)
        return jax.nn.sigmoid(self.s_gate(s_norm)) * layer_norm(a, None, None) + self.s_shift(s_norm)


class AttentionPairBias(eqx.Module):
    adaln: AdaptiveLayerNorm
    out_gate: Linear
    q_proj: Linear
    kv_proj: Linear
    g_proj: Linear
    out_proj: Linear
    pair_norm: LayerNorm
    pair_bias_proj: Linear
    num_heads: int = eqx.field(static=True)

    def __init__(
        self, d_model: int, d_pair: int, num_heads: int, d_cond: int | None = None, *, key: PRNGKeyArray
    ) -> None:
        if d_model % num_heads:
            raise ValueError(f"{d_model=} is not divisible by {num_heads=}")
        d_cond = d_cond or d_model
        k_adaln, k_gate, k_q, k_kv, k_g, k_out, k_bias = jax.random.split(key, 7)
        self.num_heads = num_heads
        self.adaln = AdaptiveLayerNorm(d_model, d_cond, key=k_adaln)
        # adaLN-Zero gate: zero weight, bias -2, so the block starts at sigmoid(-2) of its update.
        self.out_gate = Linear(d_cond, d_model, key=k_gate, initializer="zeros", bias_init=-2.0)
        self.q_proj = Linear(d_model, d_model, key=k_q, use_bias=True)
        self.kv_proj = Linear(d_model, 2 * d_model, key=k_kv, use_bias=False)
        self.g_proj = Linear(d_model, d_model, key=k_g, use_bias=False)
        self.out_proj = Linear(d_model, d_model, key=k_out, use_bias=False)
        self.pair_norm = LayerNorm(d_pair)
        self.pair_bias_proj = Linear(d_pair, num_heads, key=k_bias, use_bias=False)

    def pair_bias(self, z: Float[Array, "n n c_z"]) -> Float[Array, "h n n"]:
        """The attention bias, ``[heads, query, key]``."""
        return project_pair_bias(z, self.pair_norm, self.pair_bias_proj, heads_first=True)

    def attend(
        self,
        a: Float[Array, "n c"],
        s: Float[Array, "n d_cond"],
        pair_bias: Float[Array, "h n n"],
        attention_mask: Float[Array, " n"] | None = None,
    ) -> Float[Array, "n c"]:
        """The block's update (no residual) given a precomputed :meth:`pair_bias`."""
        n, d_model = a.shape
        head_dim = d_model // self.num_heads
        x = self.adaln(a, s)
        # Scale the query by 1/sqrt(head_dim) before attention.
        q = (self.q_proj(x) * head_dim**-0.5).reshape(n, self.num_heads, head_dim)
        k, v = (t.reshape(n, self.num_heads, head_dim) for t in jnp.split(self.kv_proj(x), 2, axis=-1))
        g = jax.nn.sigmoid(self.g_proj(x)).reshape(n, self.num_heads, head_dim)
        mask = None if attention_mask is None else attention_mask.astype(bool)[None, None, :]
        ctx = g * dot_product_attention(q, k, v, bias=pair_bias, mask=mask)
        return jax.nn.sigmoid(self.out_gate(s)) * self.out_proj(ctx.reshape(n, d_model))

    def __call__(
        self,
        a: Float[Array, "n c"],
        s: Float[Array, "n d_cond"],
        z: Float[Array, "n n c_z"],
        attention_mask: Float[Array, " n"] | None = None,
    ) -> Float[Array, "n c"]:
        return self.attend(a, s, self.pair_bias(z), attention_mask)


class ConditionedTransitionBlock(eqx.Module):
    adaln: AdaptiveLayerNorm
    output_gate: Linear
    lin_swish: Linear
    lin_out: Linear

    def __init__(
        self, d_model: int, d_cond: int | None = None, transition_multiplier: int = 2, *, key: PRNGKeyArray
    ) -> None:
        d_cond = d_cond or d_model
        hidden = transition_multiplier * d_model
        k_adaln, k_gate, k_swish, k_out = jax.random.split(key, 4)
        self.adaln = AdaptiveLayerNorm(d_model, d_cond, key=k_adaln)
        self.output_gate = Linear(d_cond, d_model, key=k_gate, initializer="zeros", bias_init=-2.0)
        self.lin_swish = Linear(d_model, 2 * hidden, key=k_swish, use_bias=False)
        self.lin_out = Linear(hidden, d_model, key=k_out, use_bias=False)

    def __call__(self, a: Float[Array, "... c"], s: Float[Array, "... d_cond"]) -> Float[Array, "... c"]:
        swish_a, swish_b = jnp.split(self.lin_swish(self.adaln(a, s)), 2, axis=-1)
        return jax.nn.sigmoid(self.output_gate(s)) * self.lin_out(jax.nn.silu(swish_a) * swish_b)


class DiffusionTransformer(eqx.Module):
    attn_blocks: list[AttentionPairBias] | Stacked
    transition_blocks: list[ConditionedTransitionBlock] | Stacked

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        num_blocks: int,
        d_cond: int | None = None,
        transition_multiplier: int = 2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        d_cond = d_cond or d_model
        k_attn, k_transition = jax.random.split(key)
        self.attn_blocks = [
            AttentionPairBias(d_model, d_pair, num_heads, d_cond, key=k) for k in jax.random.split(k_attn, num_blocks)
        ]
        self.transition_blocks = [
            ConditionedTransitionBlock(d_model, d_cond, transition_multiplier, key=k)
            for k in jax.random.split(k_transition, num_blocks)
        ]

    def pair_biases(self, z: Float[Array, "n n c_z"]) -> Float[Array, "blocks h n n"]:
        """Every block's `AttentionPairBias.pair_bias`, computed one block at a time."""
        blocks = self.attn_blocks
        if not isinstance(blocks, Stacked):
            blocks = Stacked(*stack_blocks(blocks, "DiffusionTransformer.attn_blocks"))
        return blocks.map(lambda block: block.pair_bias(z))

    def __call__(
        self,
        a: Float[Array, "n c"],
        s: Float[Array, "n d_cond"],
        z: Float[Array, "n n c_z"] | None,
        attention_mask: Float[Array, " n"] | None = None,
        *,
        pair_biases: Float[Array, "blocks h n n"] | None = None,
        remat: bool = False,
    ) -> Float[Array, "n c"]:
        """Run the stack. Pass ``z`` (bias computed in the scan) or the hoisted ``pair_biases`` (``z`` may be None)."""
        if not self.attn_blocks:
            return a
        attn, attn_static = stack_blocks(self.attn_blocks, "DiffusionTransformer.attn_blocks")
        transition, transition_static = stack_blocks(self.transition_blocks, "DiffusionTransformer.transition_blocks")
        a_sample = eqx.combine(jax.tree.map(lambda x: x[0], attn), attn_static)
        t_sample = eqx.combine(jax.tree.map(lambda x: x[0], transition), transition_static)
        standard = (
            a_sample.q_proj.bias is not None
            and a_sample.kv_proj.bias is None
            and a_sample.g_proj.bias is None
            and a_sample.out_proj.bias is None
            and t_sample.lin_swish.bias is None
            and t_sample.lin_out.bias is None
            and all(
                p.precision is None
                for p in (
                    a_sample.q_proj,
                    a_sample.kv_proj,
                    a_sample.g_proj,
                    a_sample.out_proj,
                    a_sample.adaln.s_gate,
                    a_sample.adaln.s_shift,
                    a_sample.out_gate,
                    t_sample.lin_swish,
                    t_sample.lin_out,
                    t_sample.adaln.s_gate,
                    t_sample.adaln.s_shift,
                    t_sample.output_gate,
                )
            )
        )
        folded = (
            FoldedConditioning.pack_weights(
                (attn.adaln.s_scale, transition.adaln.s_scale),
                (attn.adaln.s_gate, transition.adaln.s_gate),
                (attn.adaln.s_shift, transition.adaln.s_shift),
                (attn.out_gate, transition.output_gate),
            )
            if standard
            else None
        )
        if standard and folded is not None:
            comp = compute_dtype() or jnp.result_type(a.dtype, attn.q_proj.weight.dtype)
            wqkvgs = jnp.concatenate([attn.q_proj.weight, attn.kv_proj.weight, attn.g_proj.weight], axis=1).astype(comp)
            assert attn.q_proj.bias is not None
            q_biases = attn.q_proj.bias.astype(comp)
            wos = attn.out_proj.weight.astype(comp)
            wups = transition.lin_swish.weight.astype(comp)
            wdns = transition.lin_out.weight.astype(comp)
            num_heads = attn_static.num_heads
            normed_s = layer_norm(s, None, None)
            if folded.nbytes(s) <= FOLDED_CONDITION_BYTES:
                raw_conds: Any = folded.project_stacked(s, normed_s, apply_sigmoid=False)
                step_folded: FoldedConditioning | None = None
            else:
                raw_conds = None
                step_folded = folded
            attn_scan = attn if pair_biases is None else None

            def fused_step(x: Array, xs: tuple[Any, ...]) -> tuple[Array, None]:
                attn_p, bias, wqkvg, qb, wo, wup, wdn, rc, sf = xs
                sc1, sh1, g1, sc2, sh2, g2 = sf.project_one(s, normed_s, apply_sigmoid=False) if rc is None else rc
                q, k, v, g_sig = hpf_dt_pre_attn(x, sc1, sh1, wqkvg, qb)
                if bias is None:
                    assert z is not None
                    assert attn_p is not None
                    bias = eqx.combine(attn_p, attn_static).pair_bias(z)
                attn_out = run_dt_attention(q, k, v, bias, attention_mask, num_heads=num_heads)
                return hpf_dt_post_attn_ffn_0(attn_out, g_sig, x, g1, sc2, sh2, g2, wo, wup, wdn), None

            x_out, _ = jax.lax.scan(
                jax.checkpoint(fused_step) if remat else fused_step,
                a.astype(jnp.float32),
                (attn_scan, pair_biases, wqkvgs, q_biases, wos, wups, wdns, raw_conds, step_folded),
            )
            return x_out.astype(a.dtype)

        def step(
            x: Array, params: tuple[AttentionPairBias, ConditionedTransitionBlock, Array | None]
        ) -> tuple[Array, None]:
            attn_params, transition_params, bias = params
            attn_block = eqx.combine(attn_params, attn_static)
            if bias is None:
                assert z is not None
                bias = attn_block.pair_bias(z)
            x = x + attn_block.attend(x, s, bias, attention_mask)
            return x + eqx.combine(transition_params, transition_static)(x, s), None

        x, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, a, (attn, transition, pair_biases))
        return x
