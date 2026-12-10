import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.attention import _cudnn_attention_enabled, dot_product_attention
from mufold.nn.kernels import cuda_dt, cuda_rt_available
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, compute_dtype, env_threshold
from mufold.nn.scan import Stacked, stack_blocks
from mufold.nn.triangle import layer_norm

__all__ = [
    "AdaptiveLayerNorm",
    "AttentionPairBias",
    "ConditionedTransitionBlock",
    "DiffusionConditioning",
    "DiffusionTransformer",
    "DtWeights",
    "FourierEmbedding",
    "TransitionLayer",
    "edm_denoised",
    "edm_input",
]


type DtWeights = Any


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

        rows = x.size // x.shape[-1]
        hidden = self.a_proj.out_features
        limit = max(1, (64 << 20) // max(1, 2 * hidden * max(x.dtype.itemsize, 4)))
        chunk_size = 1 << (limit.bit_length() - 1)
        if rows <= chunk_size:
            return apply_slab(x)
        flat = x.reshape(rows, x.shape[-1])
        full_rows = (rows // chunk_size) * chunk_size
        chunks = flat[:full_rows].reshape(-1, chunk_size, x.shape[-1])
        body = jax.checkpoint(apply_slab, prevent_cse=False)
        out = jax.lax.map(body, chunks).reshape(full_rows, -1)
        if full_rows != rows:
            out = jnp.concatenate((out, body(flat[full_rows:])), axis=0)
        return out.reshape(*x.shape[:-1], out.shape[-1])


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
        if row_chunk is None:
            per_row = n * (2 * c_z) * 4
            budget = (512 << 20) if in_place else (64 << 20)
            raw = max(1, budget // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if relative_position_encoding is not None:
            get_rel: Callable[[Array | int, int], Array] = lambda i0, sz: jax.lax.dynamic_slice_in_dim(  # noqa: E731
                relative_position_encoding, i0, sz, axis=0
            )
        else:
            assert rel_pos_slice is not None
            get_rel = rel_pos_slice
        if n <= row_chunk:
            rel = relative_position_encoding if relative_position_encoding is not None else get_rel(0, n)
            out_single = slab(z_trunk, rel)
            return out_single.astype(z_trunk.dtype) if in_place else out_single
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        if in_place:

            def step(z_acc: Array, i0: Array) -> tuple[Array, None]:
                z_sl = jax.lax.dynamic_slice_in_dim(z_acc, i0, row_chunk, axis=0)
                upd = slab(z_sl, get_rel(i0, row_chunk)).astype(z_acc.dtype)
                return jax.lax.dynamic_update_slice_in_dim(z_acc, upd, i0, axis=0), None

            out, _ = jax.lax.scan(step, z_trunk, starts)
            if full != n:
                rel_tail = (
                    relative_position_encoding[full:]
                    if relative_position_encoding is not None
                    else get_rel(full, n - full)
                )
                upd_tail = slab(out[full:], rel_tail).astype(out.dtype)
                out = jax.lax.dynamic_update_slice_in_dim(out, upd_tail, full, axis=0)
            return out

        def body(i0: Array) -> Array:
            z_sl = jax.lax.dynamic_slice_in_dim(z_trunk, i0, row_chunk, axis=0)
            return slab(z_sl, get_rel(i0, row_chunk))

        out = jax.lax.map(jax.checkpoint(body, prevent_cse=False), starts).reshape(full, n, c_z)
        if full != n:
            rel_tail = (
                relative_position_encoding[full:] if relative_position_encoding is not None else get_rel(full, n - full)
            )
            out = jnp.concatenate((out, slab(z_trunk[full:], rel_tail)), axis=0)
        return out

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
        dt = compute_dtype() or jnp.result_type(z.dtype, self.pair_bias_proj.weight.dtype)
        if (
            self.pair_norm.weight is not None
            and self.pair_bias_proj.bias is None
            and self.pair_bias_proj.precision is None
            and (dt_mod := cuda_dt()) is not None
            and dt_mod.has_pair_bias_ln(z.dtype, dt, int(z.shape[-1]), self.num_heads)
        ):
            return dt_mod.pair_bias_ln(
                z,
                self.pair_norm.weight,
                self.pair_norm.bias,
                self.pair_bias_proj.weight,
                eps=self.pair_norm.eps,
                out_dtype=dt,
            )
        n, _, c_z = z.shape
        if n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
            return jnp.moveaxis(self.pair_bias_proj(self.pair_norm(z)), -1, 0)
        per_row = n * c_z * 4
        raw = max(1, (64 << 20) // max(1, per_row))
        row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return jnp.moveaxis(self.pair_bias_proj(self.pair_norm(z)), -1, 0)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: self.pair_bias_proj(self.pair_norm(jax.lax.dynamic_slice_in_dim(z, i0, row_chunk, axis=0))),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, self.num_heads)
        if full != n:
            out = jnp.concatenate((out, self.pair_bias_proj(self.pair_norm(z[full:]))), axis=0)
        return jnp.moveaxis(out, -1, 0)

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

    def prepare_dt_weights(self) -> DtWeights | None:
        dt = cuda_dt()
        if dt is None or compute_dtype() != jnp.bfloat16 or not self.attn_blocks:
            return None
        attn_st, attn_static = stack_blocks(self.attn_blocks, "DiffusionTransformer.attn_blocks")
        tr_st, tr_static = stack_blocks(self.transition_blocks, "DiffusionTransformer.transition_blocks")
        a0 = eqx.combine(jax.tree.map(lambda x: x[0], attn_st), attn_static)
        t0 = eqx.combine(jax.tree.map(lambda x: x[0], tr_st), tr_static)
        if (
            a0.num_heads != 16
            or a0.q_proj.in_features != 768
            or a0.q_proj.out_features != 768
            or a0.q_proj.bias is None
            or a0.out_gate.bias is None
            or a0.adaln.s_gate.bias is None
            or a0.adaln.s_shift.bias is not None
            or t0.adaln.s_gate.bias is None
            or t0.adaln.s_shift.bias is not None
            or t0.output_gate.bias is None
            or t0.lin_out.in_features != 1536
        ):
            return None

        ast: Any = attn_st
        tst: Any = tr_st
        return dt.prepare_diffusion_transformer(
            w_sn1=ast.adaln.s_scale,
            w_sc1=ast.adaln.s_gate.weight,
            b_sc1=ast.adaln.s_gate.bias,
            w_sh1=ast.adaln.s_shift.weight,
            w_sn2=tst.adaln.s_scale,
            w_sc2=tst.adaln.s_gate.weight,
            b_sc2=tst.adaln.s_gate.bias,
            w_sh2=tst.adaln.s_shift.weight,
            w_g1=ast.out_gate.weight,
            b_g1=ast.out_gate.bias,
            w_g2=tst.output_gate.weight,
            b_g2=tst.output_gate.bias,
            wqkvg=jnp.concatenate([ast.q_proj.weight, ast.kv_proj.weight, ast.g_proj.weight], axis=1),
            q_bias=ast.q_proj.bias,
            wo=ast.out_proj.weight,
            wup=tst.lin_swish.weight,
            wdn=tst.lin_out.weight,
        )

    @staticmethod
    def prepare_biases_bf16(biases: Array, attention_mask: Array | None) -> Array:
        """Mask and odd-pad ``pair_biases`` once outside the denoising loop for cuDNN attention."""
        dt = cuda_dt()
        if dt is not None:
            return dt.prepare_dt_biases(biases, attention_mask)
        if attention_mask is not None:
            biases_bf16 = jnp.where(
                attention_mask.astype(bool)[None, None, None, :], biases.astype(jnp.float32), -1e9
            ).astype(jnp.bfloat16)
        else:
            biases_bf16 = biases.astype(jnp.bfloat16)
        if int(biases_bf16.shape[-1]) % 2:
            biases_bf16 = jnp.pad(biases_bf16, ((0, 0), (0, 0), (0, 1), (0, 0)))
            biases_bf16 = jnp.pad(biases_bf16, ((0, 0), (0, 0), (0, 0), (0, 1)), constant_values=-jnp.inf)
        return biases_bf16

    def _call_dt_cuda(
        self,
        a: Array,
        s: Array,
        biases: Array,
        attention_mask: Array | None,
        bundle: DtWeights,
        dt: Any,
        *,
        biases_bf16: Array | None = None,
        biases_padded: bool = False,
    ) -> Array:
        return dt.run_diffusion_transformer(
            a,
            s,
            biases if biases_bf16 is None else biases_bf16,
            bundle,
            ffn_mode=0,
            fp32_residual=True,
            preserve_input_dtype=True,
            mask=attention_mask,
            biases_padded=biases_bf16 is not None or biases_padded,
        )

    def __call__(
        self,
        a: Float[Array, "n c"],
        s: Float[Array, "n d_cond"],
        z: Float[Array, "n n c_z"] | None,
        attention_mask: Float[Array, " n"] | None = None,
        *,
        pair_biases: Float[Array, "blocks h n n"] | None = None,
        pair_biases_bf16: Float[Array, "blocks h n_pad n_pad"] | None = None,
        dt_bundle: DtWeights | None = None,
        biases_padded: bool = False,
        remat: bool = False,
    ) -> Float[Array, "n c"]:
        """Run the stack. Pass ``z`` (bias computed in the scan) or the hoisted ``pair_biases`` (``z`` may be None)."""
        if not self.attn_blocks:
            return a
        if (
            dt_bundle is not None
            and pair_biases is not None
            and not remat
            and a.ndim == 2
            and s.ndim == 2
            and pair_biases.ndim == 4
            and (attention_mask is None or attention_mask.ndim == 1)
            and (dt := cuda_dt()) is not None
            and (_cudnn_attention_enabled(48) or cuda_rt_available())
            and math.prod(a.shape[:-1]) <= dt.MAX_DT_TOKENS
        ):
            return self._call_dt_cuda(
                a,
                s,
                pair_biases,
                attention_mask,
                dt_bundle,
                dt,
                biases_bf16=pair_biases_bf16,
                biases_padded=biases_padded,
            )
        attn, attn_static = stack_blocks(self.attn_blocks, "DiffusionTransformer.attn_blocks")
        transition, transition_static = stack_blocks(self.transition_blocks, "DiffusionTransformer.transition_blocks")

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


def edm_input(
    x_noisy: Float[Array, "atoms 3"], t_hat: Float[Array, ""], sigma_data: float = 16.0
) -> Float[Array, "atoms 3"]:
    t = jnp.asarray(t_hat, jnp.float32)
    return x_noisy / jnp.sqrt(t * t + sigma_data * sigma_data)


def edm_denoised(
    x_noisy: Float[Array, "atoms 3"],
    r_update: Float[Array, "atoms 3"],
    t_hat: Float[Array, ""],
    sigma_data: float = 16.0,
) -> Float[Array, "atoms 3"]:
    t = jnp.asarray(t_hat, jnp.float32)
    sigma2 = sigma_data * sigma_data
    t2 = t * t
    return (sigma2 / (sigma2 + t2)) * x_noisy + ((sigma_data * t) / jnp.sqrt(sigma2 + t2)) * r_update
