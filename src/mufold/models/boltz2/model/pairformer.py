from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.attention import AttentionPairBias
from mufold.nn.kernels import TriangleKernelSpec, cuda_infer, cuda_rt_available, split_triangle_kernels
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, bf16_pair_carry, compute_dtype, dropout_residual
from mufold.nn.scan import Stacked, cast_stacked_bf16, scan_blocks, stack_blocks
from mufold.nn.transition import PackedTransition, Transition
from mufold.nn.triangle import TriangleAttention, TriangleMultiplication
from mufold.progress import active_recycle, emit_trunk_block

__all__ = [
    "PairformerLayer",
    "PairformerModule",
    "PairformerNoSeqLayer",
    "PairformerNoSeqModule",
]

type PairUpdates = tuple[TriangleMultiplication, TriangleMultiplication, TriangleAttention, TriangleAttention]


def _plan_pair_layer(sample: "PairformerLayer | PairformerNoSeqLayer", z: Array, kernel: TriangleKernelSpec) -> Any:
    if compute_dtype() != jnp.bfloat16:
        return None
    tm_k, ta_k = split_triangle_kernels(kernel)
    if (infer := cuda_infer(tm_k)) is None or cuda_infer(ta_k) is None:
        return None
    if sample.tri_att_start.mha.c_hidden != 32 or sample.tri_att_end.mha.c_hidden != 32:
        return None
    tr = sample.transition_z
    if tr.norm is None or tr.norm.weight is None or tr.norm.bias is None:
        return None
    return infer.plan_pair_block(
        z,
        n_heads=int(sample.tri_att_start.mha.num_heads),
        swiglu_hidden=int(tr.fc3.in_features),
        check_small_fp32=True,
        require_all=True,
        eps_tm=sample.tri_mul_out.norm_in.eps,
        eps_ta=sample.tri_att_start.layer_norm.eps,
        eps_sw=tr.norm.eps,
    )


def _tm_weights(tm: TriangleMultiplication, infer: Any) -> Any:
    return infer.TriMulWeights(
        wg_in=tm.g_in.weight,
        wp_in=tm.p_in.weight,
        wo=tm.p_out.weight,
        wg_out=tm.g_out.weight,
        nw_in=tm.norm_in.weight,
        nb_in=tm.norm_in.bias,
        nw_out=tm.norm_out.weight,
        nb_out=tm.norm_out.bias,
    )


def _ta_weights(ta: TriangleAttention, infer: Any) -> Any:
    assert ta.mha.linear_g is not None
    return infer.TriAttnWeights(
        wq=ta.mha.linear_q.weight,
        wk=ta.mha.linear_k.weight,
        wv=ta.mha.linear_v.weight,
        wb=ta.linear.weight,
        wg=ta.mha.linear_g.weight,
        wo=ta.mha.linear_o.weight,
        nw=ta.layer_norm.weight,
        nb=ta.layer_norm.bias,
    )


def _prepare_pair_layer(layer: "PairformerLayer | PairformerNoSeqLayer", plan: Any, infer: Any) -> Any:
    tr = layer.transition_z
    assert tr.norm is not None
    h = int(tr.fc3.weight.shape[-1])
    w1, w2 = (
        (tr.fc12_weight[..., :h, :], tr.fc12_weight[..., h:, :])
        if isinstance(tr, PackedTransition)
        else (tr.fc1.weight, tr.fc2.weight)
    )
    return plan.prepare(
        tri_mul_out=_tm_weights(layer.tri_mul_out, infer),
        tri_mul_in=_tm_weights(layer.tri_mul_in, infer),
        tri_att_start=_ta_weights(layer.tri_att_start, infer),
        tri_att_end=_ta_weights(layer.tri_att_end, infer),
        swiglu=infer.SwiGluWeights(w1, w2, tr.fc3.weight, tr.norm.weight, tr.norm.bias),
    )


def _triangles(c_z: int, head_width: int, num_heads: int, key: PRNGKeyArray) -> PairUpdates:
    k = jax.random.split(key, 4)
    return (
        TriangleMultiplication(c_z, outgoing=True, key=k[0]),
        TriangleMultiplication(c_z, outgoing=False, key=k[1]),
        TriangleAttention(c_z, head_width, num_heads, starting=True, inf=1e9, key=k[2]),
        TriangleAttention(c_z, head_width, num_heads, starting=False, inf=1e9, key=k[3]),
    )


def _pair_stack(
    layer: "PairformerLayer | PairformerNoSeqLayer",
    z: Float[Array, "n n c_z"],
    pair_mask: Float[Array, "n n"] | None,
    kernel: TriangleKernelSpec,
    pair_plan: Any = None,
    prepared_pair: Any = None,
) -> Float[Array, "n n c_z"]:
    if pair_plan is not None and prepared_pair is not None:
        return pair_plan.apply(z, pair_mask, prepared_pair)
    tm_k, ta_k = split_triangle_kernels(kernel)
    if (plan := _plan_pair_layer(layer, z, kernel)) is not None:
        infer = cuda_infer(tm_k)
        assert infer is not None
        return plan.apply(z, pair_mask, _prepare_pair_layer(layer, plan, infer))
    z_dt = z.dtype

    def _res(u: Array) -> Array:
        return u.astype(z_dt) if z_dt == jnp.bfloat16 else dropout_residual(u)

    z = z + _res(layer.tri_mul_out(z, pair_mask, kernel=tm_k))
    z = z + _res(layer.tri_mul_in(z, pair_mask, kernel=tm_k))
    z = z + _res(layer.tri_att_start(z, pair_mask, kernel=ta_k))
    out = layer.transition_z(z, kernel=tm_k, residual=True, update=_res(layer.tri_att_end(z, pair_mask, kernel=ta_k)))
    return out.astype(z_dt) if out.dtype != z_dt else out


class PairformerLayer(eqx.Module):
    """One v2 pairformer block: the pair track, then a float32 sequence track."""

    pre_norm_s: LayerNorm
    attention: AttentionPairBias
    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    tri_att_start: TriangleAttention
    tri_att_end: TriangleAttention
    transition_s: Transition
    transition_z: Transition

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_heads: int = 16,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 4)
        self.pre_norm_s = LayerNorm(token_s)
        # AttentionPairBiasV2: no norm of its own (pre_norm_s is the layer's),
        # proj_z = [LayerNorm, Linear, Rearrange], inf 1e6, float32 core.
        self.attention = AttentionPairBias(token_s, token_z, num_heads, initial_norm=False, fp32_core=True, key=keys[0])
        (self.tri_mul_out, self.tri_mul_in, self.tri_att_start, self.tri_att_end) = _triangles(
            token_z, pairwise_head_width, pairwise_num_heads, keys[1]
        )
        self.transition_s = Transition(token_s, token_s * 4, key=keys[2])
        self.transition_z = Transition(token_z, token_z * 4, key=keys[3])

    def __call__(
        self,
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        mask: Float[Array, " n"],
        pair_mask: Float[Array, "n n"] | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
        qkvg_weight: Array | None = None,
    ) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_z"]]:
        z = _pair_stack(self, z, pair_mask, kernel, pair_plan=pair_plan, prepared_pair=prepared_pair)
        f32 = jnp.float32
        outer_dt = compute_dtype()
        with autocast(None):
            s = s.astype(f32)
            s_normed = self.pre_norm_s(s)
            bias = self.attention.pair_bias(z if z.dtype == jnp.bfloat16 else z.astype(f32))
            s = s + self.attention(
                s_normed, bias, None if pair_mask is None else mask.astype(f32), qkvg_weight=qkvg_weight
            )
            if outer_dt == jnp.bfloat16 and cuda_rt_available():
                with autocast(outer_dt):
                    s = s + self.transition_s(s, kernel="xla").astype(f32)
            else:
                s = s + self.transition_s(s)
        return s, z

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.attention, self.transition_s)


class PairformerModule(eqx.Module):
    layers: list[PairformerLayer] | Stacked

    def __init__(
        self,
        token_s: int,
        token_z: int,
        num_blocks: int,
        num_heads: int = 16,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.layers = [
            PairformerLayer(token_s, token_z, num_heads, pairwise_head_width, pairwise_num_heads, key=k)
            for k in jax.random.split(key, num_blocks)
        ]

    def prepare_pair(
        self, z: Float[Array, "n n c_z"], kernel: TriangleKernelSpec = "auto"
    ) -> tuple[Any, Any, Any, Any, Array | None]:
        """Pre-stack and optionally FP8-quantize pair weights once outside a recycle or sample loop."""
        stacked, static = stack_blocks(self.layers, "Pairformer")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        z_dtype = jnp.bfloat16 if bf16_pair_carry(z.shape[0]) else jnp.float32
        plan = _plan_pair_layer(sample, z.astype(z_dtype), kernel)
        prepared = None
        if plan is not None:
            infer = cuda_infer(split_triangle_kernels(kernel)[0])
            assert infer is not None
            prepared = _prepare_pair_layer(stacked, plan, infer)
        else:
            stacked = cast_stacked_bf16(
                stacked, "tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end", "transition_z"
            )
        attn = stacked.attention
        qkvg = (
            jnp.concatenate([attn.proj_q.weight, attn.proj_k.weight, attn.proj_v.weight, attn.proj_g.weight], axis=-2)
            if (attn.proj_k.bias is None and attn.proj_v.bias is None and attn.proj_g.bias is None)
            else None
        )
        return stacked, static, plan, prepared, qkvg

    def __call__(
        self,
        s: Float[Array, "n c_s"],
        z: Float[Array, "n n c_z"],
        mask: Float[Array, " n"],
        pair_mask: Float[Array, "n n"] | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        prepared_stack: tuple[Any, Any, Any, Any, Array | None] | None = None,
    ) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_z"]]:
        z_dtype = jnp.bfloat16 if bf16_pair_carry(z.shape[0]) else jnp.float32
        carry = (s.astype(jnp.float32), z.astype(z_dtype))
        if not self.layers:
            return carry
        if prepared_stack is not None:
            stacked, static, plan, prepared, qkvg = prepared_stack
        else:
            stacked, static, plan, prepared, qkvg = self.prepare_pair(carry[1], kernel)

        if active_recycle() is not None:
            n_blocks = len(self.layers)

            def tracked_step(
                carry_: tuple[Array, Array], xs: tuple[PairformerLayer, Any, Any, Any]
            ) -> tuple[tuple[Array, Array], None]:
                params, q_params, qkvg_i, idx = xs
                layer = eqx.combine(params, static)
                out_ = layer(
                    *carry_, mask, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params, qkvg_weight=qkvg_i
                )
                emit_trunk_block(idx, n_blocks, out_)
                return out_, None

            out, _ = jax.lax.scan(
                jax.checkpoint(tracked_step) if remat else tracked_step,
                carry,
                (stacked, prepared, qkvg, jnp.arange(n_blocks)),
            )
            return out

        def step(carry_: tuple[Array, Array], xs: tuple[PairformerLayer, Any, Any]) -> tuple[tuple[Array, Array], None]:
            params, q_params, qkvg_i = xs
            layer = eqx.combine(params, static)
            return (
                layer(
                    *carry_,
                    mask,
                    pair_mask,
                    kernel=kernel,
                    pair_plan=plan,
                    prepared_pair=q_params,
                    qkvg_weight=qkvg_i,
                ),
                None,
            )

        out, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, carry, (stacked, prepared, qkvg))
        return out


class PairformerNoSeqLayer(eqx.Module):
    """The pair track of a pairformer block alone."""

    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    tri_att_start: TriangleAttention
    tri_att_end: TriangleAttention
    transition_z: Transition

    def __init__(
        self,
        token_z: int,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k_tri, k_trans = jax.random.split(key)
        (self.tri_mul_out, self.tri_mul_in, self.tri_att_start, self.tri_att_end) = _triangles(
            token_z, pairwise_head_width, pairwise_num_heads, k_tri
        )
        self.transition_z = Transition(token_z, token_z * 4, key=k_trans)

    def __call__(
        self,
        z: Float[Array, "n n c_z"],
        pair_mask: Float[Array, "n n"] | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> Float[Array, "n n c_z"]:
        return _pair_stack(self, z, pair_mask, kernel, pair_plan=pair_plan, prepared_pair=prepared_pair)


class PairformerNoSeqModule(eqx.Module):
    layers: list[PairformerNoSeqLayer] | Stacked

    def __init__(
        self,
        token_z: int,
        num_blocks: int,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.layers = [
            PairformerNoSeqLayer(token_z, pairwise_head_width, pairwise_num_heads, key=k)
            for k in jax.random.split(key, num_blocks)
        ]

    def __call__(
        self,
        z: Float[Array, "n n c_z"],
        pair_mask: Float[Array, "n n"] | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
    ) -> Float[Array, "n n c_z"]:
        z_dtype = jnp.bfloat16 if bf16_pair_carry(z.shape[0]) else jnp.float32
        z_carry = z.astype(z_dtype)
        if not self.layers:
            return z_carry
        stacked, static = stack_blocks(self.layers, "PairformerNoSeq")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        plan = _plan_pair_layer(sample, z_carry, kernel)
        if plan is None:

            def apply(layer: PairformerNoSeqLayer, carry: Array) -> Array:
                return layer(carry, pair_mask, kernel=kernel)

            return scan_blocks(
                Stacked(cast_stacked_bf16(stacked), static),
                z_carry,
                eqx.filter_checkpoint(apply) if remat else apply,
                what="PairformerNoSeq",
            )
        infer = cuda_infer(split_triangle_kernels(kernel)[0])
        assert infer is not None
        prepared = _prepare_pair_layer(stacked, plan, infer)

        def step(carry_: Array, xs: tuple[PairformerNoSeqLayer, Any]) -> tuple[Array, None]:
            params, q_params = xs
            layer = eqx.combine(params, static)
            return layer(carry_, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params), None

        out, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, z_carry, (stacked, prepared))
        return out
