from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.model.attention import (
    MSAColumnAttention,
    MSAColumnGlobalAttention,
    MSARowAttentionWithPairBias,
    TriangleAttention,
)
from mufold.models.alphafold2.nn import LayerNorm, Linear, chunk_size, chunked, stacked
from mufold.nn.kernels import TriangleKernel, cuda_infer, resolve_trimul_kernel
from mufold.nn.precision import cast as cast_projection
from mufold.nn.scan import scan_stacked
from mufold.nn.triangle import triangle_multiplicative_update


def _plan_af2_pair(sample: "EvoformerIteration", pair_act: Array, kernel: TriangleKernel) -> Any:
    infer = cuda_infer(kernel)
    if infer is None or pair_act.dtype != jnp.bfloat16:
        return None
    c_h_out = int(sample.triangle_multiplication_outgoing.output_projection.weights.shape[-2])
    c_h_in = int(sample.triangle_multiplication_incoming.output_projection.weights.shape[-2])
    if c_h_out != c_h_in:
        return None
    for ta in (sample.triangle_attention_starting_node, sample.triangle_attention_ending_node):
        attn = ta.attention
        if (
            attn.softmax != "deepmind"
            or attn.gating_w is None
            or attn.gating_b is None
            or attn.query_w.shape[-1] != 32
            or attn.value_w.shape[-1] != 32
        ):
            return None
    return infer.plan_pair_block(
        pair_act,
        c_hidden=c_h_out,
        trimul_bias=True,
        n_heads=int(sample.triangle_attention_starting_node.attention.query_w.shape[-2]),
        triattn_bias=True,
        require_all=True,
    )


def _af2_trimul_weights(tm: "TriangleMultiplication", infer: Any) -> Any:
    w = tm.shared_weights()
    return infer.TriMulWeights(
        wg_in=w["g_in_weight"],
        wp_in=w["p_in_weight"],
        wo=w["p_out_weight"],
        wg_out=w["g_out_weight"],
        nw_in=w["norm_in_weight"],
        nb_in=w["norm_in_bias"],
        nw_out=w["norm_out_weight"],
        nb_out=w["norm_out_bias"],
        bg_in=w["g_in_bias"],
        bp_in=w["p_in_bias"],
        bo=w["p_out_bias"],
        bg_out=w["g_out_bias"],
    )


def _af2_triattn_weights(ta: TriangleAttention, infer: Any) -> Any:
    attn = ta.attention
    assert attn.gating_w is not None
    assert attn.gating_b is not None
    lead = attn.query_w.shape[:-3]
    c, h, d = attn.query_w.shape[-3:]
    hd = h * d
    return infer.TriAttnWeights(
        wq=jnp.swapaxes(attn.query_w.reshape(*lead, c, hd), -1, -2),
        wk=jnp.swapaxes(attn.key_w.reshape(*lead, c, hd), -1, -2),
        wv=jnp.swapaxes(attn.value_w.reshape(*lead, c, hd), -1, -2),
        wb=jnp.swapaxes(ta.feat_2d_weights, -1, -2),
        wg=jnp.swapaxes(attn.gating_w.reshape(*lead, c, hd), -1, -2),
        wo=jnp.swapaxes(attn.output_w.reshape(*lead, hd, c), -1, -2),
        nw=ta.query_norm.scale,
        nb=ta.query_norm.offset,
        bg=attn.gating_b.reshape(*lead, hd),
        bo=attn.output_b,
    )


def _prepare_af2_pair(stack: "EvoformerIteration", plan: Any, infer: Any) -> Any:
    return plan.prepare(
        tri_mul_out=_af2_trimul_weights(stack.triangle_multiplication_outgoing, infer),
        tri_mul_in=_af2_trimul_weights(stack.triangle_multiplication_incoming, infer),
        tri_att_start=_af2_triattn_weights(stack.triangle_attention_starting_node, infer),
        tri_att_end=_af2_triattn_weights(stack.triangle_attention_ending_node, infer),
    )


__all__ = [
    "EvoformerIteration",
    "OuterProductMean",
    "Transition",
    "TriangleMultiplication",
    "evoformer_stack",
    "run_evoformer_stack",
]

# The two contractions the configs name (``config.equation``).
_OUTGOING = "ikc,jkc->ijc"
_INCOMING = "kjc,kic->ijc"


def _present[T](*fields: T | None) -> tuple[T, ...]:
    assert all(f is not None for f in fields)
    return fields  # ty: ignore[invalid-explicit-return]


class Transition(eqx.Module):
    """Two-layer ReLU MLP on normalized input (Alg. 9 MSATransition, Alg. 15 PairTransition)."""

    input_layer_norm: LayerNorm
    transition1: Linear
    transition2: Linear

    def __init__(self, config: Config, num_channel: int, *, key: PRNGKeyArray) -> None:
        num_intermediate = int(num_channel * config.num_intermediate_factor)
        k1, k2 = jax.random.split(key)
        self.input_layer_norm = LayerNorm(num_channel)
        self.transition1 = Linear(num_channel, num_intermediate, key=k1, initializer="relu")
        self.transition2 = Linear(num_intermediate, num_channel, key=k2, initializer="zeros")

    def __call__(self, act: Float[Array, "b r c"], mask: Float[Array, "b r"] | None = None) -> Float[Array, "b r c"]:
        del mask
        hidden = self.transition1.weights.shape[-1]
        per_row = act.shape[1] * hidden * 4 if act.ndim == 3 else 0
        return chunked(self._apply, (act,), (0,), chunk_size(act.shape[0], per_row))

    def _apply(self, act: Float[Array, "b r c"]) -> Float[Array, "b r c"]:
        act = self.input_layer_norm(act)
        return self.transition2(jax.nn.relu(self.transition1(act)))


class OuterProductMean(eqx.Module):
    layer_norm_input: LayerNorm
    left_projection: Linear
    right_projection: Linear
    output_w: Float[Array, "c c c_z"]
    output_b: Float[Array, " c_z"]

    def __init__(self, config: Config, msa_channel: int, num_output_channel: int, *, key: PRNGKeyArray) -> None:
        c = config.num_outer_channel
        kl, kr = jax.random.split(key)
        self.layer_norm_input = LayerNorm(msa_channel)
        self.left_projection = Linear(msa_channel, c, key=kl)
        self.right_projection = Linear(msa_channel, c, key=kr)
        self.output_w = jnp.zeros((c, c, num_output_channel))  # zero_init
        self.output_b = jnp.zeros((num_output_channel,))

    def __call__(self, act: Float[Array, "s r c_m"], mask: Float[Array, "s r"]) -> Float[Array, "r r c_z"]:
        mask = mask[..., None]
        act = self.layer_norm_input(act)
        left_act = mask * self.left_projection(act)
        right_act = mask * self.right_projection(act)

        def compute_chunk(left_act: Array) -> Array:
            left_act = jnp.transpose(left_act, [0, 2, 1])
            act = jnp.einsum("acb,ade->dceb", left_act, right_act)
            act = jnp.einsum("dceb,cef->dbf", act, self.output_w) + self.output_b
            return jnp.transpose(act, [1, 0, 2])

        # Chunk the left residue axis when the outer-product intermediate exceeds the memory budget.
        num_res, c = left_act.shape[1], left_act.shape[2]
        chunk = chunk_size(num_res, num_res * c * c * 4)
        act = chunked(compute_chunk, (left_act,), (1,), chunk)
        norm = jnp.einsum("abc,adc->bdc", mask, mask)
        return act / (1e-3 + norm)


class TriangleMultiplication(eqx.Module):
    """The checkpoint selects fused or separate projection and gate weights."""

    # Unfused (AF2).
    layer_norm_input: LayerNorm | None
    left_projection: Linear | None
    right_projection: Linear | None
    left_gate: Linear | None
    right_gate: Linear | None
    center_layer_norm: LayerNorm | None
    # Fused (AF-Multimer v2.3).
    left_norm_input: LayerNorm | None
    projection: Linear | None
    gate: Linear | None
    center_norm: LayerNorm | None
    # Both.
    output_projection: Linear
    gating_linear: Linear
    equation: str = eqx.field(static=True)
    fused: bool = eqx.field(static=True)

    def __init__(self, config: Config, pair_channel: int, *, key: PRNGKeyArray) -> None:
        if config.equation not in (_OUTGOING, _INCOMING):
            raise ValueError(f"unknown triangle multiplication equation {config.equation!r}")
        self.equation = config.equation
        self.fused = bool(config.fuse_projection_weights)
        c, h = pair_channel, config.num_intermediate_channel
        keys = iter(jax.random.split(key, 6))

        def gate_linear(n_out: int) -> Linear:  # final_init (zero_init), bias_init=1
            return Linear(c, n_out, key=next(keys), initializer="zeros", bias_init=1.0)

        self.layer_norm_input = self.left_projection = self.right_projection = None
        self.left_gate = self.right_gate = self.center_layer_norm = None
        self.left_norm_input = self.projection = self.gate = self.center_norm = None
        if self.fused:
            self.left_norm_input = LayerNorm(c, fast_variance=True)
            self.projection = Linear(c, 2 * h, key=next(keys))
            self.gate = gate_linear(2 * h)
            self.center_norm = LayerNorm(h, fast_variance=True)
        else:
            self.layer_norm_input = LayerNorm(c)
            self.left_projection = Linear(c, h, key=next(keys))
            self.right_projection = Linear(c, h, key=next(keys))
            self.left_gate = gate_linear(h)
            self.right_gate = gate_linear(h)
            self.center_layer_norm = LayerNorm(h)
        self.output_projection = Linear(h, c, key=next(keys), initializer="zeros")
        self.gating_linear = gate_linear(c)

    @property
    def outgoing(self) -> bool:
        return self.equation == _OUTGOING

    def __call__(
        self,
        act: Float[Array, "r r c"],
        mask: Float[Array, "r r"],
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "r r c"]:
        c_hidden = self.output_projection.weights.shape[0]
        which = resolve_trimul_kernel(kernel, act, c_hidden=c_hidden, has_bias=True, fast_variance=self.fused)
        if which == "highpairformer":
            return self.shared_update(act, mask, kernel=which)
        if self.fused:
            return self._fused(act, mask)
        return self._unfused(act, mask)

    def _unfused(self, act: Array, mask: Array) -> Array:
        left_projection, right_projection = _present(self.left_projection, self.right_projection)
        left_gate, right_gate = _present(self.left_gate, self.right_gate)
        layer_norm_input, center_layer_norm = _present(self.layer_norm_input, self.center_layer_norm)
        mask = mask[..., None]
        act = layer_norm_input(act)
        input_act = act
        left_proj_act = mask * left_projection(act)
        right_proj_act = mask * right_projection(act)
        left_proj_act = left_proj_act * jax.nn.sigmoid(left_gate(act))
        right_proj_act = right_proj_act * jax.nn.sigmoid(right_gate(act))
        act = jnp.einsum(self.equation, *cast_projection(left_proj_act, right_proj_act)).astype(left_proj_act.dtype)
        act = center_layer_norm(act)
        act = self.output_projection(act)
        return act * jax.nn.sigmoid(self.gating_linear(input_act))

    def _fused(self, act: Array, mask: Array) -> Array:
        projection, gate = _present(self.projection, self.gate)
        left_norm_input, center_norm = _present(self.left_norm_input, self.center_norm)
        mask = mask[..., None]
        h = self.output_projection.weights.shape[-2]
        act = left_norm_input(act)
        proj_act = mask * projection(act)
        proj_act = proj_act * jax.nn.sigmoid(gate(act))
        left_proj_act, right_proj_act = proj_act[..., :h], proj_act[..., h:]
        out = jnp.einsum(self.equation, *cast_projection(left_proj_act, right_proj_act)).astype(left_proj_act.dtype)
        out = center_norm(out)
        out = self.output_projection(out)
        return out * jax.nn.sigmoid(self.gating_linear(act))

    def shared_weights(self) -> dict[str, Any]:
        """This layer's parameters in `triangle_multiplicative_update`'s layout."""
        if self.fused:
            projection, gate = _present(self.projection, self.gate)
            norm_in, norm_out = _present(self.left_norm_input, self.center_norm)
            h = self.output_projection.weights.shape[-2]

            def halves(t: Array | None) -> tuple[Array, Array]:  # [..., 2h] -> left, right
                assert t is not None
                return t[..., :h], t[..., h:]

            p_w, p_b = halves(projection.weights), halves(projection.bias)
            g_w, g_b = halves(gate.weights), halves(gate.bias)
        else:
            left, right = _present(self.left_projection, self.right_projection)
            left_gate, right_gate = _present(self.left_gate, self.right_gate)
            norm_in, norm_out = _present(self.layer_norm_input, self.center_layer_norm)
            p_w, p_b = (left.weights, right.weights), (left.bias, right.bias)
            g_w, g_b = (left_gate.weights, right_gate.weights), (left_gate.bias, right_gate.bias)

        def a_then_b(pair: tuple[Array | None, Array | None]) -> Array:
            first, second = pair if self.outgoing else pair[::-1]
            return jnp.concatenate(_present(first, second), axis=-1)

        return {
            "norm_in_weight": norm_in.scale,
            "norm_in_bias": norm_in.offset,
            "p_in_weight": a_then_b(p_w).mT,
            "p_in_bias": a_then_b(p_b),
            "g_in_weight": a_then_b(g_w).mT,
            "g_in_bias": a_then_b(g_b),
            "norm_out_weight": norm_out.scale,
            "norm_out_bias": norm_out.offset,
            "p_out_weight": self.output_projection.weights.mT,
            "p_out_bias": self.output_projection.bias,
            "g_out_weight": self.gating_linear.weights.mT,
            "g_out_bias": self.gating_linear.bias,
            "fast_variance": self.fused,
        }

    def shared_update(
        self,
        act: Float[Array, "r r c"],
        mask: Float[Array, "r r"],
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "r r c"]:
        """This layer through mufold's shared op (cuEquivariance-capable)."""
        return triangle_multiplicative_update(act, mask, outgoing=self.outgoing, kernel=kernel, **self.shared_weights())


class EvoformerIteration(eqx.Module):
    """One Evoformer block (Alg. 6 lines 2-10; Alg. 18 when `is_extra_msa`)."""

    outer_product_mean: OuterProductMean
    msa_row_attention_with_pair_bias: MSARowAttentionWithPairBias
    msa_column_attention: MSAColumnAttention | None
    msa_column_global_attention: MSAColumnGlobalAttention | None
    msa_transition: Transition
    triangle_multiplication_outgoing: TriangleMultiplication
    triangle_multiplication_incoming: TriangleMultiplication
    triangle_attention_starting_node: TriangleAttention
    triangle_attention_ending_node: TriangleAttention
    pair_transition: Transition
    outer_product_mean_first: bool = eqx.field(static=True)

    def __init__(
        self,
        config: Config,
        msa_channel: int,
        pair_channel: int,
        *,
        is_extra_msa: bool,
        key: PRNGKeyArray,
    ) -> None:
        keys = iter(jax.random.split(key, 9))
        self.outer_product_mean = OuterProductMean(config.outer_product_mean, msa_channel, pair_channel, key=next(keys))
        self.msa_row_attention_with_pair_bias = MSARowAttentionWithPairBias(
            config.msa_row_attention_with_pair_bias, msa_channel, pair_channel, key=next(keys)
        )
        column_key = next(keys)
        self.msa_column_attention = self.msa_column_global_attention = None
        if is_extra_msa:
            self.msa_column_global_attention = MSAColumnGlobalAttention(
                config.msa_column_attention, msa_channel, key=column_key
            )
        else:
            self.msa_column_attention = MSAColumnAttention(config.msa_column_attention, msa_channel, key=column_key)
        self.msa_transition = Transition(config.msa_transition, msa_channel, key=next(keys))
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            config.triangle_multiplication_outgoing, pair_channel, key=next(keys)
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            config.triangle_multiplication_incoming, pair_channel, key=next(keys)
        )
        self.triangle_attention_starting_node = TriangleAttention(
            config.triangle_attention_starting_node, pair_channel, key=next(keys)
        )
        self.triangle_attention_ending_node = TriangleAttention(
            config.triangle_attention_ending_node, pair_channel, key=next(keys)
        )
        self.pair_transition = Transition(config.pair_transition, pair_channel, key=next(keys))
        self.outer_product_mean_first = bool(config.outer_product_mean.first)

    def __call__(
        self,
        msa_act: Float[Array, "s r c_m"],
        pair_act: Float[Array, "r r c_z"],
        msa_mask: Float[Array, "s r"],
        pair_mask: Float[Array, "r r"],
        *,
        kernel: TriangleKernel = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> tuple[Float[Array, "s r c_m"], Float[Array, "r r c_z"]]:
        """Returns the updated `(msa_act, pair_act)`."""
        if self.outer_product_mean_first:
            pair_act = pair_act + self.outer_product_mean(msa_act, msa_mask)

        msa_act = msa_act + self.msa_row_attention_with_pair_bias(msa_act, msa_mask, pair_act)
        column = self.msa_column_global_attention or self.msa_column_attention
        assert column is not None
        msa_act = msa_act + column(msa_act, msa_mask)
        msa_act = msa_act + self.msa_transition(msa_act, msa_mask)

        if not self.outer_product_mean_first:
            pair_act = pair_act + self.outer_product_mean(msa_act, msa_mask)

        if pair_plan is not None and prepared_pair is not None:
            pair_act = pair_plan.apply(pair_act, pair_mask, prepared_pair)
        elif (plan := _plan_af2_pair(self, pair_act, kernel)) is not None:
            infer = cuda_infer(kernel)
            assert infer is not None
            pair_act = plan.apply(pair_act, pair_mask, _prepare_af2_pair(self, plan, infer))
        else:
            pair_act = pair_act + self.triangle_multiplication_outgoing(pair_act, pair_mask, kernel=kernel)
            pair_act = pair_act + self.triangle_multiplication_incoming(pair_act, pair_mask, kernel=kernel)
            pair_act = pair_act + self.triangle_attention_starting_node(pair_act, pair_mask, kernel=kernel)
            pair_act = pair_act + self.triangle_attention_ending_node(pair_act, pair_mask, kernel=kernel)
        pair_act = pair_act + self.pair_transition(pair_act, pair_mask)
        return msa_act, pair_act


def evoformer_stack(
    config: Config,
    msa_channel: int,
    pair_channel: int,
    num_block: int,
    *,
    is_extra_msa: bool,
    key: PRNGKeyArray,
) -> EvoformerIteration:
    """`num_block` Evoformer blocks as one layer-stacked block (Haiku `layer_stack` layout)."""
    return stacked(
        num_block,
        lambda k: EvoformerIteration(config, msa_channel, pair_channel, is_extra_msa=is_extra_msa, key=k),
        key,
    )


def run_evoformer_stack(
    stack: EvoformerIteration,
    msa_act: Float[Array, "s r c_m"],
    pair_act: Float[Array, "r r c_z"],
    msa_mask: Float[Array, "s r"],
    pair_mask: Float[Array, "r r"],
    *,
    kernel: TriangleKernel = "auto",
    unroll: int = 1,
) -> tuple[Float[Array, "s r c_m"], Float[Array, "r r c_z"]]:
    """Apply a layer-stacked `EvoformerIteration` block by block (`lax.scan`)."""
    params, static = eqx.partition(stack, eqx.is_array)
    sample = eqx.combine(jax.tree.map(lambda a: a[0], params), static)
    plan = _plan_af2_pair(sample, pair_act, kernel)
    if plan is None:

        def apply(block: EvoformerIteration, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            return block(*carry, msa_mask, pair_mask, kernel=kernel)

        return scan_stacked(stack, (msa_act, pair_act), apply, unroll=unroll)

    infer = cuda_infer(kernel)
    assert infer is not None
    prepared = _prepare_af2_pair(stack, plan, infer)

    def step(carry: tuple[Array, Array], xs: tuple[EvoformerIteration, Any]) -> tuple[tuple[Array, Array], None]:
        block_params, q_params = xs
        block = eqx.combine(block_params, static)
        return block(*carry, msa_mask, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params), None

    out, _ = jax.lax.scan(step, (msa_act, pair_act), (params, prepared), unroll=unroll)
    return out
