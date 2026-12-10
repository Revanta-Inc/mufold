import math
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.alphafold3.norm import AdaptiveLayerNorm
from mufold.nn.attention import Attention, _cudnn_attention_enabled, _pair_bias_row_chunked
from mufold.nn.kernels import cuda_dt, cuda_rt_available
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype
from mufold.nn.scan import Stacked, stack_blocks

__all__ = [
    "AtomTransformer",
    "AttentionCondition",
    "AttentionPairBias",
    "BlockCondition",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerBlock",
    "DtWeights",
    "FoldedConditioning",
    "Prepared",
    "TransitionCondition",
]

type Modulation = tuple[Array, Array]  # adaptive layer norm (scale, shift)
type DtWeights = Any


class AttentionCondition(NamedTuple):
    ln_a: Modulation | None
    ln_kv: Modulation | None
    gate: Array | None  # sigmoid(linear_a_last(s))


class TransitionCondition(NamedTuple):
    adaln: Modulation
    gate: Array  # sigmoid(linear_s(s))


class BlockCondition(NamedTuple):
    attention: AttentionCondition
    transition: TransitionCondition


class FoldedConditioning(NamedTuple):
    """Every block's conditioning projections, stacked `[depth, ..., c_s]` with the adaLN scales folded in."""

    modulation: Array  # attention then transition adaLN (scale, shift): [depth, 4 * c_a, c_s]
    modulation_bias: Array
    gates: Array  # attention then transition output gate: [depth, 2 * c_a, c_s]
    gate_bias: Array

    def nbytes(self, s: Array) -> int:
        """The float32 bytes `project(s, ...)` computes."""
        depth, width = self.modulation.shape[0], self.modulation.shape[1] + self.gates.shape[1]
        return math.prod(s.shape[:-1]) * depth * width * 4

    def project(self, s: Array, eps: float) -> BlockCondition:
        """Every block's condition, `[depth, ..., c_a]`, from one product per input instead of six per block.

        With few rows a product per block cannot fill the GPU; one over every block's weights can (colabfold-metal
        folds its conditioning the same way).
        """
        depth = self.modulation.shape[0]
        x = s.astype(jnp.float32)
        centered = x - x.mean(-1, keepdims=True)
        normed = centered * jax.lax.rsqrt(jnp.mean(centered**2, -1, keepdims=True) + eps)

        def by_block(x: Array, w: Array, b: Array) -> Array:
            out = x @ w.reshape(-1, w.shape[-1]).T + b.ravel()
            return jnp.moveaxis(out.reshape(*out.shape[:-1], depth, -1), -2, 0)

        scale1, shift1, scale2, shift2 = jnp.split(by_block(normed, self.modulation, self.modulation_bias), 4, axis=-1)
        gate1, gate2 = jnp.split(jax.nn.sigmoid(by_block(x, self.gates, self.gate_bias)), 2, axis=-1)
        scale1, shift1, scale2, shift2, gate1, gate2 = (
            y.astype(s.dtype) for y in (jax.nn.sigmoid(scale1), shift1, jax.nn.sigmoid(scale2), shift2, gate1, gate2)
        )
        return BlockCondition(
            AttentionCondition((scale1, shift1), None, gate1), TransitionCondition((scale2, shift2), gate2)
        )


class Prepared(NamedTuple):
    """Per-block tensors fixed across denoising steps, stacked along axis 0."""

    bias: Array | None
    condition: BlockCondition | None
    dt_bundle: DtWeights | None = None
    folded: FoldedConditioning | None = None  # projects `condition` for a new `s` when that is None


# Every block's condition is projected before the blocks run while it takes no more than this.
_FOLDED_CONDITION_BYTES = 256 << 20


class AttentionPairBias(eqx.Module):
    layernorm_a: AdaptiveLayerNorm | LayerNorm
    layernorm_kv: AdaptiveLayerNorm | LayerNorm | None
    attention: Attention
    layernorm_z: LayerNorm
    linear_nobias_z: Linear
    linear_a_last: Linear | None
    n_heads: int = eqx.field(static=True)
    has_s: bool = eqx.field(static=True)
    cross_attention_mode: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        has_s: bool = True,
        create_offset_ln_z: bool = False,
        n_heads: int = 16,
        c_a: int = 768,
        c_s: int = 384,
        c_z: int = 128,
        biasinit: float = -2.0,
        cross_attention_mode: bool = False,
    ) -> None:
        if c_a % n_heads:
            raise ValueError(f"{c_a=} must be divisible by {n_heads=}")
        keys = jax.random.split(key, 5)

        def make_norm(k: PRNGKeyArray) -> AdaptiveLayerNorm | LayerNorm:
            return AdaptiveLayerNorm(c_a=c_a, c_s=c_s, key=k) if has_s else LayerNorm(c_a)

        self.layernorm_a = make_norm(keys[0])
        self.layernorm_kv = make_norm(keys[1]) if cross_attention_mode else None
        self.attention = Attention(
            c_q=c_a,
            c_k=c_a,
            c_v=c_a,
            c_hidden=c_a // n_heads,
            num_heads=n_heads,
            key=keys[2],
            gating=True,
            q_linear_bias=True,
            # adaLN-Zero supplies the zeroed path when `s` conditions the block.
            zero_init=not has_s,
        )
        self.layernorm_z = LayerNorm(c_z, create_offset=create_offset_ln_z)
        # Algorithm 24 line 8 is a scalar; here it is one bias per head.
        self.linear_nobias_z = Linear(c_z, n_heads, key=keys[3], use_bias=False)
        self.linear_a_last = Linear(c_s, c_a, key=keys[4], initializer="zeros", bias_init=biasinit) if has_s else None
        self.n_heads = n_heads
        self.has_s = has_s
        self.cross_attention_mode = cross_attention_mode

    def condition(self, s: Float[Array, "... n c_s"] | None) -> AttentionCondition:
        if not self.has_s:
            return AttentionCondition(None, None, None)
        if s is None:
            raise ValueError("this block was built with has_s=True but got s=None")
        assert isinstance(self.layernorm_a, AdaptiveLayerNorm)
        assert self.linear_a_last is not None
        ln_kv = None
        if self.layernorm_kv is not None:
            assert isinstance(self.layernorm_kv, AdaptiveLayerNorm)
            ln_kv = self.layernorm_kv.condition(s)
        return AttentionCondition(
            ln_a=self.layernorm_a.condition(s),
            ln_kv=ln_kv,
            gate=jax.nn.sigmoid(self.linear_a_last(s)),
        )

    def pair_bias(
        self,
        z: Float[Array, "... n n c_z"] | Float[Array, "... t q k c_z"],
        *,
        local: bool = False,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
    ) -> Array:
        """The per-head logit bias, heads in front of the pair axes."""
        out_dtype = compute_dtype() or jnp.result_type(z.dtype, self.linear_nobias_z.weight.dtype)
        if (
            not local
            and z.ndim >= 3
            and z.shape[-3] == z.shape[-2]
            and self.layernorm_z.weight is not None
            and self.linear_nobias_z.bias is None
            and self.linear_nobias_z.precision is None
            and (dt := cuda_dt()) is not None
            and dt.has_pair_bias_ln(z.dtype, out_dtype, int(z.shape[-1]), self.n_heads)
        ):
            bias = dt.pair_bias_ln(
                z,
                self.layernorm_z.weight,
                self.layernorm_z.bias,
                self.linear_nobias_z.weight,
                eps=self.layernorm_z.eps,
                out_dtype=out_dtype,
            )
        elif local:
            bias = jnp.moveaxis(self.linear_nobias_z(self.layernorm_z(z)), -1, -4)
        else:
            bias = _pair_bias_row_chunked(z, self.layernorm_z, self.linear_nobias_z, heads_first=True)
        if extra_attn_bias is not None:
            if local:
                raise ValueError("extra_attn_bias is not supported on the local path")
            # Right-aligned broadcasting puts this on the pair axes; the head
            # axis needs making explicit first.
            if extra_attn_bias.ndim == bias.ndim - 1:
                extra_attn_bias = jnp.expand_dims(extra_attn_bias, axis=-3)
            bias = bias + extra_attn_bias.astype(bias.dtype)
        return bias

    def _normalize(self, norm: AdaptiveLayerNorm | LayerNorm, a: Array, modulation: Modulation | None) -> Array:
        if isinstance(norm, AdaptiveLayerNorm):
            assert modulation is not None
            return norm.modulate(a, modulation)
        return norm(a)

    def __call__(
        self,
        a: Float[Array, "... n c_a"],
        s: Float[Array, "... n c_s"] | None,
        z: Float[Array, "... n n c_z"] | Float[Array, "... t q k c_z"] | None,
        *,
        n_queries: int | None = None,
        n_keys: int | None = None,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        bias: Array | None = None,
        condition: AttentionCondition | None = None,
    ) -> Float[Array, "... n c_a"]:
        local = bool(n_queries and n_keys)
        if condition is None:
            condition = self.condition(s)
        if bias is None:
            if z is None:
                raise ValueError("need either the pair representation or its bias")
            bias = self.pair_bias(z, local=local, extra_attn_bias=extra_attn_bias)
        elif extra_attn_bias is not None:
            raise ValueError("fold extra_attn_bias into the precomputed bias instead")

        a_norm = self._normalize(self.layernorm_a, a, condition.ln_a)
        # Key and value normalization takes the already normalized query stream as input.
        kv_norm = self.layernorm_kv
        kv = a_norm if kv_norm is None else self._normalize(kv_norm, a_norm, condition.ln_kv)

        if local:
            a = self.attention(q_x=a_norm, kv_x=kv, trunked_attn_bias=bias, n_queries=n_queries, n_keys=n_keys)
        else:
            a = self.attention(q_x=a_norm, kv_x=kv, attn_bias=bias)

        if condition.gate is not None:
            a = condition.gate * a
        return a


class ConditionedTransitionBlock(eqx.Module):
    adaln: AdaptiveLayerNorm
    linear_nobias_a1: Linear
    linear_nobias_a2: Linear
    linear_nobias_b: Linear
    linear_s: Linear

    def __init__(self, c_a: int, c_s: int, *, key: PRNGKeyArray, n: int = 2, biasinit: float = -2.0) -> None:
        keys = jax.random.split(key, 5)
        self.adaln = AdaptiveLayerNorm(c_a=c_a, c_s=c_s, key=keys[0])
        self.linear_nobias_a1 = Linear(c_a, n * c_a, key=keys[1], use_bias=False, initializer="relu")
        self.linear_nobias_a2 = Linear(c_a, n * c_a, key=keys[2], use_bias=False, initializer="relu")
        self.linear_nobias_b = Linear(n * c_a, c_a, key=keys[3], use_bias=False)
        self.linear_s = Linear(c_s, c_a, key=keys[4], initializer="zeros", bias_init=biasinit)

    def condition(self, s: Float[Array, "... n c_s"]) -> TransitionCondition:
        return TransitionCondition(self.adaln.condition(s), jax.nn.sigmoid(self.linear_s(s)))

    def __call__(
        self,
        a: Float[Array, "... n c_a"],
        s: Float[Array, "... n c_s"] | None,
        condition: TransitionCondition | None = None,
    ) -> Float[Array, "... n c_a"]:
        if condition is None:
            if s is None:
                raise ValueError("need either s or its precomputed condition")
            condition = self.condition(s)
        a = self.adaln.modulate(a, condition.adaln)
        b = jax.nn.silu(self.linear_nobias_a1(a)) * self.linear_nobias_a2(a)
        return condition.gate * self.linear_nobias_b(b)


class DiffusionTransformerBlock(eqx.Module):
    attention_pair_bias: AttentionPairBias
    conditioned_transition_block: ConditionedTransitionBlock
    n_heads: int = eqx.field(static=True)

    def __init__(
        self,
        c_a: int,
        c_s: int,
        c_z: int,
        n_heads: int,
        *,
        key: PRNGKeyArray,
        biasinit: float = -2.0,
        cross_attention_mode: bool = False,
    ) -> None:
        key_attn, key_ff = jax.random.split(key)
        self.attention_pair_bias = AttentionPairBias(
            has_s=True,
            create_offset_ln_z=False,
            n_heads=n_heads,
            c_a=c_a,
            c_s=c_s,
            c_z=c_z,
            biasinit=biasinit,
            cross_attention_mode=cross_attention_mode,
            key=key_attn,
        )
        self.conditioned_transition_block = ConditionedTransitionBlock(
            c_a=c_a, c_s=c_s, n=2, biasinit=biasinit, key=key_ff
        )
        self.n_heads = n_heads

    def condition(self, s: Float[Array, "... n c_s"]) -> BlockCondition:
        return BlockCondition(self.attention_pair_bias.condition(s), self.conditioned_transition_block.condition(s))

    def __call__(
        self,
        a: Float[Array, "... n c_a"],
        s: Float[Array, "... n c_s"] | None,
        z: Float[Array, "... n n c_z"] | Float[Array, "... t q k c_z"] | None,
        *,
        n_queries: int | None = None,
        n_keys: int | None = None,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        bias: Array | None = None,
        condition: BlockCondition | None = None,
    ) -> Float[Array, "... n c_a"]:
        a = a + self.attention_pair_bias(
            a,
            s,
            z,
            n_queries=n_queries,
            n_keys=n_keys,
            extra_attn_bias=extra_attn_bias,
            bias=bias,
            condition=None if condition is None else condition.attention,
        )
        return a + self.conditioned_transition_block(a, s, None if condition is None else condition.transition)


class DiffusionTransformer(eqx.Module):
    """AF3 Algorithm 23: a stack of conditioned, pair-biased transformer blocks."""

    blocks: list[DiffusionTransformerBlock] | Stacked

    def __init__(
        self,
        c_a: int,
        c_s: int,
        c_z: int,
        n_blocks: int,
        n_heads: int,
        *,
        key: PRNGKeyArray,
        cross_attention_mode: bool = False,
    ) -> None:
        self.blocks = [
            DiffusionTransformerBlock(
                c_a=c_a,
                c_s=c_s,
                c_z=c_z,
                n_heads=n_heads,
                cross_attention_mode=cross_attention_mode,
                key=block_key,
            )
            for block_key in jax.random.split(key, n_blocks)
        ]

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def n_heads(self) -> int:
        """Attention heads per block (0 without blocks)."""
        if isinstance(self.blocks, Stacked):
            return self.blocks.static.n_heads
        return self.blocks[0].n_heads if self.blocks else 0

    def _prepare_dt_weights(self) -> DtWeights | None:
        dt = cuda_dt()
        if dt is None or compute_dtype() != jnp.bfloat16 or not self.blocks:
            return None
        stacked, static = stack_blocks(self.blocks, "Transformer")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        apb = sample.attention_pair_bias
        ctb = sample.conditioned_transition_block
        if (
            not apb.has_s
            or apb.cross_attention_mode
            or apb.n_heads != 16
            or apb.attention.linear_q.in_features != 768
            or apb.attention.linear_q.out_features != 768
            or apb.attention.linear_q.bias is None
            or apb.attention.linear_g is None
            or apb.linear_a_last is None
            or apb.linear_a_last.bias is None
            or not isinstance(apb.layernorm_a, AdaptiveLayerNorm)
            or apb.layernorm_a.layernorm_s.weight is None
            or apb.layernorm_a.linear_s.bias is None
            or apb.layernorm_a.linear_nobias_s.bias is not None
            or apb.layernorm_a.layernorm_a.eps != 1e-5
            or apb.layernorm_a.layernorm_s.eps != 1e-5
            or ctb.adaln.layernorm_s.weight is None
            or ctb.adaln.linear_s.bias is None
            or ctb.adaln.linear_nobias_s.bias is not None
            or ctb.adaln.layernorm_a.eps != 1e-5
            or ctb.adaln.layernorm_s.eps != 1e-5
            or ctb.linear_nobias_b.in_features != 1536
            or ctb.linear_s.bias is None
        ):
            return None

        st: Any = stacked
        return dt.prepare_diffusion_transformer(
            w_sn1=st.attention_pair_bias.layernorm_a.layernorm_s.weight,
            w_sc1=st.attention_pair_bias.layernorm_a.linear_s.weight,
            b_sc1=st.attention_pair_bias.layernorm_a.linear_s.bias,
            w_sh1=st.attention_pair_bias.layernorm_a.linear_nobias_s.weight,
            w_sn2=st.conditioned_transition_block.adaln.layernorm_s.weight,
            w_sc2=st.conditioned_transition_block.adaln.linear_s.weight,
            b_sc2=st.conditioned_transition_block.adaln.linear_s.bias,
            w_sh2=st.conditioned_transition_block.adaln.linear_nobias_s.weight,
            w_g1=st.attention_pair_bias.linear_a_last.weight,
            b_g1=st.attention_pair_bias.linear_a_last.bias,
            w_g2=st.conditioned_transition_block.linear_s.weight,
            b_g2=st.conditioned_transition_block.linear_s.bias,
            wqkvg=jnp.concatenate(
                [
                    st.attention_pair_bias.attention.linear_q.weight,
                    st.attention_pair_bias.attention.linear_k.weight,
                    st.attention_pair_bias.attention.linear_v.weight,
                    st.attention_pair_bias.attention.linear_g.weight,
                ],
                axis=1,
            ),
            q_bias=st.attention_pair_bias.attention.linear_q.bias,
            wo=st.attention_pair_bias.attention.linear_o.weight,
            wup=jnp.concatenate(
                [
                    st.conditioned_transition_block.linear_nobias_a1.weight,
                    st.conditioned_transition_block.linear_nobias_a2.weight,
                ],
                axis=1,
            ),
            wdn=st.conditioned_transition_block.linear_nobias_b.weight,
        )

    def fold_conditioning(self) -> FoldedConditioning | None:
        """Every block's conditioning weights for `FoldedConditioning.project`; None when a block's do not fold."""
        if not self.blocks:
            return None
        st = eqx.combine(*stack_blocks(self.blocks, "Transformer"))
        apb, ctb = st.attention_pair_bias, st.conditioned_transition_block
        attn_norm, attn_gate = apb.layernorm_a, apb.linear_a_last
        if (
            apb.cross_attention_mode
            or not isinstance(attn_norm, AdaptiveLayerNorm)
            or attn_gate is None
            or attn_gate.bias is None
            or ctb.linear_s.bias is None
            or attn_norm.layernorm_s.eps != ctb.adaln.layernorm_s.eps
        ):
            return None
        weights, biases = [], []
        for norm in (attn_norm, ctb.adaln):
            gamma, offset = norm.layernorm_s.weight, norm.linear_s.bias
            if (
                gamma is None
                or offset is None
                or norm.layernorm_s.bias is not None
                or norm.linear_nobias_s.bias is not None
            ):
                return None
            # Both adaLNs normalize the same `s`: fold each one's learned scale into its weights.
            weights += [norm.linear_s.weight * gamma[:, None, :], norm.linear_nobias_s.weight * gamma[:, None, :]]
            biases += [offset, jnp.zeros_like(offset)]
        packed = (
            jnp.concatenate(weights, axis=1),
            jnp.concatenate(biases, axis=1),
            jnp.concatenate((attn_gate.weight, ctb.linear_s.weight), axis=1),
            jnp.concatenate((attn_gate.bias, ctb.linear_s.bias), axis=1),
        )
        return FoldedConditioning(*(x.astype(jnp.float32) for x in packed))

    def prepare(
        self,
        s: Float[Array, "... n c_s"] | None = None,
        z: Float[Array, "... n n c_z"] | Float[Array, "... t q k c_z"] | None = None,
        *,
        local: bool = False,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
    ) -> Prepared:
        """Every block's pair bias (from `z`) and/or conditioning (from `s`), stacked. Without `s`, the folded
        conditioning weights project it at each call instead."""

        def stack(fn: Callable[[DiffusionTransformerBlock], Any]) -> Any:
            if isinstance(self.blocks, Stacked):  # prestacked weights: one block at a time (see Stacked.map)
                return self.blocks.map(fn)
            return jax.tree.map(lambda *xs: jnp.stack(xs), *[fn(b) for b in self.blocks])

        bias = condition = None
        if z is not None:
            bias = stack(lambda b: b.attention_pair_bias.pair_bias(z, local=local, extra_attn_bias=extra_attn_bias))
        if s is not None:
            condition = stack(lambda b: b.condition(s))
        dt_bundle = self._prepare_dt_weights() if (z is not None and not local and s is None) else None
        folded = self.fold_conditioning() if s is None and not local and dt_bundle is None else None
        return Prepared(bias, condition, dt_bundle, folded)  # ty: ignore[invalid-argument-type]

    def __call__(
        self,
        a: Float[Array, "... n c_a"],
        s: Float[Array, "... n c_s"] | None,
        z: Float[Array, "... n n c_z"] | Float[Array, "... t q k c_z"] | None,
        *,
        n_queries: int | None = None,
        n_keys: int | None = None,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        prepared: Prepared | None = None,
    ) -> Float[Array, "... n c_a"]:
        """`prepared` comes from `prepare`; its biases already include `extra_attn_bias`, which must then not be passed
        again.
        """
        if prepared is not None and prepared.bias is not None:
            extra_attn_bias = None  # folded into the prepared biases
        if not self.blocks:
            return a
        s_batch = math.prod(a.shape[:-2])
        if (
            prepared is not None
            and prepared.dt_bundle is not None
            and prepared.bias is not None
            and prepared.condition is None
            and s is not None
            and not (n_queries and n_keys)
            and (dt := cuda_dt()) is not None
            and (_cudnn_attention_enabled(48) or cuda_rt_available())
            and math.prod(a.shape[:-1]) <= dt.MAX_DT_TOKENS
            and (prepared.bias.ndim == 4 or (prepared.bias.ndim == 5 and prepared.bias.shape[1] in (1, s_batch)))
            and math.prod(s.shape[:-2]) in (1, s_batch)
        ):
            return self._call_dt_cuda(a, s, prepared.bias, prepared.dt_bundle, dt)
        # One block body, scanned over a stacked view of the blocks (the
        # denoiser runs 24 per evaluation; unrolled they dominated its compile
        # time). Prepared per-block tensors are scanned alongside.
        stacked, static = stack_blocks(self.blocks, "Transformer")
        scan_prepared = None
        if prepared is not None:
            condition, folded = prepared.condition, prepared.folded
            if (
                condition is None
                and folded is not None
                and s is not None
                and folded.nbytes(s) <= _FOLDED_CONDITION_BYTES
            ):
                norm = static.attention_pair_bias.layernorm_a
                assert isinstance(norm, AdaptiveLayerNorm)  # only adaLN blocks fold
                condition = folded.project(s, norm.layernorm_s.eps)
            scan_prepared = (prepared.bias, condition)

        def step(a: Array, xs: tuple) -> tuple[Array, None]:
            params, this = xs
            block = eqx.combine(params, static)
            return block(
                a,
                s,
                z,
                n_queries=n_queries,
                n_keys=n_keys,
                extra_attn_bias=extra_attn_bias,
                bias=None if this is None else this[0],
                condition=None if this is None else this[1],
            ), None

        a, _ = jax.lax.scan(step, a, (stacked, scan_prepared))
        return a

    def _call_dt_cuda(self, a: Array, s: Array, biases: Array, bundle: DtWeights, dt: Any) -> Float[Array, "... n c_a"]:
        return dt.run_diffusion_transformer(
            a, s, biases, bundle, ffn_mode=0, fp32_residual=True, preserve_input_dtype=True
        )


class AtomTransformer(eqx.Module):
    diffusion_transformer: DiffusionTransformer
    n_queries: int = eqx.field(static=True)
    n_keys: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        c_atom: int = 128,
        c_atompair: int = 16,
        n_blocks: int = 3,
        n_heads: int = 4,
        n_queries: int = 32,
        n_keys: int = 128,
    ) -> None:
        self.diffusion_transformer = DiffusionTransformer(
            c_a=c_atom,
            c_s=c_atom,
            c_z=c_atompair,
            n_blocks=n_blocks,
            n_heads=n_heads,
            cross_attention_mode=True,
            key=key,
        )
        self.n_queries = n_queries
        self.n_keys = n_keys

    def _check_window(self, p: Array) -> None:
        window = p.shape[-3:-1]
        if window != (self.n_queries, self.n_keys):
            raise ValueError(f"pair embedding is blocked as {window}, expected ({self.n_queries}, {self.n_keys})")

    def prepare(
        self,
        c: Float[Array, "... n_atom c_atom"],
        p: Float[Array, "... t n_queries n_keys c_atompair"],
        *,
        atom_mask: Array | None = None,
    ) -> Prepared:
        """Every block's window biases and conditioning, for a fixed `c` and `p`."""
        self._check_window(p)
        if not self.diffusion_transformer.blocks:
            return Prepared(None, None)
        prepared = self.diffusion_transformer.prepare(c, p, local=True)
        if atom_mask is not None:
            from mufold.nn.alphafold3.utils import block_qk

            _, keys = block_qk(atom_mask, self.n_queries, self.n_keys, axis=-1)
            # An allocated atom buffer can be larger than the real structure.
            # ref_mask alone only masks input features; attention must exclude
            # absent keys at every layer, including the final partial window.
            assert prepared.bias is not None
            prepared = prepared._replace(bias=prepared.bias + jnp.where(keys, 0.0, -1e9)[:, None, :])
        return prepared

    def __call__(
        self,
        q: Float[Array, "... n_atom c_atom"],
        c: Float[Array, "... n_atom c_atom"] | None,
        p: Float[Array, "... t n_queries n_keys c_atompair"] | None,
        *,
        prepared: Prepared | None = None,
        atom_mask: Array | None = None,
    ) -> Float[Array, "... n_atom c_atom"]:
        if p is not None:
            self._check_window(p)
        if atom_mask is not None and prepared is None:
            if c is None or p is None:
                raise ValueError("atom masking needs conditioning or a masked prepared cache")
            prepared = self.prepare(c, p, atom_mask=atom_mask)
        out = self.diffusion_transformer(q, c, p, n_queries=self.n_queries, n_keys=self.n_keys, prepared=prepared)
        return out if atom_mask is None else jnp.where(atom_mask[:, None], out, 0)
