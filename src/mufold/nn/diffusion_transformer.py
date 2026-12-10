import math
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.nn.attention import AttentionPairBias, _cudnn_attention_enabled
from mufold.nn.kernels import cuda_dt, cuda_dt_op, cuda_rt_available
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, cast, compute_dtype, env_threshold
from mufold.nn.scan import Stacked, stack_blocks

__all__ = [
    "AdaLN",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerLayer",
    "DtWeights",
    "LayerCondition",
    "Modulation",
    "TokenProjections",
    "TransitionCondition",
    "swiglu",
]


type DtWeights = Any
type Modulation = tuple[Array, Array]  # AdaLN (scale, shift)


class TransitionCondition(NamedTuple):
    adaln: Modulation
    gate: Array  # sigmoid(output_projection[0](s))


class LayerCondition(NamedTuple):
    adaln: Modulation
    gate: Array
    transition: TransitionCondition


class TokenConditioning(NamedTuple):
    modulation: Array
    modulation_bias: Array
    gates: Array
    gate_bias: Array

    @classmethod
    def pack(cls, layers: "DiffusionTransformerLayer") -> "TokenConditioning | None":
        mods = (layers.adaln, layers.transition.adaln)
        att_gate, ff_gate = layers.output_projection[0], layers.transition.output_projection[0]
        if mods[0].s_norm.eps != mods[1].s_norm.eps or att_gate.bias is None or ff_gate.bias is None:
            return None
        # Both AdaLNs normalize the same timestep input. Fold the learned
        # channel scales into their projection weights once per rollout.
        weights, biases = [], []
        for mod in mods:
            gamma, offset = mod.s_norm.weight, mod.s_scale.bias
            if gamma is None or offset is None or mod.s_norm.bias is not None or mod.s_bias.bias is not None:
                return None
            weights.extend(p.weight * gamma[:, None, :] for p in (mod.s_scale, mod.s_bias))
            biases.extend((offset, jnp.zeros_like(offset)))
        packed = (
            jnp.concatenate(weights, axis=1),
            jnp.concatenate(biases, axis=1),
            jnp.concatenate((att_gate.weight, ff_gate.weight), axis=1),
            jnp.concatenate((att_gate.bias, ff_gate.bias), axis=1),
        )
        return cls(*(x.astype(jnp.float32) for x in packed))

    def project(self, s: Array, normed_s: Array) -> LayerCondition:
        return _layer_condition(normed_s @ self.modulation.T + self.modulation_bias, s @ self.gates.T + self.gate_bias)

    def project_stacked(self, s: Array, normed_s: Array) -> LayerCondition:
        """Every layer's condition, `[depth, ..., c]`, from one product per input instead of one per layer.

        With few rows a product per layer cannot fill the GPU; one over every layer's weights can (colabfold-metal
        folds its conditioning the same way).
        """
        depth = self.modulation.shape[0]

        def by_layer(x: Array) -> Array:
            return jnp.moveaxis(x.reshape(*x.shape[:-1], depth, -1), -2, 0)

        modulation = normed_s @ self.modulation.reshape(-1, self.modulation.shape[-1]).T + self.modulation_bias.ravel()
        gates = s @ self.gates.reshape(-1, self.gates.shape[-1]).T + self.gate_bias.ravel()
        return _layer_condition(by_layer(modulation), by_layer(gates))

    def stacked_nbytes(self, s: Array) -> int:
        """The bytes `project_stacked(s, ...)` returns."""
        width = self.modulation.shape[0] * (self.modulation.shape[1] + self.gates.shape[1])
        return math.prod(s.shape[:-1]) * width * 4


def _layer_condition(modulation: Array, gates: Array) -> LayerCondition:
    scale1, shift1, scale2, shift2 = jnp.split(modulation, 4, axis=-1)
    gate1, gate2 = jnp.split(jax.nn.sigmoid(gates), 2, axis=-1)
    return LayerCondition(
        (jax.nn.sigmoid(scale1), shift1),
        gate1,
        TransitionCondition((jax.nn.sigmoid(scale2), shift2), gate2),
    )


# Every layer's condition is projected before the layers run while it takes no more than this.
_STACKED_CONDITION_BYTES = 256 << 20


class TokenProjections(NamedTuple):
    qkvg: Array
    transition_up: Array
    conditioning: TokenConditioning | None = None


def swiglu(x: Array) -> Array:
    x, gates = jnp.split(x, 2, axis=-1)
    return jax.nn.silu(gates) * x


def _gate(c_in: int, c_out: int, key: PRNGKeyArray) -> Linear:
    return Linear(c_in, c_out, key=key, initializer="zeros", bias_init=-2.0)


class AdaLN(eqx.Module):
    a_norm: LayerNorm
    s_norm: LayerNorm
    s_scale: Linear
    s_bias: Linear

    def __init__(self, dim: int, dim_single_cond: int, *, key: PRNGKeyArray) -> None:
        k1, k2 = jax.random.split(key)
        self.a_norm = LayerNorm(dim, create_scale=False, create_offset=False)
        self.s_norm = LayerNorm(dim_single_cond, create_offset=False)
        self.s_scale = linear(dim_single_cond, dim, k1, bias=True)
        self.s_bias = linear(dim_single_cond, dim, k2)

    def condition(self, s: Array) -> Modulation:
        s = self.s_norm(s)
        return jax.nn.sigmoid(self.s_scale(s)), self.s_bias(s)

    def modulate(self, a: Array, condition: Modulation) -> Array:
        scale, shift = condition
        return scale * self.a_norm(a) + shift

    def __call__(self, a: Array, s: Array) -> Array:
        return self.modulate(a, self.condition(s))


class ConditionedTransitionBlock(eqx.Module):
    adaln: AdaLN
    swish_gate: list  # nn.Sequential(LinearNoBias, SwiGLU)
    a_to_b: Linear
    b_to_a: Linear
    output_projection: list  # nn.Sequential(Linear, Sigmoid)

    def __init__(self, dim_single: int, dim_single_cond: int, expansion_factor: int = 2, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 5)
        inner = dim_single * expansion_factor
        self.adaln = AdaLN(dim_single, dim_single_cond, key=keys[0])
        self.swish_gate = [linear(dim_single, inner * 2, keys[1]), eqx.nn.Lambda(swiglu)]
        self.a_to_b = linear(dim_single, inner, keys[2])
        self.b_to_a = linear(inner, dim_single, keys[3])
        self.output_projection = [
            _gate(dim_single_cond, dim_single, keys[4]),
            eqx.nn.Lambda(jax.nn.sigmoid),
        ]

    def condition(self, s: Array) -> TransitionCondition:
        return TransitionCondition(self.adaln.condition(s), self.output_projection[1](self.output_projection[0](s)))

    def __call__(
        self, a: Array, s: Array | None, condition: TransitionCondition | None = None, *, up_weight: Array | None = None
    ) -> Array:
        if condition is None:
            assert s is not None
            condition = self.condition(s)
        a = self.adaln.modulate(a, condition.adaln)
        if up_weight is None:
            b = self.swish_gate[1](self.swish_gate[0](a)) * self.a_to_b(a)
        else:
            (a_proj,) = cast(a)
            signal, gate, linear = jnp.split(a_proj @ up_weight.T, 3, axis=-1)
            b = (jax.nn.silu(gate) * signal) * linear
        return condition.gate * self.b_to_a(b)


class DiffusionTransformerLayer(eqx.Module):
    """One conditioned transformer block."""

    adaln: AdaLN
    pair_bias_attn: AttentionPairBias
    output_projection_linear: Linear
    output_projection: list
    transition: ConditionedTransitionBlock
    fp32_residual: bool = eqx.field(static=True)
    fp32_conditions: bool = eqx.field(static=True)

    def __init__(
        self,
        heads: int,
        dim: int,
        dim_single_cond: int,
        dim_pairwise: int | None,
        *,
        compute_pair_bias: bool = True,
        fp32_attention: bool = False,
        fp32_residual: bool = True,
        fp32_conditions: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 4)
        self.adaln = AdaLN(dim, dim_single_cond, key=keys[0])
        self.pair_bias_attn = AttentionPairBias(
            dim,
            dim_pairwise,
            heads,
            initial_norm=False,
            compute_pair_bias=compute_pair_bias,
            fp32_core=fp32_attention,
            key=keys[1],
        )
        self.output_projection_linear = _gate(dim_single_cond, dim, keys[2])
        self.output_projection = [self.output_projection_linear, eqx.nn.Lambda(jax.nn.sigmoid)]
        self.transition = ConditionedTransitionBlock(dim, dim_single_cond, key=keys[3])
        self.fp32_residual = fp32_residual
        self.fp32_conditions = fp32_conditions

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        if not self.fp32_conditions:
            return ()
        return (
            self.adaln,
            self.output_projection_linear,
            self.output_projection,
            self.transition.adaln,
            self.transition.output_projection,
        )

    def _widen(self, x: Array) -> Array:
        return x.astype(jnp.float32) if self.fp32_residual else x

    def condition(self, s: Array) -> LayerCondition:
        return LayerCondition(
            self.adaln.condition(s),
            self.output_projection[1](self.output_projection[0](s)),
            self.transition.condition(s),
        )

    def __call__(
        self,
        a: Array,
        s: Array | None,
        bias: Array,
        mask: Array,
        to_keys=None,  # noqa: ANN001  (a callable mapping queries to key windows)
        condition: LayerCondition | None = None,
        *,
        bias_includes_mask: bool = False,
        projections: TokenProjections | None = None,
    ) -> Array:
        if condition is None:
            assert s is not None
            condition = self.condition(s)
        b = self.adaln.modulate(a, condition.adaln)
        b = self.pair_bias_attn(
            b,
            bias,
            mask,
            to_keys,
            bias_includes_mask=bias_includes_mask,
            qkvg_weight=None if projections is None else projections.qkvg,
        )
        b = condition.gate * b
        a = a + self._widen(b)
        update = self.transition(
            a, s, condition.transition, up_weight=None if projections is None else projections.transition_up
        )
        return a + self._widen(update)


def _project_pair_bias(norm_z: LayerNorm, lin_z: Linear, z: Array) -> Array:
    """Compute one layer's ``[h, M, M]`` attention bias from ``z`` without materializing full ``[M, M, c_z]`` fp32."""
    out_dtype = compute_dtype() or jnp.result_type(z.dtype, lin_z.weight.dtype)
    if (
        z.ndim == 3
        and z.shape[0] == z.shape[1]
        and norm_z.weight is not None
        and lin_z.bias is None
        and lin_z.precision is None
        and jax.config.jax_default_matmul_precision is None
        and (dt := cuda_dt()) is not None
        and dt.has_pair_bias_ln(z.dtype, out_dtype, int(z.shape[-1]), int(lin_z.out_features))
    ):
        return dt.pair_bias_ln(z, norm_z.weight, norm_z.bias, lin_z.weight, eps=norm_z.eps, out_dtype=out_dtype)

    if z.ndim != 3 or int(z.shape[0]) <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
        return jnp.moveaxis(lin_z(norm_z(z)), -1, -3)

    n, _, c_z = z.shape
    per_row = n * c_z * 4
    raw = max(1, (64 << 20) // max(1, per_row))
    row_chunk = min(n, 1 << (raw.bit_length() - 1))
    if n <= row_chunk:
        return jnp.moveaxis(lin_z(norm_z(z)), -1, -3)

    full = (n // row_chunk) * row_chunk
    starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
    body = jax.checkpoint(
        lambda i0: lin_z(norm_z(jax.lax.dynamic_slice_in_dim(z, i0, row_chunk, axis=0))),
        prevent_cse=False,
    )
    out = jax.lax.map(body, starts).reshape(full, n, -1)
    if full != n:
        out = jnp.concatenate((out, lin_z(norm_z(z[full:]))), axis=0)
    return jnp.moveaxis(out, -1, -3)


class DiffusionTransformer(eqx.Module):
    """A stack of `depth` `DiffusionTransformerLayer` blocks, run as one `lax.scan`."""

    layers: list[DiffusionTransformerLayer] | Stacked
    compute_pair_bias: bool = eqx.field(static=True)
    fp32_residual: bool = eqx.field(static=True)

    def __init__(
        self,
        depth: int,
        heads: int,
        dim: int = 384,
        dim_single_cond: int | None = None,
        dim_pairwise: int | None = 128,
        *,
        compute_pair_bias: bool = True,
        fp32_attention: bool = False,
        fp32_residual: bool = True,
        fp32_conditions: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, max(depth, 1))
        self.layers = [
            DiffusionTransformerLayer(
                heads,
                dim,
                dim_single_cond or dim,
                dim_pairwise,
                compute_pair_bias=compute_pair_bias,
                fp32_attention=fp32_attention,
                fp32_residual=fp32_residual,
                fp32_conditions=fp32_conditions,
                key=k,
            )
            for k in keys[:depth]
        ]
        self.compute_pair_bias = compute_pair_bias
        self.fp32_residual = fp32_residual

    def pair_biases(self, z: Array) -> Array:
        """Every layer's attention bias, stacked `[depth, ..., h, q, k]` for the scan."""
        if not self.layers:
            return jnp.zeros((0,))
        if not self.compute_pair_bias:
            per_layer = z.reshape(*z.shape[:-1], len(self.layers), -1)  # [..., q, k, depth, h]
            return jnp.moveaxis(jnp.moveaxis(per_layer, -2, 0), -1, -3)
        if isinstance(self.layers, Stacked):
            return self.layers.map(lambda layer: layer.pair_bias_attn.pair_bias(z))
        return jnp.stack([layer.pair_bias_attn.pair_bias(z) for layer in self.layers])

    def conditions(self, s: Array) -> LayerCondition | None:
        """Every layer's :meth:`DiffusionTransformerLayer.condition`, stacked on axis 0."""
        if not self.layers:
            return None
        if isinstance(self.layers, Stacked):
            return self.layers.map(lambda layer: layer.condition(s))
        return jax.tree.map(lambda *xs: jnp.stack(xs), *(l.condition(s) for l in self.layers))

    def prepare_dt_weights(self) -> DtWeights | None:
        dt = cuda_dt()
        if dt is None or compute_dtype() != jnp.bfloat16 or not self.layers:
            return None
        stacked, static = stack_blocks(self.layers, "transformer")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        attn = sample.pair_bias_attn
        tr = sample.transition
        if (
            attn.num_heads != 16
            or attn.proj_q.in_features != 768
            or attn.proj_q.out_features != 768
            or tr.b_to_a.in_features != 1536
            or attn.norm_s is not None
            or attn.proj_q.bias is None
            or sample.adaln.s_norm.weight is None
            or sample.adaln.s_scale.bias is None
            or sample.adaln.s_bias.bias is not None
            or sample.adaln.a_norm.eps != 1e-5
            or sample.adaln.s_norm.eps != 1e-5
            or tr.adaln.s_norm.weight is None
            or tr.adaln.s_scale.bias is None
            or tr.adaln.s_bias.bias is not None
            or tr.adaln.a_norm.eps != 1e-5
            or tr.adaln.s_norm.eps != 1e-5
            or sample.output_projection[0].bias is None
            or tr.output_projection[0].bias is None
        ):
            return None

        st: Any = stacked
        return dt.prepare_diffusion_transformer(
            w_sn1=st.adaln.s_norm.weight,
            w_sc1=st.adaln.s_scale.weight,
            b_sc1=st.adaln.s_scale.bias,
            w_sh1=st.adaln.s_bias.weight,
            w_sn2=st.transition.adaln.s_norm.weight,
            w_sc2=st.transition.adaln.s_scale.weight,
            b_sc2=st.transition.adaln.s_scale.bias,
            w_sh2=st.transition.adaln.s_bias.weight,
            w_g1=st.output_projection[0].weight,
            b_g1=st.output_projection[0].bias,
            w_g2=st.transition.output_projection[0].weight,
            b_g2=st.transition.output_projection[0].bias,
            wqkvg=jnp.concatenate(
                [
                    st.pair_bias_attn.proj_q.weight,
                    st.pair_bias_attn.proj_k.weight,
                    st.pair_bias_attn.proj_v.weight,
                    st.pair_bias_attn.proj_g.weight,
                ],
                axis=1,
            ),
            q_bias=st.pair_bias_attn.proj_q.bias,
            wo=st.pair_bias_attn.proj_o.weight,
            wup=jnp.concatenate([st.transition.swish_gate[0].weight, st.transition.a_to_b.weight], axis=1),
            wdn=st.transition.b_to_a.weight,
        )

    def prepare_atom_dt_weights(self) -> DtWeights | None:
        prepare_fn = cuda_dt_op(
            "supports_atom_transformer",
            "prepare_atom_transformer",
            fallback_flag="dt_atom_available",
        )
        if prepare_fn is None or compute_dtype() != jnp.bfloat16 or not self.layers:
            return None
        stacked, static = stack_blocks(self.layers, "transformer")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        attn = sample.pair_bias_attn
        tr = sample.transition
        if (
            attn.num_heads != 4
            or attn.proj_q.in_features != 128
            or attn.proj_q.out_features != 128
            or tr.b_to_a.in_features != 256
            or attn.norm_s is not None
            or attn.proj_q.bias is None
            or sample.adaln.a_norm.eps != 1e-5
            or tr.adaln.a_norm.eps != 1e-5
        ):
            return None
        st: Any = stacked
        return prepare_fn(
            wqkvg=jnp.concatenate(
                [
                    st.pair_bias_attn.proj_q.weight,
                    st.pair_bias_attn.proj_k.weight,
                    st.pair_bias_attn.proj_v.weight,
                    st.pair_bias_attn.proj_g.weight,
                ],
                axis=1,
            ),
            q_bias=st.pair_bias_attn.proj_q.bias,
            wo=st.pair_bias_attn.proj_o.weight,
            wup=jnp.concatenate([st.transition.swish_gate[0].weight, st.transition.a_to_b.weight], axis=1),
            wdn=st.transition.b_to_a.weight,
        )

    def pack_token_projections(self) -> TokenProjections | None:
        if not self.layers:
            return None
        st = eqx.combine(*stack_blocks(self.layers, "transformer"))
        attn = st.pair_bias_attn
        qkvg = (attn.proj_q, attn.proj_k, attn.proj_v, attn.proj_g)
        up_gate, up_lin = st.transition.swish_gate[0], st.transition.a_to_b
        if (
            any(p.bias is not None for p in qkvg[1:])
            or up_gate.bias is not None
            or up_lin.bias is not None
            or len({p.weight.shape for p in qkvg}) != 1
            or up_gate.weight.shape[1] != 2 * up_lin.weight.shape[1]
        ):
            return None
        dtype = compute_dtype() or attn.proj_q.weight.dtype
        return TokenProjections(
            jnp.concatenate([p.weight for p in qkvg], axis=1).astype(dtype),
            jnp.concatenate([up_gate.weight, up_lin.weight], axis=1).astype(dtype),
            TokenConditioning.pack(st),
        )

    def __call__(
        self,
        a: Array,
        s: Array | None,
        biases: Array | None,
        mask: Array,
        to_keys=None,  # noqa: ANN001  (a callable mapping queries to key windows)
        conditions: LayerCondition | None = None,
        *,
        dt_bundle: DtWeights | None = None,
        atom_dt_bundle: DtWeights | None = None,
        atom_window: tuple[int, int] | None = None,
        projections: TokenProjections | None = None,
        bias_includes_mask: bool = False,
        pair_z: Array | None = None,
        pair_bias_proj: list[list] | Stacked | None = None,
    ) -> Array:
        if not self.layers:
            return a
        if (
            atom_dt_bundle is not None
            and atom_window is not None
            and conditions is not None
            and biases is not None
            and bias_includes_mask
            and (
                run_atom_fn := cuda_dt_op(
                    "supports_atom_transformer",
                    "run_atom_transformer",
                    fallback_flag="dt_atom_available",
                )
            )
            is not None
        ):
            w_dim, h_key = atom_window
            return run_atom_fn(
                a,
                conditions.adaln[0],
                conditions.adaln[1],
                conditions.gate,
                conditions.transition.adaln[0],
                conditions.transition.adaln[1],
                conditions.transition.gate,
                biases,
                atom_dt_bundle,
                w=w_dim,
                h_key=h_key,
                ffn_mode=1,
                pre_sigmoid=True,
                fp32_residual=self.fp32_residual,
            )
        s_batch = math.prod(a.shape[:-2])
        if (
            dt_bundle is not None
            and biases is not None
            and s is not None
            and conditions is None
            and to_keys is None
            and (dt := cuda_dt()) is not None
            and (_cudnn_attention_enabled(48) or cuda_rt_available())
            and math.prod(a.shape[:-1]) <= dt.MAX_DT_TOKENS
            and math.prod(s.shape[:-2]) in (1, s_batch)
            and (biases.ndim == 4 or (biases.ndim == 5 and biases.shape[1] in (1, s_batch)))
            and (mask.ndim == 1 or math.prod(mask.shape[:-1]) in (1, s_batch))
        ):
            return self._call_dt_cuda(a, s, biases, mask, dt_bundle, dt, bias_includes_mask=bias_includes_mask)
        # Each layer's precomputed bias (and conditioning) is scanned alongside
        # its parameters. When `biases` is None, project one layer's bias from `pair_z` on the fly.
        stacked, static = stack_blocks(self.layers, "transformer")
        proj_params: Any = None
        proj_static: Any = None
        if biases is None:
            if pair_z is None or pair_bias_proj is None:
                raise ValueError("biases=None requires pair_z and pair_bias_proj")
            proj_params, proj_static = stack_blocks(pair_bias_proj, "diffusion_conditioning")
        normed_s = None
        if (
            s is not None
            and s.dtype == jnp.float32
            and conditions is None
            and projections is not None
            and projections.conditioning is not None
        ):
            normed_s = LayerNorm(s.shape[-1], create_scale=False, create_offset=False, eps=static.adaln.s_norm.eps)(s)
            if projections.conditioning.stacked_nbytes(s) <= _STACKED_CONDITION_BYTES:
                conditions = projections.conditioning.project_stacked(s, normed_s)
                projections, normed_s = projections._replace(conditioning=None), None

        def step(a: Array, xs: tuple) -> tuple[Array, None]:
            params, bias, proj_p, condition, packed = xs
            layer = eqx.combine(params, static)
            if bias is None:
                assert pair_z is not None
                norm_z, lin_z = eqx.combine(proj_p, proj_static)
                bias = _project_pair_bias(norm_z, lin_z, pair_z)
            if normed_s is not None:
                condition = packed.conditioning.project(s, normed_s)
            return layer(
                a, s, bias, mask, to_keys, condition, bias_includes_mask=bias_includes_mask, projections=packed
            ), None

        # The carry keeps one dtype: widen up front, as every layer would.
        a0 = a.astype(jnp.float32) if self.fp32_residual else a
        a, _ = jax.lax.scan(step, a0, (stacked, biases, proj_params, conditions, projections))
        return a

    def _call_dt_cuda(
        self,
        a: Array,
        s: Array,
        biases: Array,
        mask: Array,
        bundle: DtWeights,
        dt: Any,
        *,
        bias_includes_mask: bool,
    ) -> Array:
        return dt.run_diffusion_transformer(
            a,
            s,
            biases,
            bundle,
            ffn_mode=1,
            fp32_residual=self.fp32_residual,
            preserve_input_dtype=False,
            mask=None if bias_includes_mask else mask,
        )
