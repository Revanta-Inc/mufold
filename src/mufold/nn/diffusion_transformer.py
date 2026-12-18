import inspect
import math
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.nn.atoms import single_to_keys
from mufold.nn.attention import AttentionPairBias, _cudnn_attention_enabled, project_pair_bias
from mufold.nn.kernels import cuda_dt, cuda_dt_for_attention, cuda_dt_op, stage_backend_available
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype
from mufold.nn.scan import Stacked, stack_blocks

__all__ = [
    "FOLDED_CONDITION_BYTES",
    "AdaLN",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerLayer",
    "DtWeights",
    "FoldedConditioning",
    "LayerCondition",
    "Modulation",
    "TokenProjections",
    "TransitionCondition",
    "prepare_atom_transformers",
    "prepare_dt_bundle",
    "swiglu",
]


type DtWeights = Any
type Modulation = tuple[Array, Array]  # AdaLN (scale, shift)

# Every block's condition is projected before the blocks run while it takes no more than this.
FOLDED_CONDITION_BYTES: int = 256 << 20


class FoldedConditioning(NamedTuple):
    """Per-layer AdaLN modulation and gate weights stacked along axis 0 with ``s_norm`` scales folded in."""

    modulation: Array  # [depth, 4 * c_a, c_s]
    modulation_bias: Array
    gates: Array  # [depth, 2 * c_a, c_s]
    gate_bias: Array

    @classmethod
    def pack_weights(
        cls,
        s_norms: tuple[Array | None, Array | None],
        s_scales: tuple[Linear, Linear],
        s_biases: tuple[Linear, Linear],
        gates: tuple[Linear, Linear],
    ) -> "FoldedConditioning | None":
        if gates[0].bias is None or gates[1].bias is None:
            return None
        weights, biases = [], []
        for gamma, s_scale, s_bias in zip(s_norms, s_scales, s_biases, strict=True):
            offset = s_scale.bias
            if gamma is None or offset is None or s_bias.bias is not None:
                return None
            weights.extend(p.weight * gamma[:, None, :] for p in (s_scale, s_bias))
            biases.extend((offset, jnp.zeros_like(offset)))
        packed = (
            jnp.concatenate(weights, axis=1),
            jnp.concatenate(biases, axis=1),
            jnp.concatenate((gates[0].weight, gates[1].weight), axis=1),
            jnp.concatenate((gates[0].bias, gates[1].bias), axis=1),
        )
        return cls(*(x.astype(jnp.float32) for x in packed))

    def nbytes(self, s: Array) -> int:
        """The float32 bytes :meth:`project_stacked` returns."""
        width = self.modulation.shape[0] * (self.modulation.shape[1] + self.gates.shape[1])
        return math.prod(s.shape[:-1]) * width * 4

    def project_one(self, s: Array, normed_s: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
        return _split_condition(normed_s @ self.modulation.T + self.modulation_bias, s @ self.gates.T + self.gate_bias)

    def project_stacked(
        self, s: Array, normed_s: Array, *, out_dtype: Any | None = None
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """Every layer's condition, ``[depth, ..., c]``, from one product per input instead of six per layer."""
        depth = self.modulation.shape[0]

        def by_layer(x: Array) -> Array:
            return jnp.moveaxis(x.reshape(*x.shape[:-1], depth, -1), -2, 0)

        modulation = normed_s @ self.modulation.reshape(-1, self.modulation.shape[-1]).T + self.modulation_bias.ravel()
        gates = s @ self.gates.reshape(-1, self.gates.shape[-1]).T + self.gate_bias.ravel()
        parts = _split_condition(by_layer(modulation), by_layer(gates))
        if out_dtype is None:
            return parts
        a, b, c, d, e, f = parts
        return (
            a.astype(out_dtype),
            b.astype(out_dtype),
            c.astype(out_dtype),
            d.astype(out_dtype),
            e.astype(out_dtype),
            f.astype(out_dtype),
        )


def _split_condition(modulation: Array, gates: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
    scale1, shift1, scale2, shift2 = jnp.split(modulation, 4, axis=-1)
    gate1, gate2 = jnp.split(jax.nn.sigmoid(gates), 2, axis=-1)
    return jax.nn.sigmoid(scale1), shift1, gate1, jax.nn.sigmoid(scale2), shift2, gate2


def dt_nvfp4_kwargs(dt: Any, use_nvfp4: bool | Array | None) -> dict[str, Any]:
    """Return ``{"use_nvfp4": use_nvfp4}`` when the active ``highpairformer`` backend supports it."""
    if use_nvfp4 is None:
        return {}
    try:
        if "use_nvfp4" not in inspect.signature(dt.run_diffusion_transformer).parameters:
            return {}
    except (TypeError, ValueError):
        return {}
    return {"use_nvfp4": use_nvfp4}


def prepare_dt_bundle(
    *,
    num_heads: int,
    d_in: int,
    d_out: int,
    d_ffn: int,
    w_sn1: Array | None,
    w_sc1: Array,
    b_sc1: Array | None,
    w_sh1: Array,
    w_sn2: Array | None,
    w_sc2: Array,
    b_sc2: Array | None,
    w_sh2: Array,
    w_g1: Array,
    b_g1: Array | None,
    w_g2: Array,
    b_g2: Array | None,
    wqkvg: Array,
    q_bias: Array | None,
    wo: Array,
    wup: Array,
    wdn: Array,
    allowed: bool = True,
) -> DtWeights | None:
    """Validate 16-head / 768-dim / 1536-FFN CUDA DT preconditions and prepare folded BF16 weights."""
    dt = cuda_dt()
    if (
        not allowed
        or dt is None
        or compute_dtype() != jnp.bfloat16
        or num_heads != 16
        or d_in != 768
        or d_out != 768
        or d_ffn != 1536
        or w_sn1 is None
        or b_sc1 is None
        or w_sn2 is None
        or b_sc2 is None
        or b_g1 is None
        or b_g2 is None
        or q_bias is None
    ):
        return None
    try:
        if "allow_fp8" not in inspect.signature(dt.prepare_diffusion_transformer).parameters:
            return None
    except (TypeError, ValueError):
        return None
    return dt.prepare_diffusion_transformer(
        w_sn1=w_sn1,
        w_sc1=w_sc1,
        b_sc1=b_sc1,
        w_sh1=w_sh1,
        w_sn2=w_sn2,
        w_sc2=w_sc2,
        b_sc2=b_sc2,
        w_sh2=w_sh2,
        w_g1=w_g1,
        b_g1=b_g1,
        w_g2=w_g2,
        b_g2=b_g2,
        wqkvg=wqkvg,
        q_bias=q_bias,
        wo=wo,
        wup=wup,
        wdn=wdn,
        allow_fp8=False,
    )


class TransitionCondition(NamedTuple):
    adaln: Modulation
    gate: Array  # sigmoid(output_projection[0](s))


class LayerCondition(NamedTuple):
    adaln: Modulation
    gate: Array
    transition: TransitionCondition


def _to_layer_condition(parts: tuple[Array, Array, Array, Array, Array, Array]) -> LayerCondition:
    scale1, shift1, gate1, scale2, shift2, gate2 = parts
    return LayerCondition((scale1, shift1), gate1, TransitionCondition((scale2, shift2), gate2))


def _pack_token_conditioning(layers: "DiffusionTransformerLayer") -> FoldedConditioning | None:
    mods = (layers.adaln, layers.transition.adaln)
    if mods[0].s_norm.eps != mods[1].s_norm.eps or mods[0].s_norm.bias is not None or mods[1].s_norm.bias is not None:
        return None
    return FoldedConditioning.pack_weights(
        (mods[0].s_norm.weight, mods[1].s_norm.weight),
        (mods[0].s_scale, mods[1].s_scale),
        (mods[0].s_bias, mods[1].s_bias),
        (layers.output_projection[0], layers.transition.output_projection[0]),
    )


class TokenProjections(NamedTuple):
    qkvg: Array
    transition_up: Array
    conditioning: FoldedConditioning | None = None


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
            self.pair_bias_attn.proj_z,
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
        if not self.layers or cuda_dt() is None or compute_dtype() != jnp.bfloat16:
            return None
        stacked, static = stack_blocks(self.layers, "transformer")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        attn, tr = sample.pair_bias_attn, sample.transition
        allowed = (
            attn.norm_s is None
            and sample.adaln.s_bias.bias is None
            and sample.adaln.a_norm.eps == 1e-5
            and sample.adaln.s_norm.eps == 1e-5
            and tr.adaln.s_bias.bias is None
            and tr.adaln.a_norm.eps == 1e-5
            and tr.adaln.s_norm.eps == 1e-5
        )
        st: Any = stacked
        return prepare_dt_bundle(
            num_heads=attn.num_heads,
            d_in=attn.proj_q.in_features,
            d_out=attn.proj_q.out_features,
            d_ffn=tr.b_to_a.in_features,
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
            allowed=allowed,
        )

    def prepare_atom_dt_weights(self) -> DtWeights | None:
        prepare_fn = cuda_dt_op("supports_atom_transformer", "prepare_atom_transformer")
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
            _pack_token_conditioning(st),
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
        use_nvfp4: bool | Array | None = None,
    ) -> Array:
        if not self.layers:
            return a
        if (
            atom_dt_bundle is not None
            and atom_window is not None
            and conditions is not None
            and biases is not None
            and bias_includes_mask
            and (run_atom_fn := cuda_dt_op("supports_atom_transformer", "run_atom_transformer")) is not None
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
            and compute_dtype() == jnp.bfloat16
            and (dt := cuda_dt_for_attention(48)) is not None
            and math.prod(a.shape[:-1]) <= dt.MAX_DT_TOKENS
            and math.prod(s.shape[:-2]) in (1, s_batch)
            and (biases.ndim == 4 or (biases.ndim == 5 and biases.shape[1] in (1, s_batch)))
            and (mask.ndim == 1 or math.prod(mask.shape[:-1]) in (1, s_batch))
        ):
            return self._call_dt_cuda(
                a, s, biases, mask, dt_bundle, dt, bias_includes_mask=bias_includes_mask, use_nvfp4=use_nvfp4
            )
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
            if projections.conditioning.nbytes(s) <= FOLDED_CONDITION_BYTES:
                conditions = _to_layer_condition(projections.conditioning.project_stacked(s, normed_s))
                projections, normed_s = projections._replace(conditioning=None), None

        def step(a: Array, xs: tuple) -> tuple[Array, None]:
            params, bias, proj_p, condition, packed = xs
            layer = eqx.combine(params, static)
            if bias is None:
                assert pair_z is not None
                norm_z, lin_z = eqx.combine(proj_p, proj_static)
                bias = project_pair_bias(pair_z, norm_z, lin_z, heads_first=True)
            if normed_s is not None:
                condition = _to_layer_condition(packed.conditioning.project_one(s, normed_s))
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
        use_nvfp4: bool | Array | None = None,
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
            **dt_nvfp4_kwargs(dt, use_nvfp4),
        )


def prepare_atom_transformers(
    encoder: Any,
    decoder: Any,
    atom_pad_mask: Array,
    encoder_biases: Array,
    decoder_biases: Array,
    encoder_conditions: LayerCondition | None,
    decoder_conditions: LayerCondition | None,
) -> tuple[Array, Array, LayerCondition | None, LayerCondition | None, DtWeights | None, DtWeights | None, bool]:
    """Pre-apply atom padding mask to biases and pack BF16 atom DT weights when eligible."""
    use_bf16 = compute_dtype() == jnp.bfloat16
    default_prec = jax.config.jax_default_matmul_precision is None
    stage_gpu = stage_backend_available() and default_prec
    masked = False
    if (
        default_prec
        and (stage_gpu or (use_bf16 and _cudnn_attention_enabled(32)))
        and encoder.attn_window_queries == decoder.attn_window_queries
        and encoder.attn_window_keys == decoder.attn_window_keys
    ):
        key_mask = single_to_keys(
            atom_pad_mask.astype(jnp.float32)[..., None],
            None,
            encoder.attn_window_queries,
            encoder.attn_window_keys,
        )[..., 0]
        atom_pad = (1.0 - key_mask[None, :, None, None, :]) * -1e6
        bias_dt = jnp.float32 if stage_gpu else jnp.bfloat16
        if encoder_biases.ndim == 5:
            encoder_biases = (encoder_biases.astype(jnp.float32) + atom_pad).astype(bias_dt)
        if decoder_biases.ndim == 5:
            decoder_biases = (decoder_biases.astype(jnp.float32) + atom_pad).astype(bias_dt)
        masked = True

    def _pack(mod: Any, cond: LayerCondition | None) -> tuple[LayerCondition | None, DtWeights | None]:
        dt = mod.diffusion_transformer.prepare_atom_dt_weights() if use_bf16 and masked and cond is not None else None
        if dt is not None and cond is not None:
            cond = jax.tree.map(lambda x: x.astype(jnp.bfloat16), cond)
        return cond, dt

    encoder_conditions, encoder_dt = _pack(encoder, encoder_conditions)
    decoder_conditions, decoder_dt = _pack(decoder, decoder_conditions)
    return encoder_biases, decoder_biases, encoder_conditions, decoder_conditions, encoder_dt, decoder_dt, masked
