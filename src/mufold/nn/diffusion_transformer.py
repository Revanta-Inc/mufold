import functools
import math
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, PRNGKeyArray

from mufold.nn.attention import AttentionPairBias, project_pair_bias
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype
from mufold.nn.scan import Stacked, stack_blocks

__all__ = [
    "FOLDED_CONDITION_BYTES",
    "AdaLN",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerLayer",
    "FoldedConditioning",
    "LayerCondition",
    "Modulation",
    "TransitionCondition",
    "hpf_dt_post_attn_ffn_0",
    "hpf_dt_post_attn_ffn_1",
    "hpf_dt_post_attn_ffn_1_presig",
    "hpf_dt_pre_attn",
    "hpf_dt_pre_attn_presig",
    "run_dt_attention",
    "swiglu",
]


type Modulation = tuple[Array, Array]  # AdaLN (scale, shift)

# Every block's condition is projected before the blocks run while it takes no more than this.
FOLDED_CONDITION_BYTES: int = 256 << 20


def _ln_no_affine(x: Array) -> Array:
    x32 = x.astype(jnp.float32)
    centered = x32 - x32.mean(-1, keepdims=True)
    return centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), -1, keepdims=True) + 1e-5)


def _dt_pre_attn_impl(
    a: Array, sc1: Array, sh1: Array, wqkvg: Array, q_bias: Array, *, pre_sigmoid: bool
) -> tuple[Array, Array, Array, Array]:
    s1 = sc1 if pre_sigmoid else jax.nn.sigmoid(sc1)
    b = (s1.astype(jnp.float32) * _ln_no_affine(a) + sh1.astype(jnp.float32)).astype(wqkvg.dtype)
    q, k, v, g = jnp.split(b @ wqkvg.T, 4, axis=-1)
    q = q + q_bias.astype(q.dtype)
    return q, k, v, jax.nn.sigmoid(g)


@functools.partial(jax.jit, inline=False)
def hpf_dt_pre_attn(
    a: Array, sc1_logits: Array, sh1: Array, wqkvg: Array, q_bias: Array
) -> tuple[Array, Array, Array, Array]:
    return _dt_pre_attn_impl(a, sc1_logits, sh1, wqkvg, q_bias, pre_sigmoid=False)


@functools.partial(jax.jit, inline=False)
def hpf_dt_pre_attn_presig(
    a: Array, sc1: Array, sh1: Array, wqkvg: Array, q_bias: Array
) -> tuple[Array, Array, Array, Array]:
    return _dt_pre_attn_impl(a, sc1, sh1, wqkvg, q_bias, pre_sigmoid=True)


def _dt_post_attn_impl(
    attn_out: Array,
    g_sig: Array,
    a: Array,
    g1: Array,
    sc2: Array,
    sh2: Array,
    g2: Array,
    wo: Array,
    wup: Array,
    wdn: Array,
    *,
    ffn_mode: int,
    pre_sigmoid: bool,
) -> Array:
    comp = wo.dtype
    proj = (g_sig.astype(comp) * attn_out.astype(comp)) @ wo.T
    gate1 = g1 if pre_sigmoid else jax.nn.sigmoid(g1)
    a = a + (gate1.astype(jnp.float32) * proj.astype(jnp.float32)).astype(a.dtype)
    s2 = sc2 if pre_sigmoid else jax.nn.sigmoid(sc2)
    h = (s2.astype(jnp.float32) * _ln_no_affine(a) + sh2.astype(jnp.float32)).astype(wup.dtype)
    up = h @ wup.T
    if ffn_mode == 0:
        h0, h1 = jnp.split(up, 2, axis=-1)
        mid = jax.nn.silu(h0) * h1
    else:
        h0, h1, h2 = jnp.split(up, 3, axis=-1)
        mid = (jax.nn.silu(h1) * h0) * h2
    out = mid.astype(wdn.dtype) @ wdn.T
    gate2 = g2 if pre_sigmoid else jax.nn.sigmoid(g2)
    return a + (gate2.astype(jnp.float32) * out.astype(jnp.float32)).astype(a.dtype)


@functools.partial(jax.jit, inline=False)
def hpf_dt_post_attn_ffn_0(
    attn_out: Array,
    g_sig: Array,
    a: Array,
    g1_logits: Array,
    sc2_logits: Array,
    sh2: Array,
    g2_logits: Array,
    wo: Array,
    wup: Array,
    wdn: Array,
) -> Array:
    return _dt_post_attn_impl(
        attn_out, g_sig, a, g1_logits, sc2_logits, sh2, g2_logits, wo, wup, wdn, ffn_mode=0, pre_sigmoid=False
    )


@functools.partial(jax.jit, inline=False)
def hpf_dt_post_attn_ffn_1(
    attn_out: Array,
    g_sig: Array,
    a: Array,
    g1_logits: Array,
    sc2_logits: Array,
    sh2: Array,
    g2_logits: Array,
    wo: Array,
    wup: Array,
    wdn: Array,
) -> Array:
    return _dt_post_attn_impl(
        attn_out, g_sig, a, g1_logits, sc2_logits, sh2, g2_logits, wo, wup, wdn, ffn_mode=1, pre_sigmoid=False
    )


@functools.partial(jax.jit, inline=False)
def hpf_dt_post_attn_ffn_1_presig(
    attn_out: Array,
    g_sig: Array,
    a: Array,
    g1: Array,
    sc2: Array,
    sh2: Array,
    g2: Array,
    wo: Array,
    wup: Array,
    wdn: Array,
) -> Array:
    return _dt_post_attn_impl(attn_out, g_sig, a, g1, sc2, sh2, g2, wo, wup, wdn, ffn_mode=1, pre_sigmoid=True)


def run_dt_attention(q: Array, k: Array, v: Array, bias: Array, mask: Array | None, *, num_heads: int) -> Array:
    """Flattened 4D ``hpf_jax.biased_attention`` for diffusion transformers (preserves MLX/cuDNN/cuda_rt fast paths)."""
    *lead, n_q, c = q.shape
    n_kv = k.shape[-2]
    head_dim = c // num_heads
    q4, k4, v4 = (x.reshape(-1, x.shape[-2], num_heads, head_dim) for x in (q, k, v))
    if all(d == 1 for d in bias.shape[:-3]):
        b4 = bias.reshape(1, *bias.shape[-3:])
    else:
        b4 = jnp.broadcast_to(bias, (*lead, num_heads, n_q, n_kv)).reshape(-1, num_heads, n_q, n_kv)
    m4 = None
    if mask is not None:
        if all(d == 1 for d in mask.shape[:-1]):
            m4 = mask.reshape(1, 1, 1, n_kv) != 0
        else:
            m4 = jnp.broadcast_to(mask, (*lead, n_kv)).reshape(-1, 1, 1, n_kv) != 0
    return hpf_jax.biased_attention(q4, k4, v4, b4, m4, scale=head_dim**-0.5).reshape(*lead, n_q, c)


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

    def project_one(
        self, s: Array, normed_s: Array, *, apply_sigmoid: bool = True
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        return _split_condition(
            normed_s.astype(jnp.float32) @ self.modulation.T + self.modulation_bias,
            s.astype(jnp.float32) @ self.gates.T + self.gate_bias,
            apply_sigmoid=apply_sigmoid,
        )

    def project_stacked(
        self, s: Array, normed_s: Array, *, out_dtype: Any | None = None, apply_sigmoid: bool = True
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """Every layer's condition, ``[depth, ..., c]``, from one product per input instead of six per layer."""
        depth = self.modulation.shape[0]

        def by_layer(x: Array) -> Array:
            return jnp.moveaxis(x.reshape(*x.shape[:-1], depth, -1), -2, 0)

        modulation = (
            normed_s.astype(jnp.float32) @ self.modulation.reshape(-1, self.modulation.shape[-1]).T
            + self.modulation_bias.ravel()
        )
        gates = s.astype(jnp.float32) @ self.gates.reshape(-1, self.gates.shape[-1]).T + self.gate_bias.ravel()
        parts = _split_condition(by_layer(modulation), by_layer(gates), apply_sigmoid=apply_sigmoid)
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


def _split_condition(
    modulation: Array, gates: Array, *, apply_sigmoid: bool = True
) -> tuple[Array, Array, Array, Array, Array, Array]:
    scale1, shift1, scale2, shift2 = jnp.split(modulation, 4, axis=-1)
    gate1, gate2 = jnp.split(jax.nn.sigmoid(gates) if apply_sigmoid else gates, 2, axis=-1)
    if apply_sigmoid:
        scale1, scale2 = jax.nn.sigmoid(scale1), jax.nn.sigmoid(scale2)
    return scale1, shift1, gate1, scale2, shift2, gate2


class TransitionCondition(NamedTuple):
    adaln: Modulation
    gate: Array  # sigmoid(output_projection[0](s))


class LayerCondition(NamedTuple):
    adaln: Modulation
    gate: Array
    transition: TransitionCondition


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

    def __call__(self, a: Array, s: Array | None, condition: TransitionCondition | None = None) -> Array:
        if condition is None:
            assert s is not None
            condition = self.condition(s)
        a = self.adaln.modulate(a, condition.adaln)
        b = self.swish_gate[1](self.swish_gate[0](a)) * self.a_to_b(a)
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
    ) -> Array:
        if condition is None:
            assert s is not None
            condition = self.condition(s)
        b = self.adaln.modulate(a, condition.adaln)
        b = self.pair_bias_attn(b, bias, mask, to_keys, bias_includes_mask=bias_includes_mask)
        b = condition.gate * b
        a = a + self._widen(b)
        update = self.transition(a, s, condition.transition)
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

    def __call__(
        self,
        a: Array,
        s: Array | None,
        biases: Array | None,
        mask: Array,
        to_keys=None,  # noqa: ANN001  (a callable mapping queries to key windows)
        conditions: LayerCondition | None = None,
        *,
        atom_window: tuple[int, int] | None = None,
        bias_includes_mask: bool = False,
        pair_z: Array | None = None,
        pair_bias_proj: list[list] | Stacked | None = None,
    ) -> Array:
        if not self.layers:
            return a
        stacked, static = stack_blocks(self.layers, "transformer")
        proj_params: Any = None
        proj_static: Any = None
        if biases is None:
            if pair_z is None or pair_bias_proj is None:
                raise ValueError("biases=None requires pair_z and pair_bias_proj")
            proj_params, proj_static = stack_blocks(pair_bias_proj, "diffusion_conditioning")

        # The carry keeps one dtype: widen up front, as every layer would.
        a0 = a.astype(jnp.float32) if self.fp32_residual else a
        st = eqx.combine(stacked, static)
        attn, tr = st.pair_bias_attn, st.transition
        qkvg_lin = (attn.proj_q, attn.proj_k, attn.proj_v, attn.proj_g)
        standard = (
            attn.norm_s is None
            and attn.proj_q.bias is not None
            and all(p.bias is None for p in (attn.proj_k, attn.proj_v, attn.proj_g, attn.proj_o))
            and tr.swish_gate[0].bias is None
            and tr.a_to_b.bias is None
            and tr.b_to_a.bias is None
            and all(p.precision is None for p in (*qkvg_lin, attn.proj_o, tr.swish_gate[0], tr.a_to_b, tr.b_to_a))
            and static.adaln.a_norm.eps == 1e-5
            and static.transition.adaln.a_norm.eps == 1e-5
        )
        if standard:
            comp = compute_dtype() or attn.proj_q.weight.dtype
            wqkvg = jnp.concatenate([p.weight for p in qkvg_lin], axis=1).astype(comp)
            q_bias = attn.proj_q.bias.astype(comp)
            wo = attn.proj_o.weight.astype(comp)
            wup = jnp.concatenate([tr.swish_gate[0].weight, tr.a_to_b.weight], axis=1).astype(comp)
            wdn = tr.b_to_a.weight.astype(comp)

            if atom_window is not None and conditions is not None and biases is not None:
                w_dim, h_key = atom_window
                num_heads = attn.num_heads
                head_dim = int(a.shape[-1]) // num_heads
                use_wba = hpf_jax.supports_windowed_biased_attention(wqkvg.dtype, head_dim) or to_keys is None
                mask_1d = None if bias_includes_mask else mask.reshape(-1)
                key_mask = None if (bias_includes_mask or use_wba) else to_keys(mask[..., None])[..., 0]

                def atom_step(a_c: Array, xs: tuple) -> tuple[Array, None]:
                    w_qkvg, qb, w_o, w_up, w_dn, bias, cond = xs
                    q, k, v, g_sig = hpf_dt_pre_attn_presig(a_c, cond.adaln[0], cond.adaln[1], w_qkvg, qb)
                    if use_wba:
                        *lead, n_win, w_q, _ = a_c.shape
                        q_w, k_w, v_w = (x.reshape(*lead, n_win * w_q, num_heads, head_dim) for x in (q, k, v))
                        attn_out = hpf_jax.windowed_biased_attention(
                            q_w, k_w, v_w, bias, mask_1d, window_queries=w_dim, window_keys=h_key, scale=head_dim**-0.5
                        ).reshape(*a_c.shape)
                    else:
                        assert to_keys is not None
                        attn_out = run_dt_attention(q, to_keys(k), to_keys(v), bias, key_mask, num_heads=num_heads)
                    return hpf_dt_post_attn_ffn_1_presig(
                        attn_out,
                        g_sig,
                        a_c,
                        cond.gate,
                        cond.transition.adaln[0],
                        cond.transition.adaln[1],
                        cond.transition.gate,
                        w_o,
                        w_up,
                        w_dn,
                    ), None

                a_out, _ = jax.lax.scan(atom_step, a0, (wqkvg, q_bias, wo, wup, wdn, biases, conditions))
                return a_out

            folded = _pack_token_conditioning(st)
            if to_keys is None and conditions is None and s is not None and folded is not None:
                normed_s = LayerNorm(s.shape[-1], create_scale=False, create_offset=False, eps=static.adaln.s_norm.eps)(
                    s
                )
                if folded.nbytes(s) <= FOLDED_CONDITION_BYTES:
                    raw_conds: Any = folded.project_stacked(s, normed_s, apply_sigmoid=False)
                    step_folded: FoldedConditioning | None = None
                else:
                    raw_conds = None
                    step_folded = folded
                attn_mask = None if bias_includes_mask else mask

                def token_step(a_c: Array, xs: tuple) -> tuple[Array, None]:
                    w_qkvg, qb, w_o, w_up, w_dn, bias, proj_p, rc, sf = xs
                    sc1, sh1, g1, sc2, sh2, g2 = sf.project_one(s, normed_s, apply_sigmoid=False) if rc is None else rc
                    q, k, v, g_sig = hpf_dt_pre_attn(a_c, sc1, sh1, w_qkvg, qb)
                    if bias is None:
                        assert pair_z is not None
                        norm_z, lin_z = eqx.combine(proj_p, proj_static)
                        bias = project_pair_bias(pair_z, norm_z, lin_z, heads_first=True)
                    attn_out = run_dt_attention(q, k, v, bias, attn_mask, num_heads=attn.num_heads)
                    return hpf_dt_post_attn_ffn_1(attn_out, g_sig, a_c, g1, sc2, sh2, g2, w_o, w_up, w_dn), None

                a_out, _ = jax.lax.scan(
                    token_step, a0, (wqkvg, q_bias, wo, wup, wdn, biases, proj_params, raw_conds, step_folded)
                )
                return a_out

        def step(a_c: Array, xs: tuple) -> tuple[Array, None]:
            params, bias, proj_p, condition = xs
            layer = eqx.combine(params, static)
            if bias is None:
                assert pair_z is not None
                norm_z, lin_z = eqx.combine(proj_p, proj_static)
                bias = project_pair_bias(pair_z, norm_z, lin_z, heads_first=True)
            return layer(a_c, s, bias, mask, to_keys, condition, bias_includes_mask=bias_includes_mask), None

        a_out, _ = jax.lax.scan(step, a0, (stacked, biases, proj_params, conditions))
        return a_out
