"""Diffusion transformer modules for Promera-2 (packed/unpacked projections + 3D RoPE)."""

from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera2.model.rope import apply_atom_3d_rope
from mufold.nn.atoms import single_to_keys
from mufold.nn.attention import project_pair_bias
from mufold.nn.diffusion_transformer import (
    FOLDED_CONDITION_BYTES,
    FoldedConditioning,
    LayerCondition,
    Modulation,
    TransitionCondition,
    _gate,
    hpf_dt_post_attn_ffn_0,
    hpf_dt_pre_attn,
    run_dt_attention,
    swiglu,
)
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype
from mufold.nn.scan import Stacked, stack_blocks

__all__ = [
    "AdaLN",
    "AtomTransformer",
    "AttentionPairBiasRoPE",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerLayer",
    "LayerCondition",
    "Modulation",
    "RoPEPair",
    "TransitionCondition",
]


class RoPEPair(NamedTuple):
    """Precomputed 3D rotary cosines and sines for queries and keys."""

    q_cos: Array
    q_sin: Array
    k_cos: Array
    k_sin: Array


class AdaLN(eqx.Module):
    """Adaptive layer norm supporting both unpacked (`s_scale`, `s_bias`) and packed (`s_affine`, `s_scale_bias`)."""

    a_norm: LayerNorm
    s_norm: LayerNorm
    s_scale: Linear | None
    s_bias: Linear | None
    s_affine: Linear | None
    s_scale_bias: Array | None
    packed_projection: bool = eqx.field(static=True)

    def __init__(self, dim: int, dim_single_cond: int, *, packed_projection: bool = False, key: PRNGKeyArray) -> None:
        self.a_norm = LayerNorm(dim, create_scale=False, create_offset=False)
        self.s_norm = LayerNorm(dim_single_cond, create_offset=False)
        self.packed_projection = packed_projection
        if packed_projection:
            self.s_scale = None
            self.s_bias = None
            self.s_affine = linear(dim_single_cond, 2 * dim, key)
            self.s_scale_bias = jnp.zeros((dim,), jnp.float32)
        else:
            k1, k2 = jax.random.split(key)
            self.s_scale = linear(dim_single_cond, dim, k1, bias=True)
            self.s_bias = linear(dim_single_cond, dim, k2)
            self.s_affine = None
            self.s_scale_bias = None

    def condition(self, s: Array, *, apply_sigmoid: bool = True) -> Modulation:
        s = self.s_norm(s)
        if self.packed_projection:
            assert self.s_affine is not None
            assert self.s_scale_bias is not None
            scale_logits, shift = jnp.split(self.s_affine(s), 2, axis=-1)
            scale_logits = scale_logits + self.s_scale_bias.astype(scale_logits.dtype)
            return (jax.nn.sigmoid(scale_logits) if apply_sigmoid else scale_logits), shift
        assert self.s_scale is not None
        assert self.s_bias is not None
        scale_logits = self.s_scale(s)
        return (jax.nn.sigmoid(scale_logits) if apply_sigmoid else scale_logits), self.s_bias(s)

    def modulate(self, a: Array, condition: Modulation) -> Array:
        scale, shift = condition
        return scale * self.a_norm(a) + shift

    def __call__(self, a: Array, s: Array) -> Array:
        return self.modulate(a, self.condition(s))


class AttentionPairBiasRoPE(eqx.Module):
    """Multi-head attention with pair bias and 3D RoPE (unpacked or packed QKVG)."""

    proj_q: Linear | None
    proj_k: Linear | None
    proj_v: Linear | None
    proj_g: Linear | None
    proj_qkvg: Linear | None
    proj_q_bias: Array | None
    proj_z: list  # [LayerNorm, LinearNoBias]
    proj_o: Linear
    c_s: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    packed_projection: bool = eqx.field(static=True)

    def __init__(
        self,
        c_s: int,
        c_z: int,
        num_heads: int,
        *,
        packed_projection: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        if c_s % num_heads != 0:
            raise ValueError(f"c_s={c_s} must be divisible by num_heads={num_heads}")
        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.packed_projection = packed_projection
        if packed_projection:
            k_qkvg, k_z, k_o = jax.random.split(key, 3)
            self.proj_q = self.proj_k = self.proj_v = self.proj_g = None
            self.proj_qkvg = linear(c_s, 4 * c_s, k_qkvg)
            self.proj_q_bias = jnp.zeros((c_s,), jnp.float32)
        else:
            k_q, k_k, k_v, k_g, k_z, k_o = jax.random.split(key, 6)
            self.proj_q = linear(c_s, c_s, k_q, bias=True)
            self.proj_k = linear(c_s, c_s, k_k)
            self.proj_v = linear(c_s, c_s, k_v)
            self.proj_g = linear(c_s, c_s, k_g)
            self.proj_qkvg = None
            self.proj_q_bias = None
        self.proj_z = [LayerNorm(c_z), linear(c_z, num_heads, k_z)]
        self.proj_o = linear(c_s, c_s, k_o, init="final")

    def pair_bias(self, z: Array) -> Array:
        """Project `[..., q, k, c_z]` to `[..., h, q, k]` via fused ``pair_bias_projection``."""
        return project_pair_bias(z, self.proj_z[0], self.proj_z[1], heads_first=True)

    def __call__(
        self,
        s: Array,
        bias: Array,
        mask: Array,
        rope: RoPEPair,
        to_keys: Callable[[Array], Array] | None = None,
        *,
        bias_includes_mask: bool = False,
    ) -> Array:
        if to_keys is not None:
            k_in = to_keys(s)
            key_mask = None if bias_includes_mask else to_keys(mask[..., None])[..., 0]
        else:
            k_in = s
            key_mask = None if bias_includes_mask else mask

        if self.packed_projection:
            if to_keys is not None:
                raise ValueError("packed QKVG does not support a separate key input")
            assert self.proj_qkvg is not None
            assert self.proj_q_bias is not None
            q, k, v, g = jnp.split(self.proj_qkvg(s), 4, axis=-1)
            q = q + self.proj_q_bias.astype(q.dtype)
        else:
            assert self.proj_q is not None
            assert self.proj_k is not None
            assert self.proj_v is not None
            assert self.proj_g is not None
            q = self.proj_q(s)
            k = self.proj_k(k_in)
            v = self.proj_v(k_in)
            g = self.proj_g(s)

        *lead, n_q, _ = q.shape
        n_kv = k.shape[-2]
        q = apply_atom_3d_rope(q.reshape(*lead, n_q, self.num_heads, self.head_dim), rope.q_cos, rope.q_sin).reshape(
            *lead, n_q, self.c_s
        )
        k = apply_atom_3d_rope(k.reshape(*lead, n_kv, self.num_heads, self.head_dim), rope.k_cos, rope.k_sin).reshape(
            *lead, n_kv, self.c_s
        )
        o = run_dt_attention(q, k, v, bias, key_mask, num_heads=self.num_heads)
        comp = compute_dtype() or o.dtype
        return self.proj_o(jax.nn.sigmoid(g).astype(comp) * o.astype(comp))


class ConditionedTransitionBlock(eqx.Module):
    """SwiGLU transition on AdaLN(a, s), gated by conditioning `s` (no Boltz `a_to_b`)."""

    adaln: AdaLN
    input_projection: Linear | None
    swish_gate: list | None  # [LinearNoBias, Lambda(swiglu)]
    b_to_a: Linear
    output_projection: list  # [Linear, Lambda(sigmoid)]
    packed_projection: bool = eqx.field(static=True)

    def __init__(
        self,
        dim_single: int,
        dim_single_cond: int,
        expansion_factor: int = 2,
        *,
        packed_projection: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        k_adaln, k_in, k_out, k_gate = jax.random.split(key, 4)
        inner = int(dim_single * expansion_factor)
        self.adaln = AdaLN(dim_single, dim_single_cond, packed_projection=packed_projection, key=k_adaln)
        self.packed_projection = packed_projection
        if packed_projection:
            self.input_projection = linear(dim_single, 2 * inner, k_in)
            self.swish_gate = None
        else:
            self.input_projection = None
            self.swish_gate = [linear(dim_single, 2 * inner, k_in), eqx.nn.Lambda(swiglu)]
        self.b_to_a = linear(inner, dim_single, k_out)
        self.output_projection = [_gate(dim_single_cond, dim_single, k_gate), eqx.nn.Lambda(jax.nn.sigmoid)]

    def condition(self, s: Array, *, apply_sigmoid: bool = True) -> TransitionCondition:
        gate_logits = self.output_projection[0](s)
        return TransitionCondition(
            self.adaln.condition(s, apply_sigmoid=apply_sigmoid),
            self.output_projection[1](gate_logits) if apply_sigmoid else gate_logits,
        )

    def __call__(self, a: Array, s: Array | None, condition: TransitionCondition | None = None) -> Array:
        if condition is None:
            assert s is not None
            condition = self.condition(s)
        a = self.adaln.modulate(a, condition.adaln)
        if self.packed_projection:
            assert self.input_projection is not None
            b = swiglu(self.input_projection(a))
        else:
            assert self.swish_gate is not None
            b = self.swish_gate[1](self.swish_gate[0](a))
        return condition.gate * self.b_to_a(b)


class DiffusionTransformerLayer(eqx.Module):
    """One conditioned transformer block with 3D RoPE."""

    adaln: AdaLN
    pair_bias_attn: AttentionPairBiasRoPE
    output_projection_linear: Linear
    output_projection: list
    transition: ConditionedTransitionBlock
    fp32_conditions: bool = eqx.field(static=True)

    def __init__(
        self,
        heads: int,
        dim: int,
        dim_single_cond: int,
        dim_pairwise: int,
        *,
        packed_projection: bool = False,
        fp32_conditions: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.adaln = AdaLN(dim, dim_single_cond, packed_projection=packed_projection, key=k1)
        self.pair_bias_attn = AttentionPairBiasRoPE(
            dim, dim_pairwise, heads, packed_projection=packed_projection, key=k2
        )
        # Registered twice to match PyTorch state_dict carrying both output_projection_linear.* and output_projection.0.
        self.output_projection_linear = _gate(dim_single_cond, dim, k3)
        self.output_projection = [self.output_projection_linear, eqx.nn.Lambda(jax.nn.sigmoid)]
        self.transition = ConditionedTransitionBlock(dim, dim_single_cond, packed_projection=packed_projection, key=k4)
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

    def condition(self, s: Array, *, apply_sigmoid: bool = True) -> LayerCondition:
        gate_logits = self.output_projection[0](s)
        return LayerCondition(
            self.adaln.condition(s, apply_sigmoid=apply_sigmoid),
            self.output_projection[1](gate_logits) if apply_sigmoid else gate_logits,
            self.transition.condition(s, apply_sigmoid=apply_sigmoid),
        )

    def __call__(
        self,
        a: Array,
        s: Array | None,
        bias: Array,
        mask: Array,
        rope: RoPEPair,
        to_keys: Callable[[Array], Array] | None = None,
        condition: LayerCondition | None = None,
        *,
        bias_includes_mask: bool = False,
    ) -> Array:
        if condition is None:
            assert s is not None
            condition = self.condition(s)
        b = self.adaln.modulate(a, condition.adaln)
        b = self.pair_bias_attn(b, bias, mask, rope, to_keys, bias_includes_mask=bias_includes_mask)
        a = a + (condition.gate * b).astype(jnp.float32)
        return a + self.transition(a, s, condition.transition).astype(jnp.float32)


def _pack_token_conditioning(layers: DiffusionTransformerLayer) -> FoldedConditioning | None:
    """Fold per-layer ``s_norm`` scales into stacked packed AdaLN + gate projections."""
    mods = (layers.adaln, layers.transition.adaln)
    gates = (layers.output_projection[0], layers.transition.output_projection[0])
    if (
        not (mods[0].packed_projection and mods[1].packed_projection)
        or mods[0].s_norm.eps != mods[1].s_norm.eps
        or mods[0].s_norm.bias is not None
        or mods[1].s_norm.bias is not None
        or gates[0].bias is None
        or gates[1].bias is None
    ):
        return None
    weights, biases = [], []
    for mod in mods:
        gamma, affine, scale_bias = mod.s_norm.weight, mod.s_affine, mod.s_scale_bias
        if gamma is None or affine is None or affine.bias is not None or scale_bias is None:
            return None
        weights.append(affine.weight * gamma[:, None, :])
        biases.extend((scale_bias, jnp.zeros_like(scale_bias)))
    packed = (
        jnp.concatenate(weights, axis=1),
        jnp.concatenate(biases, axis=1),
        jnp.concatenate((gates[0].weight, gates[1].weight), axis=1),
        jnp.concatenate((gates[0].bias, gates[1].bias), axis=1),
    )
    return FoldedConditioning(*(x.astype(jnp.float32) for x in packed))


def _pack_standard_dt_weights(
    st: DiffusionTransformerLayer, static: DiffusionTransformerLayer
) -> tuple[Array, Array, Array, Array, Array] | None:
    """Extract stacked ``(wqkvg, q_bias, wo, wup, wdn)`` for ``hpf_dt_pre_attn`` / ``hpf_dt_post_attn_ffn_0``."""
    attn, tr = st.pair_bias_attn, st.transition
    if (
        static.adaln.a_norm.eps != 1e-5
        or static.transition.adaln.a_norm.eps != 1e-5
        or attn.proj_o.bias is not None
        or tr.b_to_a.bias is not None
        or attn.proj_o.precision is not None
        or tr.b_to_a.precision is not None
    ):
        return None
    if static.pair_bias_attn.packed_projection:
        if (
            attn.proj_qkvg is None
            or attn.proj_qkvg.bias is not None
            or attn.proj_qkvg.precision is not None
            or attn.proj_q_bias is None
        ):
            return None
        comp = compute_dtype() or attn.proj_qkvg.weight.dtype
        wqkvg = attn.proj_qkvg.weight.astype(comp)
        q_bias = attn.proj_q_bias.astype(comp)
    else:
        if attn.proj_q is None or attn.proj_k is None or attn.proj_v is None or attn.proj_g is None:
            return None
        qkvg_lin = (attn.proj_q, attn.proj_k, attn.proj_v, attn.proj_g)
        if (
            attn.proj_q.bias is None
            or any(p.bias is not None for p in qkvg_lin[1:])
            or any(p.precision is not None for p in qkvg_lin)
        ):
            return None
        comp = compute_dtype() or attn.proj_q.weight.dtype
        wqkvg = jnp.concatenate([p.weight for p in qkvg_lin], axis=1).astype(comp)
        q_bias = attn.proj_q.bias.astype(comp)

    if static.transition.packed_projection:
        if (
            tr.input_projection is None
            or tr.input_projection.bias is not None
            or tr.input_projection.precision is not None
        ):
            return None
        raw_up = tr.input_projection.weight
    else:
        if tr.swish_gate is None or tr.swish_gate[0].bias is not None or tr.swish_gate[0].precision is not None:
            return None
        raw_up = tr.swish_gate[0].weight
    # Both packed and unpacked transitions compute ``value * silu(gate)`` with layout ``[value, gate]``;
    # ``hpf_dt_post_attn_ffn_0`` computes ``silu(h0) * h1``, so swap halves once outside the scan.
    w_val, w_gate = jnp.split(raw_up, 2, axis=1)
    wup = jnp.concatenate([w_gate, w_val], axis=1).astype(comp)
    wo = attn.proj_o.weight.astype(comp)
    wdn = tr.b_to_a.weight.astype(comp)
    return wqkvg, q_bias, wo, wup, wdn


class DiffusionTransformer(eqx.Module):
    """Stack of `DiffusionTransformerLayer` blocks run as one `lax.scan`."""

    layers: list[DiffusionTransformerLayer] | Stacked

    def __init__(
        self,
        depth: int,
        heads: int,
        dim: int,
        dim_single_cond: int,
        dim_pairwise: int,
        *,
        packed_projection: bool = False,
        fp32_conditions: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, max(depth, 1))
        self.layers = [
            DiffusionTransformerLayer(
                heads,
                dim,
                dim_single_cond,
                dim_pairwise,
                packed_projection=packed_projection,
                fp32_conditions=fp32_conditions,
                key=k,
            )
            for k in keys[:depth]
        ]

    def pair_biases(self, z: Array) -> Array:
        if not self.layers:
            return jnp.zeros((0,))
        if isinstance(self.layers, Stacked):
            return self.layers.map(lambda layer: layer.pair_bias_attn.pair_bias(z))
        return jnp.stack([layer.pair_bias_attn.pair_bias(z) for layer in self.layers])

    def conditions(self, s: Array, *, apply_sigmoid: bool = True) -> LayerCondition | None:
        if not self.layers:
            return None
        if isinstance(self.layers, Stacked):
            return self.layers.map(lambda layer: layer.condition(s, apply_sigmoid=apply_sigmoid))
        return jax.tree.map(
            lambda *xs: jnp.stack(xs), *(layer.condition(s, apply_sigmoid=apply_sigmoid) for layer in self.layers)
        )

    def __call__(
        self,
        a: Array,
        s: Array | None,
        biases: Array,
        mask: Array,
        rope: RoPEPair | tuple[Array, Array],
        to_keys: Callable[[Array], Array] | None = None,
        conditions: LayerCondition | None = None,
        *,
        atom_window: tuple[int, int] | None = None,
        bias_includes_mask: bool = False,
        conditions_are_logits: bool = False,
    ) -> Array:
        if not self.layers:
            return a
        stacked, static = stack_blocks(self.layers, "transformer")
        a0 = a.astype(jnp.float32)
        st = eqx.combine(stacked, static)
        attn = st.pair_bias_attn
        num_heads = attn.num_heads
        head_dim = int(a.shape[-1]) // num_heads
        packed_weights = _pack_standard_dt_weights(st, static)

        if packed_weights is not None:
            wqkvg, q_bias, wo, wup, wdn = packed_weights

            if atom_window is not None and conditions is not None and conditions_are_logits:
                w_dim, h_key = atom_window
                use_wba = hpf_jax.supports_windowed_biased_attention(wqkvg.dtype, head_dim) or to_keys is None
                mask_1d = None if bias_includes_mask else mask.reshape(-1)
                key_mask = None if (bias_includes_mask or use_wba) else to_keys(mask[..., None])[..., 0]
                if isinstance(rope, RoPEPair):
                    rope_cos, rope_sin = rope.q_cos, rope.q_sin
                else:
                    rope_cos, rope_sin = rope

                def atom_step(a_c: Array, xs: tuple) -> tuple[Array, None]:
                    w_qkvg, qb, w_o, w_up, w_dn, bias, cond = xs
                    q, k, v, g_sig = hpf_dt_pre_attn(a_c, cond.adaln[0], cond.adaln[1], w_qkvg, qb)
                    *lead, n_win, w_q, _ = a_c.shape
                    n_atoms = n_win * w_q
                    q_w = apply_atom_3d_rope(q.reshape(*lead, n_atoms, num_heads, head_dim), rope_cos, rope_sin)
                    k_w = apply_atom_3d_rope(k.reshape(*lead, n_atoms, num_heads, head_dim), rope_cos, rope_sin)
                    v_w = v.reshape(*lead, n_atoms, num_heads, head_dim)
                    if use_wba:
                        attn_out = hpf_jax.windowed_biased_attention(
                            q_w, k_w, v_w, bias, mask_1d, window_queries=w_dim, window_keys=h_key, scale=head_dim**-0.5
                        ).reshape(*a_c.shape)
                    else:
                        assert to_keys is not None
                        k_win = to_keys(k_w.reshape(*a_c.shape))
                        v_win = to_keys(v_w.reshape(*a_c.shape))
                        attn_out = run_dt_attention(
                            q_w.reshape(*a_c.shape), k_win, v_win, bias, key_mask, num_heads=num_heads
                        )
                    return hpf_dt_post_attn_ffn_0(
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
            if (
                atom_window is None
                and to_keys is None
                and conditions is None
                and s is not None
                and folded is not None
                and isinstance(rope, RoPEPair)
            ):
                normed_s = LayerNorm(s.shape[-1], create_scale=False, create_offset=False, eps=static.adaln.s_norm.eps)(
                    s
                )
                if folded.nbytes(s) <= FOLDED_CONDITION_BYTES:
                    raw_conds: tuple[Array, Array, Array, Array, Array, Array] | None = folded.project_stacked(
                        s, normed_s, apply_sigmoid=False
                    )
                    step_folded: FoldedConditioning | None = None
                else:
                    raw_conds = None
                    step_folded = folded
                attn_mask = None if bias_includes_mask else mask

                def token_step(a_c: Array, xs: tuple) -> tuple[Array, None]:
                    w_qkvg, qb, w_o, w_up, w_dn, bias, rc, sf = xs
                    sc1, sh1, g1, sc2, sh2, g2 = sf.project_one(s, normed_s, apply_sigmoid=False) if rc is None else rc
                    q, k, v, g_sig = hpf_dt_pre_attn(a_c, sc1, sh1, w_qkvg, qb)
                    *lead, n_q, _ = a_c.shape
                    q = apply_atom_3d_rope(q.reshape(*lead, n_q, num_heads, head_dim), rope.q_cos, rope.q_sin).reshape(
                        *a_c.shape
                    )
                    k = apply_atom_3d_rope(k.reshape(*lead, n_q, num_heads, head_dim), rope.k_cos, rope.k_sin).reshape(
                        *a_c.shape
                    )
                    attn_out = run_dt_attention(q, k, v, bias, attn_mask, num_heads=num_heads)
                    return hpf_dt_post_attn_ffn_0(attn_out, g_sig, a_c, g1, sc2, sh2, g2, w_o, w_up, w_dn), None

                a_out, _ = jax.lax.scan(token_step, a0, (wqkvg, q_bias, wo, wup, wdn, biases, raw_conds, step_folded))
                return a_out

        if isinstance(rope, RoPEPair):
            rope_pair = rope
        else:
            assert atom_window is not None
            w_dim, h_key = atom_window
            rope_cos, rope_sin = rope
            *lead, n_win, w_q, _ = a.shape
            half_dim = rope_cos.shape[-1]
            rope_pair = RoPEPair(
                q_cos=rope_cos.reshape(*lead, n_win, w_q, half_dim),
                q_sin=rope_sin.reshape(*lead, n_win, w_q, half_dim),
                k_cos=single_to_keys(rope_cos, w_dim, h_key),
                k_sin=single_to_keys(rope_sin, w_dim, h_key),
            )

        if conditions is not None and conditions_are_logits:
            conditions = LayerCondition(
                (jax.nn.sigmoid(conditions.adaln[0]), conditions.adaln[1]),
                jax.nn.sigmoid(conditions.gate),
                TransitionCondition(
                    (jax.nn.sigmoid(conditions.transition.adaln[0]), conditions.transition.adaln[1]),
                    jax.nn.sigmoid(conditions.transition.gate),
                ),
            )

        def step(a_c: Array, xs: tuple) -> tuple[Array, None]:
            params, bias, condition = xs
            layer = eqx.combine(params, static)
            return layer(a_c, s, bias, mask, rope_pair, to_keys, condition, bias_includes_mask=bias_includes_mask), None

        a_out, _ = jax.lax.scan(step, a0, (stacked, biases, conditions))
        return a_out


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
            depth,
            heads,
            dim,
            dim_single_cond,
            dim_pairwise,
            packed_projection=False,
            fp32_conditions=True,
            key=key,
        )

    def pair_biases(self, p: Float[Array, "K W H c"]) -> Array:
        return self.diffusion_transformer.pair_biases(p)

    def conditions(self, c: Float[Array, "N D"], *, apply_sigmoid: bool = True) -> LayerCondition | None:
        N = c.shape[-2]
        W = self.attn_window_queries
        return self.diffusion_transformer.conditions(c.reshape(N // W, W, -1), apply_sigmoid=apply_sigmoid)

    def __call__(
        self,
        q: Float[Array, "S N D"],
        c: Float[Array, "S N D"] | None,
        biases: Array,
        mask: Float[Array, " N"],
        rope: tuple[Array, Array],
        conditions: LayerCondition | None = None,
        *,
        bias_includes_mask: bool = False,
        conditions_are_logits: bool = False,
    ) -> Float[Array, "S N D"]:
        W, H = self.attn_window_queries, self.attn_window_keys
        S, N, D = q.shape
        K = N // W
        q = q.reshape(S, K, W, D)
        if conditions is None:
            assert c is not None
            c_w = c.reshape(*c.shape[:-2], K, W, -1)
            conditions = self.diffusion_transformer.conditions(c_w, apply_sigmoid=False)
            conditions_are_logits = True
            c = None
        mask_w = mask.reshape(K, W).astype(jnp.float32)

        def to_keys(x: Array) -> Array:
            return single_to_keys(x.reshape(*x.shape[:-3], N, x.shape[-1]), W, H)

        q = self.diffusion_transformer(
            q,
            c,
            biases,
            mask_w,
            rope,
            to_keys,
            conditions,
            atom_window=(W, H),
            bias_includes_mask=bias_includes_mask,
            conditions_are_logits=conditions_are_logits,
        )
        return q.reshape(S, N, D)
