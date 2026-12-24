"""Shared pair-block planning and weight extraction across model trunks."""

from typing import Any

import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array

from mufold.nn.kernels import TriangleKernelSpec, split_triangle_kernels
from mufold.nn.precision import compute_dtype
from mufold.nn.transition import PackedTransition, Transition
from mufold.nn.triangle import TriangleMultiplication

__all__ = [
    "plan_pair_block",
    "prepare_pair_block",
    "swiglu_weights",
    "triattn_weights",
    "trimul_weights",
]

type TriMulModule = Any
type TriAttnModule = Any


def trimul_weights(tm: TriMulModule) -> hpf_jax.TriMulWeights:
    """Extract raw ``TriMulWeights`` from any supported triangle multiplication module."""
    tm = getattr(tm, "_engine", tm)
    if isinstance(tm, TriangleMultiplication):
        return hpf_jax.TriMulWeights(
            wg_in=tm.g_in.weight,
            wp_in=tm.p_in.weight,
            wo=tm.p_out.weight,
            wg_out=tm.g_out.weight,
            nw_in=tm.norm_in.weight,
            nb_in=tm.norm_in.bias,
            nw_out=tm.norm_out.weight,
            nb_out=tm.norm_out.bias,
        )
    if hasattr(tm, "proj_bundle"):
        w = tm.proj_bundle.weight
        two_h = w.shape[-2] // 2
        return hpf_jax.TriMulWeights(
            wg_in=w[..., two_h:, :],
            wp_in=w[..., :two_h, :],
            wo=tm.proj_emit.weight,
            wg_out=tm.proj_gate.weight,
            nw_in=tm.norm_start.weight,
            nb_in=tm.norm_start.bias,
            nw_out=tm.norm_mix.weight,
            nb_out=tm.norm_mix.bias,
        )
    if hasattr(tm, "shared_weights"):
        w = tm.shared_weights()
        return hpf_jax.TriMulWeights(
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
    fw = tm.fused_weights()
    return hpf_jax.TriMulWeights(
        wg_in=fw.g_in_weight,
        wp_in=fw.p_in_weight,
        wo=fw.p_out_weight,
        wg_out=fw.g_out_weight,
        nw_in=fw.norm_in_weight,
        nb_in=fw.norm_in_bias,
        nw_out=fw.norm_out_weight,
        nb_out=fw.norm_out_bias,
        bg_in=fw.g_in_bias,
        bp_in=fw.p_in_bias,
        bo=fw.p_out_bias,
        bg_out=fw.g_out_bias,
    )


def triattn_weights(ta: TriAttnModule) -> hpf_jax.TriAttnWeights:
    """Extract raw ``TriAttnWeights`` from a ``TriangleAttention`` (shared or AlphaFold-2 layout)."""
    if hasattr(ta, "attention") and hasattr(ta, "query_norm"):
        attn = ta.attention
        assert attn.gating_w is not None
        assert attn.gating_b is not None
        assert ta.query_norm.scale is not None
        assert ta.query_norm.offset is not None
        lead = attn.query_w.shape[:-3]
        c, h, d = attn.query_w.shape[-3:]
        hd = h * d
        return hpf_jax.TriAttnWeights(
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
    assert ta.mha.linear_g is not None
    assert ta.layer_norm.weight is not None
    assert ta.layer_norm.bias is not None
    return hpf_jax.TriAttnWeights(
        wq=ta.mha.linear_q.weight,
        wk=ta.mha.linear_k.weight,
        wv=ta.mha.linear_v.weight,
        wb=ta.linear.weight,
        wg=ta.mha.linear_g.weight,
        wo=ta.mha.linear_o.weight,
        nw=ta.layer_norm.weight,
        nb=ta.layer_norm.bias,
    )


def swiglu_weights(tr: Any) -> hpf_jax.SwiGluWeights:
    """Extract raw ``SwiGluWeights`` from any supported SwiGLU transition module."""
    if hasattr(tr, "ffn"):
        w12 = tr.ffn.w12.weight
        h = w12.shape[-2] // 2
        return hpf_jax.SwiGluWeights(w12[..., :h, :], w12[..., h:, :], tr.ffn.w3.weight, tr.norm.weight, tr.norm.bias)
    if isinstance(tr, PackedTransition) or hasattr(tr, "fc12"):
        assert tr.norm is not None
        h = int(tr.fc3.weight.shape[-1])
        w12 = tr.fc12_weight if isinstance(tr, PackedTransition) else tr.fc12.weight
        return hpf_jax.SwiGluWeights(w12[..., :h, :], w12[..., h:, :], tr.fc3.weight, tr.norm.weight, tr.norm.bias)
    if isinstance(tr, Transition):
        assert tr.norm is not None
        return hpf_jax.SwiGluWeights(tr.fc1.weight, tr.fc2.weight, tr.fc3.weight, tr.norm.weight, tr.norm.bias)
    return hpf_jax.SwiGluWeights(
        w1=tr.linear_no_bias_a.weight,
        w2=tr.linear_no_bias_b.weight,
        w3=tr.linear_no_bias.weight,
        nw=tr.layernorm1.weight,
        nb=tr.layernorm1.bias,
    )


def _trimul_ok(
    tm: TriMulModule, c_z: int, *, allow_bias: bool, require_c_z_match: bool
) -> tuple[bool, int | None, bool, float]:
    tm = getattr(tm, "_engine", tm)
    if isinstance(tm, TriangleMultiplication):
        ok = (
            tm.norm_in.weight is not None
            and tm.norm_in.bias is not None
            and tm.norm_out.weight is not None
            and tm.norm_out.bias is not None
        )
        return ok, None, False, tm.norm_in.eps
    if hasattr(tm, "proj_bundle"):
        ok = (
            tm.norm_start.weight is not None
            and tm.norm_start.bias is not None
            and tm.norm_mix.weight is not None
            and tm.norm_mix.bias is not None
            and tm.proj_emit.in_features == c_z
        )
        return ok, None, False, tm.norm_start.eps
    if hasattr(tm, "shared_weights"):
        c_h = int(tm.output_projection.weights.shape[-2])
        ok = allow_bias and (not require_c_z_match or c_h == c_z)
        return ok, c_h, True, 1e-5
    ok = (
        (allow_bias or not tm.use_bias)
        and (not require_c_z_match or (tm.c_z == c_z and tm.c_hidden == c_z))
        and tm.layer_norm_in.weight is not None
        and tm.layer_norm_in.bias is not None
        and tm.layer_norm_out.weight is not None
        and tm.layer_norm_out.bias is not None
    )
    return ok, int(tm.c_hidden), bool(tm.use_bias), tm.layer_norm_in.eps


def _triattn_ok(
    ta: TriAttnModule, c_z: int, *, allow_bias: bool, require_c_z_match: bool
) -> tuple[bool, int | None, bool, float]:
    if hasattr(ta, "attention") and hasattr(ta, "query_norm"):
        attn = ta.attention
        ok = (
            allow_bias
            and attn.softmax == "deepmind"
            and attn.gating_w is not None
            and attn.gating_b is not None
            and ta.query_norm.scale is not None
            and ta.query_norm.offset is not None
            and attn.query_w.shape[-1] == 32
            and attn.value_w.shape[-1] == 32
        )
        return ok, (int(attn.query_w.shape[-2]) if ok else None), True, 1e-5
    ok = (
        ta.mha.c_hidden == 32
        and (not require_c_z_match or ta.mha.num_heads * 32 == c_z)
        and ta.mha.linear_g is not None
        and ta.mha.linear_q.bias is None
        and ta.layer_norm.weight is not None
        and ta.layer_norm.bias is not None
    )
    return ok, (int(ta.mha.num_heads) if ok else None), False, ta.layer_norm.eps


def _swiglu_ok(tr: Any) -> tuple[bool, int | None, float]:
    if hasattr(tr, "ffn"):
        if tr.norm.weight is None or tr.norm.bias is None:
            return False, None, 1e-5
        return True, int(tr.ffn.w3.in_features), tr.norm.eps
    if isinstance(tr, (Transition, PackedTransition)) or hasattr(tr, "fc12"):
        if tr.norm is None or tr.norm.weight is None or tr.norm.bias is None:
            return False, None, 1e-5
        if hasattr(tr, "fc12") and (tr.fc12.precision is not None or tr.fc3.precision is not None):
            return False, None, 1e-5
        return True, int(tr.fc3.in_features), tr.norm.eps
    ok = (
        tr.layernorm1.weight is not None
        and tr.layernorm1.bias is not None
        and tr.linear_no_bias_a.precision is None
        and tr.linear_no_bias_b.precision is None
        and tr.linear_no_bias.precision is None
    )
    return ok, (int(tr.linear_no_bias_a.out_features) if ok else None), tr.layernorm1.eps


def plan_pair_block(
    z: Array,
    *,
    tri_mul_out: TriMulModule,
    tri_mul_in: TriMulModule,
    tri_att_start: TriAttnModule | None = None,
    tri_att_end: TriAttnModule | None = None,
    transition: Any | None = None,
    kernel: TriangleKernelSpec = "auto",
    check_small_fp32: bool = False,
    require_all: bool = False,
    allow_bf16_z: bool = False,
    allow_trimul_bias: bool = False,
    allow_triattn_bias: bool = False,
    require_c_z_match: bool = False,
) -> Any:
    """Return a ``PairBlockPlan`` when accelerated pair-block inference kernels apply, else None."""
    if (compute_dtype() or (z.dtype if allow_bf16_z else None)) != jnp.bfloat16 or z.dtype not in (
        jnp.bfloat16,
        jnp.float32,
    ):
        return None
    tm_k, ta_k = split_triangle_kernels(kernel)
    if tm_k == "xla" or jax.config.jax_default_matmul_precision is not None:
        return None
    c_z = int(z.shape[-1])
    ok_out, c_hidden, use_bias, eps_tm = _trimul_ok(
        tri_mul_out, c_z, allow_bias=allow_trimul_bias, require_c_z_match=require_c_z_match
    )
    ok_in, c_hidden_in, _, _ = _trimul_ok(
        tri_mul_in, c_z, allow_bias=allow_trimul_bias, require_c_z_match=require_c_z_match
    )
    if not (ok_out and ok_in) or c_hidden != c_hidden_in:
        return None

    n_heads: int | None = None
    triattn_bias = False
    eps_ta = 1e-5
    allow_triattn = tri_att_start is not None and tri_att_end is not None and ta_k != "xla"
    if allow_triattn:
        ok_s, nh_s, tb_s, eps_s = _triattn_ok(
            tri_att_start, c_z, allow_bias=allow_triattn_bias, require_c_z_match=require_c_z_match
        )
        ok_e, nh_e, tb_e, _ = _triattn_ok(
            tri_att_end, c_z, allow_bias=allow_triattn_bias, require_c_z_match=require_c_z_match
        )
        allow_triattn = ok_s and ok_e and nh_s == nh_e and tb_s == tb_e
        if allow_triattn:
            n_heads, triattn_bias, eps_ta = nh_s, tb_s, eps_s
    if require_all and (tri_att_start is not None or tri_att_end is not None) and not allow_triattn:
        return None

    allow_swiglu = False
    swiglu_hidden: int | None = None
    eps_sw = 1e-5
    if transition is not None:
        allow_swiglu, swiglu_hidden, eps_sw = _swiglu_ok(transition)
        if require_all and not allow_swiglu:
            return None

    return hpf_jax.plan_pair_block(
        z,
        c_hidden=c_hidden,
        trimul_bias=use_bias,
        n_heads=n_heads,
        triattn_bias=triattn_bias,
        swiglu_hidden=swiglu_hidden,
        allow_triattn=allow_triattn,
        allow_swiglu=allow_swiglu,
        check_small_fp32=check_small_fp32,
        require_all=require_all,
        eps_tm=eps_tm,
        eps_ta=eps_ta,
        eps_sw=eps_sw,
    )


def prepare_pair_block(
    plan: Any,
    *,
    tri_mul_out: TriMulModule,
    tri_mul_in: TriMulModule,
    tri_att_start: TriAttnModule | None = None,
    tri_att_end: TriAttnModule | None = None,
    transition: Any | None = None,
) -> Any:
    """Prepare raw pair-block weights for ``plan.apply``."""
    return plan.prepare(
        tri_mul_out=trimul_weights(tri_mul_out),
        tri_mul_in=trimul_weights(tri_mul_in),
        tri_att_start=triattn_weights(tri_att_start) if plan.use_triattn and tri_att_start is not None else None,
        tri_att_end=triattn_weights(tri_att_end) if plan.use_triattn and tri_att_end is not None else None,
        swiglu=swiglu_weights(transition) if plan.use_swiglu and transition is not None else None,
    )
