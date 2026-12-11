"""Shared CUDA pair-block planning and weight extraction across model trunks."""

from typing import Any

import jax.numpy as jnp
from jaxtyping import Array

from mufold.nn.kernels import TriangleKernelSpec, cuda_infer, split_triangle_kernels
from mufold.nn.precision import compute_dtype
from mufold.nn.transition import PackedTransition, Transition
from mufold.nn.triangle import TriangleAttention, TriangleMultiplication
from mufold.nn.trimul import TriangleMultiplicativeUpdate

__all__ = [
    "plan_pair_block",
    "prepare_pair_block",
    "swiglu_weights",
    "triattn_weights",
    "trimul_weights",
]

type TriMulModule = TriangleMultiplication | TriangleMultiplicativeUpdate


def trimul_weights(tm: TriMulModule, infer: Any) -> Any:
    """Extract raw ``TriMulWeights`` from a ``TriangleMultiplication`` or ``TriangleMultiplicativeUpdate``."""
    if isinstance(tm, TriangleMultiplication):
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
    wp = (
        jnp.concatenate([tm.linear_a_p.weight, tm.linear_b_p.weight], axis=-2)
        if tm.stacked_p_in is None
        else tm.stacked_p_in
    )
    wg = (
        jnp.concatenate([tm.linear_a_g.weight, tm.linear_b_g.weight], axis=-2)
        if tm.stacked_g_in is None
        else tm.stacked_g_in
    )
    bg_in = bp_in = bo = bg_out = None
    if tm.use_bias:
        assert tm.linear_a_g.bias is not None
        assert tm.linear_b_g.bias is not None
        assert tm.linear_a_p.bias is not None
        assert tm.linear_b_p.bias is not None
        assert tm.linear_z.bias is not None
        assert tm.linear_g.bias is not None
        bg_in = jnp.concatenate([tm.linear_a_g.bias, tm.linear_b_g.bias], axis=-1)
        bp_in = jnp.concatenate([tm.linear_a_p.bias, tm.linear_b_p.bias], axis=-1)
        bo = tm.linear_z.bias
        bg_out = tm.linear_g.bias
    return infer.TriMulWeights(
        wg_in=wg,
        wp_in=wp,
        wo=tm.linear_z.weight,
        wg_out=tm.linear_g.weight,
        nw_in=tm.layer_norm_in.weight,
        nb_in=tm.layer_norm_in.bias,
        nw_out=tm.layer_norm_out.weight,
        nb_out=tm.layer_norm_out.bias,
        bg_in=bg_in,
        bp_in=bp_in,
        bo=bo,
        bg_out=bg_out,
    )


def triattn_weights(ta: TriangleAttention, infer: Any) -> Any:
    """Extract raw ``TriAttnWeights`` from a ``TriangleAttention``."""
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


def swiglu_weights(tr: Any, infer: Any) -> Any:
    """Extract raw ``SwiGluWeights`` from a ``Transition``, ``PackedTransition``, or AF3 ``Transition``."""
    if isinstance(tr, PackedTransition):
        assert tr.norm is not None
        h = int(tr.fc3.weight.shape[-1])
        return infer.SwiGluWeights(
            tr.fc12_weight[..., :h, :], tr.fc12_weight[..., h:, :], tr.fc3.weight, tr.norm.weight, tr.norm.bias
        )
    if isinstance(tr, Transition):
        assert tr.norm is not None
        return infer.SwiGluWeights(tr.fc1.weight, tr.fc2.weight, tr.fc3.weight, tr.norm.weight, tr.norm.bias)
    return infer.SwiGluWeights(
        w1=tr.linear_no_bias_a.weight,
        w2=tr.linear_no_bias_b.weight,
        w3=tr.linear_no_bias.weight,
        nw=tr.layernorm1.weight,
        nb=tr.layernorm1.bias,
    )


def _trimul_ok(
    tm: TriMulModule, c_z: int, *, allow_bias: bool, require_c_z_match: bool
) -> tuple[bool, int | None, bool, float]:
    if isinstance(tm, TriangleMultiplication):
        ok = (
            tm.norm_in.weight is not None
            and tm.norm_in.bias is not None
            and tm.norm_out.weight is not None
            and tm.norm_out.bias is not None
        )
        return ok, None, False, tm.norm_in.eps
    ok = (
        (allow_bias or not tm.use_bias)
        and (not require_c_z_match or (tm.c_z == c_z and tm.c_hidden == c_z))
        and tm.layer_norm_in.weight is not None
        and tm.layer_norm_in.bias is not None
        and tm.layer_norm_out.weight is not None
        and tm.layer_norm_out.bias is not None
    )
    return ok, int(tm.c_hidden), bool(tm.use_bias), tm.layer_norm_in.eps


def _swiglu_ok(tr: Any) -> tuple[bool, int | None, float]:
    if isinstance(tr, (Transition, PackedTransition)):
        if tr.norm is None or tr.norm.weight is None or tr.norm.bias is None:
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
    tri_att_start: TriangleAttention | None = None,
    tri_att_end: TriangleAttention | None = None,
    transition: Any | None = None,
    kernel: TriangleKernelSpec = "auto",
    check_small_fp32: bool = False,
    require_all: bool = False,
    allow_bf16_z: bool = False,
    allow_trimul_bias: bool = False,
    require_c_z_match: bool = False,
) -> Any:
    """Return a CUDA ``PairBlockPlan`` when accelerated pair-block inference kernels apply, else None."""
    if (compute_dtype() != jnp.bfloat16 and not (allow_bf16_z and z.dtype == jnp.bfloat16)) or z.dtype not in (
        jnp.bfloat16,
        jnp.float32,
    ):
        return None
    tm_k, ta_k = split_triangle_kernels(kernel)
    if (infer := cuda_infer(tm_k)) is None:
        return None
    c_z = int(z.shape[-1])
    ok_out, c_hidden, use_bias, eps_tm = _trimul_ok(
        tri_mul_out, c_z, allow_bias=allow_trimul_bias, require_c_z_match=require_c_z_match
    )
    ok_in, _, _, _ = _trimul_ok(tri_mul_in, c_z, allow_bias=allow_trimul_bias, require_c_z_match=require_c_z_match)
    if not (ok_out and ok_in):
        return None

    n_heads: int | None = None
    eps_ta = 1e-5
    allow_triattn = tri_att_start is not None and tri_att_end is not None and cuda_infer(ta_k) is not None
    if allow_triattn:
        assert tri_att_start is not None
        assert tri_att_end is not None
        for ta in (tri_att_start, tri_att_end):
            if (
                ta.mha.c_hidden != 32
                or (require_c_z_match and ta.mha.num_heads * 32 != c_z)
                or ta.mha.linear_g is None
                or ta.mha.linear_q.bias is not None
                or ta.layer_norm.weight is None
                or ta.layer_norm.bias is None
            ):
                allow_triattn = False
                break
        if allow_triattn:
            n_heads = int(tri_att_start.mha.num_heads)
            eps_ta = tri_att_start.layer_norm.eps
    if require_all and (tri_att_start is not None or tri_att_end is not None) and not allow_triattn:
        return None

    allow_swiglu = False
    swiglu_hidden: int | None = None
    eps_sw = 1e-5
    if transition is not None:
        allow_swiglu, swiglu_hidden, eps_sw = _swiglu_ok(transition)
        if require_all and not allow_swiglu:
            return None

    return infer.plan_pair_block(
        z,
        c_hidden=c_hidden,
        trimul_bias=use_bias,
        n_heads=n_heads,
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
    infer: Any,
    *,
    tri_mul_out: TriMulModule,
    tri_mul_in: TriMulModule,
    tri_att_start: TriangleAttention | None = None,
    tri_att_end: TriangleAttention | None = None,
    transition: Any | None = None,
) -> Any:
    """Prepare raw pair-block weights for ``plan.apply``."""
    return plan.prepare(
        tri_mul_out=trimul_weights(tri_mul_out, infer),
        tri_mul_in=trimul_weights(tri_mul_in, infer),
        tri_att_start=triattn_weights(tri_att_start, infer) if plan.use_triattn and tri_att_start is not None else None,
        tri_att_end=triattn_weights(tri_att_end, infer) if plan.use_triattn and tri_att_end is not None else None,
        swiglu=swiglu_weights(transition, infer) if plan.use_swiglu and transition is not None else None,
    )
