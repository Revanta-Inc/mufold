"""Zero-toolchain JAX Pallas (Triton) fused pairwise scoring kernels for CUDA GPUs.

Also exposes ``interpret=True`` execution on CPU so the exact kernel logic (forward,
analytic backward via ``custom_vjp``, and fused rotamer-pair scoring) is parity-tested
in CPU CI without requiring an NVIDIA GPU or C++/CUDA build tools.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from functools import cache, partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu
from jaxtyping import Array

if TYPE_CHECKING:
    from .blocks import BlockTopology

_ELEC_KEYS = (
    "min_dis",
    "max_dis",
    "D",
    "D0",
    "S",
    "min_score",
    "low_score",
    "low_deriv",
    "high_score",
    "high_deriv",
    "cutoff_offset",
)
_HB_GLOBAL_KEYS = (
    "max_ha_dis",
    "hb_sp3_softmax_fade",
    "hb_sp2_BAH180_rise",
    "hb_sp2_range_span",
    "hb_sp2_outer_width",
)
_HB_POLY_KEYS = ("AHdist", "cosAHD", "cosBAH")
_N_HB_ACC_TYPES = 14


def pallas_available(platform_name: str = "gpu") -> bool:
    """Return True if Pallas-Triton GPU kernels should be used for this platform."""
    if os.environ.get("MUFOLD_TMOL_KERNELS", "1") == "0":
        return False
    if os.environ.get("MUFOLD_TMOL_PALLAS", "1") == "0":
        return False
    return platform_name in ("gpu", "cuda")


@cache
def packed_kernel_tables(platform_name: str) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Pack global float32 LJ, LK, Elec, and H-bond lookup tables once per platform."""
    from ._radial_parameters import global_radial_parameters
    from .hbond import _polynomial_table, hbond_database
    from .nonbonded import database

    device = jax.devices(platform_name)[0]
    nb_data = database()
    hb_data = hbond_database()
    with jax.ensure_compile_time_eval(), jax.default_device(device):
        rad = global_radial_parameters(device)
        lj_pack, lk_pack = rad.packed()
        elec_g = jnp.asarray([nb_data["elec_globals"][k] for k in _ELEC_KEYS], jnp.float32)
        hb_pair = jnp.stack(
            [jnp.asarray(hb_data[k], jnp.float32) for k in ("donor_weight", "acceptor_weight", "hybridization")],
            axis=-1,
        ).reshape(-1, 3)
        poly_rows = []
        for name in _HB_POLY_KEYS:
            t = _polynomial_table(hb_data["polynomials"][name])
            poly_rows.append(
                jnp.concatenate((t["chebyshev"], t["range"], t["interval"], t["bound"]), axis=-1).reshape(-1, 17)
            )
        hb_polys = jnp.stack(poly_rows, axis=0)
        hb_g = jnp.asarray([hb_data["globals"][k] for k in _HB_GLOBAL_KEYS], jnp.float32)
        return lj_pack, lk_pack, elec_g, hb_pair, hb_polys, hb_g


def topology_kernel_buffers(topo: BlockTopology, platform_name: str) -> tuple[Array, ...]:
    """Collect flat array buffers shared by Pallas and Metal pairwise kernels."""
    tables = packed_kernel_tables(platform_name)
    return (
        topo.atom_mask,
        topo.atom_types,
        topo.lj_radius,
        topo.charges,
        topo.water_valid,
        topo.region_a,
        topo.region_b,
        topo.donors,
        topo.donor_valid,
        topo.acceptors,
        topo.acc_valid,
        topo.pair_path_id,
        topo.bonded_paths,
        topo.bonded_elec_paths,
        topo.bonded_hb_fwd,
        topo.bonded_hb_rev,
        *tables,
    )


# ---------------------------------------------------------------------------
# Pure tile-level math helpers (100% Triton-legal: power-of-2 shapes, no .at)


def _interp_vd(
    x: Array, x0: Array | float, p0: Array | float, d0: Array | float, x1: Array | float, p1: Array, d1: Array
) -> tuple[Array, Array]:
    w = x1 - x0
    t = (x - x0) / w
    a = d0 * w
    b = d1 * w
    c2 = -2.0 * a - b - 3.0 * p0 + 3.0 * p1
    c3 = a + b + 2.0 * p0 - 2.0 * p1
    return p0 + t * (a + t * (c2 + t * c3)), (a + t * (2.0 * c2 + 3.0 * t * c3)) / w


def _to_zero_vd(x: Array, x0: Array | float, p0: Array, d0: Array, x1: Array | float) -> tuple[Array, Array]:
    w = x1 - x0
    t = (x - x0) / w
    a = d0 * w
    c2 = -2.0 * a - 3.0 * p0
    c3 = a + 2.0 * p0
    return p0 + t * (a + t * (c2 + t * c3)), (a + t * (2.0 * c2 + 3.0 * t * c3)) / w


def _conn_weight(path: Array) -> Array:
    return jnp.where(path > 4, 1.0, jnp.where(path == 4, 0.2, 0.0))


def _lj_tile(
    r: Array, path: Array, t_idx: Array, mask: Array, lj_ref: Any, max_dis: float
) -> tuple[Array, Array, Array, Array]:
    w = jnp.where(mask & (r < max_dis), _conn_weight(path), 0.0)
    load_m = mask & (r < max_dis) & (path >= 4)
    sigma = plgpu.load(lj_ref.at[t_idx, 0], mask=load_m, other=1.0)
    eps = plgpu.load(lj_ref.at[t_idx, 1], mask=load_m, other=0.0)
    lin = plgpu.load(lj_ref.at[t_idx, 2], mask=load_m, other=0.5)
    far = plgpu.load(lj_ref.at[t_idx, 3], mask=load_m, other=max_dis - 1.5)
    lin_v = plgpu.load(lj_ref.at[t_idx, 4], mask=load_m, other=0.0)
    lin_s = plgpu.load(lj_ref.at[t_idx, 5], mask=load_m, other=0.0)
    far_v = plgpu.load(lj_ref.at[t_idx, 6], mask=load_m, other=0.0)
    far_s = plgpu.load(lj_ref.at[t_idx, 7], mask=load_m, other=0.0)

    safe = jnp.maximum(r, lin)
    s_over_r = sigma / safe
    r2 = s_over_r * s_over_r
    r6 = r2 * r2 * r2
    vdw_v = eps * (r6 * r6 - 2.0 * r6)
    vdw_d = 12.0 * eps * (r6 - r6 * r6) / safe
    far_val, far_d = _to_zero_vd(r, far, far_v, far_s, max_dis)
    val = jnp.where(r > far, far_val, jnp.where(r > lin, vdw_v, lin_v + lin_s * (r - lin)))
    dval = jnp.where(r > far, far_d, jnp.where(r > lin, vdw_d, lin_s))
    below = r < sigma
    atr = w * jnp.where(below, -eps, val)
    rep = w * jnp.where(below, val + eps, 0.0)
    datr = w * jnp.where(below, 0.0, dval)
    drep = w * jnp.where(below, dval, 0.0)
    return atr, rep, datr, drep


def _lk_tile(r: Array, path: Array, t_idx: Array, mask: Array, lk_ref: Any, max_dis: float) -> tuple[Array, Array]:
    load_m = mask & (r < max_dis) & (path >= 4)
    heavy = plgpu.load(lk_ref.at[t_idx, 10], mask=load_m, other=0.0)
    w = jnp.where(load_m, _conn_weight(path) * heavy, 0.0)
    plateau = plgpu.load(lk_ref.at[t_idx, 0], mask=load_m, other=0.0)
    c_start = plgpu.load(lk_ref.at[t_idx, 1], mask=load_m, other=0.5)
    c_end = plgpu.load(lk_ref.at[t_idx, 2], mask=load_m, other=1.0)
    c_val = plgpu.load(lk_ref.at[t_idx, 3], mask=load_m, other=0.0)
    c_slp = plgpu.load(lk_ref.at[t_idx, 4], mask=load_m, other=0.0)
    f_val = plgpu.load(lk_ref.at[t_idx, 5], mask=load_m, other=0.0)
    f_slp = plgpu.load(lk_ref.at[t_idx, 6], mask=load_m, other=0.0)
    coeff = plgpu.load(lk_ref.at[t_idx, 7], mask=load_m, other=0.0)
    inv_l2 = plgpu.load(lk_ref.at[t_idx, 8], mask=load_m, other=0.0)
    rad = plgpu.load(lk_ref.at[t_idx, 9], mask=load_m, other=0.0)

    far_start = max_dis - 1.5
    safe = jnp.maximum(r, c_end)
    delta = safe - rad
    direct = coeff / (safe * safe) * jnp.exp(-(delta * delta) * inv_l2)
    ddirect = direct * (-2.0 / safe - 2.0 * delta * inv_l2)
    far_v, far_d = _to_zero_vd(r, far_start, f_val, f_slp, max_dis)
    cls_v, cls_d = _interp_vd(r, c_start, plateau, 0.0, c_end, c_val, c_slp)
    val = jnp.where(r > far_start, far_v, jnp.where(r > c_end, direct, jnp.where(r > c_start, cls_v, plateau)))
    dval = jnp.where(r > far_start, far_d, jnp.where(r > c_end, ddirect, jnp.where(r > c_start, cls_d, 0.0)))
    return w * val, w * dval


def _elec_tile(r: Array, qij: Array, path: Array, mask: Array, elec_g_ref: Any) -> tuple[Array, Array]:
    min_dis = elec_g_ref[0]
    max_dis = elec_g_ref[1]
    d_val = elec_g_ref[2]
    d0_val = elec_g_ref[3]
    s_val = elec_g_ref[4]
    min_sc = elec_g_ref[5]
    low_sc = elec_g_ref[6]
    low_dr = elec_g_ref[7]
    hi_sc = elec_g_ref[8]
    hi_dr = elec_g_ref[9]
    cut_off = elec_g_ref[10]

    scale = jnp.where(mask & (r < max_dis), _conn_weight(path) * qij, 0.0)
    low_s, low_e = min_dis - 0.25, min_dis + 0.25
    hi_s = max_dis - 1.0
    safe_r = jnp.maximum(r, low_e)
    s = safe_r * s_val
    diff = d_val - d0_val
    exp_ms = jnp.exp(-s)
    eps = d_val - 0.5 * diff * (2.0 + 2.0 * s + s * s) * exp_ms
    deps = 0.5 * diff * (safe_r * safe_r) * (s_val * s_val * s_val) * exp_ms
    denom = safe_r * eps
    mid_v = 322.0637 / denom - cut_off
    mid_d = -322.0637 * (eps + safe_r * deps) / (denom * denom)
    low_v, low_d = _interp_vd(r, low_s, min_sc, 0.0, low_e, low_sc, low_dr)
    hi_v, hi_d = _to_zero_vd(r, hi_s, hi_sc, hi_dr, max_dis)
    val = jnp.where(
        r < low_s, min_sc, jnp.where(r < low_e, low_v, jnp.where(r < hi_s, mid_v, jnp.where(r < max_dis, hi_v, 0.0)))
    )
    dval = jnp.where(
        r < low_s, 0.0, jnp.where(r < low_e, low_d, jnp.where(r < hi_s, mid_d, jnp.where(r < max_dis, hi_d, 0.0)))
    )
    return scale * val, scale * dval


def _hb_poly_vd(x: Array, poly_id: int, hb_idx: Array, mask: Array, hb_polys_ref: Any) -> tuple[Array, Array]:
    low = plgpu.load(hb_polys_ref.at[poly_id, hb_idx, 11], mask=mask, other=0.0)
    high = plgpu.load(hb_polys_ref.at[poly_id, hb_idx, 12], mask=mask, other=1.0)
    int_lo = plgpu.load(hb_polys_ref.at[poly_id, hb_idx, 13], mask=mask, other=0.0)
    int_hi = plgpu.load(hb_polys_ref.at[poly_id, hb_idx, 14], mask=mask, other=1.0)
    b_lo = plgpu.load(hb_polys_ref.at[poly_id, hb_idx, 15], mask=mask, other=0.0)
    b_hi = plgpu.load(hb_polys_ref.at[poly_id, hb_idx, 16], mask=mask, other=0.0)
    below = x < int_lo
    above = x > int_hi
    clipped = jnp.where(below, low, jnp.where(above, high, x))
    inv_span = 1.0 / jnp.where(high > low, high - low, 1.0)
    sc = (2.0 * clipped - low - high) * inv_span

    b1 = jnp.zeros_like(x)
    b2 = jnp.zeros_like(x)
    db1 = jnp.zeros_like(x)
    db2 = jnp.zeros_like(x)
    for k in range(10, 0, -1):
        ck = plgpu.load(hb_polys_ref.at[poly_id, hb_idx, k], mask=mask, other=0.0)
        nb1 = 2.0 * sc * b1 - b2 + ck
        ndb1 = 2.0 * b1 + 2.0 * sc * db1 - db2
        b2, b1 = b1, nb1
        db2, db1 = db1, ndb1
    c0 = plgpu.load(hb_polys_ref.at[poly_id, hb_idx, 0], mask=mask, other=0.0)
    val = sc * b1 - b2 + c0
    dval_dx = (b1 + sc * db1 - db2) * (2.0 * inv_span)
    in_rng = ~(below | above)
    return jnp.where(below, b_lo, jnp.where(above, b_hi, val)), jnp.where(in_rng, dval_dx, 0.0)


def _cross3(ax: Array, ay: Array, az: Array, bx: Array, by: Array, bz: Array) -> tuple[Array, Array, Array]:
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


def _angle_vd(
    ux: Array, uy: Array, uz: Array, vx: Array, vy: Array, vz: Array
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Interior angle(u, v) and analytic gradients wrt u and v matching hbond._angle."""
    cx, cy, cz = _cross3(ux, uy, uz, vx, vy, vz)
    cn = jnp.sqrt(cx * cx + cy * cy + cz * cz)
    un = jnp.sqrt(ux * ux + uy * uy + uz * uz)
    vn = jnp.sqrt(vx * vx + vy * vy + vz * vz)
    dot = ux * vx + uy * vy + uz * vz
    ang = 2.0 * jnp.arctan2(cn, un * vn + dot)

    cn_s = jnp.where(cn > 0.0, cn, 1.0)
    un_s = jnp.where(un > 0.0, un, 1.0)
    vn_s = jnp.where(vn > 0.0, vn, 1.0)
    nx, ny, nz = cx / cn_s, cy / cn_s, cz / cn_s
    gux, guy, guz = _cross3(ux / un_s, uy / un_s, uz / un_s, nx, ny, nz)
    gux, guy, guz = gux / un_s, guy / un_s, guz / un_s
    gvx, gvy, gvz = _cross3(vx / vn_s, vy / vn_s, vz / vn_s, nx, ny, nz)
    gvx, gvy, gvz = -gvx / vn_s, -gvy / vn_s, -gvz / vn_s
    return ang, gux, guy, guz, gvx, gvy, gvz


def _base_angle_vd(
    bx: Array,
    by: Array,
    bz: Array,
    ax: Array,
    ay: Array,
    az: Array,
    hx: Array,
    hy: Array,
    hz: Array,
    hb_idx: Array,
    mask: Array,
    hb_polys_ref: Any,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    ahx, ahy, ahz = hx - ax, hy - ay, hz - az
    bax, bay, baz = ax - bx, ay - by, az - bz
    ahn = jnp.sqrt(ahx * ahx + ahy * ahy + ahz * ahz)
    ban = jnp.sqrt(bax * bax + bay * bay + baz * baz)
    ahn_s = jnp.where(ahn > 0.0, ahn, 1.0)
    ban_s = jnp.where(ban > 0.0, ban, 1.0)
    dot = ahx * bax + ahy * bay + ahz * baz
    cosv = dot / (ahn_s * ban_s)
    val, dval = _hb_poly_vd(cosv, 2, hb_idx, mask, hb_polys_ref)

    inv_ab = dval / (ahn_s * ban_s)
    c_ah = dval * cosv / (ahn_s * ahn_s)
    c_ba = dval * cosv / (ban_s * ban_s)
    gahx = inv_ab * bax - c_ah * ahx
    gahy = inv_ab * bay - c_ah * ahy
    gahz = inv_ab * baz - c_ah * ahz
    gbax = inv_ab * ahx - c_ba * bax
    gbay = inv_ab * ahy - c_ba * bay
    gbaz = inv_ab * ahz - c_ba * baz
    # ah = h - a, ba = a - b -> g_h = g_ah, g_b = -g_ba, g_a = g_ba - g_ah
    return val, -gbax, -gbay, -gbaz, gbax - gahx, gbay - gahy, gbaz - gahz, gahx, gahy, gahz


def _sp2_chi_vd(
    b0x: Array,
    b0y: Array,
    b0z: Array,
    bx: Array,
    by: Array,
    bz: Array,
    ax: Array,
    ay: Array,
    az: Array,
    hx: Array,
    hy: Array,
    hz: Array,
    hb_g_ref: Any,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    ux, uy, uz = bx - ax, by - ay, bz - az  # b - a
    vx, vy, vz = hx - ax, hy - ay, hz - az  # h - a
    wx, wy, wz = b0x - bx, b0y - by, b0z - bz  # b0 - b
    ang, gux, guy, guz, gvx, gvy, gvz = _angle_vd(ux, uy, uz, vx, vy, vz)

    lx, ly, lz = _cross3(wx, wy, wz, ux, uy, uz)
    rx, ry, rz = _cross3(vx, vy, vz, ux, uy, uz)
    ln = jnp.sqrt(lx * lx + ly * ly + lz * lz)
    rn = jnp.sqrt(rx * rx + ry * ry + rz * rz)
    denom = ln * rn
    denom_s = jnp.where(denom > 0.0, denom, 1.0)
    raw_cos = (lx * rx + ly * ry + lz * rz) / denom_s
    cosv = jnp.clip(raw_cos, -1.0, 1.0)
    planar = cosv * cosv

    d = hb_g_ref[2]
    m = hb_g_ref[3]
    width = hb_g_ref[4]
    pi = float(math.pi)
    two_thirds_pi = pi * (2.0 / 3.0)

    inner = 0.5 * d * jnp.cos(3.0 * (pi - ang)) + 0.5 * d - 0.5
    dinner = 1.5 * d * jnp.sin(3.0 * (pi - ang))
    phase = pi - (two_thirds_pi - ang) / width
    rise = jnp.cos(phase)
    drise = -jnp.sin(phase) / width
    outer_f = 0.5 * m * rise + 0.5 * m - 0.5
    douter_f = 0.5 * m * drise
    outer_g = 0.5 * (m - d) * rise + 0.5 * (m - d) + d - 0.5
    douter_g = 0.5 * (m - d) * drise

    hi = ang > two_thirds_pi
    mid = ang >= pi * (2.0 / 3.0 - width)
    val = jnp.where(
        hi,
        planar * inner + (1.0 - planar) * (d - 0.5),
        jnp.where(mid, planar * outer_f + (1.0 - planar) * outer_g, m - 0.5),
    )
    d_planar = jnp.where(hi, inner - (d - 0.5), jnp.where(mid, outer_f - outer_g, 0.0))
    d_ang = jnp.where(hi, planar * dinner, jnp.where(mid, planar * douter_f + (1.0 - planar) * douter_g, 0.0))

    # Backprop through planar = clip(raw_cos, -1, 1)^2
    in_clip = (raw_cos > -1.0) & (raw_cos < 1.0) & (denom > 0.0)
    d_cos = jnp.where(in_clip, d_planar * 2.0 * cosv, 0.0)
    inv_d = d_cos / denom_s
    ln2 = jnp.where(ln > 0.0, ln * ln, 1.0)
    rn2 = jnp.where(rn > 0.0, rn * rn, 1.0)
    glx = inv_d * rx - (d_cos * raw_cos / ln2) * lx
    gly = inv_d * ry - (d_cos * raw_cos / ln2) * ly
    glz = inv_d * rz - (d_cos * raw_cos / ln2) * lz
    grx = inv_d * lx - (d_cos * raw_cos / rn2) * rx
    gry = inv_d * ly - (d_cos * raw_cos / rn2) * ry
    grz = inv_d * lz - (d_cos * raw_cos / rn2) * rz

    # l = w x u -> gw = u x gl, gu += gl x w
    gwx, gwy, gwz = _cross3(ux, uy, uz, glx, gly, glz)
    gu1x, gu1y, gu1z = _cross3(glx, gly, glz, wx, wy, wz)
    # r = v x u -> gv = u x gr, gu += gr x v
    gv1x, gv1y, gv1z = _cross3(ux, uy, uz, grx, gry, grz)
    gu2x, gu2y, gu2z = _cross3(grx, gry, grz, vx, vy, vz)

    gux_t = d_ang * gux + gu1x + gu2x
    guy_t = d_ang * guy + gu1y + gu2y
    guz_t = d_ang * guz + gu1z + gu2z
    gvx_t = d_ang * gvx + gv1x
    gvy_t = d_ang * gvy + gv1y
    gvz_t = d_ang * gvz + gv1z
    # u = b - a, v = h - a, w = b0 - b
    return (
        val,
        gwx,
        gwy,
        gwz,
        gux_t - gwx,
        guy_t - gwy,
        guz_t - gwz,
        -gux_t - gvx_t,
        -guy_t - gvy_t,
        -guz_t - gvz_t,
        gvx_t,
        gvy_t,
        gvz_t,
    )


def _hbond_dir_tile(
    xyz_d_ref: Any,
    xyz_a_ref: Any,
    p_d: Array,
    p_a: Array,
    rd: Array,
    ra: Array,
    pid: Array,
    hb_elig_ref: Any,
    donors_ref: Any,
    donor_valid_ref: Any,
    acceptors_ref: Any,
    acc_valid_ref: Any,
    reg_a_ref: Any,
    reg_b_ref: Any,
    hb_pair_ref: Any,
    hb_polys_ref: Any,
    hb_g_ref: Any,
    cot_hb: Array,
    *,
    b_pad: int,
    need_grad: bool,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Evaluate directed [8, 4] H-bond energy and optionally scatter 5-atom forces into [b_pad]."""
    di = jnp.arange(8)
    ai = jnp.arange(4)
    dv = plgpu.load(donor_valid_ref.at[rd, di])
    av = plgpu.load(acc_valid_ref.at[ra, ai])
    dh = plgpu.load(donors_ref.at[rd, di, 0])
    dd = plgpu.load(donors_ref.at[rd, di, 1])
    dt = plgpu.load(donors_ref.at[rd, di, 2])
    aa = plgpu.load(acceptors_ref.at[ra, ai, 0])
    ab = plgpu.load(acceptors_ref.at[ra, ai, 1])
    ab0 = plgpu.load(acceptors_ref.at[ra, ai, 2])
    at = plgpu.load(acceptors_ref.at[ra, ai, 3])

    hx = plgpu.load(xyz_d_ref.at[p_d, dh, 0], mask=dv, other=2.0)
    hy = plgpu.load(xyz_d_ref.at[p_d, dh, 1], mask=dv, other=0.2)
    hz = plgpu.load(xyz_d_ref.at[p_d, dh, 2], mask=dv, other=0.1)
    dx = plgpu.load(xyz_d_ref.at[p_d, dd, 0], mask=dv, other=3.0)
    dy = plgpu.load(xyz_d_ref.at[p_d, dd, 1], mask=dv, other=0.3)
    dz = plgpu.load(xyz_d_ref.at[p_d, dd, 2], mask=dv, other=0.2)

    ax = plgpu.load(xyz_a_ref.at[p_a, aa, 0], mask=av, other=0.0)
    ay = plgpu.load(xyz_a_ref.at[p_a, aa, 1], mask=av, other=0.0)
    az = plgpu.load(xyz_a_ref.at[p_a, aa, 2], mask=av, other=0.0)
    bx = plgpu.load(xyz_a_ref.at[p_a, ab, 0], mask=av, other=-1.0)
    by = plgpu.load(xyz_a_ref.at[p_a, ab, 1], mask=av, other=0.0)
    bz = plgpu.load(xyz_a_ref.at[p_a, ab, 2], mask=av, other=0.0)
    b0x = plgpu.load(xyz_a_ref.at[p_a, ab0, 0], mask=av, other=-1.0)
    b0y = plgpu.load(xyz_a_ref.at[p_a, ab0, 1], mask=av, other=1.0)
    b0z = plgpu.load(xyz_a_ref.at[p_a, ab0, 2], mask=av, other=0.0)

    ra_h = plgpu.load(reg_a_ref.at[rd, dh], mask=dv, other=False)
    rb_h = plgpu.load(reg_b_ref.at[rd, dh], mask=dv, other=False)
    ra_a = plgpu.load(reg_a_ref.at[ra, aa], mask=av, other=False)
    rb_a = plgpu.load(reg_b_ref.at[ra, aa], mask=av, other=False)
    regions = (ra_h[:, None] & rb_a[None, :]) | (rb_h[:, None] & ra_a[None, :])
    elig = plgpu.load(hb_elig_ref.at[pid, di[:, None], ai[None, :]])

    ha_x = hx[:, None] - ax[None, :]
    ha_y = hy[:, None] - ay[None, :]
    ha_z = hz[:, None] - az[None, :]
    ha_d2 = ha_x * ha_x + ha_y * ha_y + ha_z * ha_z
    max_ha = hb_g_ref[0]
    active = dv[:, None] & av[None, :] & elig & regions & (ha_d2 < max_ha * max_ha)

    # Safe broadcasted coordinates (8, 4)
    d_x = jnp.where(active, dx[:, None], 3.0)
    d_y = jnp.where(active, dy[:, None], 0.3)
    d_z = jnp.where(active, dz[:, None], 0.2)
    h_x = jnp.where(active, hx[:, None], 2.0)
    h_y = jnp.where(active, hy[:, None], 0.2)
    h_z = jnp.where(active, hz[:, None], 0.1)
    a_x = jnp.where(active, ax[None, :], 0.0)
    a_y = jnp.where(active, ay[None, :], 0.0)
    a_z = jnp.where(active, az[None, :], 0.0)
    b_x = jnp.where(active, bx[None, :], -1.0)
    b_y = jnp.where(active, by[None, :], 0.0)
    b_z = jnp.where(active, bz[None, :], 0.0)
    b0_x = jnp.where(active, b0x[None, :], -1.0)
    b0_y = jnp.where(active, b0y[None, :], 1.0)
    b0_z = jnp.where(active, b0z[None, :], 0.0)

    hb_idx = dt[:, None] * _N_HB_ACC_TYPES + at[None, :]
    dw = plgpu.load(hb_pair_ref.at[hb_idx, 0], mask=active, other=0.0)
    aw = plgpu.load(hb_pair_ref.at[hb_idx, 1], mask=active, other=0.0)
    hyb = plgpu.load(hb_pair_ref.at[hb_idx, 2], mask=active, other=0.0)

    # 1. AHdist
    ahx, ahy, ahz = a_x - h_x, a_y - h_y, a_z - h_z
    r_ah = jnp.sqrt(ahx * ahx + ahy * ahy + ahz * ahz)
    e_ah, de_ah = _hb_poly_vd(r_ah, 0, hb_idx, active, hb_polys_ref)

    # 2. cosAHD = angle(a - h, d - h)
    dhx, dhy, dhz = d_x - h_x, d_y - h_y, d_z - h_z
    ang_ahd, gux, guy, guz, gvx, gvy, gvz = _angle_vd(ahx, ahy, ahz, dhx, dhy, dhz)
    e_ahd, de_ahd = _hb_poly_vd(ang_ahd, 1, hb_idx, active, hb_polys_ref)

    # 3. cosBAH (ring uses midpoint (b+b0)/2; sp3 uses logaddexp(primary, secondary))
    is_ring = hyb == 3.0
    is_sp3 = hyb == 2.0
    is_sp2 = hyb == 1.0
    base_x = jnp.where(is_ring, 0.5 * (b_x + b0_x), b_x)
    base_y = jnp.where(is_ring, 0.5 * (b_y + b0_y), b_y)
    base_z = jnp.where(is_ring, 0.5 * (b_z + b0_z), b_z)
    e_p, pbx, pby, pbz, pax, pay, paz, phx, phy, phz = _base_angle_vd(
        base_x, base_y, base_z, a_x, a_y, a_z, h_x, h_y, h_z, hb_idx, active, hb_polys_ref
    )
    e_s, sbx, sby, sbz, sax, say, saz, shx, shy, shz = _base_angle_vd(
        b0_x, b0_y, b0_z, a_x, a_y, a_z, h_x, h_y, h_z, hb_idx, active & is_sp3, hb_polys_ref
    )
    fade = hb_g_ref[1]
    pf, sf = e_p * fade, e_s * fade
    mx = jnp.maximum(pf, sf)
    sp3_val = (mx + jnp.log(jnp.exp(pf - mx) + jnp.exp(sf - mx))) / fade
    e_bah = jnp.where(is_sp3, sp3_val, e_p)

    # 4. sp2 chi
    chi_b0x = jnp.where(is_sp2, b0_x, b_x + 0.3)
    chi_b0y = jnp.where(is_sp2, b0_y, b_y + 0.7)
    chi_b0z = jnp.where(is_sp2, b0_z, b_z + 0.2)
    e_chi, c0x, c0y, c0z, cbx, cby, cbz, cax, cay, caz, chx, chy, chz = _sp2_chi_vd(
        chi_b0x, chi_b0y, chi_b0z, b_x, b_y, b_z, a_x, a_y, a_z, h_x, h_y, h_z, hb_g_ref
    )
    e_chi = jnp.where(is_sp2, e_chi, 0.0)

    raw_e = (e_ah + e_ahd + e_bah + e_chi) * (dw * aw)
    smooth_e = jnp.where(raw_e > 0.1, 0.0, jnp.where(raw_e > -0.1, -0.025 + 0.5 * raw_e - 2.5 * raw_e * raw_e, raw_e))
    total_e = jnp.sum(jnp.where(active, smooth_e, 0.0))

    z_pad = jnp.zeros((b_pad,), jnp.float32)
    if not need_grad:
        return total_e, z_pad, z_pad, z_pad, z_pad, z_pad, z_pad

    dsmooth = jnp.where(raw_e > 0.1, 0.0, jnp.where(raw_e > -0.1, 0.5 - 5.0 * raw_e, 1.0))
    w_tot = jnp.where(active, cot_hb * dsmooth * dw * aw, 0.0)

    # Accumulate forces on (D, H, A, B, B0)
    r_ah_s = jnp.where(r_ah > 0.0, r_ah, 1.0)
    f_ah = de_ah / r_ah_s
    g_ax = f_ah * ahx + de_ahd * gux
    g_ay = f_ah * ahy + de_ahd * guy
    g_az = f_ah * ahz + de_ahd * guz
    g_dx = de_ahd * gvx
    g_dy = de_ahd * gvy
    g_dz = de_ahd * gvz
    g_hx = -f_ah * ahx - de_ahd * (gux + gvx)
    g_hy = -f_ah * ahy - de_ahd * (guy + gvy)
    g_hz = -f_ah * ahz - de_ahd * (guz + gvz)

    # sp3 softmax weights
    wp = jnp.where(is_sp3, 1.0 / (1.0 + jnp.exp(sf - pf)), 1.0)
    ws = jnp.where(is_sp3, 1.0 - wp, 0.0)
    g_ax = g_ax + wp * pax + ws * sax + jnp.where(is_sp2, cax, 0.0)
    g_ay = g_ay + wp * pay + ws * say + jnp.where(is_sp2, cay, 0.0)
    g_az = g_az + wp * paz + ws * saz + jnp.where(is_sp2, caz, 0.0)
    g_hx = g_hx + wp * phx + ws * shx + jnp.where(is_sp2, chx, 0.0)
    g_hy = g_hy + wp * phy + ws * shy + jnp.where(is_sp2, chy, 0.0)
    g_hz = g_hz + wp * phz + ws * shz + jnp.where(is_sp2, chz, 0.0)

    ring_s = jnp.where(is_ring, 0.5, 1.0)
    g_bx = wp * ring_s * pbx + jnp.where(is_sp2, cbx, 0.0)
    g_by = wp * ring_s * pby + jnp.where(is_sp2, cby, 0.0)
    g_bz = wp * ring_s * pbz + jnp.where(is_sp2, cbz, 0.0)
    g_b0x = jnp.where(is_ring, 0.5 * pbx, ws * sbx + jnp.where(is_sp2, c0x, 0.0))
    g_b0y = jnp.where(is_ring, 0.5 * pby, ws * sby + jnp.where(is_sp2, c0y, 0.0))
    g_b0z = jnp.where(is_ring, 0.5 * pbz, ws * sbz + jnp.where(is_sp2, c0z, 0.0))

    # Scale by w_tot and reduce onto donor [8] and acceptor [4] lists, then scatter to [b_pad]
    fd_x, fd_y, fd_z = jnp.sum(w_tot * g_dx, axis=1), jnp.sum(w_tot * g_dy, axis=1), jnp.sum(w_tot * g_dz, axis=1)
    fh_x, fh_y, fh_z = jnp.sum(w_tot * g_hx, axis=1), jnp.sum(w_tot * g_hy, axis=1), jnp.sum(w_tot * g_hz, axis=1)
    fa_x, fa_y, fa_z = jnp.sum(w_tot * g_ax, axis=0), jnp.sum(w_tot * g_ay, axis=0), jnp.sum(w_tot * g_az, axis=0)
    fb_x, fb_y, fb_z = jnp.sum(w_tot * g_bx, axis=0), jnp.sum(w_tot * g_by, axis=0), jnp.sum(w_tot * g_bz, axis=0)
    f0_x, f0_y, f0_z = jnp.sum(w_tot * g_b0x, axis=0), jnp.sum(w_tot * g_b0y, axis=0), jnp.sum(w_tot * g_b0z, axis=0)

    idx = jnp.arange(b_pad)
    md_d = (idx[:, None] == dd[None, :]) & dv[None, :]
    md_h = (idx[:, None] == dh[None, :]) & dv[None, :]
    ma_a = (idx[:, None] == aa[None, :]) & av[None, :]
    ma_b = (idx[:, None] == ab[None, :]) & av[None, :]
    ma_0 = (idx[:, None] == ab0[None, :]) & av[None, :]

    gd_x = jnp.sum(jnp.where(md_d, fd_x[None, :], 0.0) + jnp.where(md_h, fh_x[None, :], 0.0), axis=1)
    gd_y = jnp.sum(jnp.where(md_d, fd_y[None, :], 0.0) + jnp.where(md_h, fh_y[None, :], 0.0), axis=1)
    gd_z = jnp.sum(jnp.where(md_d, fd_z[None, :], 0.0) + jnp.where(md_h, fh_z[None, :], 0.0), axis=1)
    ga_x = jnp.sum(
        jnp.where(ma_a, fa_x[None, :], 0.0) + jnp.where(ma_b, fb_x[None, :], 0.0) + jnp.where(ma_0, f0_x[None, :], 0.0),
        axis=1,
    )
    ga_y = jnp.sum(
        jnp.where(ma_a, fa_y[None, :], 0.0) + jnp.where(ma_b, fb_y[None, :], 0.0) + jnp.where(ma_0, f0_y[None, :], 0.0),
        axis=1,
    )
    ga_z = jnp.sum(
        jnp.where(ma_a, fa_z[None, :], 0.0) + jnp.where(ma_b, fb_z[None, :], 0.0) + jnp.where(ma_0, f0_z[None, :], 0.0),
        axis=1,
    )
    return total_e, gd_x, gd_y, gd_z, ga_x, ga_y, ga_z


def _lk_ball_dir_tile(
    *,
    am_p: Array,
    am_h: Array,
    ra_p: Array,
    rb_p: Array,
    ra_h: Array,
    rb_h: Array,
    has_w_p: Array,
    x_p: Array,
    y_p: Array,
    z_p: Array,
    x_h: Array,
    y_h: Array,
    z_h: Array,
    t_p: Array,
    t_h: Array,
    rad_h: Array,
    wv_p: list[Array],
    wx_p: list[Array],
    wy_p: list[Array],
    wz_p: list[Array],
    p_wh: Array,
    self_mask: Array,
    lk_pack_ref: Any,
    n_types: int,
    max_dis: float,
    c_iso: Array,
    c_ball: Array,
    need_grad: bool,
) -> tuple[Array, Array, tuple[Array, Array, Array], tuple[Array, Array, Array], list[tuple[Array, Array, Array]]]:
    """Evaluate one directed [w_pad, h_pad] LKBall polar-vs-heavy tile (energy + optional forces)."""
    w_pad, h_pad = am_p.shape[0], am_h.shape[0]
    m_wh = (
        am_p[:, None]
        & am_h[None, :]
        & ((ra_p[:, None] & rb_h[None, :]) | (rb_p[:, None] & ra_h[None, :]))
        & self_mask
        & has_w_p[:, None]
    )
    dx = x_p[:, None] - x_h[None, :]
    dy = y_p[:, None] - y_h[None, :]
    dz = z_p[:, None] - z_h[None, :]
    r2 = dx * dx + dy * dy + dz * dz
    act = m_wh & (p_wh > 3) & (r2 < max_dis * max_dis)
    r = jnp.sqrt(jnp.where(act, r2, 1.0))
    iso, diso = _lk_tile(r, p_wh, t_p[:, None] * n_types + t_h[None, :], act, lk_pack_ref, max_dis)
    iso = jnp.where(act, iso, 0.0)
    diso = jnp.where(act, diso, 0.0)

    low = jnp.maximum((1.4 + rad_h[None, :]) ** 2 - 3.709, 0.0)
    exp_sum = jnp.zeros((w_pad, h_pad), jnp.float32)
    exps: list[tuple[Array, Array, Array, Array]] = []
    terms: list[Array] = []
    for s in range(4):
        dwx = wx_p[s][:, None] - x_h[None, :]
        dwy = wy_p[s][:, None] - y_h[None, :]
        dwz = wz_p[s][:, None] - z_h[None, :]
        e_s = low - (dwx * dwx + dwy * dwy + dwz * dwz)
        t_s = jnp.where(wv_p[s][:, None], jnp.exp(jnp.minimum(e_s, 0.0)), 0.0)
        exps.append((e_s, dwx, dwy, dwz))
        terms.append(t_s)
        exp_sum = exp_sum + t_s
    exp_m3709 = float(math.exp(-3.709))
    clip = jnp.clip(exp_sum, exp_m3709, 1.0)
    q_f = -jnp.log(clip) / 3.709
    frac = (1.0 - q_f * q_f) ** 2
    e_iso = jnp.sum(iso)
    e_ball = jnp.sum(iso * frac)

    z_w = jnp.zeros((w_pad,), jnp.float32)
    z_h = jnp.zeros((h_pad,), jnp.float32)
    gw = [(z_w, z_w, z_w) for _ in range(4)]
    if not need_grad:
        return e_iso, e_ball, (z_w, z_w, z_w), (z_h, z_h, z_h), gw

    f_r = (c_iso + c_ball * frac) * diso
    c_xy = f_r * jnp.where(act & (r > 0.0), 1.0 / r, 0.0)
    gpx, gpy, gpz = jnp.sum(c_xy * dx, axis=1), jnp.sum(c_xy * dy, axis=1), jnp.sum(c_xy * dz, axis=1)
    ghx, ghy, ghz = -jnp.sum(c_xy * dx, axis=0), -jnp.sum(c_xy * dy, axis=0), -jnp.sum(c_xy * dz, axis=0)

    slope = jnp.where((exp_sum > exp_m3709) & (exp_sum < 1.0), 4.0 * q_f * (1.0 - q_f * q_f) / (3.709 * clip), 0.0)
    w_frac = jnp.where(act, c_ball * iso * slope, 0.0)
    for s in range(4):
        e_s, dwx, dwy, dwz = exps[s]
        ds = jnp.where(wv_p[s][:, None] & (e_s < 0.0), -2.0 * w_frac * terms[s], 0.0)
        fx, fy, fz = ds * dwx, ds * dwy, ds * dwz
        gw[s] = (jnp.sum(fx, axis=1), jnp.sum(fy, axis=1), jnp.sum(fz, axis=1))
        ghx = ghx - jnp.sum(fx, axis=0)
        ghy = ghy - jnp.sum(fy, axis=0)
        ghz = ghz - jnp.sum(fz, axis=0)
    return e_iso, e_ball, (gpx, gpy, gpz), (ghx, ghy, ghz), gw


def _eval_one_pair(
    *,
    p1: Array,
    p2: Array,
    res1: Array,
    res2: Array,
    xyz1_ref: Any,
    xyz2_ref: Any,
    w1_ref: Any,
    w2_ref: Any,
    topo_refs: tuple[Any, ...],
    cot: tuple[Array, ...] | None,
    block_size: int,
    heavy_size: int,
    polar_size: int,
    n_types: int,
    has_beta: bool,
    max_dis: float,
    water_dist: float,
    need_grad: bool,
) -> tuple[
    tuple[Array, ...],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[list[tuple[Array, Array, Array]], list[tuple[Array, Array, Array]]],
]:
    """Core single-CTA tile evaluator shared by fwd, bwd, and rotamer-pair kernels."""
    (
        atom_mask_ref,
        atom_types_ref,
        lj_radius_ref,
        charges_ref,
        water_valid_ref,
        region_a_ref,
        region_b_ref,
        donors_ref,
        donor_valid_ref,
        acceptors_ref,
        acc_valid_ref,
        pair_path_id_ref,
        bonded_paths_ref,
        bonded_elec_paths_ref,
        bonded_hb_fwd_ref,
        bonded_hb_rev_ref,
        lj_pack_ref,
        lk_pack_ref,
        elec_g_ref,
        hb_pair_ref,
        hb_polys_ref,
        hb_g_ref,
    ) = topo_refs
    b_pad = max(16, pl.next_power_of_2(block_size))
    h_pad = max(16, pl.next_power_of_2(heavy_size))
    w_pad = max(8, pl.next_power_of_2(polar_size))

    i = jnp.arange(b_pad)
    m_i = i < block_size
    am1 = plgpu.load(atom_mask_ref.at[res1, i], mask=m_i, other=False)
    am2 = plgpu.load(atom_mask_ref.at[res2, i], mask=m_i, other=False)
    x1 = plgpu.load(xyz1_ref.at[p1, i, 0], mask=am1, other=0.0)
    y1 = plgpu.load(xyz1_ref.at[p1, i, 1], mask=am1, other=0.0)
    z1 = plgpu.load(xyz1_ref.at[p1, i, 2], mask=am1, other=0.0)
    x2 = plgpu.load(xyz2_ref.at[p2, i, 0], mask=am2, other=0.0)
    y2 = plgpu.load(xyz2_ref.at[p2, i, 1], mask=am2, other=0.0)
    z2 = plgpu.load(xyz2_ref.at[p2, i, 2], mask=am2, other=0.0)
    t1 = plgpu.load(atom_types_ref.at[res1, i], mask=am1, other=0)
    t2 = plgpu.load(atom_types_ref.at[res2, i], mask=am2, other=0)
    q1 = plgpu.load(charges_ref.at[res1, i], mask=am1, other=0.0)
    q2 = plgpu.load(charges_ref.at[res2, i], mask=am2, other=0.0)
    ra1 = plgpu.load(region_a_ref.at[res1, i], mask=am1, other=False)
    rb1 = plgpu.load(region_b_ref.at[res1, i], mask=am1, other=False)
    ra2 = plgpu.load(region_a_ref.at[res2, i], mask=am2, other=False)
    rb2 = plgpu.load(region_b_ref.at[res2, i], mask=am2, other=False)

    is_self = res1 == res2
    pid = pair_path_id_ref[res1, res2]
    i2d = i[:, None]
    j2d = i[None, :]
    m_ij = am1[:, None] & am2[None, :]
    regions = (ra1[:, None] & rb2[None, :]) | (rb1[:, None] & ra2[None, :])
    base_mask = m_ij & regions & jnp.where(is_self, i2d < j2d, True)

    has_pid = pid > 0
    path = jnp.where(has_pid, plgpu.load(bonded_paths_ref.at[pid, i2d, j2d], mask=base_mask & has_pid, other=5), 5)
    epath = jnp.where(
        has_pid, plgpu.load(bonded_elec_paths_ref.at[pid, i2d, j2d], mask=base_mask & has_pid, other=5), 5
    )

    nb_active = base_mask & ((path >= 4) | (epath >= 4))
    dx = x1[:, None] - x2[None, :]
    dy = y1[:, None] - y2[None, :]
    dz = z1[:, None] - z2[None, :]
    r2 = dx * dx + dy * dy + dz * dz
    r = jnp.sqrt(jnp.where(nb_active, r2, 1.0))

    t12 = t1[:, None] * n_types + t2[None, :]
    atr, rep, datr, drep = _lj_tile(r, path, t12, nb_active, lj_pack_ref, max_dis)
    el, del_dr = _elec_tile(r, q1[:, None] * q2[None, :], epath, nb_active, elec_g_ref)

    hh_mask = base_mask & (i2d < heavy_size) & (j2d < heavy_size) & (path >= 4)
    t21 = t2[None, :] * n_types + t1[:, None]
    iso12, diso12 = _lk_tile(r, path, t12, hh_mask, lk_pack_ref, max_dis)
    iso21, diso21 = _lk_tile(r, path, t21, hh_mask, lk_pack_ref, max_dis)

    e_atr = jnp.sum(jnp.where(nb_active, atr, 0.0))
    e_rep = jnp.sum(jnp.where(nb_active, rep, 0.0))
    e_sol = jnp.sum(jnp.where(hh_mask, iso12 + iso21, 0.0))
    e_el = jnp.sum(jnp.where(nb_active, el, 0.0))

    gx1 = jnp.zeros((b_pad,), jnp.float32)
    gy1 = jnp.zeros((b_pad,), jnp.float32)
    gz1 = jnp.zeros((b_pad,), jnp.float32)
    gx2 = jnp.zeros((b_pad,), jnp.float32)
    gy2 = jnp.zeros((b_pad,), jnp.float32)
    gz2 = jnp.zeros((b_pad,), jnp.float32)

    if need_grad:
        assert cot is not None
        f_nb = (
            cot[0] * jnp.where(nb_active, datr, 0.0)
            + cot[1] * jnp.where(nb_active, drep, 0.0)
            + cot[2] * jnp.where(hh_mask, diso12 + diso21, 0.0)
            + cot[3] * jnp.where(nb_active, del_dr, 0.0)
        )
        inv_r = jnp.where(nb_active & (r > 0.0), 1.0 / r, 0.0)
        coeff_nb = f_nb * inv_r
        fx_ij, fy_ij, fz_ij = coeff_nb * dx, coeff_nb * dy, coeff_nb * dz
        gx1 = gx1 + jnp.sum(fx_ij, axis=1)
        gy1 = gy1 + jnp.sum(fy_ij, axis=1)
        gz1 = gz1 + jnp.sum(fz_ij, axis=1)
        gx2 = gx2 - jnp.sum(fx_ij, axis=0)
        gy2 = gy2 - jnp.sum(fy_ij, axis=0)
        gz2 = gz2 - jnp.sum(fz_ij, axis=0)

    # H-bond forward (res1 -> res2) and reverse (res2 -> res1 when res1 != res2)
    cot_hb = cot[4] if (need_grad and cot is not None) else jnp.asarray(0.0, jnp.float32)
    hb_f, gd1x, gd1y, gd1z, ga2x, ga2y, ga2z = _hbond_dir_tile(
        xyz1_ref,
        xyz2_ref,
        p1,
        p2,
        res1,
        res2,
        pid,
        bonded_hb_fwd_ref,
        donors_ref,
        donor_valid_ref,
        acceptors_ref,
        acc_valid_ref,
        region_a_ref,
        region_b_ref,
        hb_pair_ref,
        hb_polys_ref,
        hb_g_ref,
        cot_hb,
        b_pad=b_pad,
        need_grad=need_grad,
    )
    hb_r, gd2x, gd2y, gd2z, ga1x, ga1y, ga1z = _hbond_dir_tile(
        xyz2_ref,
        xyz1_ref,
        p2,
        p1,
        res2,
        res1,
        pid,
        bonded_hb_rev_ref,
        donors_ref,
        donor_valid_ref,
        acceptors_ref,
        acc_valid_ref,
        region_a_ref,
        region_b_ref,
        hb_pair_ref,
        hb_polys_ref,
        hb_g_ref,
        jnp.where(is_self, 0.0, cot_hb),
        b_pad=b_pad,
        need_grad=need_grad,
    )
    e_hb = hb_f + jnp.where(is_self, 0.0, hb_r)
    if need_grad:
        gx1 = gx1 + gd1x + jnp.where(is_self, 0.0, ga1x)
        gy1 = gy1 + gd1y + jnp.where(is_self, 0.0, ga1y)
        gz1 = gz1 + gd1z + jnp.where(is_self, 0.0, ga1z)
        gx2 = gx2 + ga2x + jnp.where(is_self, 0.0, gd2x)
        gy2 = gy2 + ga2y + jnp.where(is_self, 0.0, gd2y)
        gz2 = gz2 + ga2z + jnp.where(is_self, 0.0, gd2z)

    z_w = jnp.zeros((w_pad,), jnp.float32)
    gw1 = [(z_w, z_w, z_w) for _ in range(4)]
    gw2 = [(z_w, z_w, z_w) for _ in range(4)]

    if not has_beta:
        return (e_atr, e_rep, e_sol, e_el, e_hb), (gx1, gy1, gz1, gx2, gy2, gz2), (gw1, gw2)

    # LKBall terms on compact [w_pad, h_pad] and [w_pad, w_pad] tiles!
    wi = jnp.arange(w_pad)
    hi = jnp.arange(h_pad)
    m_w = wi < polar_size
    m_h = hi < heavy_size

    am1_w = plgpu.load(atom_mask_ref.at[res1, wi], mask=m_w, other=False)
    am2_w = plgpu.load(atom_mask_ref.at[res2, wi], mask=m_w, other=False)
    am1_h = plgpu.load(atom_mask_ref.at[res1, hi], mask=m_h, other=False)
    am2_h = plgpu.load(atom_mask_ref.at[res2, hi], mask=m_h, other=False)
    x1_h = plgpu.load(xyz1_ref.at[p1, hi, 0], mask=am1_h, other=0.0)
    y1_h = plgpu.load(xyz1_ref.at[p1, hi, 1], mask=am1_h, other=0.0)
    z1_h = plgpu.load(xyz1_ref.at[p1, hi, 2], mask=am1_h, other=0.0)
    x2_h = plgpu.load(xyz2_ref.at[p2, hi, 0], mask=am2_h, other=0.0)
    y2_h = plgpu.load(xyz2_ref.at[p2, hi, 1], mask=am2_h, other=0.0)
    z2_h = plgpu.load(xyz2_ref.at[p2, hi, 2], mask=am2_h, other=0.0)
    t1_h = plgpu.load(atom_types_ref.at[res1, hi], mask=am1_h, other=0)
    t2_h = plgpu.load(atom_types_ref.at[res2, hi], mask=am2_h, other=0)
    rad1_h = plgpu.load(lj_radius_ref.at[res1, hi], mask=am1_h, other=0.0)
    rad2_h = plgpu.load(lj_radius_ref.at[res2, hi], mask=am2_h, other=0.0)
    ra1_h = plgpu.load(region_a_ref.at[res1, hi], mask=am1_h, other=False)
    rb1_h = plgpu.load(region_b_ref.at[res1, hi], mask=am1_h, other=False)
    ra2_h = plgpu.load(region_a_ref.at[res2, hi], mask=am2_h, other=False)
    rb2_h = plgpu.load(region_b_ref.at[res2, hi], mask=am2_h, other=False)

    # Load all 4 water slots for polar atoms of res1 & res2
    wv1 = [plgpu.load(water_valid_ref.at[res1, wi, s], mask=am1_w, other=False) for s in range(4)]
    wv2 = [plgpu.load(water_valid_ref.at[res2, wi, s], mask=am2_w, other=False) for s in range(4)]
    w1x = [plgpu.load(w1_ref.at[p1, wi, s, 0], mask=wv1[s], other=0.0) for s in range(4)]
    w1y = [plgpu.load(w1_ref.at[p1, wi, s, 1], mask=wv1[s], other=0.0) for s in range(4)]
    w1z = [plgpu.load(w1_ref.at[p1, wi, s, 2], mask=wv1[s], other=0.0) for s in range(4)]
    w2x = [plgpu.load(w2_ref.at[p2, wi, s, 0], mask=wv2[s], other=0.0) for s in range(4)]
    w2y = [plgpu.load(w2_ref.at[p2, wi, s, 1], mask=wv2[s], other=0.0) for s in range(4)]
    w2z = [plgpu.load(w2_ref.at[p2, wi, s, 2], mask=wv2[s], other=0.0) for s in range(4)]
    has_w1 = wv1[0] | wv1[1] | wv1[2] | wv1[3]
    has_w2 = wv2[0] | wv2[1] | wv2[2] | wv2[3]

    # Helper for heavy-heavy [w_pad, h_pad] direction 1->2 and 2->1
    x1_w = plgpu.load(xyz1_ref.at[p1, wi, 0], mask=am1_w, other=0.0)
    y1_w = plgpu.load(xyz1_ref.at[p1, wi, 1], mask=am1_w, other=0.0)
    z1_w = plgpu.load(xyz1_ref.at[p1, wi, 2], mask=am1_w, other=0.0)
    x2_w = plgpu.load(xyz2_ref.at[p2, wi, 0], mask=am2_w, other=0.0)
    y2_w = plgpu.load(xyz2_ref.at[p2, wi, 1], mask=am2_w, other=0.0)
    z2_w = plgpu.load(xyz2_ref.at[p2, wi, 2], mask=am2_w, other=0.0)
    t1_w = plgpu.load(atom_types_ref.at[res1, wi], mask=am1_w, other=0)
    t2_w = plgpu.load(atom_types_ref.at[res2, wi], mask=am2_w, other=0)
    ra1_w = plgpu.load(region_a_ref.at[res1, wi], mask=am1_w, other=False)
    rb1_w = plgpu.load(region_b_ref.at[res1, wi], mask=am1_w, other=False)
    ra2_w = plgpu.load(region_a_ref.at[res2, wi], mask=am2_w, other=False)
    rb2_w = plgpu.load(region_b_ref.at[res2, wi], mask=am2_w, other=False)

    c_iso = cot[5] if (need_grad and cot is not None) else jnp.asarray(0.0, jnp.float32)
    c_ball = cot[6] if (need_grad and cot is not None) else jnp.asarray(0.0, jnp.float32)

    # Direction 1: polar of res1 (w_pad) vs heavy of res2 (h_pad)
    self_1 = jnp.where(is_self, wi[:, None] < hi[None, :], True)
    p_wh1 = jnp.where(
        has_pid,
        plgpu.load(
            bonded_paths_ref.at[pid, wi[:, None], hi[None, :]], mask=am1_w[:, None] & am2_h[None, :] & has_pid, other=5
        ),
        5,
    )
    e_iso1, e_ball1, (g1w_x, g1w_y, g1w_z), (g2h_x, g2h_y, g2h_z), gw1 = _lk_ball_dir_tile(
        am_p=am1_w,
        am_h=am2_h,
        ra_p=ra1_w,
        rb_p=rb1_w,
        ra_h=ra2_h,
        rb_h=rb2_h,
        has_w_p=has_w1,
        x_p=x1_w,
        y_p=y1_w,
        z_p=z1_w,
        x_h=x2_h,
        y_h=y2_h,
        z_h=z2_h,
        t_p=t1_w,
        t_h=t2_h,
        rad_h=rad2_h,
        wv_p=wv1,
        wx_p=w1x,
        wy_p=w1y,
        wz_p=w1z,
        p_wh=p_wh1,
        self_mask=self_1,
        lk_pack_ref=lk_pack_ref,
        n_types=n_types,
        max_dis=max_dis,
        c_iso=c_iso,
        c_ball=c_ball,
        need_grad=need_grad,
    )

    # Direction 2: polar of res2 (w_pad) vs heavy of res1 (h_pad)
    self_2 = jnp.where(is_self, hi[None, :] < wi[:, None], True)
    p_wh2 = jnp.where(
        has_pid,
        plgpu.load(
            bonded_paths_ref.at[pid, hi[None, :], wi[:, None]], mask=am2_w[:, None] & am1_h[None, :] & has_pid, other=5
        ),
        5,
    )
    e_iso2, e_ball2, (g2w_x, g2w_y, g2w_z), (g1h_x, g1h_y, g1h_z), gw2 = _lk_ball_dir_tile(
        am_p=am2_w,
        am_h=am1_h,
        ra_p=ra2_w,
        rb_p=rb2_w,
        ra_h=ra1_h,
        rb_h=rb1_h,
        has_w_p=has_w2,
        x_p=x2_w,
        y_p=y2_w,
        z_p=z2_w,
        x_h=x1_h,
        y_h=y1_h,
        z_h=z1_h,
        t_p=t2_w,
        t_h=t1_h,
        rad_h=rad1_h,
        wv_p=wv2,
        wx_p=w2x,
        wy_p=w2y,
        wz_p=w2z,
        p_wh=p_wh2,
        self_mask=self_2,
        lk_pack_ref=lk_pack_ref,
        n_types=n_types,
        max_dis=max_dis,
        c_iso=c_iso,
        c_ball=c_ball,
        need_grad=need_grad,
    )

    # Water bridges on [w_pad, w_pad] polar x polar tile!
    m_pp = am1_w[:, None] & am2_w[None, :] & ((ra1_w[:, None] & rb2_w[None, :]) | (rb1_w[:, None] & ra2_w[None, :]))
    m_pp = m_pp & jnp.where(is_self, wi[:, None] < wi[None, :], True) & has_w1[:, None] & has_w2[None, :]
    p_pp = jnp.where(
        has_pid, plgpu.load(bonded_paths_ref.at[pid, wi[:, None], wi[None, :]], mask=m_pp & has_pid, other=5), 5
    )
    dx_p = x1_w[:, None] - x2_w[None, :]
    dy_p = y1_w[:, None] - y2_w[None, :]
    dz_p = z1_w[:, None] - z2_w[None, :]
    r2_p = dx_p * dx_p + dy_p * dy_p + dz_p * dz_p
    act_pp = m_pp & (p_pp > 3) & (r2_p < max_dis * max_dis)
    r_p = jnp.sqrt(jnp.where(act_pp, r2_p, 1.0))
    iso_pp1, diso_pp1 = _lk_tile(r_p, p_pp, t1_w[:, None] * n_types + t2_w[None, :], act_pp, lk_pack_ref, max_dis)
    iso_pp2, diso_pp2 = _lk_tile(r_p, p_pp, t2_w[None, :] * n_types + t1_w[:, None], act_pp, lk_pack_ref, max_dis)
    iso_pp = jnp.where(act_pp, iso_pp1 + iso_pp2, 0.0)
    diso_pp = jnp.where(act_pp, diso_pp1 + diso_pp2, 0.0)

    exp_sum_b = jnp.zeros((w_pad, w_pad), jnp.float32)
    b_terms = []
    for s1 in range(4):
        for s2 in range(4):
            dwx = w1x[s1][:, None] - w2x[s2][None, :]
            dwy = w1y[s1][:, None] - w2y[s2][None, :]
            dwz = w1z[s1][:, None] - w2z[s2][None, :]
            e_b = 0.5 - (dwx * dwx + dwy * dwy + dwz * dwz)
            vm = wv1[s1][:, None] & wv2[s2][None, :]
            tb = jnp.where(vm, jnp.exp(jnp.minimum(e_b, 0.0)), 0.0)
            b_terms.append((s1, s2, vm, e_b, tb, dwx, dwy, dwz))
            exp_sum_b = exp_sum_b + tb
    exp_m26 = float(math.exp(-2.6))
    clip_b = jnp.clip(exp_sum_b, exp_m26, 1.0)
    q_b = -jnp.log(clip_b) / 2.6
    overlap = (1.0 - q_b * q_b) ** 2
    slope_b = jnp.where((exp_sum_b > exp_m26) & (exp_sum_b < 1.0), 4.0 * q_b * (1.0 - q_b * q_b) / (2.6 * clip_b), 0.0)

    base_delta = r2_p - (8.0 / 3.0) * (water_dist * water_dist)
    u_raw = base_delta / 7.28
    u = jnp.clip(u_raw, -1.0, 1.0)
    geom = (1.0 - u * u) ** 2
    dgeom_dr = jnp.where((u_raw > -1.0) & (u_raw < 1.0), -4.0 * u * (1.0 - u * u) * (2.0 * r_p / 7.28), 0.0)
    bridge = overlap * geom

    e_lk_iso = e_iso1 + e_iso2
    e_lk_ball = e_ball1 + e_ball2
    e_lk_br = jnp.sum(jnp.where(act_pp, iso_pp * bridge, 0.0))
    e_lk_bru = jnp.sum(jnp.where(act_pp, bridge, 0.0))

    if need_grad:
        assert cot is not None
        c_br, c_bru = cot[7], cot[8]

        # Gradients from bridges (w_pad x w_pad)
        w_br_tot = jnp.where(act_pp, c_br * iso_pp + c_bru, 0.0)
        fb_r = jnp.where(act_pp, c_br * bridge * diso_pp + w_br_tot * overlap * dgeom_dr, 0.0)
        inv_rp = jnp.where(act_pp & (r_p > 0.0), 1.0 / r_p, 0.0)
        cb_xy = fb_r * inv_rp
        g1w_x = g1w_x + jnp.sum(cb_xy * dx_p, axis=1)
        g1w_y = g1w_y + jnp.sum(cb_xy * dy_p, axis=1)
        g1w_z = g1w_z + jnp.sum(cb_xy * dz_p, axis=1)
        g2w_x = g2w_x - jnp.sum(cb_xy * dx_p, axis=0)
        g2w_y = g2w_y - jnp.sum(cb_xy * dy_p, axis=0)
        g2w_z = g2w_z - jnp.sum(cb_xy * dz_p, axis=0)

        w_ov = w_br_tot * geom * slope_b
        for s1, s2, vm, e_b, tb, dwx, dwy, dwz in b_terms:
            ds = jnp.where(vm & (e_b < 0.0), -2.0 * w_ov * tb, 0.0)
            fx, fy, fz = ds * dwx, ds * dwy, ds * dwz
            o1x, o1y, o1z = gw1[s1]
            gw1[s1] = (o1x + jnp.sum(fx, axis=1), o1y + jnp.sum(fy, axis=1), o1z + jnp.sum(fz, axis=1))
            o2x, o2y, o2z = gw2[s2]
            gw2[s2] = (o2x - jnp.sum(fx, axis=0), o2y - jnp.sum(fy, axis=0), o2z - jnp.sum(fz, axis=0))

        # Scatter [w_pad] and [h_pad] coordinate gradients back into [b_pad] (no .at ops!)
        mw_b = i[:, None] == wi[None, :]
        mh_b = i[:, None] == hi[None, :]
        gx1 = (
            gx1
            + jnp.sum(jnp.where(mw_b, g1w_x[None, :], 0.0), axis=1)
            + jnp.sum(jnp.where(mh_b, g1h_x[None, :], 0.0), axis=1)
        )
        gy1 = (
            gy1
            + jnp.sum(jnp.where(mw_b, g1w_y[None, :], 0.0), axis=1)
            + jnp.sum(jnp.where(mh_b, g1h_y[None, :], 0.0), axis=1)
        )
        gz1 = (
            gz1
            + jnp.sum(jnp.where(mw_b, g1w_z[None, :], 0.0), axis=1)
            + jnp.sum(jnp.where(mh_b, g1h_z[None, :], 0.0), axis=1)
        )
        gx2 = (
            gx2
            + jnp.sum(jnp.where(mw_b, g2w_x[None, :], 0.0), axis=1)
            + jnp.sum(jnp.where(mh_b, g2h_x[None, :], 0.0), axis=1)
        )
        gy2 = (
            gy2
            + jnp.sum(jnp.where(mw_b, g2w_y[None, :], 0.0), axis=1)
            + jnp.sum(jnp.where(mh_b, g2h_y[None, :], 0.0), axis=1)
        )
        gz2 = (
            gz2
            + jnp.sum(jnp.where(mw_b, g2w_z[None, :], 0.0), axis=1)
            + jnp.sum(jnp.where(mh_b, g2h_z[None, :], 0.0), axis=1)
        )

    return (
        (e_atr, e_rep, e_sol, e_el, e_hb, e_lk_iso, e_lk_ball, e_lk_br, e_lk_bru),
        (gx1, gy1, gz1, gx2, gy2, gz2),
        (gw1, gw2),
    )


# ---------------------------------------------------------------------------
# Pallas kernels + custom_vjp wrapper


def _make_pallas_block_pair_vjp(
    block_size: int,
    heavy_size: int,
    polar_size: int,
    n_types: int,
    has_beta: bool,
    max_dis: float,
    water_dist: float,
    interpret: bool,
) -> Callable[..., Array]:
    n_out = 9 if has_beta else 5
    b_pad = max(16, pl.next_power_of_2(block_size))
    w_pad = max(8, pl.next_power_of_2(polar_size))

    def fwd_kernel(*refs: Any) -> None:
        xyz1_ref, xyz2_ref, w1_ref, w2_ref, r1_ref, r2_ref, valid_ref = refs[:7]
        topo_refs, out_ref = refs[7:-1], refs[-1]
        p = pl.program_id(0)

        @pl.when(valid_ref[p])
        def _active() -> None:
            energies, _, _ = _eval_one_pair(
                p1=p,
                p2=p,
                res1=r1_ref[p],
                res2=r2_ref[p],
                xyz1_ref=xyz1_ref,
                xyz2_ref=xyz2_ref,
                w1_ref=w1_ref,
                w2_ref=w2_ref,
                topo_refs=topo_refs,
                cot=None,
                block_size=block_size,
                heavy_size=heavy_size,
                polar_size=polar_size,
                n_types=n_types,
                has_beta=has_beta,
                max_dis=max_dis,
                water_dist=water_dist,
                need_grad=False,
            )
            for t, val in enumerate(energies):
                out_ref[p, t] = val

        @pl.when(~valid_ref[p])
        def _inactive() -> None:
            for t in range(n_out):
                out_ref[p, t] = 0.0

    def bwd_kernel(*refs: Any) -> None:
        xyz1_ref, xyz2_ref, w1_ref, w2_ref, r1_ref, r2_ref, valid_ref, cot_ref = refs[:8]
        topo_refs = refs[8:-4]
        gx1_ref, gx2_ref, gw1_ref, gw2_ref = refs[-4:]
        p = pl.program_id(0)
        i = jnp.arange(b_pad)
        m_i = i < block_size
        wi = jnp.arange(w_pad)
        m_w = wi < polar_size

        @pl.when(valid_ref[p])
        def _active() -> None:
            cot = tuple(cot_ref[p, t] for t in range(n_out))
            _, (gx1, gy1, gz1, gx2, gy2, gz2), (gw1, gw2) = _eval_one_pair(
                p1=p,
                p2=p,
                res1=r1_ref[p],
                res2=r2_ref[p],
                xyz1_ref=xyz1_ref,
                xyz2_ref=xyz2_ref,
                w1_ref=w1_ref,
                w2_ref=w2_ref,
                topo_refs=topo_refs,
                cot=cot,
                block_size=block_size,
                heavy_size=heavy_size,
                polar_size=polar_size,
                n_types=n_types,
                has_beta=has_beta,
                max_dis=max_dis,
                water_dist=water_dist,
                need_grad=True,
            )
            plgpu.store(gx1_ref.at[p, i, 0], gx1, mask=m_i)
            plgpu.store(gx1_ref.at[p, i, 1], gy1, mask=m_i)
            plgpu.store(gx1_ref.at[p, i, 2], gz1, mask=m_i)
            plgpu.store(gx2_ref.at[p, i, 0], gx2, mask=m_i)
            plgpu.store(gx2_ref.at[p, i, 1], gy2, mask=m_i)
            plgpu.store(gx2_ref.at[p, i, 2], gz2, mask=m_i)
            if has_beta:
                for s in range(4):
                    plgpu.store(gw1_ref.at[p, wi, s, 0], gw1[s][0], mask=m_w)
                    plgpu.store(gw1_ref.at[p, wi, s, 1], gw1[s][1], mask=m_w)
                    plgpu.store(gw1_ref.at[p, wi, s, 2], gw1[s][2], mask=m_w)
                    plgpu.store(gw2_ref.at[p, wi, s, 0], gw2[s][0], mask=m_w)
                    plgpu.store(gw2_ref.at[p, wi, s, 1], gw2[s][1], mask=m_w)
                    plgpu.store(gw2_ref.at[p, wi, s, 2], gw2[s][2], mask=m_w)

        @pl.when(~valid_ref[p])
        def _inactive() -> None:
            z_b = jnp.zeros((b_pad,), jnp.float32)
            for c in range(3):
                plgpu.store(gx1_ref.at[p, i, c], z_b, mask=m_i)
                plgpu.store(gx2_ref.at[p, i, c], z_b, mask=m_i)
            if has_beta:
                z_w = jnp.zeros((w_pad,), jnp.float32)
                for s in range(4):
                    for c in range(3):
                        plgpu.store(gw1_ref.at[p, wi, s, c], z_w, mask=m_w)
                        plgpu.store(gw2_ref.at[p, wi, s, c], z_w, mask=m_w)

    @partial(jax.custom_vjp, nondiff_argnums=())
    def _eval(
        xyz1: Array,
        xyz2: Array,
        w1: Array,
        w2: Array,
        r1: Array,
        r2: Array,
        pair_valid: Array,
        *topo_bufs: Array,
    ) -> Array:
        n_args = 7 + len(topo_bufs)
        return pl.pallas_call(
            fwd_kernel,
            out_shape=jax.ShapeDtypeStruct((len(r1), n_out), jnp.float32),
            grid=(len(r1),),
            in_specs=[pl.no_block_spec] * n_args,
            out_specs=pl.no_block_spec,
            interpret=interpret,
        )(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs)

    def _fwd(
        xyz1: Array,
        xyz2: Array,
        w1: Array,
        w2: Array,
        r1: Array,
        r2: Array,
        pair_valid: Array,
        *topo_bufs: Array,
    ) -> tuple[Array, tuple[Array, ...]]:
        y = _eval(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs)
        return y, (xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs)

    def _bwd(res: tuple[Array, ...], cotangent: Array) -> tuple[Array | None, ...]:
        xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs = res
        n_args = 8 + len(topo_bufs)
        out_shapes = (
            jax.ShapeDtypeStruct(xyz1.shape, jnp.float32),
            jax.ShapeDtypeStruct(xyz2.shape, jnp.float32),
            jax.ShapeDtypeStruct(w1.shape, jnp.float32),
            jax.ShapeDtypeStruct(w2.shape, jnp.float32),
        )
        gx1, gx2, gw1, gw2 = pl.pallas_call(
            bwd_kernel,
            out_shape=out_shapes,
            grid=(len(r1),),
            in_specs=[pl.no_block_spec] * n_args,
            out_specs=(pl.no_block_spec,) * 4,
            interpret=interpret,
        )(xyz1, xyz2, w1, w2, r1, r2, pair_valid, cotangent.astype(jnp.float32), *topo_bufs)
        if not has_beta:
            gw1 = jnp.zeros_like(w1)
            gw2 = jnp.zeros_like(w2)
        return (gx1, gx2, gw1, gw2, None, None, None, *((None,) * len(topo_bufs)))

    _eval.defvjp(_fwd, _bwd)
    return _eval


@cache
def _cached_pallas_block_fn(
    block_size: int,
    heavy_size: int,
    polar_size: int,
    n_types: int,
    has_beta: bool,
    max_dis: float,
    water_dist: float,
    interpret: bool,
) -> Callable[..., Array]:
    return _make_pallas_block_pair_vjp(
        block_size, heavy_size, polar_size, n_types, has_beta, max_dis, water_dist, interpret
    )


def pallas_score_block_pairs(
    topo: BlockTopology,
    xyz1: Array,
    xyz2: Array,
    r1: Array,
    r2: Array,
    pair_valid: Array,
    *,
    w1: Array | None = None,
    w2: Array | None = None,
    interpret: bool = False,
) -> Array:
    """Evaluate block-pair energies (+ analytic custom_vjp backward) via fused Pallas-Triton kernel."""
    p_len = len(r1)
    w1_in = jnp.zeros((p_len, topo.polar_size, 4, 3), jnp.float32) if w1 is None else w1
    w2_in = jnp.zeros((p_len, topo.polar_size, 4, 3), jnp.float32) if w2 is None else w2
    fn = _cached_pallas_block_fn(
        topo.block_size,
        topo.heavy_size,
        topo.polar_size,
        topo.radial.n_types,
        topo.has_beta2016,
        topo.cutoff,
        topo.water_distance_val,
        interpret,
    )
    return fn(xyz1, xyz2, w1_in, w2_in, r1, r2, pair_valid, *topology_kernel_buffers(topo, topo.platform))


@cache
def _cached_pallas_rot_fn(
    block_size: int,
    heavy_size: int,
    polar_size: int,
    n_types: int,
    has_beta: bool,
    max_dis: float,
    water_dist: float,
    interpret: bool,
) -> Callable[..., Array]:
    def rot_kernel(*refs: Any) -> None:
        rot_xyz_ref, rot_w_ref, k1_ref, k2_ref, r1_ref, r2_ref, pw_ref = refs[:7]
        topo_refs, out_ref = refs[7:-1], refs[-1]
        p = pl.program_id(0)
        energies, _, _ = _eval_one_pair(
            p1=k1_ref[p],
            p2=k2_ref[p],
            res1=r1_ref[p],
            res2=r2_ref[p],
            xyz1_ref=rot_xyz_ref,
            xyz2_ref=rot_xyz_ref,
            w1_ref=rot_w_ref,
            w2_ref=rot_w_ref,
            topo_refs=topo_refs,
            cot=None,
            block_size=block_size,
            heavy_size=heavy_size,
            polar_size=polar_size,
            n_types=n_types,
            has_beta=has_beta,
            max_dis=max_dis,
            water_dist=water_dist,
            need_grad=False,
        )
        total = jnp.asarray(0.0, jnp.float32)
        for t, val in enumerate(energies):
            total = total + pw_ref[t] * val
        out_ref[p] = total

    @jax.jit
    def _run(
        rot_xyz: Array, rot_w: Array, k1: Array, k2: Array, r1: Array, r2: Array, pw: Array, *bufs: Array
    ) -> Array:
        n_jobs = len(k1)
        n_args = 7 + len(bufs)
        return pl.pallas_call(
            rot_kernel,
            out_shape=jax.ShapeDtypeStruct((n_jobs,), jnp.float32),
            grid=(n_jobs,),
            in_specs=[pl.no_block_spec] * n_args,
            out_specs=pl.no_block_spec,
            interpret=interpret,
        )(rot_xyz, rot_w, k1, k2, r1, r2, pw, *bufs)

    return _run


def pallas_score_rotamer_pairs(
    topo: BlockTopology,
    weights: Array,
    rot_xyz: Array,
    rot_waters: Array | None,
    k1: Array,
    k2: Array,
    r1: Array,
    r2: Array,
    *,
    interpret: bool = False,
) -> Array:
    """Evaluate all rotamer pair jobs directly via fused Pallas-Triton kernel (zero gather copies)."""
    if len(k1) == 0:
        return jnp.zeros((0,), jnp.float32)
    pw = jnp.concatenate((weights[:5], weights[10:14])) if topo.has_beta2016 else weights[:5]
    rw = jnp.zeros((1, topo.polar_size, 4, 3), jnp.float32) if rot_waters is None else rot_waters
    fn = _cached_pallas_rot_fn(
        topo.block_size,
        topo.heavy_size,
        topo.polar_size,
        topo.radial.n_types,
        topo.has_beta2016,
        topo.cutoff,
        topo.water_distance_val,
        interpret,
    )
    return fn(
        rot_xyz.astype(jnp.float32),
        rw.astype(jnp.float32),
        k1,
        k2,
        r1,
        r2,
        pw.astype(jnp.float32),
        *topology_kernel_buffers(topo, topo.platform),
    )
