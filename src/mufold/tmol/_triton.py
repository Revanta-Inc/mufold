# ruff: noqa: ANN001, ANN202
"""Zero-toolchain native Triton GPU kernels (``@triton.jit`` + ``jax_triton``).

Compiles fused residue-block forward, analytic ``custom_vjp`` backward, and
zero-gather rotamer-pair kernels directly via Triton + ``jax_triton`` — no
C++/CUDA build tools, no deprecated ``jax.experimental.pallas.triton`` backend,
and full compatibility across Ampere (SM80), Ada (SM89), Hopper (SM90), and
Blackwell (SM100) GPUs.

When ``triton`` or ``jax_triton`` is not installed (or on non-GPU platforms),
``triton_available()`` returns ``False`` and callers fall back cleanly to MLX
Metal or pure JAX.
"""

import importlib
import os
from collections.abc import Callable
from functools import cache, partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ._radial_parameters import global_radial_parameters
from .hbond import _polynomial_table, hbond_database
from .nonbonded import database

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


class _DummyTL:
    """Fallback placeholder so module annotations load cleanly without triton."""

    constexpr = Any


def _load_triton() -> tuple[Any, Any, Any, Any]:
    try:
        triton_mod = importlib.import_module("triton")
        triton_lang = importlib.import_module("triton.language")
        libdev = importlib.import_module("triton.language.extra.libdevice")
        jax_triton = importlib.import_module("jax_triton")
        return triton_mod, triton_lang, libdev, jax_triton
    except Exception:
        return None, _DummyTL, None, None


_triton_mod, tl, libdevice, _jt_mod = _load_triton()
_jit: Callable[[Any], Any] = _triton_mod.jit if _triton_mod is not None else (lambda fn: fn)


def _next_pow2(n: int) -> int:
    return 1 << max(0, (max(1, n) - 1).bit_length())


def triton_available(platform: str) -> bool:
    """Return True if native Triton GPU kernels can run on ``platform``."""
    if os.environ.get("MUFOLD_TMOL_KERNELS", "1").lower() in ("0", "false", "no", "off"):
        return False
    if os.environ.get("MUFOLD_TMOL_TRITON", "1").lower() in ("0", "false", "no", "off"):
        return False
    return platform in ("gpu", "cuda") and _triton_mod is not None and _jt_mod is not None


@cache
def packed_kernel_tables(platform_name: str) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Pack canonical database LJ, LK, Elec, and HBond tables into flat float32 GPU buffers.

    Shared by both the native Triton (CUDA) and MLX Metal (Apple Silicon) backends.
    """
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


# ---------------------------------------------------------------------------
# Triton scalar/tile physics helpers
# ---------------------------------------------------------------------------


@_jit
def _hermite_vd(x, x0, p0, d0, x1, p1, d1):
    w = x1 - x0
    t = (x - x0) / w
    a = d0 * w
    b = d1 * w
    c2 = -2.0 * a - b - 3.0 * p0 + 3.0 * p1
    c3 = a + b + 2.0 * p0 - 2.0 * p1
    val = p0 + t * (a + t * (c2 + t * c3))
    deriv = (a + t * (2.0 * c2 + 3.0 * t * c3)) / w
    return val, deriv


@_jit
def _to_zero_vd(x, x0, p0, d0, x1):
    w = x1 - x0
    t = (x - x0) / w
    a = d0 * w
    c2 = -2.0 * a - 3.0 * p0
    c3 = a + 2.0 * p0
    val = p0 + t * (a + t * (c2 + t * c3))
    deriv = (a + t * (2.0 * c2 + 3.0 * t * c3)) / w
    return val, deriv


@_jit
def _lj_tile(r, path, t12, mask, lj_pack_ptr, MAX_DIS: tl.constexpr):
    base = t12 * 8
    sigma = tl.load(lj_pack_ptr + base + 0, mask=mask, other=3.0)
    eps = tl.load(lj_pack_ptr + base + 1, mask=mask, other=0.0)
    linear = tl.load(lj_pack_ptr + base + 2, mask=mask, other=1.0)
    far = tl.load(lj_pack_ptr + base + 3, mask=mask, other=4.5)
    lin_v = tl.load(lj_pack_ptr + base + 4, mask=mask, other=0.0)
    lin_s = tl.load(lj_pack_ptr + base + 5, mask=mask, other=0.0)
    far_v = tl.load(lj_pack_ptr + base + 6, mask=mask, other=0.0)
    far_s = tl.load(lj_pack_ptr + base + 7, mask=mask, other=0.0)

    safe = tl.maximum(r, linear)
    sr = sigma / safe
    sr3 = sr * sr * sr
    r6 = sr3 * sr3
    vdw_v = eps * (r6 * r6 - 2.0 * r6)
    vdw_d = 12.0 * eps * (r6 - r6 * r6) / safe
    far_val, far_d = _to_zero_vd(r, far, far_v, far_s, MAX_DIS)

    val = tl.where(r > far, far_val, tl.where(r > linear, vdw_v, lin_v + lin_s * (r - linear)))
    dval = tl.where(r > far, far_d, tl.where(r > linear, vdw_d, lin_s))
    w = tl.where(path > 4, 1.0, tl.where(path == 4, 0.2, 0.0)) * tl.where(r < MAX_DIS, 1.0, 0.0)
    below = r < sigma
    atr = w * tl.where(below, -eps, val)
    rep = w * tl.where(below, val + eps, 0.0)
    datr = w * tl.where(below, 0.0, dval)
    drep = w * tl.where(below, dval, 0.0)
    return atr, rep, datr, drep


@_jit
def _lk_tile(r, path, tidx, mask, lk_pack_ptr, MAX_DIS: tl.constexpr):
    base = tidx * 11
    plateau = tl.load(lk_pack_ptr + base + 0, mask=mask, other=0.0)
    c_start = tl.load(lk_pack_ptr + base + 1, mask=mask, other=0.5)
    c_end = tl.load(lk_pack_ptr + base + 2, mask=mask, other=1.0)
    c_val = tl.load(lk_pack_ptr + base + 3, mask=mask, other=0.0)
    c_slp = tl.load(lk_pack_ptr + base + 4, mask=mask, other=0.0)
    f_val = tl.load(lk_pack_ptr + base + 5, mask=mask, other=0.0)
    f_slp = tl.load(lk_pack_ptr + base + 6, mask=mask, other=0.0)
    coeff = tl.load(lk_pack_ptr + base + 7, mask=mask, other=0.0)
    inv_l2 = tl.load(lk_pack_ptr + base + 8, mask=mask, other=0.0)
    rad = tl.load(lk_pack_ptr + base + 9, mask=mask, other=1.0)
    heavy = tl.load(lk_pack_ptr + base + 10, mask=mask, other=0.0)

    safe = tl.maximum(r, c_end)
    delta = safe - rad
    direct = (coeff / (safe * safe)) * tl.exp(-(delta * delta) * inv_l2)
    ddirect = direct * (-2.0 / safe - 2.0 * delta * inv_l2)
    f_start = MAX_DIS - 1.5
    far_val, far_d = _to_zero_vd(r, f_start, f_val, f_slp, MAX_DIS)
    cls_val, cls_d = _hermite_vd(r, c_start, plateau, 0.0, c_end, c_val, c_slp)

    val = tl.where(r > f_start, far_val, tl.where(r > c_end, direct, tl.where(r > c_start, cls_val, plateau)))
    dval = tl.where(r > f_start, far_d, tl.where(r > c_end, ddirect, tl.where(r > c_start, cls_d, 0.0)))
    w = tl.where(path > 4, 1.0, tl.where(path == 4, 0.2, 0.0)) * tl.where(r < MAX_DIS, 1.0, 0.0) * heavy
    return w * val, w * dval


@_jit
def _elec_tile(r, qq, epath, elec_g_ptr):
    min_dis = tl.load(elec_g_ptr + 0)
    max_dis = tl.load(elec_g_ptr + 1)
    d_val = tl.load(elec_g_ptr + 2)
    d0_val = tl.load(elec_g_ptr + 3)
    s_val = tl.load(elec_g_ptr + 4)
    min_score = tl.load(elec_g_ptr + 5)
    low_score = tl.load(elec_g_ptr + 6)
    low_deriv = tl.load(elec_g_ptr + 7)
    high_score = tl.load(elec_g_ptr + 8)
    high_deriv = tl.load(elec_g_ptr + 9)
    cutoff_off = tl.load(elec_g_ptr + 10)

    low_start = min_dis - 0.25
    low_end = min_dis + 0.25
    high_start = max_dis - 1.0
    safe = tl.maximum(r, low_end)
    s = safe * s_val
    diff = d_val - d0_val
    ex = tl.exp(-s)
    eps = d_val - 0.5 * diff * (2.0 + 2.0 * s + s * s) * ex
    deps = 0.5 * diff * (safe * safe) * (s_val * s_val * s_val) * ex
    mid_v = 322.0637 / (safe * eps) - cutoff_off
    mid_d = -322.0637 * (eps + safe * deps) / ((safe * eps) * (safe * eps))
    low_v, low_d = _hermite_vd(r, low_start, min_score, 0.0, low_end, low_score, low_deriv)
    hi_v, hi_d = _to_zero_vd(r, high_start, high_score, high_deriv, max_dis)

    val = tl.where(
        r < low_start,
        min_score,
        tl.where(r < low_end, low_v, tl.where(r < high_start, mid_v, tl.where(r < max_dis, hi_v, 0.0))),
    )
    dval = tl.where(
        r < low_start,
        0.0,
        tl.where(r < low_end, low_d, tl.where(r < high_start, mid_d, tl.where(r < max_dis, hi_d, 0.0))),
    )
    scale = qq * tl.where(epath > 4, 1.0, tl.where(epath == 4, 0.2, 0.0))
    return scale * val, scale * dval


@_jit
def _hb_poly_vd(x, kind: tl.constexpr, hb_idx, active, hb_polys_ptr):
    base = (kind * 168 + hb_idx) * 17
    r0 = tl.load(hb_polys_ptr + base + 11, mask=active, other=0.0)
    r1 = tl.load(hb_polys_ptr + base + 12, mask=active, other=1.0)
    lo = tl.load(hb_polys_ptr + base + 13, mask=active, other=0.0)
    hi = tl.load(hb_polys_ptr + base + 14, mask=active, other=1.0)
    b0 = tl.load(hb_polys_ptr + base + 15, mask=active, other=0.0)
    b1 = tl.load(hb_polys_ptr + base + 16, mask=active, other=0.0)

    c0 = tl.load(hb_polys_ptr + base + 0, mask=active, other=0.0)
    c1 = tl.load(hb_polys_ptr + base + 1, mask=active, other=0.0)
    c2 = tl.load(hb_polys_ptr + base + 2, mask=active, other=0.0)
    c3 = tl.load(hb_polys_ptr + base + 3, mask=active, other=0.0)
    c4 = tl.load(hb_polys_ptr + base + 4, mask=active, other=0.0)
    c5 = tl.load(hb_polys_ptr + base + 5, mask=active, other=0.0)
    c6 = tl.load(hb_polys_ptr + base + 6, mask=active, other=0.0)
    c7 = tl.load(hb_polys_ptr + base + 7, mask=active, other=0.0)
    c8 = tl.load(hb_polys_ptr + base + 8, mask=active, other=0.0)
    c9 = tl.load(hb_polys_ptr + base + 9, mask=active, other=0.0)
    c10 = tl.load(hb_polys_ptr + base + 10, mask=active, other=0.0)

    # Horner evaluation for value and derivative (matching hbond.py::_polynomial)
    val = c0
    dval = 0.0 * x
    dval = dval * x + val
    val = val * x + c1
    dval = dval * x + val
    val = val * x + c2
    dval = dval * x + val
    val = val * x + c3
    dval = dval * x + val
    val = val * x + c4
    dval = dval * x + val
    val = val * x + c5
    dval = dval * x + val
    val = val * x + c6
    dval = dval * x + val
    val = val * x + c7
    dval = dval * x + val
    val = val * x + c8
    dval = dval * x + val
    val = val * x + c9
    dval = dval * x + val
    val = val * x + c10

    in_bounds = (x >= lo) & (x <= hi) & (r1 > r0)
    out_val = tl.where(x < lo, b0, tl.where(x > hi, b1, val))
    out_dval = tl.where(in_bounds, dval, 0.0)
    return out_val, out_dval


@_jit
def _cross3(ax, ay, az, bx, by, bz):
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


@_jit
def _angle_vd(ux, uy, uz, vx, vy, vz):
    cx, cy, cz = _cross3(ux, uy, uz, vx, vy, vz)
    cn = tl.sqrt(cx * cx + cy * cy + cz * cz)
    un = tl.sqrt(ux * ux + uy * uy + uz * uz)
    vn = tl.sqrt(vx * vx + vy * vy + vz * vz)
    ang = 2.0 * libdevice.atan2(cn, un * vn + ux * vx + uy * vy + uz * vz)
    cn_s = tl.where(cn > 0.0, cn, 1.0)
    nx, ny, nz = cx / cn_s, cy / cn_s, cz / cn_s
    un_s = tl.where(un > 0.0, un, 1.0)
    vn_s = tl.where(vn > 0.0, vn, 1.0)
    gux, guy, guz = _cross3(ux / un_s, uy / un_s, uz / un_s, nx, ny, nz)
    gvx, gvy, gvz = _cross3(vx / vn_s, vy / vn_s, vz / vn_s, nx, ny, nz)
    return ang, gux / un_s, guy / un_s, guz / un_s, -gvx / vn_s, -gvy / vn_s, -gvz / vn_s


@_jit
def _base_angle_vd(bx, by, bz, ax, ay, az, hx, hy, hz, hb_idx, active, hb_polys_ptr):
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = hx - ax, hy - ay, hz - az
    ang, gux, guy, guz, gvx, gvy, gvz = _angle_vd(ux, uy, uz, vx, vy, vz)
    e, de = _hb_poly_vd(ang, 2, hb_idx, active, hb_polys_ptr)
    gbx, gby, gbz = de * gux, de * guy, de * guz
    ghx, ghy, ghz = de * gvx, de * gvy, de * gvz
    return e, gbx, gby, gbz, -(gbx + ghx), -(gby + ghy), -(gbz + ghz), ghx, ghy, ghz


@_jit
def _sp2_chi_vd(b0x, b0y, b0z, bx, by, bz, ax, ay, az, hx, hy, hz, hb_g_ptr):
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = hx - ax, hy - ay, hz - az
    wx, wy, wz = b0x - bx, b0y - by, b0z - bz
    ang, gux, guy, guz, gvx, gvy, gvz = _angle_vd(ux, uy, uz, vx, vy, vz)

    lx, ly, lz = _cross3(wx, wy, wz, ux, uy, uz)
    rx, ry, rz = _cross3(vx, vy, vz, ux, uy, uz)
    ln = tl.sqrt(lx * lx + ly * ly + lz * lz)
    rn = tl.sqrt(rx * rx + ry * ry + rz * rz)
    denom = ln * rn
    denom_s = tl.where(denom > 0.0, denom, 1.0)
    raw_cos = (lx * rx + ly * ry + lz * rz) / denom_s
    cosv = tl.minimum(tl.maximum(raw_cos, -1.0), 1.0)
    planar = cosv * cosv

    d = tl.load(hb_g_ptr + 2)
    m = tl.load(hb_g_ptr + 3)
    width = tl.load(hb_g_ptr + 4)
    pi = 3.141592653589793
    two_thirds_pi = pi * (2.0 / 3.0)

    inner = 0.5 * d * tl.cos(3.0 * (pi - ang)) + 0.5 * d - 0.5
    dinner = 1.5 * d * tl.sin(3.0 * (pi - ang))
    phase = pi - (two_thirds_pi - ang) / width
    rise = tl.cos(phase)
    drise = -tl.sin(phase) / width
    outer_f = 0.5 * m * rise + 0.5 * m - 0.5
    douter_f = 0.5 * m * drise
    outer_g = 0.5 * (m - d) * rise + 0.5 * (m - d) + d - 0.5
    douter_g = 0.5 * (m - d) * drise

    hi = ang > two_thirds_pi
    mid = ang >= pi * (2.0 / 3.0 - width)
    val = tl.where(
        hi,
        planar * inner + (1.0 - planar) * (d - 0.5),
        tl.where(mid, planar * outer_f + (1.0 - planar) * outer_g, m - 0.5),
    )
    d_planar = tl.where(hi, inner - (d - 0.5), tl.where(mid, outer_f - outer_g, 0.0))
    d_ang = tl.where(hi, planar * dinner, tl.where(mid, planar * douter_f + (1.0 - planar) * douter_g, 0.0))

    in_clip = (raw_cos > -1.0) & (raw_cos < 1.0) & (denom > 0.0)
    d_cos = tl.where(in_clip, d_planar * 2.0 * cosv, 0.0)
    inv_d = d_cos / denom_s
    ln2 = tl.where(ln > 0.0, ln * ln, 1.0)
    rn2 = tl.where(rn > 0.0, rn * rn, 1.0)
    glx = inv_d * rx - (d_cos * raw_cos / ln2) * lx
    gly = inv_d * ry - (d_cos * raw_cos / ln2) * ly
    glz = inv_d * rz - (d_cos * raw_cos / ln2) * lz
    grx = inv_d * lx - (d_cos * raw_cos / rn2) * rx
    gry = inv_d * ly - (d_cos * raw_cos / rn2) * ry
    grz = inv_d * lz - (d_cos * raw_cos / rn2) * rz

    gwx, gwy, gwz = _cross3(ux, uy, uz, glx, gly, glz)
    gu1x, gu1y, gu1z = _cross3(glx, gly, glz, wx, wy, wz)
    gv1x, gv1y, gv1z = _cross3(ux, uy, uz, grx, gry, grz)
    gu2x, gu2y, gu2z = _cross3(grx, gry, grz, vx, vy, vz)

    gux_t = d_ang * gux + gu1x + gu2x
    guy_t = d_ang * guy + gu1y + gu2y
    guz_t = d_ang * guz + gu1z + gu2z
    gvx_t = d_ang * gvx + gv1x
    gvy_t = d_ang * gvy + gv1y
    gvz_t = d_ang * gvz + gv1z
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


@_jit
def _hbond_dir_tile(
    xyz_d_ptr,
    xyz_a_ptr,
    p_d,
    p_a,
    rd,
    ra,
    pid,
    hb_elig_ptr,
    donors_ptr,
    donor_valid_ptr,
    acceptors_ptr,
    acc_valid_ptr,
    reg_a_ptr,
    reg_b_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    hb_g_ptr,
    cot_hb,
    B_MAX: tl.constexpr,
    B_PAD: tl.constexpr,
    NEED_GRAD: tl.constexpr,
):
    di = tl.arange(0, 8)
    ai = tl.arange(0, 4)
    dv = tl.load(donor_valid_ptr + rd * 8 + di) != 0
    av = tl.load(acc_valid_ptr + ra * 4 + ai) != 0
    d_base = (rd * 8 + di) * 3
    a_base = (ra * 4 + ai) * 4
    dh = tl.load(donors_ptr + d_base + 0)
    dd = tl.load(donors_ptr + d_base + 1)
    dt = tl.load(donors_ptr + d_base + 2)
    aa = tl.load(acceptors_ptr + a_base + 0)
    ab = tl.load(acceptors_ptr + a_base + 1)
    ab0 = tl.load(acceptors_ptr + a_base + 2)
    at = tl.load(acceptors_ptr + a_base + 3)

    d_h_off = (p_d * B_MAX + dh) * 3
    d_d_off = (p_d * B_MAX + dd) * 3
    hx = tl.load(xyz_d_ptr + d_h_off + 0, mask=dv, other=2.0)
    hy = tl.load(xyz_d_ptr + d_h_off + 1, mask=dv, other=0.2)
    hz = tl.load(xyz_d_ptr + d_h_off + 2, mask=dv, other=0.1)
    dx = tl.load(xyz_d_ptr + d_d_off + 0, mask=dv, other=3.0)
    dy = tl.load(xyz_d_ptr + d_d_off + 1, mask=dv, other=0.3)
    dz = tl.load(xyz_d_ptr + d_d_off + 2, mask=dv, other=0.2)

    a_a_off = (p_a * B_MAX + aa) * 3
    a_b_off = (p_a * B_MAX + ab) * 3
    a_0_off = (p_a * B_MAX + ab0) * 3
    ax = tl.load(xyz_a_ptr + a_a_off + 0, mask=av, other=0.0)
    ay = tl.load(xyz_a_ptr + a_a_off + 1, mask=av, other=0.0)
    az = tl.load(xyz_a_ptr + a_a_off + 2, mask=av, other=0.0)
    bx = tl.load(xyz_a_ptr + a_b_off + 0, mask=av, other=-1.0)
    by = tl.load(xyz_a_ptr + a_b_off + 1, mask=av, other=0.0)
    bz = tl.load(xyz_a_ptr + a_b_off + 2, mask=av, other=0.0)
    b0x = tl.load(xyz_a_ptr + a_0_off + 0, mask=av, other=-1.0)
    b0y = tl.load(xyz_a_ptr + a_0_off + 1, mask=av, other=1.0)
    b0z = tl.load(xyz_a_ptr + a_0_off + 2, mask=av, other=0.0)

    ra_h = tl.load(reg_a_ptr + rd * B_MAX + dh, mask=dv, other=0) != 0
    rb_h = tl.load(reg_b_ptr + rd * B_MAX + dh, mask=dv, other=0) != 0
    ra_a = tl.load(reg_a_ptr + ra * B_MAX + aa, mask=av, other=0) != 0
    rb_a = tl.load(reg_b_ptr + ra * B_MAX + aa, mask=av, other=0) != 0
    regions = (ra_h[:, None] & rb_a[None, :]) | (rb_h[:, None] & ra_a[None, :])
    elig = tl.load(hb_elig_ptr + (pid * 8 + di[:, None]) * 4 + ai[None, :]) != 0

    ha_x = hx[:, None] - ax[None, :]
    ha_y = hy[:, None] - ay[None, :]
    ha_z = hz[:, None] - az[None, :]
    ha_d2 = ha_x * ha_x + ha_y * ha_y + ha_z * ha_z
    max_ha = tl.load(hb_g_ptr + 0)
    active = dv[:, None] & av[None, :] & elig & regions & (ha_d2 < max_ha * max_ha)

    d_x = tl.where(active, dx[:, None], 3.0)
    d_y = tl.where(active, dy[:, None], 0.3)
    d_z = tl.where(active, dz[:, None], 0.2)
    h_x = tl.where(active, hx[:, None], 2.0)
    h_y = tl.where(active, hy[:, None], 0.2)
    h_z = tl.where(active, hz[:, None], 0.1)
    a_x = tl.where(active, ax[None, :], 0.0)
    a_y = tl.where(active, ay[None, :], 0.0)
    a_z = tl.where(active, az[None, :], 0.0)
    b_x = tl.where(active, bx[None, :], -1.0)
    b_y = tl.where(active, by[None, :], 0.0)
    b_z = tl.where(active, bz[None, :], 0.0)
    b0_x = tl.where(active, b0x[None, :], -1.0)
    b0_y = tl.where(active, b0y[None, :], 1.0)
    b0_z = tl.where(active, b0z[None, :], 0.0)

    hb_idx = dt[:, None] * 14 + at[None, :]
    dw = tl.load(hb_pair_ptr + hb_idx * 3 + 0, mask=active, other=0.0)
    aw = tl.load(hb_pair_ptr + hb_idx * 3 + 1, mask=active, other=0.0)
    hyb = tl.load(hb_pair_ptr + hb_idx * 3 + 2, mask=active, other=0.0)

    ahx, ahy, ahz = a_x - h_x, a_y - h_y, a_z - h_z
    r_ah = tl.sqrt(ahx * ahx + ahy * ahy + ahz * ahz)
    e_ah, de_ah = _hb_poly_vd(r_ah, 0, hb_idx, active, hb_polys_ptr)

    dhx, dhy, dhz = d_x - h_x, d_y - h_y, d_z - h_z
    ang_ahd, gux, guy, guz, gvx, gvy, gvz = _angle_vd(ahx, ahy, ahz, dhx, dhy, dhz)
    e_ahd, de_ahd = _hb_poly_vd(ang_ahd, 1, hb_idx, active, hb_polys_ptr)

    is_ring = hyb == 3.0
    is_sp3 = hyb == 2.0
    is_sp2 = hyb == 1.0
    base_x = tl.where(is_ring, 0.5 * (b_x + b0_x), b_x)
    base_y = tl.where(is_ring, 0.5 * (b_y + b0_y), b_y)
    base_z = tl.where(is_ring, 0.5 * (b_z + b0_z), b_z)
    e_p, pbx, pby, pbz, pax, pay, paz, phx, phy, phz = _base_angle_vd(
        base_x, base_y, base_z, a_x, a_y, a_z, h_x, h_y, h_z, hb_idx, active, hb_polys_ptr
    )
    e_s, sbx, sby, sbz, sax, say, saz, shx, shy, shz = _base_angle_vd(
        b0_x, b0_y, b0_z, a_x, a_y, a_z, h_x, h_y, h_z, hb_idx, active & is_sp3, hb_polys_ptr
    )
    fade = tl.load(hb_g_ptr + 1)
    pf, sf = e_p * fade, e_s * fade
    mx = tl.maximum(pf, sf)
    sp3_val = (mx + tl.log(tl.exp(pf - mx) + tl.exp(sf - mx))) / fade
    e_bah = tl.where(is_sp3, sp3_val, e_p)

    chi_b0x = tl.where(is_sp2, b0_x, b_x + 0.3)
    chi_b0y = tl.where(is_sp2, b0_y, b_y + 0.7)
    chi_b0z = tl.where(is_sp2, b0_z, b_z + 0.2)
    e_chi, c0x, c0y, c0z, cbx, cby, cbz, cax, cay, caz, chx, chy, chz = _sp2_chi_vd(
        chi_b0x, chi_b0y, chi_b0z, b_x, b_y, b_z, a_x, a_y, a_z, h_x, h_y, h_z, hb_g_ptr
    )
    e_chi = tl.where(is_sp2, e_chi, 0.0)

    raw_e = (e_ah + e_ahd + e_bah + e_chi) * (dw * aw)
    smooth_e = tl.where(raw_e > 0.1, 0.0, tl.where(raw_e > -0.1, -0.025 + 0.5 * raw_e - 2.5 * raw_e * raw_e, raw_e))
    total_e = tl.sum(tl.where(active, smooth_e, 0.0))

    z_pad = tl.zeros((B_PAD,), dtype=tl.float32)
    if not NEED_GRAD:
        return total_e, z_pad, z_pad, z_pad, z_pad, z_pad, z_pad

    dsmooth = tl.where(raw_e > 0.1, 0.0, tl.where(raw_e > -0.1, 0.5 - 5.0 * raw_e, 1.0))
    w_tot = tl.where(active, cot_hb * dsmooth * dw * aw, 0.0)

    r_ah_s = tl.where(r_ah > 0.0, r_ah, 1.0)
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

    wp = tl.where(is_sp3, 1.0 / (1.0 + tl.exp(sf - pf)), 1.0)
    ws = tl.where(is_sp3, 1.0 - wp, 0.0)
    g_ax = g_ax + wp * pax + ws * sax + tl.where(is_sp2, cax, 0.0)
    g_ay = g_ay + wp * pay + ws * say + tl.where(is_sp2, cay, 0.0)
    g_az = g_az + wp * paz + ws * saz + tl.where(is_sp2, caz, 0.0)
    g_hx = g_hx + wp * phx + ws * shx + tl.where(is_sp2, chx, 0.0)
    g_hy = g_hy + wp * phy + ws * shy + tl.where(is_sp2, chy, 0.0)
    g_hz = g_hz + wp * phz + ws * shz + tl.where(is_sp2, chz, 0.0)

    ring_s = tl.where(is_ring, 0.5, 1.0)
    g_bx = wp * ring_s * pbx + tl.where(is_sp2, cbx, 0.0)
    g_by = wp * ring_s * pby + tl.where(is_sp2, cby, 0.0)
    g_bz = wp * ring_s * pbz + tl.where(is_sp2, cbz, 0.0)
    g_b0x = tl.where(is_ring, 0.5 * pbx, ws * sbx + tl.where(is_sp2, c0x, 0.0))
    g_b0y = tl.where(is_ring, 0.5 * pby, ws * sby + tl.where(is_sp2, c0y, 0.0))
    g_b0z = tl.where(is_ring, 0.5 * pbz, ws * sbz + tl.where(is_sp2, c0z, 0.0))

    fd_x, fd_y, fd_z = tl.sum(w_tot * g_dx, axis=1), tl.sum(w_tot * g_dy, axis=1), tl.sum(w_tot * g_dz, axis=1)
    fh_x, fh_y, fh_z = tl.sum(w_tot * g_hx, axis=1), tl.sum(w_tot * g_hy, axis=1), tl.sum(w_tot * g_hz, axis=1)
    fa_x, fa_y, fa_z = tl.sum(w_tot * g_ax, axis=0), tl.sum(w_tot * g_ay, axis=0), tl.sum(w_tot * g_az, axis=0)
    fb_x, fb_y, fb_z = tl.sum(w_tot * g_bx, axis=0), tl.sum(w_tot * g_by, axis=0), tl.sum(w_tot * g_bz, axis=0)
    f0_x, f0_y, f0_z = tl.sum(w_tot * g_b0x, axis=0), tl.sum(w_tot * g_b0y, axis=0), tl.sum(w_tot * g_b0z, axis=0)

    idx = tl.arange(0, B_PAD)
    md_d = (idx[:, None] == dd[None, :]) & dv[None, :]
    md_h = (idx[:, None] == dh[None, :]) & dv[None, :]
    ma_a = (idx[:, None] == aa[None, :]) & av[None, :]
    ma_b = (idx[:, None] == ab[None, :]) & av[None, :]
    ma_0 = (idx[:, None] == ab0[None, :]) & av[None, :]

    gd_x = tl.sum(tl.where(md_d, fd_x[None, :], 0.0) + tl.where(md_h, fh_x[None, :], 0.0), axis=1)
    gd_y = tl.sum(tl.where(md_d, fd_y[None, :], 0.0) + tl.where(md_h, fh_y[None, :], 0.0), axis=1)
    gd_z = tl.sum(tl.where(md_d, fd_z[None, :], 0.0) + tl.where(md_h, fh_z[None, :], 0.0), axis=1)
    ga_x = tl.sum(
        tl.where(ma_a, fa_x[None, :], 0.0) + tl.where(ma_b, fb_x[None, :], 0.0) + tl.where(ma_0, f0_x[None, :], 0.0),
        axis=1,
    )
    ga_y = tl.sum(
        tl.where(ma_a, fa_y[None, :], 0.0) + tl.where(ma_b, fb_y[None, :], 0.0) + tl.where(ma_0, f0_y[None, :], 0.0),
        axis=1,
    )
    ga_z = tl.sum(
        tl.where(ma_a, fa_z[None, :], 0.0) + tl.where(ma_b, fb_z[None, :], 0.0) + tl.where(ma_0, f0_z[None, :], 0.0),
        axis=1,
    )
    return total_e, gd_x, gd_y, gd_z, ga_x, ga_y, ga_z


@_jit
def _lk_ball_dir_tile(
    am_p,
    am_h,
    ra_p,
    rb_p,
    ra_h,
    rb_h,
    has_w_p,
    x_p,
    y_p,
    z_p,
    x_h,
    y_h,
    z_h,
    t_p,
    t_h,
    rad_h,
    wv_p,
    wx_p,
    wy_p,
    wz_p,
    p_wh,
    self_mask,
    lk_pack_ptr,
    c_iso,
    c_ball,
    W_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    N_TYPES: tl.constexpr,
    MAX_DIS: tl.constexpr,
    NEED_GRAD: tl.constexpr,
):
    """Evaluate one directed [W_PAD, H_PAD] LKBall polar-vs-heavy tile (vectorized over 4 waters)."""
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
    act = m_wh & (p_wh > 3) & (r2 < MAX_DIS * MAX_DIS)
    r = tl.sqrt(tl.where(act, r2, 1.0))
    iso, diso = _lk_tile(r, p_wh, t_p[:, None] * N_TYPES + t_h[None, :], act, lk_pack_ptr, MAX_DIS)
    iso = tl.where(act, iso, 0.0)
    diso = tl.where(act, diso, 0.0)

    low = tl.maximum((1.4 + rad_h[None, :]) * (1.4 + rad_h[None, :]) - 3.709, 0.0)
    dwx = wx_p[:, None, :] - x_h[None, :, None]
    dwy = wy_p[:, None, :] - y_h[None, :, None]
    dwz = wz_p[:, None, :] - z_h[None, :, None]
    e_s = low[:, :, None] - (dwx * dwx + dwy * dwy + dwz * dwz)
    t_s = tl.where(wv_p[:, None, :], tl.exp(tl.minimum(e_s, 0.0)), 0.0)
    exp_sum = tl.sum(t_s, axis=2)

    exp_m3709 = 0.024502059216629258
    clip = tl.minimum(tl.maximum(exp_sum, exp_m3709), 1.0)
    q_f = -tl.log(clip) / 3.709
    one_m_q2 = 1.0 - q_f * q_f
    frac = one_m_q2 * one_m_q2
    e_iso = tl.sum(iso)
    e_ball = tl.sum(iso * frac)

    z_w = tl.zeros((W_PAD,), dtype=tl.float32)
    z_h = tl.zeros((H_PAD,), dtype=tl.float32)
    z_w4 = tl.zeros((W_PAD, 4), dtype=tl.float32)
    if not NEED_GRAD:
        return e_iso, e_ball, z_w, z_w, z_w, z_h, z_h, z_h, z_w4, z_w4, z_w4

    f_r = (c_iso + c_ball * frac) * diso
    c_xy = f_r * tl.where(act & (r > 0.0), 1.0 / r, 0.0)
    gpx = tl.sum(c_xy * dx, axis=1)
    gpy = tl.sum(c_xy * dy, axis=1)
    gpz = tl.sum(c_xy * dz, axis=1)
    ghx = -tl.sum(c_xy * dx, axis=0)
    ghy = -tl.sum(c_xy * dy, axis=0)
    ghz = -tl.sum(c_xy * dz, axis=0)

    slope = tl.where((exp_sum > exp_m3709) & (exp_sum < 1.0), 4.0 * q_f * one_m_q2 / (3.709 * clip), 0.0)
    w_frac = tl.where(act, c_ball * iso * slope, 0.0)
    ds = tl.where(wv_p[:, None, :] & (e_s < 0.0), -2.0 * w_frac[:, :, None] * t_s, 0.0)
    fx, fy, fz = ds * dwx, ds * dwy, ds * dwz
    gwx = tl.sum(fx, axis=1)
    gwy = tl.sum(fy, axis=1)
    gwz = tl.sum(fz, axis=1)
    ghx = ghx - tl.sum(tl.sum(fx, axis=2), axis=0)
    ghy = ghy - tl.sum(tl.sum(fy, axis=2), axis=0)
    ghz = ghz - tl.sum(tl.sum(fz, axis=2), axis=0)
    return e_iso, e_ball, gpx, gpy, gpz, ghx, ghy, ghz, gwx, gwy, gwz


@_jit
def _eval_one_pair(
    p1,
    p2,
    res1,
    res2,
    xyz1_ptr,
    xyz2_ptr,
    w1_ptr,
    w2_ptr,
    atom_mask_ptr,
    atom_types_ptr,
    lj_radius_ptr,
    charges_ptr,
    water_valid_ptr,
    region_a_ptr,
    region_b_ptr,
    donors_ptr,
    donor_valid_ptr,
    acceptors_ptr,
    acc_valid_ptr,
    pair_path_id_ptr,
    bonded_paths_ptr,
    bonded_elec_paths_ptr,
    bonded_hb_fwd_ptr,
    bonded_hb_rev_ptr,
    lj_pack_ptr,
    lk_pack_ptr,
    elec_g_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    hb_g_ptr,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    c6,
    c7,
    c8,
    B_MAX: tl.constexpr,
    H_MAX: tl.constexpr,
    P_MAX: tl.constexpr,
    B_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    W_PAD: tl.constexpr,
    N_TYPES: tl.constexpr,
    N_RES: tl.constexpr,
    HAS_BETA: tl.constexpr,
    MAX_DIS: tl.constexpr,
    WATER_DIST: tl.constexpr,
    NEED_GRAD: tl.constexpr,
):
    """Single-CTA tile evaluator shared by fwd, bwd, and rotamer-pair Triton kernels."""
    i = tl.arange(0, B_PAD)
    m_i = i < B_MAX
    r1_off = res1 * B_MAX + i
    r2_off = res2 * B_MAX + i
    am1 = tl.load(atom_mask_ptr + r1_off, mask=m_i, other=0) != 0
    am2 = tl.load(atom_mask_ptr + r2_off, mask=m_i, other=0) != 0

    x1_off = (p1 * B_MAX + i) * 3
    x2_off = (p2 * B_MAX + i) * 3
    x1 = tl.load(xyz1_ptr + x1_off + 0, mask=am1, other=0.0)
    y1 = tl.load(xyz1_ptr + x1_off + 1, mask=am1, other=0.0)
    z1 = tl.load(xyz1_ptr + x1_off + 2, mask=am1, other=0.0)
    x2 = tl.load(xyz2_ptr + x2_off + 0, mask=am2, other=0.0)
    y2 = tl.load(xyz2_ptr + x2_off + 1, mask=am2, other=0.0)
    z2 = tl.load(xyz2_ptr + x2_off + 2, mask=am2, other=0.0)
    t1 = tl.load(atom_types_ptr + r1_off, mask=am1, other=0)
    t2 = tl.load(atom_types_ptr + r2_off, mask=am2, other=0)
    q1 = tl.load(charges_ptr + r1_off, mask=am1, other=0.0)
    q2 = tl.load(charges_ptr + r2_off, mask=am2, other=0.0)
    ra1 = tl.load(region_a_ptr + r1_off, mask=am1, other=0) != 0
    rb1 = tl.load(region_b_ptr + r1_off, mask=am1, other=0) != 0
    ra2 = tl.load(region_a_ptr + r2_off, mask=am2, other=0) != 0
    rb2 = tl.load(region_b_ptr + r2_off, mask=am2, other=0) != 0

    is_self = res1 == res2
    pid = tl.load(pair_path_id_ptr + res1 * N_RES + res2)
    i2d = i[:, None]
    j2d = i[None, :]
    m_ij = am1[:, None] & am2[None, :]
    regions = (ra1[:, None] & rb2[None, :]) | (rb1[:, None] & ra2[None, :])
    base_mask = m_ij & regions & tl.where(is_self, i2d < j2d, True)

    has_pid = pid > 0
    bp_off = (pid * B_MAX + i2d) * B_MAX + j2d
    path = tl.where(has_pid, tl.load(bonded_paths_ptr + bp_off, mask=base_mask & has_pid, other=5), 5)
    epath = tl.where(has_pid, tl.load(bonded_elec_paths_ptr + bp_off, mask=base_mask & has_pid, other=5), 5)

    nb_active = base_mask & ((path >= 4) | (epath >= 4))
    dx = x1[:, None] - x2[None, :]
    dy = y1[:, None] - y2[None, :]
    dz = z1[:, None] - z2[None, :]
    r2 = dx * dx + dy * dy + dz * dz
    r = tl.sqrt(tl.where(nb_active, r2, 1.0))

    t12 = t1[:, None] * N_TYPES + t2[None, :]
    atr, rep, datr, drep = _lj_tile(r, path, t12, nb_active, lj_pack_ptr, MAX_DIS)
    el, del_dr = _elec_tile(r, q1[:, None] * q2[None, :], epath, elec_g_ptr)

    hh_mask = base_mask & (i2d < H_MAX) & (j2d < H_MAX) & (path >= 4)
    t21 = t2[None, :] * N_TYPES + t1[:, None]
    iso12, diso12 = _lk_tile(r, path, t12, hh_mask, lk_pack_ptr, MAX_DIS)
    iso21, diso21 = _lk_tile(r, path, t21, hh_mask, lk_pack_ptr, MAX_DIS)

    e_atr = tl.sum(tl.where(nb_active, atr, 0.0))
    e_rep = tl.sum(tl.where(nb_active, rep, 0.0))
    e_sol = tl.sum(tl.where(hh_mask, iso12 + iso21, 0.0))
    e_el = tl.sum(tl.where(nb_active, el, 0.0))

    gx1 = tl.zeros((B_PAD,), dtype=tl.float32)
    gy1 = tl.zeros((B_PAD,), dtype=tl.float32)
    gz1 = tl.zeros((B_PAD,), dtype=tl.float32)
    gx2 = tl.zeros((B_PAD,), dtype=tl.float32)
    gy2 = tl.zeros((B_PAD,), dtype=tl.float32)
    gz2 = tl.zeros((B_PAD,), dtype=tl.float32)

    if NEED_GRAD:
        f_nb = (
            c0 * tl.where(nb_active, datr, 0.0)
            + c1 * tl.where(nb_active, drep, 0.0)
            + c2 * tl.where(hh_mask, diso12 + diso21, 0.0)
            + c3 * tl.where(nb_active, del_dr, 0.0)
        )
        coeff_nb = f_nb * tl.where(nb_active & (r > 0.0), 1.0 / r, 0.0)
        fx_ij, fy_ij, fz_ij = coeff_nb * dx, coeff_nb * dy, coeff_nb * dz
        gx1 = gx1 + tl.sum(fx_ij, axis=1)
        gy1 = gy1 + tl.sum(fy_ij, axis=1)
        gz1 = gz1 + tl.sum(fz_ij, axis=1)
        gx2 = gx2 - tl.sum(fx_ij, axis=0)
        gy2 = gy2 - tl.sum(fy_ij, axis=0)
        gz2 = gz2 - tl.sum(fz_ij, axis=0)

    hb_f, gd1x, gd1y, gd1z, ga2x, ga2y, ga2z = _hbond_dir_tile(
        xyz1_ptr,
        xyz2_ptr,
        p1,
        p2,
        res1,
        res2,
        pid,
        bonded_hb_fwd_ptr,
        donors_ptr,
        donor_valid_ptr,
        acceptors_ptr,
        acc_valid_ptr,
        region_a_ptr,
        region_b_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        hb_g_ptr,
        c4,
        B_MAX,
        B_PAD,
        NEED_GRAD,
    )
    hb_r, gd2x, gd2y, gd2z, ga1x, ga1y, ga1z = _hbond_dir_tile(
        xyz2_ptr,
        xyz1_ptr,
        p2,
        p1,
        res2,
        res1,
        pid,
        bonded_hb_rev_ptr,
        donors_ptr,
        donor_valid_ptr,
        acceptors_ptr,
        acc_valid_ptr,
        region_a_ptr,
        region_b_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        hb_g_ptr,
        tl.where(is_self, 0.0, c4),
        B_MAX,
        B_PAD,
        NEED_GRAD,
    )
    e_hb = hb_f + tl.where(is_self, 0.0, hb_r)
    if NEED_GRAD:
        gx1 = gx1 + gd1x + tl.where(is_self, 0.0, ga1x)
        gy1 = gy1 + gd1y + tl.where(is_self, 0.0, ga1y)
        gz1 = gz1 + gd1z + tl.where(is_self, 0.0, ga1z)
        gx2 = gx2 + ga2x + tl.where(is_self, 0.0, gd2x)
        gy2 = gy2 + ga2y + tl.where(is_self, 0.0, gd2y)
        gz2 = gz2 + ga2z + tl.where(is_self, 0.0, gd2z)

    z_w4 = tl.zeros((W_PAD, 4), dtype=tl.float32)
    z0 = 0.0 * e_atr
    if not HAS_BETA:
        return (
            e_atr,
            e_rep,
            e_sol,
            e_el,
            e_hb,
            z0,
            z0,
            z0,
            z0,
            gx1,
            gy1,
            gz1,
            gx2,
            gy2,
            gz2,
            z_w4,
            z_w4,
            z_w4,
            z_w4,
            z_w4,
            z_w4,
        )

    wi = tl.arange(0, W_PAD)
    hi = tl.arange(0, H_PAD)
    s4 = tl.arange(0, 4)
    m_w = wi < P_MAX
    m_h = hi < H_MAX

    am1_w = tl.load(atom_mask_ptr + res1 * B_MAX + wi, mask=m_w, other=0) != 0
    am2_w = tl.load(atom_mask_ptr + res2 * B_MAX + wi, mask=m_w, other=0) != 0
    am1_h = tl.load(atom_mask_ptr + res1 * B_MAX + hi, mask=m_h, other=0) != 0
    am2_h = tl.load(atom_mask_ptr + res2 * B_MAX + hi, mask=m_h, other=0) != 0

    x1_h = tl.load(xyz1_ptr + (p1 * B_MAX + hi) * 3 + 0, mask=am1_h, other=0.0)
    y1_h = tl.load(xyz1_ptr + (p1 * B_MAX + hi) * 3 + 1, mask=am1_h, other=0.0)
    z1_h = tl.load(xyz1_ptr + (p1 * B_MAX + hi) * 3 + 2, mask=am1_h, other=0.0)
    x2_h = tl.load(xyz2_ptr + (p2 * B_MAX + hi) * 3 + 0, mask=am2_h, other=0.0)
    y2_h = tl.load(xyz2_ptr + (p2 * B_MAX + hi) * 3 + 1, mask=am2_h, other=0.0)
    z2_h = tl.load(xyz2_ptr + (p2 * B_MAX + hi) * 3 + 2, mask=am2_h, other=0.0)
    t1_h = tl.load(atom_types_ptr + res1 * B_MAX + hi, mask=am1_h, other=0)
    t2_h = tl.load(atom_types_ptr + res2 * B_MAX + hi, mask=am2_h, other=0)
    rad1_h = tl.load(lj_radius_ptr + res1 * B_MAX + hi, mask=am1_h, other=0.0)
    rad2_h = tl.load(lj_radius_ptr + res2 * B_MAX + hi, mask=am2_h, other=0.0)
    ra1_h = tl.load(region_a_ptr + res1 * B_MAX + hi, mask=am1_h, other=0) != 0
    rb1_h = tl.load(region_b_ptr + res1 * B_MAX + hi, mask=am1_h, other=0) != 0
    ra2_h = tl.load(region_a_ptr + res2 * B_MAX + hi, mask=am2_h, other=0) != 0
    rb2_h = tl.load(region_b_ptr + res2 * B_MAX + hi, mask=am2_h, other=0) != 0

    x1_w = tl.load(xyz1_ptr + (p1 * B_MAX + wi) * 3 + 0, mask=am1_w, other=0.0)
    y1_w = tl.load(xyz1_ptr + (p1 * B_MAX + wi) * 3 + 1, mask=am1_w, other=0.0)
    z1_w = tl.load(xyz1_ptr + (p1 * B_MAX + wi) * 3 + 2, mask=am1_w, other=0.0)
    x2_w = tl.load(xyz2_ptr + (p2 * B_MAX + wi) * 3 + 0, mask=am2_w, other=0.0)
    y2_w = tl.load(xyz2_ptr + (p2 * B_MAX + wi) * 3 + 1, mask=am2_w, other=0.0)
    z2_w = tl.load(xyz2_ptr + (p2 * B_MAX + wi) * 3 + 2, mask=am2_w, other=0.0)
    t1_w = tl.load(atom_types_ptr + res1 * B_MAX + wi, mask=am1_w, other=0)
    t2_w = tl.load(atom_types_ptr + res2 * B_MAX + wi, mask=am2_w, other=0)
    ra1_w = tl.load(region_a_ptr + res1 * B_MAX + wi, mask=am1_w, other=0) != 0
    rb1_w = tl.load(region_b_ptr + res1 * B_MAX + wi, mask=am1_w, other=0) != 0
    ra2_w = tl.load(region_a_ptr + res2 * B_MAX + wi, mask=am2_w, other=0) != 0
    rb2_w = tl.load(region_b_ptr + res2 * B_MAX + wi, mask=am2_w, other=0) != 0

    wv1 = tl.load(water_valid_ptr + (res1 * P_MAX + wi[:, None]) * 4 + s4[None, :], mask=am1_w[:, None], other=0) != 0
    wv2 = tl.load(water_valid_ptr + (res2 * P_MAX + wi[:, None]) * 4 + s4[None, :], mask=am2_w[:, None], other=0) != 0
    w1_off = ((p1 * P_MAX + wi[:, None]) * 4 + s4[None, :]) * 3
    w2_off = ((p2 * P_MAX + wi[:, None]) * 4 + s4[None, :]) * 3
    w1x = tl.load(w1_ptr + w1_off + 0, mask=wv1, other=0.0)
    w1y = tl.load(w1_ptr + w1_off + 1, mask=wv1, other=0.0)
    w1z = tl.load(w1_ptr + w1_off + 2, mask=wv1, other=0.0)
    w2x = tl.load(w2_ptr + w2_off + 0, mask=wv2, other=0.0)
    w2y = tl.load(w2_ptr + w2_off + 1, mask=wv2, other=0.0)
    w2z = tl.load(w2_ptr + w2_off + 2, mask=wv2, other=0.0)
    has_w1 = tl.sum(tl.where(wv1, 1, 0), axis=1) > 0
    has_w2 = tl.sum(tl.where(wv2, 1, 0), axis=1) > 0

    # Direction 1: polar of res1 vs heavy of res2
    self_1 = tl.where(is_self, wi[:, None] < hi[None, :], True)
    p_wh1 = tl.where(
        has_pid,
        tl.load(
            bonded_paths_ptr + (pid * B_MAX + wi[:, None]) * B_MAX + hi[None, :],
            mask=am1_w[:, None] & am2_h[None, :] & has_pid,
            other=5,
        ),
        5,
    )
    e_iso1, e_ball1, g1w_x, g1w_y, g1w_z, g2h_x, g2h_y, g2h_z, gw1_x, gw1_y, gw1_z = _lk_ball_dir_tile(
        am1_w,
        am2_h,
        ra1_w,
        rb1_w,
        ra2_h,
        rb2_h,
        has_w1,
        x1_w,
        y1_w,
        z1_w,
        x2_h,
        y2_h,
        z2_h,
        t1_w,
        t2_h,
        rad2_h,
        wv1,
        w1x,
        w1y,
        w1z,
        p_wh1,
        self_1,
        lk_pack_ptr,
        c5,
        c6,
        W_PAD,
        H_PAD,
        N_TYPES,
        MAX_DIS,
        NEED_GRAD,
    )

    # Direction 2: polar of res2 vs heavy of res1
    self_2 = tl.where(is_self, hi[None, :] < wi[:, None], True)
    p_wh2 = tl.where(
        has_pid,
        tl.load(
            bonded_paths_ptr + (pid * B_MAX + hi[None, :]) * B_MAX + wi[:, None],
            mask=am2_w[:, None] & am1_h[None, :] & has_pid,
            other=5,
        ),
        5,
    )
    e_iso2, e_ball2, g2w_x, g2w_y, g2w_z, g1h_x, g1h_y, g1h_z, gw2_x, gw2_y, gw2_z = _lk_ball_dir_tile(
        am2_w,
        am1_h,
        ra2_w,
        rb2_w,
        ra1_h,
        rb1_h,
        has_w2,
        x2_w,
        y2_w,
        z2_w,
        x1_h,
        y1_h,
        z1_h,
        t2_w,
        t1_h,
        rad1_h,
        wv2,
        w2x,
        w2y,
        w2z,
        p_wh2,
        self_2,
        lk_pack_ptr,
        c5,
        c6,
        W_PAD,
        H_PAD,
        N_TYPES,
        MAX_DIS,
        NEED_GRAD,
    )

    # Water bridges on [W_PAD, W_PAD] polar x polar tile
    m_pp = am1_w[:, None] & am2_w[None, :] & ((ra1_w[:, None] & rb2_w[None, :]) | (rb1_w[:, None] & ra2_w[None, :]))
    m_pp = m_pp & tl.where(is_self, wi[:, None] < wi[None, :], True) & has_w1[:, None] & has_w2[None, :]
    p_pp = tl.where(
        has_pid,
        tl.load(bonded_paths_ptr + (pid * B_MAX + wi[:, None]) * B_MAX + wi[None, :], mask=m_pp & has_pid, other=5),
        5,
    )
    dx_p = x1_w[:, None] - x2_w[None, :]
    dy_p = y1_w[:, None] - y2_w[None, :]
    dz_p = z1_w[:, None] - z2_w[None, :]
    r2_p = dx_p * dx_p + dy_p * dy_p + dz_p * dz_p
    act_pp = m_pp & (p_pp > 3) & (r2_p < MAX_DIS * MAX_DIS)
    r_p = tl.sqrt(tl.where(act_pp, r2_p, 1.0))
    iso_pp1, diso_pp1 = _lk_tile(r_p, p_pp, t1_w[:, None] * N_TYPES + t2_w[None, :], act_pp, lk_pack_ptr, MAX_DIS)
    iso_pp2, diso_pp2 = _lk_tile(r_p, p_pp, t2_w[None, :] * N_TYPES + t1_w[:, None], act_pp, lk_pack_ptr, MAX_DIS)
    iso_pp = tl.where(act_pp, iso_pp1 + iso_pp2, 0.0)
    diso_pp = tl.where(act_pp, diso_pp1 + diso_pp2, 0.0)

    exp_sum_b = tl.zeros((W_PAD, W_PAD), dtype=tl.float32)
    for s1 in tl.static_range(4):
        wv1_s1 = tl.load(water_valid_ptr + (res1 * P_MAX + wi) * 4 + s1, mask=am1_w, other=0) != 0
        wo1 = ((p1 * P_MAX + wi) * 4 + s1) * 3
        w1x_s1 = tl.load(w1_ptr + wo1 + 0, mask=wv1_s1, other=0.0)
        w1y_s1 = tl.load(w1_ptr + wo1 + 1, mask=wv1_s1, other=0.0)
        w1z_s1 = tl.load(w1_ptr + wo1 + 2, mask=wv1_s1, other=0.0)
        dwx = w1x_s1[:, None, None] - w2x[None, :, :]
        dwy = w1y_s1[:, None, None] - w2y[None, :, :]
        dwz = w1z_s1[:, None, None] - w2z[None, :, :]
        e_b = 0.5 - (dwx * dwx + dwy * dwy + dwz * dwz)
        vm = wv1_s1[:, None, None] & wv2[None, :, :]
        exp_sum_b = exp_sum_b + tl.sum(tl.where(vm, tl.exp(tl.minimum(e_b, 0.0)), 0.0), axis=2)

    exp_m26 = 0.07427357821433388
    clip_b = tl.minimum(tl.maximum(exp_sum_b, exp_m26), 1.0)
    q_b = -tl.log(clip_b) / 2.6
    one_m_qb2 = 1.0 - q_b * q_b
    overlap = one_m_qb2 * one_m_qb2

    base_delta = r2_p - (8.0 / 3.0) * (WATER_DIST * WATER_DIST)
    u_raw = base_delta / 7.28
    u = tl.minimum(tl.maximum(u_raw, -1.0), 1.0)
    one_m_u2 = 1.0 - u * u
    geom = one_m_u2 * one_m_u2
    bridge = overlap * geom

    e_lk_iso = e_iso1 + e_iso2
    e_lk_ball = e_ball1 + e_ball2
    e_lk_br = tl.sum(tl.where(act_pp, iso_pp * bridge, 0.0))
    e_lk_bru = tl.sum(tl.where(act_pp, bridge, 0.0))

    if NEED_GRAD:
        dgeom_dr = tl.where((u_raw > -1.0) & (u_raw < 1.0), -4.0 * u * one_m_u2 * (2.0 * r_p / 7.28), 0.0)
        w_br_tot = tl.where(act_pp, c7 * iso_pp + c8, 0.0)
        fb_r = tl.where(act_pp, c7 * bridge * diso_pp + w_br_tot * overlap * dgeom_dr, 0.0)
        cb_xy = fb_r * tl.where(act_pp & (r_p > 0.0), 1.0 / r_p, 0.0)
        g1w_x = g1w_x + tl.sum(cb_xy * dx_p, axis=1)
        g1w_y = g1w_y + tl.sum(cb_xy * dy_p, axis=1)
        g1w_z = g1w_z + tl.sum(cb_xy * dz_p, axis=1)
        g2w_x = g2w_x - tl.sum(cb_xy * dx_p, axis=0)
        g2w_y = g2w_y - tl.sum(cb_xy * dy_p, axis=0)
        g2w_z = g2w_z - tl.sum(cb_xy * dz_p, axis=0)

        slope_b = tl.where((exp_sum_b > exp_m26) & (exp_sum_b < 1.0), 4.0 * q_b * one_m_qb2 / (2.6 * clip_b), 0.0)
        w_ov = w_br_tot * geom * slope_b
        for s1 in tl.static_range(4):
            wv1_s1 = tl.load(water_valid_ptr + (res1 * P_MAX + wi) * 4 + s1, mask=am1_w, other=0) != 0
            wo1 = ((p1 * P_MAX + wi) * 4 + s1) * 3
            w1x_s1 = tl.load(w1_ptr + wo1 + 0, mask=wv1_s1, other=0.0)
            w1y_s1 = tl.load(w1_ptr + wo1 + 1, mask=wv1_s1, other=0.0)
            w1z_s1 = tl.load(w1_ptr + wo1 + 2, mask=wv1_s1, other=0.0)
            dwx = w1x_s1[:, None, None] - w2x[None, :, :]
            dwy = w1y_s1[:, None, None] - w2y[None, :, :]
            dwz = w1z_s1[:, None, None] - w2z[None, :, :]
            e_b = 0.5 - (dwx * dwx + dwy * dwy + dwz * dwz)
            vm = wv1_s1[:, None, None] & wv2[None, :, :]
            ds = tl.where(vm & (e_b < 0.0), -2.0 * w_ov[:, :, None] * tl.exp(tl.minimum(e_b, 0.0)), 0.0)
            fx, fy, fz = ds * dwx, ds * dwy, ds * dwz
            g1_s1_x = tl.sum(tl.sum(fx, axis=2), axis=1)
            g1_s1_y = tl.sum(tl.sum(fy, axis=2), axis=1)
            g1_s1_z = tl.sum(tl.sum(fz, axis=2), axis=1)
            m_s1 = s4[None, :] == s1
            gw1_x = gw1_x + tl.where(m_s1, g1_s1_x[:, None], 0.0)
            gw1_y = gw1_y + tl.where(m_s1, g1_s1_y[:, None], 0.0)
            gw1_z = gw1_z + tl.where(m_s1, g1_s1_z[:, None], 0.0)
            gw2_x = gw2_x - tl.sum(fx, axis=0)
            gw2_y = gw2_y - tl.sum(fy, axis=0)
            gw2_z = gw2_z - tl.sum(fz, axis=0)

        mw_b = i[:, None] == wi[None, :]
        mh_b = i[:, None] == hi[None, :]
        gx1 = (
            gx1
            + tl.sum(tl.where(mw_b, g1w_x[None, :], 0.0), axis=1)
            + tl.sum(tl.where(mh_b, g1h_x[None, :], 0.0), axis=1)
        )
        gy1 = (
            gy1
            + tl.sum(tl.where(mw_b, g1w_y[None, :], 0.0), axis=1)
            + tl.sum(tl.where(mh_b, g1h_y[None, :], 0.0), axis=1)
        )
        gz1 = (
            gz1
            + tl.sum(tl.where(mw_b, g1w_z[None, :], 0.0), axis=1)
            + tl.sum(tl.where(mh_b, g1h_z[None, :], 0.0), axis=1)
        )
        gx2 = (
            gx2
            + tl.sum(tl.where(mw_b, g2w_x[None, :], 0.0), axis=1)
            + tl.sum(tl.where(mh_b, g2h_x[None, :], 0.0), axis=1)
        )
        gy2 = (
            gy2
            + tl.sum(tl.where(mw_b, g2w_y[None, :], 0.0), axis=1)
            + tl.sum(tl.where(mh_b, g2h_y[None, :], 0.0), axis=1)
        )
        gz2 = (
            gz2
            + tl.sum(tl.where(mw_b, g2w_z[None, :], 0.0), axis=1)
            + tl.sum(tl.where(mh_b, g2h_z[None, :], 0.0), axis=1)
        )

    return (
        e_atr,
        e_rep,
        e_sol,
        e_el,
        e_hb,
        e_lk_iso,
        e_lk_ball,
        e_lk_br,
        e_lk_bru,
        gx1,
        gy1,
        gz1,
        gx2,
        gy2,
        gz2,
        gw1_x,
        gw1_y,
        gw1_z,
        gw2_x,
        gw2_y,
        gw2_z,
    )


# ---------------------------------------------------------------------------
# Entry Triton kernels (fwd, bwd, zero-gather rotamer pairs)
# ---------------------------------------------------------------------------


@_jit
def _block_pair_fwd_kernel(
    xyz1_ptr,
    xyz2_ptr,
    w1_ptr,
    w2_ptr,
    r1_ptr,
    r2_ptr,
    pair_valid_ptr,
    atom_mask_ptr,
    atom_types_ptr,
    lj_radius_ptr,
    charges_ptr,
    water_valid_ptr,
    region_a_ptr,
    region_b_ptr,
    donors_ptr,
    donor_valid_ptr,
    acceptors_ptr,
    acc_valid_ptr,
    pair_path_id_ptr,
    bonded_paths_ptr,
    bonded_elec_paths_ptr,
    bonded_hb_fwd_ptr,
    bonded_hb_rev_ptr,
    lj_pack_ptr,
    lk_pack_ptr,
    elec_g_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    hb_g_ptr,
    out_ptr,
    B_MAX: tl.constexpr,
    H_MAX: tl.constexpr,
    P_MAX: tl.constexpr,
    B_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    W_PAD: tl.constexpr,
    N_TYPES: tl.constexpr,
    N_RES: tl.constexpr,
    HAS_BETA: tl.constexpr,
    MAX_DIS: tl.constexpr,
    WATER_DIST: tl.constexpr,
):
    p = tl.program_id(0)
    valid = tl.load(pair_valid_ptr + p) != 0
    res1 = tl.load(r1_ptr + p)
    res2 = tl.load(r2_ptr + p)
    e0, e1, e2, e3, e4, e5, e6, e7, e8, _, _, _, _, _, _, _, _, _, _, _, _ = _eval_one_pair(
        p,
        p,
        res1,
        res2,
        xyz1_ptr,
        xyz2_ptr,
        w1_ptr,
        w2_ptr,
        atom_mask_ptr,
        atom_types_ptr,
        lj_radius_ptr,
        charges_ptr,
        water_valid_ptr,
        region_a_ptr,
        region_b_ptr,
        donors_ptr,
        donor_valid_ptr,
        acceptors_ptr,
        acc_valid_ptr,
        pair_path_id_ptr,
        bonded_paths_ptr,
        bonded_elec_paths_ptr,
        bonded_hb_fwd_ptr,
        bonded_hb_rev_ptr,
        lj_pack_ptr,
        lk_pack_ptr,
        elec_g_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        hb_g_ptr,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        B_MAX,
        H_MAX,
        P_MAX,
        B_PAD,
        H_PAD,
        W_PAD,
        N_TYPES,
        N_RES,
        HAS_BETA,
        MAX_DIS,
        WATER_DIST,
        False,
    )
    n_out = 9 if HAS_BETA else 5
    base = p * n_out
    tl.store(out_ptr + base + 0, tl.where(valid, e0, 0.0))
    tl.store(out_ptr + base + 1, tl.where(valid, e1, 0.0))
    tl.store(out_ptr + base + 2, tl.where(valid, e2, 0.0))
    tl.store(out_ptr + base + 3, tl.where(valid, e3, 0.0))
    tl.store(out_ptr + base + 4, tl.where(valid, e4, 0.0))
    if HAS_BETA:
        tl.store(out_ptr + base + 5, tl.where(valid, e5, 0.0))
        tl.store(out_ptr + base + 6, tl.where(valid, e6, 0.0))
        tl.store(out_ptr + base + 7, tl.where(valid, e7, 0.0))
        tl.store(out_ptr + base + 8, tl.where(valid, e8, 0.0))


@_jit
def _block_pair_bwd_kernel(
    xyz1_ptr,
    xyz2_ptr,
    w1_ptr,
    w2_ptr,
    r1_ptr,
    r2_ptr,
    pair_valid_ptr,
    cot_ptr,
    atom_mask_ptr,
    atom_types_ptr,
    lj_radius_ptr,
    charges_ptr,
    water_valid_ptr,
    region_a_ptr,
    region_b_ptr,
    donors_ptr,
    donor_valid_ptr,
    acceptors_ptr,
    acc_valid_ptr,
    pair_path_id_ptr,
    bonded_paths_ptr,
    bonded_elec_paths_ptr,
    bonded_hb_fwd_ptr,
    bonded_hb_rev_ptr,
    lj_pack_ptr,
    lk_pack_ptr,
    elec_g_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    hb_g_ptr,
    gx1_ptr,
    gx2_ptr,
    gw1_ptr,
    gw2_ptr,
    B_MAX: tl.constexpr,
    H_MAX: tl.constexpr,
    P_MAX: tl.constexpr,
    B_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    W_PAD: tl.constexpr,
    N_TYPES: tl.constexpr,
    N_RES: tl.constexpr,
    HAS_BETA: tl.constexpr,
    MAX_DIS: tl.constexpr,
    WATER_DIST: tl.constexpr,
):
    p = tl.program_id(0)
    valid = tl.load(pair_valid_ptr + p) != 0
    res1 = tl.load(r1_ptr + p)
    res2 = tl.load(r2_ptr + p)
    n_out = 9 if HAS_BETA else 5
    cb = p * n_out
    c0 = tl.where(valid, tl.load(cot_ptr + cb + 0), 0.0)
    c1 = tl.where(valid, tl.load(cot_ptr + cb + 1), 0.0)
    c2 = tl.where(valid, tl.load(cot_ptr + cb + 2), 0.0)
    c3 = tl.where(valid, tl.load(cot_ptr + cb + 3), 0.0)
    c4 = tl.where(valid, tl.load(cot_ptr + cb + 4), 0.0)
    c5 = tl.where(valid, tl.load(cot_ptr + cb + 5), 0.0) if HAS_BETA else 0.0
    c6 = tl.where(valid, tl.load(cot_ptr + cb + 6), 0.0) if HAS_BETA else 0.0
    c7 = tl.where(valid, tl.load(cot_ptr + cb + 7), 0.0) if HAS_BETA else 0.0
    c8 = tl.where(valid, tl.load(cot_ptr + cb + 8), 0.0) if HAS_BETA else 0.0

    _, _, _, _, _, _, _, _, _, gx1, gy1, gz1, gx2, gy2, gz2, gw1_x, gw1_y, gw1_z, gw2_x, gw2_y, gw2_z = _eval_one_pair(
        p,
        p,
        res1,
        res2,
        xyz1_ptr,
        xyz2_ptr,
        w1_ptr,
        w2_ptr,
        atom_mask_ptr,
        atom_types_ptr,
        lj_radius_ptr,
        charges_ptr,
        water_valid_ptr,
        region_a_ptr,
        region_b_ptr,
        donors_ptr,
        donor_valid_ptr,
        acceptors_ptr,
        acc_valid_ptr,
        pair_path_id_ptr,
        bonded_paths_ptr,
        bonded_elec_paths_ptr,
        bonded_hb_fwd_ptr,
        bonded_hb_rev_ptr,
        lj_pack_ptr,
        lk_pack_ptr,
        elec_g_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        hb_g_ptr,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        c8,
        B_MAX,
        H_MAX,
        P_MAX,
        B_PAD,
        H_PAD,
        W_PAD,
        N_TYPES,
        N_RES,
        HAS_BETA,
        MAX_DIS,
        WATER_DIST,
        True,
    )
    i = tl.arange(0, B_PAD)
    m_i = i < B_MAX
    xo = (p * B_MAX + i) * 3
    tl.store(gx1_ptr + xo + 0, tl.where(valid, gx1, 0.0), mask=m_i)
    tl.store(gx1_ptr + xo + 1, tl.where(valid, gy1, 0.0), mask=m_i)
    tl.store(gx1_ptr + xo + 2, tl.where(valid, gz1, 0.0), mask=m_i)
    tl.store(gx2_ptr + xo + 0, tl.where(valid, gx2, 0.0), mask=m_i)
    tl.store(gx2_ptr + xo + 1, tl.where(valid, gy2, 0.0), mask=m_i)
    tl.store(gx2_ptr + xo + 2, tl.where(valid, gz2, 0.0), mask=m_i)

    wi = tl.arange(0, W_PAD)
    s4 = tl.arange(0, 4)
    m_w = wi[:, None] < P_MAX
    wo = ((p * P_MAX + wi[:, None]) * 4 + s4[None, :]) * 3
    tl.store(gw1_ptr + wo + 0, tl.where(valid, gw1_x, 0.0), mask=m_w)
    tl.store(gw1_ptr + wo + 1, tl.where(valid, gw1_y, 0.0), mask=m_w)
    tl.store(gw1_ptr + wo + 2, tl.where(valid, gw1_z, 0.0), mask=m_w)
    tl.store(gw2_ptr + wo + 0, tl.where(valid, gw2_x, 0.0), mask=m_w)
    tl.store(gw2_ptr + wo + 1, tl.where(valid, gw2_y, 0.0), mask=m_w)
    tl.store(gw2_ptr + wo + 2, tl.where(valid, gw2_z, 0.0), mask=m_w)


@_jit
def _rotamer_pairs_kernel(
    rot_xyz_ptr,
    rot_w_ptr,
    k1_ptr,
    k2_ptr,
    r1_ptr,
    r2_ptr,
    pw_ptr,
    atom_mask_ptr,
    atom_types_ptr,
    lj_radius_ptr,
    charges_ptr,
    water_valid_ptr,
    region_a_ptr,
    region_b_ptr,
    donors_ptr,
    donor_valid_ptr,
    acceptors_ptr,
    acc_valid_ptr,
    pair_path_id_ptr,
    bonded_paths_ptr,
    bonded_elec_paths_ptr,
    bonded_hb_fwd_ptr,
    bonded_hb_rev_ptr,
    lj_pack_ptr,
    lk_pack_ptr,
    elec_g_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    hb_g_ptr,
    out_ptr,
    B_MAX: tl.constexpr,
    H_MAX: tl.constexpr,
    P_MAX: tl.constexpr,
    B_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    W_PAD: tl.constexpr,
    N_TYPES: tl.constexpr,
    N_RES: tl.constexpr,
    HAS_BETA: tl.constexpr,
    MAX_DIS: tl.constexpr,
    WATER_DIST: tl.constexpr,
):
    p = tl.program_id(0)
    k1 = tl.load(k1_ptr + p)
    k2 = tl.load(k2_ptr + p)
    res1 = tl.load(r1_ptr + p)
    res2 = tl.load(r2_ptr + p)
    e0, e1, e2, e3, e4, e5, e6, e7, e8, _, _, _, _, _, _, _, _, _, _, _, _ = _eval_one_pair(
        k1,
        k2,
        res1,
        res2,
        rot_xyz_ptr,
        rot_xyz_ptr,
        rot_w_ptr,
        rot_w_ptr,
        atom_mask_ptr,
        atom_types_ptr,
        lj_radius_ptr,
        charges_ptr,
        water_valid_ptr,
        region_a_ptr,
        region_b_ptr,
        donors_ptr,
        donor_valid_ptr,
        acceptors_ptr,
        acc_valid_ptr,
        pair_path_id_ptr,
        bonded_paths_ptr,
        bonded_elec_paths_ptr,
        bonded_hb_fwd_ptr,
        bonded_hb_rev_ptr,
        lj_pack_ptr,
        lk_pack_ptr,
        elec_g_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        hb_g_ptr,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        B_MAX,
        H_MAX,
        P_MAX,
        B_PAD,
        H_PAD,
        W_PAD,
        N_TYPES,
        N_RES,
        HAS_BETA,
        MAX_DIS,
        WATER_DIST,
        False,
    )
    total = (
        tl.load(pw_ptr + 0) * e0
        + tl.load(pw_ptr + 1) * e1
        + tl.load(pw_ptr + 2) * e2
        + tl.load(pw_ptr + 3) * e3
        + tl.load(pw_ptr + 4) * e4
    )
    if HAS_BETA:
        total = (
            total
            + tl.load(pw_ptr + 5) * e5
            + tl.load(pw_ptr + 6) * e6
            + tl.load(pw_ptr + 7) * e7
            + tl.load(pw_ptr + 8) * e8
        )
    tl.store(out_ptr + p, total)


# ---------------------------------------------------------------------------
# JAX integration (custom_vjp + custom_vmap over jax_triton.triton_call)
# ---------------------------------------------------------------------------


def _triton_topo_arrays(topo: "BlockTopology") -> tuple[Array, ...]:
    lj_pack, lk_pack, elec_g, hb_pair, hb_polys, hb_g = packed_kernel_tables(topo.platform)
    return (
        topo.atom_mask.astype(jnp.uint8),
        topo.atom_types.astype(jnp.int32),
        topo.lj_radius.astype(jnp.float32),
        topo.charges.astype(jnp.float32),
        topo.water_valid.astype(jnp.uint8),
        topo.region_a.astype(jnp.uint8),
        topo.region_b.astype(jnp.uint8),
        topo.donors.astype(jnp.int32),
        topo.donor_valid.astype(jnp.uint8),
        topo.acceptors.astype(jnp.int32),
        topo.acc_valid.astype(jnp.uint8),
        topo.pair_path_id.astype(jnp.int32),
        topo.bonded_paths.astype(jnp.int32),
        topo.bonded_elec_paths.astype(jnp.int32),
        topo.bonded_hb_fwd.astype(jnp.uint8),
        topo.bonded_hb_rev.astype(jnp.uint8),
        lj_pack,
        lk_pack,
        elec_g,
        hb_pair,
        hb_polys,
        hb_g,
    )


def _kernel_meta(
    block_size: int,
    heavy_size: int,
    polar_size: int,
    n_types: int,
    n_res: int,
    has_beta: bool,
    max_dis: float,
    water_dist: float,
) -> dict[str, Any]:
    return {
        "B_MAX": block_size,
        "H_MAX": heavy_size,
        "P_MAX": polar_size,
        "B_PAD": max(16, _next_pow2(block_size)),
        "H_PAD": max(16, _next_pow2(heavy_size)),
        "W_PAD": max(8, _next_pow2(polar_size)),
        "N_TYPES": n_types,
        "N_RES": n_res,
        "HAS_BETA": has_beta,
        "MAX_DIS": float(max_dis),
        "WATER_DIST": float(water_dist),
    }


def _flat_batch_arg(arr: Array, batched: bool, bsz: int, n_pairs: int) -> Array:
    if not batched:
        return jnp.broadcast_to(arr, (bsz, *arr.shape)).reshape(bsz * n_pairs, *arr.shape[1:])
    return arr.reshape(bsz * n_pairs, *arr.shape[2:])


@cache
def _cached_triton_block_fn(
    block_size: int,
    heavy_size: int,
    polar_size: int,
    n_types: int,
    n_res: int,
    has_beta: bool,
    max_dis: float,
    water_dist: float,
) -> Callable[..., Array]:
    n_out = 9 if has_beta else 5
    meta = _kernel_meta(block_size, heavy_size, polar_size, n_types, n_res, has_beta, max_dis, water_dist)

    @jax.custom_batching.custom_vmap
    def _fwd_call(
        xyz1: Array,
        xyz2: Array,
        w1: Array,
        w2: Array,
        r1: Array,
        r2: Array,
        pair_valid: Array,
        *topo_args: Array,
    ) -> Array:
        assert _jt_mod is not None
        n_pairs = len(r1)
        return _jt_mod.triton_call(
            xyz1,
            xyz2,
            w1,
            w2,
            r1,
            r2,
            pair_valid.astype(jnp.uint8),
            *topo_args,
            kernel=_block_pair_fwd_kernel,
            out_shape=jax.ShapeDtypeStruct((n_pairs, n_out), jnp.float32),
            grid=(n_pairs,),
            num_warps=4,
            **meta,
        )

    @_fwd_call.def_vmap
    def _fwd_call_vmap(axis_size: int, in_batched: tuple[bool, ...], *args: Array) -> tuple[Array, bool]:
        xyz1, topo = args[0], args[7:]
        b_pair, b_topo = in_batched[:7], in_batched[7:]
        n_pairs = xyz1.shape[1] if b_pair[0] else xyz1.shape[0]
        if not any(b_topo):
            # Homogeneous PoseStack: flatten B*P into one fused Triton launch.
            flat_pair = tuple(_flat_batch_arg(a, b, axis_size, n_pairs) for a, b in zip(args[:7], b_pair, strict=True))
            out = _fwd_call(*flat_pair, *topo)
            return out.reshape(axis_size, n_pairs, n_out), True
        full_args = tuple(
            a if b else jnp.broadcast_to(a, (axis_size, *a.shape)) for a, b in zip(args, in_batched, strict=True)
        )
        return jax.lax.map(lambda xs: _fwd_call(*xs), full_args), True

    @jax.custom_batching.custom_vmap
    def _bwd_call(
        xyz1: Array,
        xyz2: Array,
        w1: Array,
        w2: Array,
        r1: Array,
        r2: Array,
        pair_valid: Array,
        cot: Array,
        *topo_args: Array,
    ) -> tuple[Array, Array, Array, Array]:
        assert _jt_mod is not None
        n_pairs = len(r1)
        return _jt_mod.triton_call(
            xyz1,
            xyz2,
            w1,
            w2,
            r1,
            r2,
            pair_valid.astype(jnp.uint8),
            cot.astype(jnp.float32),
            *topo_args,
            kernel=_block_pair_bwd_kernel,
            out_shape=(
                jax.ShapeDtypeStruct(xyz1.shape, jnp.float32),
                jax.ShapeDtypeStruct(xyz2.shape, jnp.float32),
                jax.ShapeDtypeStruct(w1.shape, jnp.float32),
                jax.ShapeDtypeStruct(w2.shape, jnp.float32),
            ),
            grid=(n_pairs,),
            num_warps=4,
            **meta,
        )

    @_bwd_call.def_vmap
    def _bwd_call_vmap(
        axis_size: int, in_batched: tuple[bool, ...], *args: Array
    ) -> tuple[tuple[Array, Array, Array, Array], tuple[bool, bool, bool, bool]]:
        xyz1, topo = args[0], args[8:]
        b_pair, b_topo = in_batched[:8], in_batched[8:]
        n_pairs = xyz1.shape[1] if b_pair[0] else xyz1.shape[0]
        if not any(b_topo):
            flat_pair = tuple(_flat_batch_arg(a, b, axis_size, n_pairs) for a, b in zip(args[:8], b_pair, strict=True))
            gx1, gx2, gw1, gw2 = _bwd_call(*flat_pair, *topo)
            return (
                (
                    gx1.reshape(axis_size, n_pairs, block_size, 3),
                    gx2.reshape(axis_size, n_pairs, block_size, 3),
                    gw1.reshape(axis_size, n_pairs, polar_size, 4, 3),
                    gw2.reshape(axis_size, n_pairs, polar_size, 4, 3),
                ),
                (True, True, True, True),
            )
        full_args = tuple(
            a if b else jnp.broadcast_to(a, (axis_size, *a.shape)) for a, b in zip(args, in_batched, strict=True)
        )
        return jax.lax.map(lambda xs: _bwd_call(*xs), full_args), (True, True, True, True)

    @partial(jax.custom_vjp, nondiff_argnums=())
    def _eval(
        xyz1: Array,
        xyz2: Array,
        w1: Array,
        w2: Array,
        r1: Array,
        r2: Array,
        pair_valid: Array,
        *topo_args: Array,
    ) -> Array:
        return _fwd_call(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_args)

    def _fwd(
        xyz1: Array,
        xyz2: Array,
        w1: Array,
        w2: Array,
        r1: Array,
        r2: Array,
        pair_valid: Array,
        *topo_args: Array,
    ) -> tuple[Array, tuple[Array, ...]]:
        y = _fwd_call(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_args)
        return y, (xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_args)

    def _bwd(res: tuple[Array, ...], cotangent: Array) -> tuple[Array | None, ...]:
        xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_args = res
        gx1, gx2, gw1, gw2 = _bwd_call(xyz1, xyz2, w1, w2, r1, r2, pair_valid, cotangent, *topo_args)
        return (gx1, gx2, gw1, gw2, None, None, None, *((None,) * len(topo_args)))

    _eval.defvjp(_fwd, _bwd)
    return _eval


def triton_score_block_pairs(
    topo: "BlockTopology",
    xyz1: Array,
    xyz2: Array,
    r1: Array,
    r2: Array,
    pair_valid: Array,
    *,
    w1: Array | None = None,
    w2: Array | None = None,
) -> Array:
    """Evaluate block-pair energies (+ analytic custom_vjp backward) via native Triton."""
    p_len = len(r1)
    w1_in = jnp.zeros((p_len, topo.polar_size, 4, 3), jnp.float32) if w1 is None else w1
    w2_in = jnp.zeros((p_len, topo.polar_size, 4, 3), jnp.float32) if w2 is None else w2
    fn = _cached_triton_block_fn(
        topo.block_size,
        topo.heavy_size,
        topo.polar_size,
        topo.radial.n_types,
        topo.n_res,
        topo.has_beta2016,
        topo.cutoff,
        topo.water_distance_val,
    )
    return fn(xyz1, xyz2, w1_in, w2_in, r1, r2, pair_valid, *_triton_topo_arrays(topo))


def triton_score_rotamer_pairs(
    topo: "BlockTopology",
    weights: Array,
    rot_xyz: Array,
    rot_waters: Array | None,
    k1: Array,
    k2: Array,
    r1: Array,
    r2: Array,
) -> Array:
    """Evaluate all rotamer pair jobs in one zero-gather Triton launch."""
    assert _jt_mod is not None
    n_jobs = len(k1)
    if n_jobs == 0:
        return jnp.zeros((0,), jnp.float32)
    pw = (jnp.concatenate((weights[:5], weights[10:14])) if topo.has_beta2016 else weights[:5]).astype(jnp.float32)
    rw = jnp.zeros((1, topo.polar_size, 4, 3), jnp.float32) if rot_waters is None else rot_waters
    meta = _kernel_meta(
        topo.block_size,
        topo.heavy_size,
        topo.polar_size,
        topo.radial.n_types,
        topo.n_res,
        topo.has_beta2016,
        topo.cutoff,
        topo.water_distance_val,
    )
    return _jt_mod.triton_call(
        rot_xyz,
        rw,
        k1.astype(jnp.int32),
        k2.astype(jnp.int32),
        r1.astype(jnp.int32),
        r2.astype(jnp.int32),
        pw,
        *_triton_topo_arrays(topo),
        kernel=_rotamer_pairs_kernel,
        out_shape=jax.ShapeDtypeStruct((n_jobs,), jnp.float32),
        grid=(n_jobs,),
        num_warps=4,
        **meta,
    )
