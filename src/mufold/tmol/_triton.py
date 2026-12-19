# ruff: noqa: ANN001, ANN202
"""Zero-toolchain native Triton GPU kernels (``@triton.jit`` + ``jax_triton``).

Compiles fused residue-block forward, analytic ``custom_vjp`` backward, and
zero-gather rotamer-pair kernels directly via Triton + ``jax_triton`` — no
C++/CUDA build tools, no deprecated ``jax.experimental.pallas.triton`` backend,
and full compatibility across Ampere (SM80), Ada (SM89), Hopper (SM90), and
Blackwell (SM100) GPUs.

Also provides ``packed_kernel_tables`` and ``pack_gpu_topo_buffers``, the shared
14-buffer packed GPU representation used by both Triton (CUDA) and MLX Metal.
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


class _DummyTL:
    """Fallback placeholder so module annotations load cleanly without triton."""

    constexpr = Any


def _load_triton() -> tuple[Any, Any, Any, Any]:
    try:
        return (
            importlib.import_module("triton"),
            importlib.import_module("triton.language"),
            importlib.import_module("triton.language.extra.libdevice"),
            importlib.import_module("jax_triton"),
        )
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
    """Pack canonical database LJ, LK, Elec, and HBond tables into flat float32 GPU buffers."""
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
        poly_rows = [
            jnp.concatenate((t["chebyshev"], t["range"], t["interval"], t["bound"]), axis=-1).reshape(-1, 17)
            for t in (_polynomial_table(hb_data["polynomials"][name]) for name in _HB_POLY_KEYS)
        ]
        hb_polys = jnp.stack(poly_rows, axis=0)
        hb_g = jnp.asarray([hb_data["globals"][k] for k in _HB_GLOBAL_KEYS], jnp.float32)
        return lj_pack, lk_pack, elec_g, hb_pair, hb_polys, hb_g


def pack_gpu_topo_buffers(topo: "BlockTopology") -> tuple[Array, ...]:
    """Pack topology + global tables into 14 flat buffers shared by Triton and Metal kernels."""
    lj_pack, lk_pack, elec_g, hb_pair, hb_polys, hb_g = packed_kernel_tables(topo.platform)
    atom_flags = (
        topo.atom_mask.astype(jnp.uint8)
        | (topo.region_a.astype(jnp.uint8) << 1)
        | (topo.region_b.astype(jnp.uint8) << 2)
    )
    atom_props = jnp.stack((topo.lj_radius.astype(jnp.float32), topo.charges.astype(jnp.float32)), axis=-1)
    donors = jnp.concatenate((topo.donors, topo.donor_valid.astype(jnp.int32)[..., None]), axis=-1)
    acceptors = jnp.concatenate((topo.acceptors, topo.acc_valid.astype(jnp.int32)[..., None]), axis=-1)
    bonded_paths_both = jnp.stack((topo.bonded_paths, topo.bonded_elec_paths), axis=-1)
    bonded_hb_both = jnp.stack((topo.bonded_hb_fwd.astype(jnp.uint8), topo.bonded_hb_rev.astype(jnp.uint8)), axis=-1)
    globals_f = jnp.concatenate(
        (elec_g, hb_g, jnp.asarray([topo.cutoff, topo.water_distance_val], jnp.float32)), axis=0
    )
    return (
        atom_flags,
        topo.atom_types.astype(jnp.int32),
        atom_props,
        topo.water_valid.astype(jnp.uint8),
        donors.astype(jnp.int32),
        acceptors.astype(jnp.int32),
        topo.pair_path_id.astype(jnp.int32),
        bonded_paths_both.astype(jnp.int32),
        bonded_hb_both,
        lj_pack,
        lk_pack,
        hb_pair,
        hb_polys,
        globals_f,
    )


# ---------------------------------------------------------------------------
# Triton scalar/tile physics helpers
# ---------------------------------------------------------------------------


@_jit
def _load3(ptr, idx, mask, ox, oy, oz):
    off = idx * 3
    return (
        tl.load(ptr + off + 0, mask=mask, other=ox),
        tl.load(ptr + off + 1, mask=mask, other=oy),
        tl.load(ptr + off + 2, mask=mask, other=oz),
    )


@_jit
def _store3(ptr, idx, x, y, z, mask):
    off = idx * 3
    tl.store(ptr + off + 0, x, mask=mask)
    tl.store(ptr + off + 1, y, mask=mask)
    tl.store(ptr + off + 2, z, mask=mask)


@_jit
def _hermite_vd(x, x0, p0, d0, x1, p1, d1):
    w = x1 - x0
    t = (x - x0) / w
    a, b = d0 * w, d1 * w
    c2 = -2.0 * a - b - 3.0 * p0 + 3.0 * p1
    c3 = a + b + 2.0 * p0 - 2.0 * p1
    return p0 + t * (a + t * (c2 + t * c3)), (a + t * (2.0 * c2 + 3.0 * t * c3)) / w


@_jit
def _to_zero_vd(x, x0, p0, d0, x1):
    w = x1 - x0
    t = (x - x0) / w
    a = d0 * w
    c2, c3 = -2.0 * a - 3.0 * p0, a + 2.0 * p0
    return p0 + t * (a + t * (c2 + t * c3)), (a + t * (2.0 * c2 + 3.0 * t * c3)) / w


@_jit
def _lj_tile(r, path, t12, mask, lj_pack_ptr, max_dis):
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
    r6 = (sr * sr * sr) * (sr * sr * sr)
    vdw_v = eps * (r6 * r6 - 2.0 * r6)
    vdw_d = 12.0 * eps * (r6 - r6 * r6) / safe
    far_val, far_d = _to_zero_vd(r, far, far_v, far_s, max_dis)

    val = tl.where(r > far, far_val, tl.where(r > linear, vdw_v, lin_v + lin_s * (r - linear)))
    dval = tl.where(r > far, far_d, tl.where(r > linear, vdw_d, lin_s))
    w = tl.where(path > 4, 1.0, tl.where(path == 4, 0.2, 0.0)) * tl.where(r < max_dis, 1.0, 0.0)
    below = r < sigma
    return (
        w * tl.where(below, -eps, val),
        w * tl.where(below, val + eps, 0.0),
        w * tl.where(below, 0.0, dval),
        w * tl.where(below, dval, 0.0),
    )


@_jit
def _lk_tile(r, path, tidx, mask, lk_pack_ptr, max_dis):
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
    f_start = max_dis - 1.5
    far_val, far_d = _to_zero_vd(r, f_start, f_val, f_slp, max_dis)
    cls_val, cls_d = _hermite_vd(r, c_start, plateau, 0.0, c_end, c_val, c_slp)

    val = tl.where(r > f_start, far_val, tl.where(r > c_end, direct, tl.where(r > c_start, cls_val, plateau)))
    dval = tl.where(r > f_start, far_d, tl.where(r > c_end, ddirect, tl.where(r > c_start, cls_d, 0.0)))
    w = tl.where(path > 4, 1.0, tl.where(path == 4, 0.2, 0.0)) * tl.where(r < max_dis, 1.0, 0.0) * heavy
    return w * val, w * dval


@_jit
def _elec_tile(r, qq, epath, globals_ptr):
    min_dis = tl.load(globals_ptr + 0)
    max_dis = tl.load(globals_ptr + 1)
    d_val = tl.load(globals_ptr + 2)
    d0_val = tl.load(globals_ptr + 3)
    s_val = tl.load(globals_ptr + 4)
    min_score = tl.load(globals_ptr + 5)
    low_score = tl.load(globals_ptr + 6)
    low_deriv = tl.load(globals_ptr + 7)
    high_score = tl.load(globals_ptr + 8)
    high_deriv = tl.load(globals_ptr + 9)
    cutoff_off = tl.load(globals_ptr + 10)

    low_start, low_end, high_start = min_dis - 0.25, min_dis + 0.25, max_dis - 1.0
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

    below = x < lo
    above = x > hi
    span = r1 - r0
    safe_span = tl.where(span > 0.0, span, 1.0)
    inv_span = tl.where(span > 0.0, 1.0 / safe_span, 0.0)
    clipped = tl.where(below, r0, tl.where(above, r1, x))
    sc = (2.0 * clipped - r0 - r1) * inv_span

    c1 = 0.0 * x
    c2 = 0.0 * x
    dc1 = 0.0 * x
    dc2 = 0.0 * x
    for i in tl.static_range(0, 10):
        k = 10 - i
        coeff = tl.load(hb_polys_ptr + base + k, mask=active, other=0.0)
        nc1 = 2.0 * sc * c1 - c2 + coeff
        ndc1 = 2.0 * c1 + 2.0 * sc * dc1 - dc2
        c2 = c1
        c1 = nc1
        dc2 = dc1
        dc1 = ndc1

    c0 = tl.load(hb_polys_ptr + base + 0, mask=active, other=0.0)
    val = sc * c1 - c2 + c0
    dval = (c1 + sc * dc1 - dc2) * (2.0 * inv_span)

    in_bounds = (~below) & (~above) & (span > 0.0)
    return tl.where(below, b0, tl.where(above, b1, val)), tl.where(in_bounds, dval, 0.0)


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
    un_s, vn_s = tl.where(un > 0.0, un, 1.0), tl.where(vn > 0.0, vn, 1.0)
    gux, guy, guz = _cross3(ux / un_s, uy / un_s, uz / un_s, nx, ny, nz)
    gvx, gvy, gvz = _cross3(vx / vn_s, vy / vn_s, vz / vn_s, nx, ny, nz)
    return ang, gux / un_s, guy / un_s, guz / un_s, -gvx / vn_s, -gvy / vn_s, -gvz / vn_s


@_jit
def _base_angle_vd(bx, by, bz, ax, ay, az, hx, hy, hz, hb_idx, active, hb_polys_ptr):
    ahx, ahy, ahz = hx - ax, hy - ay, hz - az
    bax, bay, baz = ax - bx, ay - by, az - bz
    ahn = tl.sqrt(ahx * ahx + ahy * ahy + ahz * ahz)
    ban = tl.sqrt(bax * bax + bay * bay + baz * baz)
    ahn_s = tl.where(ahn > 0.0, ahn, 1.0)
    ban_s = tl.where(ban > 0.0, ban, 1.0)
    cosv = (ahx * bax + ahy * bay + ahz * baz) / (ahn_s * ban_s)
    e, de = _hb_poly_vd(cosv, 2, hb_idx, active, hb_polys_ptr)
    inv_ab = de / (ahn_s * ban_s)
    c_ah = de * cosv / (ahn_s * ahn_s)
    c_ba = de * cosv / (ban_s * ban_s)
    gahx, gahy, gahz = inv_ab * bax - c_ah * ahx, inv_ab * bay - c_ah * ahy, inv_ab * baz - c_ah * ahz
    gbax, gbay, gbaz = inv_ab * ahx - c_ba * bax, inv_ab * ahy - c_ba * bay, inv_ab * ahz - c_ba * baz
    return e, -gbax, -gbay, -gbaz, gbax - gahx, gbay - gahy, gbaz - gahz, gahx, gahy, gahz


@_jit
def _sp2_chi_vd(b0x, b0y, b0z, bx, by, bz, ax, ay, az, hx, hy, hz, globals_ptr):
    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = hx - ax, hy - ay, hz - az
    wx, wy, wz = b0x - bx, b0y - by, b0z - bz
    ang, gux, guy, guz, gvx, gvy, gvz = _angle_vd(ux, uy, uz, vx, vy, vz)

    lx, ly, lz = _cross3(wx, wy, wz, ux, uy, uz)
    rx, ry, rz = _cross3(vx, vy, vz, ux, uy, uz)
    ln, rn = tl.sqrt(lx * lx + ly * ly + lz * lz), tl.sqrt(rx * rx + ry * ry + rz * rz)
    denom = ln * rn
    denom_s = tl.where(denom > 0.0, denom, 1.0)
    raw_cos = (lx * rx + ly * ry + lz * rz) / denom_s
    cosv = tl.minimum(tl.maximum(raw_cos, -1.0), 1.0)
    planar = cosv * cosv

    d, m, width = tl.load(globals_ptr + 13), tl.load(globals_ptr + 14), tl.load(globals_ptr + 15)
    pi = 3.141592653589793
    two_thirds_pi = pi * (2.0 / 3.0)

    inner = 0.5 * d * tl.cos(3.0 * (pi - ang)) + 0.5 * d - 0.5
    dinner = 1.5 * d * tl.sin(3.0 * (pi - ang))
    phase = pi - (two_thirds_pi - ang) / width
    rise, drise = tl.cos(phase), -tl.sin(phase) / width
    outer_f, outer_g = 0.5 * m * rise + 0.5 * m - 0.5, 0.5 * (m - d) * rise + 0.5 * (m - d) + d - 0.5

    hi, mid = ang > two_thirds_pi, ang >= pi * (2.0 / 3.0 - width)
    val = tl.where(
        hi,
        planar * inner + (1.0 - planar) * (d - 0.5),
        tl.where(mid, planar * outer_f + (1.0 - planar) * outer_g, m - 0.5),
    )
    d_planar = tl.where(hi, inner - (d - 0.5), tl.where(mid, outer_f - outer_g, 0.0))
    d_ang = tl.where(
        hi, planar * dinner, tl.where(mid, (planar * 0.5 * m + (1.0 - planar) * 0.5 * (m - d)) * drise, 0.0)
    )

    in_clip = (raw_cos > -1.0) & (raw_cos < 1.0) & (denom > 0.0)
    d_cos = tl.where(in_clip, d_planar * 2.0 * cosv, 0.0)
    inv_d = d_cos / denom_s
    ln2, rn2 = tl.where(ln > 0.0, ln * ln, 1.0), tl.where(rn > 0.0, rn * rn, 1.0)
    glx, gly, glz = (
        inv_d * rx - (d_cos * raw_cos / ln2) * lx,
        inv_d * ry - (d_cos * raw_cos / ln2) * ly,
        inv_d * rz - (d_cos * raw_cos / ln2) * lz,
    )
    grx, gry, grz = (
        inv_d * lx - (d_cos * raw_cos / rn2) * rx,
        inv_d * ly - (d_cos * raw_cos / rn2) * ry,
        inv_d * lz - (d_cos * raw_cos / rn2) * rz,
    )
    gwx, gwy, gwz = _cross3(ux, uy, uz, glx, gly, glz)
    gu1x, gu1y, gu1z = _cross3(glx, gly, glz, wx, wy, wz)
    gv1x, gv1y, gv1z = _cross3(ux, uy, uz, grx, gry, grz)
    gu2x, gu2y, gu2z = _cross3(grx, gry, grz, vx, vy, vz)
    gux_t, guy_t, guz_t = d_ang * gux + gu1x + gu2x, d_ang * guy + gu1y + gu2y, d_ang * guz + gu1z + gu2z
    gvx_t, gvy_t, gvz_t = d_ang * gvx + gv1x, d_ang * gvy + gv1y, d_ang * gvz + gv1z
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
    dir_slot: tl.constexpr,
    atom_flags_ptr,
    donors_ptr,
    acceptors_ptr,
    bonded_hb_both_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    globals_ptr,
    cot_hb,
    B_MAX: tl.constexpr,
    B_PAD: tl.constexpr,
    NEED_GRAD: tl.constexpr,
):
    di, ai = tl.arange(0, 8), tl.arange(0, 4)
    d_base, a_base = (rd * 8 + di) * 4, (ra * 4 + ai) * 5
    dh, dd, dt = tl.load(donors_ptr + d_base + 0), tl.load(donors_ptr + d_base + 1), tl.load(donors_ptr + d_base + 2)
    dv = tl.load(donors_ptr + d_base + 3) != 0
    aa, ab = tl.load(acceptors_ptr + a_base + 0), tl.load(acceptors_ptr + a_base + 1)
    ab0, at = tl.load(acceptors_ptr + a_base + 2), tl.load(acceptors_ptr + a_base + 3)
    av = tl.load(acceptors_ptr + a_base + 4) != 0

    hx, hy, hz = _load3(xyz_d_ptr, p_d * B_MAX + dh, dv, 2.0, 0.2, 0.1)
    dx, dy, dz = _load3(xyz_d_ptr, p_d * B_MAX + dd, dv, 3.0, 0.3, 0.2)
    ax, ay, az = _load3(xyz_a_ptr, p_a * B_MAX + aa, av, 0.0, 0.0, 0.0)
    bx, by, bz = _load3(xyz_a_ptr, p_a * B_MAX + ab, av, -1.0, 0.0, 0.0)
    b0x, b0y, b0z = _load3(xyz_a_ptr, p_a * B_MAX + ab0, av, -1.0, 1.0, 0.0)

    fh = tl.load(atom_flags_ptr + rd * B_MAX + dh, mask=dv, other=0)
    fa = tl.load(atom_flags_ptr + ra * B_MAX + aa, mask=av, other=0)
    regions = (((fh & 2) != 0)[:, None] & ((fa & 4) != 0)[None, :]) | (
        ((fh & 4) != 0)[:, None] & ((fa & 2) != 0)[None, :]
    )
    elig = tl.load(bonded_hb_both_ptr + ((pid * 8 + di[:, None]) * 4 + ai[None, :]) * 2 + dir_slot) != 0

    ha_x, ha_y, ha_z = hx[:, None] - ax[None, :], hy[:, None] - ay[None, :], hz[:, None] - az[None, :]
    max_ha = tl.load(globals_ptr + 11)
    active = dv[:, None] & av[None, :] & elig & regions & (ha_x * ha_x + ha_y * ha_y + ha_z * ha_z < max_ha * max_ha)

    d_x, d_y, d_z = (
        tl.where(active, dx[:, None], 3.0),
        tl.where(active, dy[:, None], 0.3),
        tl.where(active, dz[:, None], 0.2),
    )
    h_x, h_y, h_z = (
        tl.where(active, hx[:, None], 2.0),
        tl.where(active, hy[:, None], 0.2),
        tl.where(active, hz[:, None], 0.1),
    )
    a_x, a_y, a_z = (
        tl.where(active, ax[None, :], 0.0),
        tl.where(active, ay[None, :], 0.0),
        tl.where(active, az[None, :], 0.0),
    )
    b_x, b_y, b_z = (
        tl.where(active, bx[None, :], -1.0),
        tl.where(active, by[None, :], 0.0),
        tl.where(active, bz[None, :], 0.0),
    )
    b0_x, b0_y, b0_z = (
        tl.where(active, b0x[None, :], -1.0),
        tl.where(active, b0y[None, :], 1.0),
        tl.where(active, b0z[None, :], 0.0),
    )

    hb_idx = dt[:, None] * 14 + at[None, :]
    dw = tl.load(hb_pair_ptr + hb_idx * 3 + 0, mask=active, other=0.0)
    aw = tl.load(hb_pair_ptr + hb_idx * 3 + 1, mask=active, other=0.0)
    hyb = tl.load(hb_pair_ptr + hb_idx * 3 + 2, mask=active, other=0.0)

    ahx, ahy, ahz = a_x - h_x, a_y - h_y, a_z - h_z
    r_ah = tl.sqrt(ahx * ahx + ahy * ahy + ahz * ahz)
    e_ah, de_ah = _hb_poly_vd(r_ah, 0, hb_idx, active, hb_polys_ptr)

    ang_ahd, gux, guy, guz, gvx, gvy, gvz = _angle_vd(ahx, ahy, ahz, d_x - h_x, d_y - h_y, d_z - h_z)
    e_ahd, de_ahd = _hb_poly_vd(ang_ahd, 1, hb_idx, active, hb_polys_ptr)

    is_ring, is_sp3, is_sp2 = hyb == 3.0, hyb == 2.0, hyb == 1.0
    e_p, pbx, pby, pbz, pax, pay, paz, phx, phy, phz = _base_angle_vd(
        tl.where(is_ring, 0.5 * (b_x + b0_x), b_x),
        tl.where(is_ring, 0.5 * (b_y + b0_y), b_y),
        tl.where(is_ring, 0.5 * (b_z + b0_z), b_z),
        a_x,
        a_y,
        a_z,
        h_x,
        h_y,
        h_z,
        hb_idx,
        active,
        hb_polys_ptr,
    )
    e_s, sbx, sby, sbz, sax, say, saz, shx, shy, shz = _base_angle_vd(
        b0_x, b0_y, b0_z, a_x, a_y, a_z, h_x, h_y, h_z, hb_idx, active & is_sp3, hb_polys_ptr
    )
    fade = tl.load(globals_ptr + 12)
    pf, sf = e_p * fade, e_s * fade
    mx = tl.maximum(pf, sf)
    e_bah = tl.where(is_sp3, (mx + tl.log(tl.exp(pf - mx) + tl.exp(sf - mx))) / fade, e_p)

    e_chi, c0x, c0y, c0z, cbx, cby, cbz, cax, cay, caz, chx, chy, chz = _sp2_chi_vd(
        tl.where(is_sp2, b0_x, b_x + 0.3),
        tl.where(is_sp2, b0_y, b_y + 0.7),
        tl.where(is_sp2, b0_z, b_z + 0.2),
        b_x,
        b_y,
        b_z,
        a_x,
        a_y,
        a_z,
        h_x,
        h_y,
        h_z,
        globals_ptr,
    )
    raw_e = (e_ah + e_ahd + e_bah + tl.where(is_sp2, e_chi, 0.0)) * (dw * aw)
    smooth_e = tl.where(raw_e > 0.1, 0.0, tl.where(raw_e > -0.1, -0.025 + 0.5 * raw_e - 2.5 * raw_e * raw_e, raw_e))
    total_e = tl.sum(tl.where(active, smooth_e, 0.0))

    z_pad = tl.zeros((B_PAD,), dtype=tl.float32)
    if not NEED_GRAD:
        return total_e, z_pad, z_pad, z_pad, z_pad, z_pad, z_pad

    dsmooth = tl.where(raw_e > 0.1, 0.0, tl.where(raw_e > -0.1, 0.5 - 5.0 * raw_e, 1.0))
    w_tot = tl.where(active, cot_hb * dsmooth * dw * aw, 0.0)
    f_ah = de_ah / tl.where(r_ah > 0.0, r_ah, 1.0)
    wp = tl.where(is_sp3, 1.0 / (1.0 + tl.exp(sf - pf)), 1.0)
    ws = tl.where(is_sp3, 1.0 - wp, 0.0)
    ring_s = tl.where(is_ring, 0.5, 1.0)

    g_dx, g_dy, g_dz = de_ahd * gvx, de_ahd * gvy, de_ahd * gvz
    g_ax = f_ah * ahx + de_ahd * gux + wp * pax + ws * sax + tl.where(is_sp2, cax, 0.0)
    g_ay = f_ah * ahy + de_ahd * guy + wp * pay + ws * say + tl.where(is_sp2, cay, 0.0)
    g_az = f_ah * ahz + de_ahd * guz + wp * paz + ws * saz + tl.where(is_sp2, caz, 0.0)
    g_hx = -f_ah * ahx - de_ahd * (gux + gvx) + wp * phx + ws * shx + tl.where(is_sp2, chx, 0.0)
    g_hy = -f_ah * ahy - de_ahd * (guy + gvy) + wp * phy + ws * shy + tl.where(is_sp2, chy, 0.0)
    g_hz = -f_ah * ahz - de_ahd * (guz + gvz) + wp * phz + ws * shz + tl.where(is_sp2, chz, 0.0)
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
    md_d, md_h = (idx[:, None] == dd[None, :]) & dv[None, :], (idx[:, None] == dh[None, :]) & dv[None, :]
    ma_a = (idx[:, None] == aa[None, :]) & av[None, :]
    ma_b = (idx[:, None] == ab[None, :]) & av[None, :]
    ma_0 = (idx[:, None] == ab0[None, :]) & av[None, :]
    return (
        total_e,
        tl.sum(tl.where(md_d, fd_x[None, :], 0.0) + tl.where(md_h, fh_x[None, :], 0.0), axis=1),
        tl.sum(tl.where(md_d, fd_y[None, :], 0.0) + tl.where(md_h, fh_y[None, :], 0.0), axis=1),
        tl.sum(tl.where(md_d, fd_z[None, :], 0.0) + tl.where(md_h, fh_z[None, :], 0.0), axis=1),
        tl.sum(
            tl.where(ma_a, fa_x[None, :], 0.0)
            + tl.where(ma_b, fb_x[None, :], 0.0)
            + tl.where(ma_0, f0_x[None, :], 0.0),
            axis=1,
        ),
        tl.sum(
            tl.where(ma_a, fa_y[None, :], 0.0)
            + tl.where(ma_b, fb_y[None, :], 0.0)
            + tl.where(ma_0, f0_y[None, :], 0.0),
            axis=1,
        ),
        tl.sum(
            tl.where(ma_a, fa_z[None, :], 0.0)
            + tl.where(ma_b, fb_z[None, :], 0.0)
            + tl.where(ma_0, f0_z[None, :], 0.0),
            axis=1,
        ),
    )


@_jit
def _lk_ball_dir_tile(
    fp,
    fh,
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
    max_dis,
    c_iso,
    c_ball,
    W_PAD: tl.constexpr,
    H_PAD: tl.constexpr,
    N_TYPES: tl.constexpr,
    NEED_GRAD: tl.constexpr,
):
    """Evaluate one directed [W_PAD, H_PAD] LKBall polar-vs-heavy tile (vectorized over 4 waters)."""
    reg = (((fp & 2) != 0)[:, None] & ((fh & 4) != 0)[None, :]) | (((fp & 4) != 0)[:, None] & ((fh & 2) != 0)[None, :])
    m_wh = ((fp & 1) != 0)[:, None] & ((fh & 1) != 0)[None, :] & reg & self_mask & has_w_p[:, None]
    dx, dy, dz = x_p[:, None] - x_h[None, :], y_p[:, None] - y_h[None, :], z_p[:, None] - z_h[None, :]
    r2 = dx * dx + dy * dy + dz * dz
    act = m_wh & (p_wh > 3) & (r2 < max_dis * max_dis)
    r = tl.sqrt(tl.where(act, r2, 1.0))
    iso, diso = _lk_tile(r, p_wh, t_p[:, None] * N_TYPES + t_h[None, :], act, lk_pack_ptr, max_dis)
    iso, diso = tl.where(act, iso, 0.0), tl.where(act, diso, 0.0)

    low = tl.maximum((1.4 + rad_h[None, :]) * (1.4 + rad_h[None, :]) - 3.709, 0.0)
    dwx, dwy, dwz = (
        wx_p[:, None, :] - x_h[None, :, None],
        wy_p[:, None, :] - y_h[None, :, None],
        wz_p[:, None, :] - z_h[None, :, None],
    )
    e_s = low[:, :, None] - (dwx * dwx + dwy * dwy + dwz * dwz)
    t_s = tl.where(wv_p[:, None, :], tl.exp(tl.minimum(e_s, 0.0)), 0.0)
    exp_sum = tl.sum(t_s, axis=2)

    exp_m3709 = 0.024502059216629258
    clip = tl.minimum(tl.maximum(exp_sum, exp_m3709), 1.0)
    q_f = -tl.log(clip) / 3.709
    one_m_q2 = 1.0 - q_f * q_f
    frac = one_m_q2 * one_m_q2
    e_iso, e_ball = tl.sum(iso), tl.sum(iso * frac)

    z_w, z_h, z_w4 = (
        tl.zeros((W_PAD,), dtype=tl.float32),
        tl.zeros((H_PAD,), dtype=tl.float32),
        tl.zeros((W_PAD, 4), dtype=tl.float32),
    )
    if not NEED_GRAD:
        return e_iso, e_ball, z_w, z_w, z_w, z_h, z_h, z_h, z_w4, z_w4, z_w4

    c_xy = (c_iso + c_ball * frac) * diso * tl.where(act & (r > 0.0), 1.0 / r, 0.0)
    gpx, gpy, gpz = tl.sum(c_xy * dx, axis=1), tl.sum(c_xy * dy, axis=1), tl.sum(c_xy * dz, axis=1)
    ghx, ghy, ghz = -tl.sum(c_xy * dx, axis=0), -tl.sum(c_xy * dy, axis=0), -tl.sum(c_xy * dz, axis=0)
    slope = tl.where((exp_sum > exp_m3709) & (exp_sum < 1.0), 4.0 * q_f * one_m_q2 / (3.709 * clip), 0.0)
    ds = tl.where(
        wv_p[:, None, :] & (e_s < 0.0), -2.0 * tl.where(act, c_ball * iso * slope, 0.0)[:, :, None] * t_s, 0.0
    )
    fx, fy, fz = ds * dwx, ds * dwy, ds * dwz
    return (
        e_iso,
        e_ball,
        gpx,
        gpy,
        gpz,
        ghx - tl.sum(tl.sum(fx, axis=2), axis=0),
        ghy - tl.sum(tl.sum(fy, axis=2), axis=0),
        ghz - tl.sum(tl.sum(fz, axis=2), axis=0),
        tl.sum(fx, axis=1),
        tl.sum(fy, axis=1),
        tl.sum(fz, axis=1),
    )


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
    atom_flags_ptr,
    atom_types_ptr,
    atom_props_ptr,
    water_valid_ptr,
    donors_ptr,
    acceptors_ptr,
    pair_path_id_ptr,
    bonded_paths_both_ptr,
    bonded_hb_both_ptr,
    lj_pack_ptr,
    lk_pack_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    globals_ptr,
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
    NEED_GRAD: tl.constexpr,
):
    """Single-CTA tile evaluator shared by fwd, bwd, and rotamer-pair Triton kernels."""
    max_dis, water_dist = tl.load(globals_ptr + 16), tl.load(globals_ptr + 17)
    i = tl.arange(0, B_PAD)
    m_i = i < B_MAX
    r1_off, r2_off = res1 * B_MAX + i, res2 * B_MAX + i
    f1 = tl.load(atom_flags_ptr + r1_off, mask=m_i, other=0)
    f2 = tl.load(atom_flags_ptr + r2_off, mask=m_i, other=0)
    am1, am2 = (f1 & 1) != 0, (f2 & 1) != 0

    x1, y1, z1 = _load3(xyz1_ptr, p1 * B_MAX + i, am1, 0.0, 0.0, 0.0)
    x2, y2, z2 = _load3(xyz2_ptr, p2 * B_MAX + i, am2, 0.0, 0.0, 0.0)
    t1 = tl.load(atom_types_ptr + r1_off, mask=am1, other=0)
    t2 = tl.load(atom_types_ptr + r2_off, mask=am2, other=0)
    q1 = tl.load(atom_props_ptr + r1_off * 2 + 1, mask=am1, other=0.0)
    q2 = tl.load(atom_props_ptr + r2_off * 2 + 1, mask=am2, other=0.0)

    is_self = res1 == res2
    pid = tl.load(pair_path_id_ptr + res1 * N_RES + res2)
    i2d, j2d = i[:, None], i[None, :]
    regions = (((f1 & 2) != 0)[:, None] & ((f2 & 4) != 0)[None, :]) | (
        ((f1 & 4) != 0)[:, None] & ((f2 & 2) != 0)[None, :]
    )
    base_mask = am1[:, None] & am2[None, :] & regions & tl.where(is_self, i2d < j2d, True)

    has_pid = pid > 0
    bp_off = ((pid * B_MAX + i2d) * B_MAX + j2d) * 2
    path = tl.where(has_pid, tl.load(bonded_paths_both_ptr + bp_off + 0, mask=base_mask & has_pid, other=5), 5)
    epath = tl.where(has_pid, tl.load(bonded_paths_both_ptr + bp_off + 1, mask=base_mask & has_pid, other=5), 5)

    nb_active = base_mask & ((path >= 4) | (epath >= 4))
    dx, dy, dz = x1[:, None] - x2[None, :], y1[:, None] - y2[None, :], z1[:, None] - z2[None, :]
    r = tl.sqrt(tl.where(nb_active, dx * dx + dy * dy + dz * dz, 1.0))

    t12, t21 = t1[:, None] * N_TYPES + t2[None, :], t2[None, :] * N_TYPES + t1[:, None]
    atr, rep, datr, drep = _lj_tile(r, path, t12, nb_active, lj_pack_ptr, max_dis)
    el, del_dr = _elec_tile(r, q1[:, None] * q2[None, :], epath, globals_ptr)
    hh_mask = base_mask & (i2d < H_MAX) & (j2d < H_MAX) & (path >= 4)
    iso12, diso12 = _lk_tile(r, path, t12, hh_mask, lk_pack_ptr, max_dis)
    iso21, diso21 = _lk_tile(r, path, t21, hh_mask, lk_pack_ptr, max_dis)

    e_atr = tl.sum(tl.where(nb_active, atr, 0.0))
    e_rep = tl.sum(tl.where(nb_active, rep, 0.0))
    e_sol = tl.sum(tl.where(hh_mask, iso12 + iso21, 0.0))
    e_el = tl.sum(tl.where(nb_active, el, 0.0))

    gx1 = gy1 = gz1 = gx2 = gy2 = gz2 = tl.zeros((B_PAD,), dtype=tl.float32)
    if NEED_GRAD:
        f_nb = (
            c0 * tl.where(nb_active, datr, 0.0)
            + c1 * tl.where(nb_active, drep, 0.0)
            + c2 * tl.where(hh_mask, diso12 + diso21, 0.0)
            + c3 * tl.where(nb_active, del_dr, 0.0)
        )
        coeff_nb = f_nb * tl.where(nb_active & (r > 0.0), 1.0 / r, 0.0)
        fx_ij, fy_ij, fz_ij = coeff_nb * dx, coeff_nb * dy, coeff_nb * dz
        gx1, gy1, gz1 = tl.sum(fx_ij, axis=1), tl.sum(fy_ij, axis=1), tl.sum(fz_ij, axis=1)
        gx2, gy2, gz2 = -tl.sum(fx_ij, axis=0), -tl.sum(fy_ij, axis=0), -tl.sum(fz_ij, axis=0)

    hb_f, gd1x, gd1y, gd1z, ga2x, ga2y, ga2z = _hbond_dir_tile(
        xyz1_ptr,
        xyz2_ptr,
        p1,
        p2,
        res1,
        res2,
        pid,
        0,
        atom_flags_ptr,
        donors_ptr,
        acceptors_ptr,
        bonded_hb_both_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        globals_ptr,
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
        1,
        atom_flags_ptr,
        donors_ptr,
        acceptors_ptr,
        bonded_hb_both_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        globals_ptr,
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

    z_w4, z0 = tl.zeros((W_PAD, 4), dtype=tl.float32), 0.0 * e_atr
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

    wi, hi, s4 = tl.arange(0, W_PAD), tl.arange(0, H_PAD), tl.arange(0, 4)
    m_w, m_h = wi < P_MAX, hi < H_MAX
    f1_w = tl.load(atom_flags_ptr + res1 * B_MAX + wi, mask=m_w, other=0)
    f2_w = tl.load(atom_flags_ptr + res2 * B_MAX + wi, mask=m_w, other=0)
    f1_h = tl.load(atom_flags_ptr + res1 * B_MAX + hi, mask=m_h, other=0)
    f2_h = tl.load(atom_flags_ptr + res2 * B_MAX + hi, mask=m_h, other=0)
    am1_w, am2_w, am1_h, am2_h = (f1_w & 1) != 0, (f2_w & 1) != 0, (f1_h & 1) != 0, (f2_h & 1) != 0

    x1_h, y1_h, z1_h = _load3(xyz1_ptr, p1 * B_MAX + hi, am1_h, 0.0, 0.0, 0.0)
    x2_h, y2_h, z2_h = _load3(xyz2_ptr, p2 * B_MAX + hi, am2_h, 0.0, 0.0, 0.0)
    t1_h = tl.load(atom_types_ptr + res1 * B_MAX + hi, mask=am1_h, other=0)
    t2_h = tl.load(atom_types_ptr + res2 * B_MAX + hi, mask=am2_h, other=0)
    rad1_h = tl.load(atom_props_ptr + (res1 * B_MAX + hi) * 2 + 0, mask=am1_h, other=0.0)
    rad2_h = tl.load(atom_props_ptr + (res2 * B_MAX + hi) * 2 + 0, mask=am2_h, other=0.0)

    x1_w, y1_w, z1_w = _load3(xyz1_ptr, p1 * B_MAX + wi, am1_w, 0.0, 0.0, 0.0)
    x2_w, y2_w, z2_w = _load3(xyz2_ptr, p2 * B_MAX + wi, am2_w, 0.0, 0.0, 0.0)
    t1_w = tl.load(atom_types_ptr + res1 * B_MAX + wi, mask=am1_w, other=0)
    t2_w = tl.load(atom_types_ptr + res2 * B_MAX + wi, mask=am2_w, other=0)

    wv1 = tl.load(water_valid_ptr + (res1 * P_MAX + wi[:, None]) * 4 + s4[None, :], mask=am1_w[:, None], other=0) != 0
    wv2 = tl.load(water_valid_ptr + (res2 * P_MAX + wi[:, None]) * 4 + s4[None, :], mask=am2_w[:, None], other=0) != 0
    w1x, w1y, w1z = _load3(w1_ptr, (p1 * P_MAX + wi[:, None]) * 4 + s4[None, :], wv1, 0.0, 0.0, 0.0)
    w2x, w2y, w2z = _load3(w2_ptr, (p2 * P_MAX + wi[:, None]) * 4 + s4[None, :], wv2, 0.0, 0.0, 0.0)
    has_w1 = tl.sum(tl.where(wv1, 1, 0), axis=1) > 0
    has_w2 = tl.sum(tl.where(wv2, 1, 0), axis=1) > 0

    p_wh1 = tl.where(
        has_pid,
        tl.load(
            bonded_paths_both_ptr + ((pid * B_MAX + wi[:, None]) * B_MAX + hi[None, :]) * 2,
            mask=am1_w[:, None] & am2_h[None, :] & has_pid,
            other=5,
        ),
        5,
    )
    e_iso1, e_ball1, g1w_x, g1w_y, g1w_z, g2h_x, g2h_y, g2h_z, gw1_x, gw1_y, gw1_z = _lk_ball_dir_tile(
        f1_w,
        f2_h,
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
        tl.where(is_self, wi[:, None] < hi[None, :], True),
        lk_pack_ptr,
        max_dis,
        c5,
        c6,
        W_PAD,
        H_PAD,
        N_TYPES,
        NEED_GRAD,
    )
    p_wh2 = tl.where(
        has_pid,
        tl.load(
            bonded_paths_both_ptr + ((pid * B_MAX + hi[None, :]) * B_MAX + wi[:, None]) * 2,
            mask=am2_w[:, None] & am1_h[None, :] & has_pid,
            other=5,
        ),
        5,
    )
    e_iso2, e_ball2, g2w_x, g2w_y, g2w_z, g1h_x, g1h_y, g1h_z, gw2_x, gw2_y, gw2_z = _lk_ball_dir_tile(
        f2_w,
        f1_h,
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
        tl.where(is_self, hi[None, :] < wi[:, None], True),
        lk_pack_ptr,
        max_dis,
        c5,
        c6,
        W_PAD,
        H_PAD,
        N_TYPES,
        NEED_GRAD,
    )

    reg_pp = (((f1_w & 2) != 0)[:, None] & ((f2_w & 4) != 0)[None, :]) | (
        ((f1_w & 4) != 0)[:, None] & ((f2_w & 2) != 0)[None, :]
    )
    m_pp = (
        am1_w[:, None]
        & am2_w[None, :]
        & reg_pp
        & tl.where(is_self, wi[:, None] < wi[None, :], True)
        & has_w1[:, None]
        & has_w2[None, :]
    )
    p_pp = tl.where(
        has_pid,
        tl.load(
            bonded_paths_both_ptr + ((pid * B_MAX + wi[:, None]) * B_MAX + wi[None, :]) * 2,
            mask=m_pp & has_pid,
            other=5,
        ),
        5,
    )
    dx_p, dy_p, dz_p = x1_w[:, None] - x2_w[None, :], y1_w[:, None] - y2_w[None, :], z1_w[:, None] - z2_w[None, :]
    r2_p = dx_p * dx_p + dy_p * dy_p + dz_p * dz_p
    act_pp = m_pp & (p_pp > 3) & (r2_p < max_dis * max_dis)
    r_p = tl.sqrt(tl.where(act_pp, r2_p, 1.0))
    iso_pp1, diso_pp1 = _lk_tile(r_p, p_pp, t1_w[:, None] * N_TYPES + t2_w[None, :], act_pp, lk_pack_ptr, max_dis)
    iso_pp2, diso_pp2 = _lk_tile(r_p, p_pp, t2_w[None, :] * N_TYPES + t1_w[:, None], act_pp, lk_pack_ptr, max_dis)
    iso_pp, diso_pp = tl.where(act_pp, iso_pp1 + iso_pp2, 0.0), tl.where(act_pp, diso_pp1 + diso_pp2, 0.0)

    exp_sum_b = tl.zeros((W_PAD, W_PAD), dtype=tl.float32)
    for s1 in tl.static_range(4):
        wv1_s1 = tl.load(water_valid_ptr + (res1 * P_MAX + wi) * 4 + s1, mask=am1_w, other=0) != 0
        w1x_s1, w1y_s1, w1z_s1 = _load3(w1_ptr, (p1 * P_MAX + wi) * 4 + s1, wv1_s1, 0.0, 0.0, 0.0)
        dwx, dwy, dwz = (
            w1x_s1[:, None, None] - w2x[None, :, :],
            w1y_s1[:, None, None] - w2y[None, :, :],
            w1z_s1[:, None, None] - w2z[None, :, :],
        )
        e_b = 0.5 - (dwx * dwx + dwy * dwy + dwz * dwz)
        exp_sum_b = exp_sum_b + tl.sum(
            tl.where(wv1_s1[:, None, None] & wv2[None, :, :], tl.exp(tl.minimum(e_b, 0.0)), 0.0), axis=2
        )

    exp_m26 = 0.07427357821433388
    clip_b = tl.minimum(tl.maximum(exp_sum_b, exp_m26), 1.0)
    q_b = -tl.log(clip_b) / 2.6
    one_m_qb2 = 1.0 - q_b * q_b
    overlap = one_m_qb2 * one_m_qb2
    u_raw = (r2_p - (8.0 / 3.0) * (water_dist * water_dist)) / 7.28
    u = tl.minimum(tl.maximum(u_raw, -1.0), 1.0)
    one_m_u2 = 1.0 - u * u
    geom = one_m_u2 * one_m_u2
    bridge = overlap * geom

    e_lk_iso, e_lk_ball = e_iso1 + e_iso2, e_ball1 + e_ball2
    e_lk_br, e_lk_bru = tl.sum(tl.where(act_pp, iso_pp * bridge, 0.0)), tl.sum(tl.where(act_pp, bridge, 0.0))

    if NEED_GRAD:
        dgeom_dr = tl.where((u_raw > -1.0) & (u_raw < 1.0), -4.0 * u * one_m_u2 * (2.0 * r_p / 7.28), 0.0)
        w_br_tot = tl.where(act_pp, c7 * iso_pp + c8, 0.0)
        cb_xy = tl.where(act_pp, c7 * bridge * diso_pp + w_br_tot * overlap * dgeom_dr, 0.0) * tl.where(
            act_pp & (r_p > 0.0), 1.0 / r_p, 0.0
        )
        g1w_x, g1w_y, g1w_z = (
            g1w_x + tl.sum(cb_xy * dx_p, axis=1),
            g1w_y + tl.sum(cb_xy * dy_p, axis=1),
            g1w_z + tl.sum(cb_xy * dz_p, axis=1),
        )
        g2w_x, g2w_y, g2w_z = (
            g2w_x - tl.sum(cb_xy * dx_p, axis=0),
            g2w_y - tl.sum(cb_xy * dy_p, axis=0),
            g2w_z - tl.sum(cb_xy * dz_p, axis=0),
        )

        w_ov = (
            w_br_tot
            * geom
            * tl.where((exp_sum_b > exp_m26) & (exp_sum_b < 1.0), 4.0 * q_b * one_m_qb2 / (2.6 * clip_b), 0.0)
        )
        for s1 in tl.static_range(4):
            wv1_s1 = tl.load(water_valid_ptr + (res1 * P_MAX + wi) * 4 + s1, mask=am1_w, other=0) != 0
            w1x_s1, w1y_s1, w1z_s1 = _load3(w1_ptr, (p1 * P_MAX + wi) * 4 + s1, wv1_s1, 0.0, 0.0, 0.0)
            dwx, dwy, dwz = (
                w1x_s1[:, None, None] - w2x[None, :, :],
                w1y_s1[:, None, None] - w2y[None, :, :],
                w1z_s1[:, None, None] - w2z[None, :, :],
            )
            e_b = 0.5 - (dwx * dwx + dwy * dwy + dwz * dwz)
            ds = tl.where(
                (wv1_s1[:, None, None] & wv2[None, :, :]) & (e_b < 0.0),
                -2.0 * w_ov[:, :, None] * tl.exp(tl.minimum(e_b, 0.0)),
                0.0,
            )
            fx, fy, fz = ds * dwx, ds * dwy, ds * dwz
            m_s1 = s4[None, :] == s1
            gw1_x = gw1_x + tl.where(m_s1, tl.sum(tl.sum(fx, axis=2), axis=1)[:, None], 0.0)
            gw1_y = gw1_y + tl.where(m_s1, tl.sum(tl.sum(fy, axis=2), axis=1)[:, None], 0.0)
            gw1_z = gw1_z + tl.where(m_s1, tl.sum(tl.sum(fz, axis=2), axis=1)[:, None], 0.0)
            gw2_x, gw2_y, gw2_z = gw2_x - tl.sum(fx, axis=0), gw2_y - tl.sum(fy, axis=0), gw2_z - tl.sum(fz, axis=0)

        mw_b, mh_b = i[:, None] == wi[None, :], i[:, None] == hi[None, :]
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
    atom_flags_ptr,
    atom_types_ptr,
    atom_props_ptr,
    water_valid_ptr,
    donors_ptr,
    acceptors_ptr,
    pair_path_id_ptr,
    bonded_paths_both_ptr,
    bonded_hb_both_ptr,
    lj_pack_ptr,
    lk_pack_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    globals_ptr,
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
):
    p = tl.program_id(0)
    valid = tl.load(pair_valid_ptr + p) != 0
    e0, e1, e2, e3, e4, e5, e6, e7, e8, _, _, _, _, _, _, _, _, _, _, _, _ = _eval_one_pair(
        p,
        p,
        tl.load(r1_ptr + p),
        tl.load(r2_ptr + p),
        xyz1_ptr,
        xyz2_ptr,
        w1_ptr,
        w2_ptr,
        atom_flags_ptr,
        atom_types_ptr,
        atom_props_ptr,
        water_valid_ptr,
        donors_ptr,
        acceptors_ptr,
        pair_path_id_ptr,
        bonded_paths_both_ptr,
        bonded_hb_both_ptr,
        lj_pack_ptr,
        lk_pack_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        globals_ptr,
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
        False,
    )
    base = p * (9 if HAS_BETA else 5)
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
    atom_flags_ptr,
    atom_types_ptr,
    atom_props_ptr,
    water_valid_ptr,
    donors_ptr,
    acceptors_ptr,
    pair_path_id_ptr,
    bonded_paths_both_ptr,
    bonded_hb_both_ptr,
    lj_pack_ptr,
    lk_pack_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    globals_ptr,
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
):
    p = tl.program_id(0)
    valid = tl.load(pair_valid_ptr + p) != 0
    cb = p * (9 if HAS_BETA else 5)
    c0, c1, c2 = (
        tl.where(valid, tl.load(cot_ptr + cb + 0), 0.0),
        tl.where(valid, tl.load(cot_ptr + cb + 1), 0.0),
        tl.where(valid, tl.load(cot_ptr + cb + 2), 0.0),
    )
    c3, c4 = tl.where(valid, tl.load(cot_ptr + cb + 3), 0.0), tl.where(valid, tl.load(cot_ptr + cb + 4), 0.0)
    c5 = tl.where(valid, tl.load(cot_ptr + cb + 5), 0.0) if HAS_BETA else 0.0
    c6 = tl.where(valid, tl.load(cot_ptr + cb + 6), 0.0) if HAS_BETA else 0.0
    c7 = tl.where(valid, tl.load(cot_ptr + cb + 7), 0.0) if HAS_BETA else 0.0
    c8 = tl.where(valid, tl.load(cot_ptr + cb + 8), 0.0) if HAS_BETA else 0.0

    _, _, _, _, _, _, _, _, _, gx1, gy1, gz1, gx2, gy2, gz2, gw1_x, gw1_y, gw1_z, gw2_x, gw2_y, gw2_z = _eval_one_pair(
        p,
        p,
        tl.load(r1_ptr + p),
        tl.load(r2_ptr + p),
        xyz1_ptr,
        xyz2_ptr,
        w1_ptr,
        w2_ptr,
        atom_flags_ptr,
        atom_types_ptr,
        atom_props_ptr,
        water_valid_ptr,
        donors_ptr,
        acceptors_ptr,
        pair_path_id_ptr,
        bonded_paths_both_ptr,
        bonded_hb_both_ptr,
        lj_pack_ptr,
        lk_pack_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        globals_ptr,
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
        True,
    )
    i = tl.arange(0, B_PAD)
    m_i = i < B_MAX
    _store3(
        gx1_ptr, p * B_MAX + i, tl.where(valid, gx1, 0.0), tl.where(valid, gy1, 0.0), tl.where(valid, gz1, 0.0), m_i
    )
    _store3(
        gx2_ptr, p * B_MAX + i, tl.where(valid, gx2, 0.0), tl.where(valid, gy2, 0.0), tl.where(valid, gz2, 0.0), m_i
    )
    wi, s4 = tl.arange(0, W_PAD), tl.arange(0, 4)
    m_w = wi[:, None] < P_MAX
    w_idx = (p * P_MAX + wi[:, None]) * 4 + s4[None, :]
    _store3(gw1_ptr, w_idx, tl.where(valid, gw1_x, 0.0), tl.where(valid, gw1_y, 0.0), tl.where(valid, gw1_z, 0.0), m_w)
    _store3(gw2_ptr, w_idx, tl.where(valid, gw2_x, 0.0), tl.where(valid, gw2_y, 0.0), tl.where(valid, gw2_z, 0.0), m_w)


@_jit
def _rotamer_pairs_kernel(
    rot_xyz_ptr,
    rot_w_ptr,
    k1_ptr,
    k2_ptr,
    r1_ptr,
    r2_ptr,
    pw_ptr,
    atom_flags_ptr,
    atom_types_ptr,
    atom_props_ptr,
    water_valid_ptr,
    donors_ptr,
    acceptors_ptr,
    pair_path_id_ptr,
    bonded_paths_both_ptr,
    bonded_hb_both_ptr,
    lj_pack_ptr,
    lk_pack_ptr,
    hb_pair_ptr,
    hb_polys_ptr,
    globals_ptr,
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
):
    p = tl.program_id(0)
    e0, e1, e2, e3, e4, e5, e6, e7, e8, _, _, _, _, _, _, _, _, _, _, _, _ = _eval_one_pair(
        tl.load(k1_ptr + p),
        tl.load(k2_ptr + p),
        tl.load(r1_ptr + p),
        tl.load(r2_ptr + p),
        rot_xyz_ptr,
        rot_xyz_ptr,
        rot_w_ptr,
        rot_w_ptr,
        atom_flags_ptr,
        atom_types_ptr,
        atom_props_ptr,
        water_valid_ptr,
        donors_ptr,
        acceptors_ptr,
        pair_path_id_ptr,
        bonded_paths_both_ptr,
        bonded_hb_both_ptr,
        lj_pack_ptr,
        lk_pack_ptr,
        hb_pair_ptr,
        hb_polys_ptr,
        globals_ptr,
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


def _kernel_meta(
    block_size: int, heavy_size: int, polar_size: int, n_types: int, n_res: int, has_beta: bool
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
    }


def _flat_batch_arg(arr: Array, batched: bool, bsz: int, n_pairs: int) -> Array:
    if not batched:
        return jnp.broadcast_to(arr, (bsz, *arr.shape)).reshape(bsz * n_pairs, *arr.shape[1:])
    return arr.reshape(bsz * n_pairs, *arr.shape[2:])


@cache
def _cached_triton_block_fn(
    block_size: int, heavy_size: int, polar_size: int, n_types: int, n_res: int, has_beta: bool
) -> Callable[..., Array]:
    n_out = 9 if has_beta else 5
    meta = _kernel_meta(block_size, heavy_size, polar_size, n_types, n_res, has_beta)

    @jax.custom_batching.custom_vmap
    def _fwd_call(
        xyz1: Array, xyz2: Array, w1: Array, w2: Array, r1: Array, r2: Array, pair_valid: Array, *topo: Array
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
            *topo,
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
            flat = tuple(_flat_batch_arg(a, b, axis_size, n_pairs) for a, b in zip(args[:7], b_pair, strict=True))
            return _fwd_call(*flat, *topo).reshape(axis_size, n_pairs, n_out), True
        full = tuple(
            a if b else jnp.broadcast_to(a, (axis_size, *a.shape)) for a, b in zip(args, in_batched, strict=True)
        )
        return jax.lax.map(lambda xs: _fwd_call(*xs), full), True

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
        *topo: Array,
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
            *topo,
            kernel=_block_pair_bwd_kernel,
            out_shape=tuple(jax.ShapeDtypeStruct(a.shape, jnp.float32) for a in (xyz1, xyz2, w1, w2)),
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
            flat = tuple(_flat_batch_arg(a, b, axis_size, n_pairs) for a, b in zip(args[:8], b_pair, strict=True))
            gx1, gx2, gw1, gw2 = _bwd_call(*flat, *topo)
            return (
                (
                    gx1.reshape(axis_size, n_pairs, block_size, 3),
                    gx2.reshape(axis_size, n_pairs, block_size, 3),
                    gw1.reshape(axis_size, n_pairs, polar_size, 4, 3),
                    gw2.reshape(axis_size, n_pairs, polar_size, 4, 3),
                ),
                (True, True, True, True),
            )
        full = tuple(
            a if b else jnp.broadcast_to(a, (axis_size, *a.shape)) for a, b in zip(args, in_batched, strict=True)
        )
        return jax.lax.map(lambda xs: _bwd_call(*xs), full), (True, True, True, True)

    @partial(jax.custom_vjp, nondiff_argnums=())
    def _eval(
        xyz1: Array, xyz2: Array, w1: Array, w2: Array, r1: Array, r2: Array, pair_valid: Array, *topo: Array
    ) -> Array:
        return _fwd_call(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo)

    def _fwd(
        xyz1: Array, xyz2: Array, w1: Array, w2: Array, r1: Array, r2: Array, pair_valid: Array, *topo: Array
    ) -> tuple[Array, tuple[Array, ...]]:
        return _fwd_call(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo), (xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo)

    def _bwd(res: tuple[Array, ...], cotangent: Array) -> tuple[Array | None, ...]:
        xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo = res
        gx1, gx2, gw1, gw2 = _bwd_call(xyz1, xyz2, w1, w2, r1, r2, pair_valid, cotangent, *topo)
        return (gx1, gx2, gw1, gw2, None, None, None, *((None,) * len(topo)))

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
        topo.block_size, topo.heavy_size, topo.polar_size, topo.radial.n_types, topo.n_res, topo.has_beta2016
    )
    return fn(xyz1, xyz2, w1_in, w2_in, r1, r2, pair_valid, *pack_gpu_topo_buffers(topo))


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
        topo.block_size, topo.heavy_size, topo.polar_size, topo.radial.n_types, topo.n_res, topo.has_beta2016
    )
    return _jt_mod.triton_call(
        rot_xyz,
        rw,
        k1.astype(jnp.int32),
        k2.astype(jnp.int32),
        r1.astype(jnp.int32),
        r2.astype(jnp.int32),
        pw,
        *pack_gpu_topo_buffers(topo),
        kernel=_rotamer_pairs_kernel,
        out_shape=jax.ShapeDtypeStruct((n_jobs,), jnp.float32),
        grid=(n_jobs,),
        num_warps=4,
        **meta,
    )
