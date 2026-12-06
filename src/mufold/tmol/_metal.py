"""Zero-toolchain Apple Silicon MLX Metal kernels (``mx.fast.metal_kernel``).

Compiles embedded Metal Shading Language (MSL) shaders in-process via Apple's
Metal framework at runtime — no Xcode, clang, or C++ build tools required.
Silently unavailable on non-macOS, headless sandboxes, or without the ``mlx``
extra, in which case callers fall back cleanly to pure JAX.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from functools import cache, partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._pallas import packed_kernel_tables

if TYPE_CHECKING:
    from .blocks import BlockTopology

_N_HB_ACC_TYPES = 14


@cache
def _mlx_module() -> Any | None:
    if sys.platform != "darwin":
        return None
    try:
        import mlx.core as mx

        if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
            return None
        return mx
    except Exception:
        return None


def metal_available() -> bool:
    """Return True if Apple Silicon MLX Metal GPU kernels can run."""
    if os.environ.get("MUFOLD_TMOL_KERNELS", "1") == "0":
        return False
    if os.environ.get("MUFOLD_TMOL_METAL", "1") == "0":
        return False
    return _mlx_module() is not None


@cache
def _hpf_mlx_module() -> Any | None:
    if _mlx_module() is None:
        return None
    try:
        from highpairformer.jax import _mlx as hpf_mlx

        return hpf_mlx
    except Exception:
        return None


def mlx_stage_available() -> bool:
    """Return True if whole-pipeline Apple Silicon MLX stage execution via highpairformer is active."""
    if not metal_available():
        return False
    if os.environ.get("MUFOLD_TMOL_MLX_STAGE", "1") == "0":
        return False
    hpf_mlx = _hpf_mlx_module()
    if hpf_mlx is None:
        return False
    try:
        return bool(hpf_mlx.available())
    except Exception:
        return False


def _is_hpf_tracing() -> bool:
    hpf_mlx = _hpf_mlx_module()
    return bool(hpf_mlx is not None and hpf_mlx.is_tracing())


# ---------------------------------------------------------------------------
# Embedded MSL shader header (exact float32 beta2016 physics + analytic grads)

_MSL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline float conn_weight_m(int path) {
    return (path > 4) ? 1.0f : ((path == 4) ? 0.2f : 0.0f);
}

inline void interp_vd_m(float x, float x0, float p0, float d0, float x1, float p1, float d1,
                        thread float& val, thread float& deriv) {
    float w = x1 - x0;
    float t = (x - x0) / w;
    float a = d0 * w;
    float b = d1 * w;
    float c2 = -2.0f * a - b - 3.0f * p0 + 3.0f * p1;
    float c3 = a + b + 2.0f * p0 - 2.0f * p1;
    val = p0 + t * (a + t * (c2 + t * c3));
    deriv = (a + t * (2.0f * c2 + 3.0f * t * c3)) / w;
}

inline void to_zero_vd_m(float x, float x0, float p0, float d0, float x1,
                         thread float& val, thread float& deriv) {
    float w = x1 - x0;
    float t = (x - x0) / w;
    float a = d0 * w;
    float c2 = -2.0f * a - 3.0f * p0;
    float c3 = a + 2.0f * p0;
    val = p0 + t * (a + t * (c2 + t * c3));
    deriv = (a + t * (2.0f * c2 + 3.0f * t * c3)) / w;
}

inline void eval_lj_m(float r, int path, const device float* p, float max_dis,
                      thread float& atr, thread float& rep,
                      thread float& datr, thread float& drep) {
    float w = (r < max_dis) ? conn_weight_m(path) : 0.0f;
    if (w == 0.0f) { atr = rep = datr = drep = 0.0f; return; }
    float sigma = p[0], eps = p[1], lin = p[2], far = p[3];
    float val, dval;
    if (r > far) {
        to_zero_vd_m(r, far, p[6], p[7], max_dis, val, dval);
    } else if (r > lin) {
        float sr = sigma / r;
        float r2 = sr * sr;
        float r6 = r2 * r2 * r2;
        val = eps * (r6 * r6 - 2.0f * r6);
        dval = 12.0f * eps * (r6 - r6 * r6) / r;
    } else {
        val = p[4] + p[5] * (r - lin);
        dval = p[5];
    }
    if (r < sigma) {
        atr = -w * eps; rep = w * (val + eps);
        datr = 0.0f; drep = w * dval;
    } else {
        atr = w * val; rep = 0.0f;
        datr = w * dval; drep = 0.0f;
    }
}

inline void eval_lk_m(float r, int path, const device float* p, float max_dis,
                      thread float& val_out, thread float& dval_out) {
    if (r >= max_dis || p[10] == 0.0f) { val_out = dval_out = 0.0f; return; }
    float w = conn_weight_m(path);
    if (w == 0.0f) { val_out = dval_out = 0.0f; return; }
    float plateau = p[0], cs = p[1], ce = p[2], far_s = max_dis - 1.5f;
    float val, dval;
    if (r > far_s) {
        to_zero_vd_m(r, far_s, p[5], p[6], max_dis, val, dval);
    } else if (r > ce) {
        float delta = r - p[9];
        float inv_l2 = p[8];
        val = p[7] / (r * r) * exp(-(delta * delta) * inv_l2);
        dval = val * (-2.0f / r - 2.0f * delta * inv_l2);
    } else if (r > cs) {
        interp_vd_m(r, cs, plateau, 0.0f, ce, p[3], p[4], val, dval);
    } else {
        val = plateau; dval = 0.0f;
    }
    val_out = w * val;
    dval_out = w * dval;
}

inline void eval_elec_m(float r, float qij, int path, const device float* g,
                        thread float& val_out, thread float& dval_out) {
    float max_dis = g[1];
    if (r >= max_dis) { val_out = dval_out = 0.0f; return; }
    float scale = conn_weight_m(path) * qij;
    if (scale == 0.0f) { val_out = dval_out = 0.0f; return; }
    float low_s = g[0] - 0.25f, low_e = g[0] + 0.25f, hi_s = max_dis - 1.0f;
    float val, dval;
    if (r < low_s) {
        val = g[5]; dval = 0.0f;
    } else if (r < low_e) {
        interp_vd_m(r, low_s, g[5], 0.0f, low_e, g[6], g[7], val, dval);
    } else if (r < hi_s) {
        float s = r * g[4];
        float diff = g[2] - g[3];
        float ems = exp(-s);
        float eps = g[2] - 0.5f * diff * (2.0f + 2.0f * s + s * s) * ems;
        float deps = 0.5f * diff * r * r * g[4] * g[4] * g[4] * ems;
        float denom = r * eps;
        val = 322.0637f / denom - g[10];
        dval = -322.0637f * (eps + r * deps) / (denom * denom);
    } else {
        to_zero_vd_m(r, hi_s, g[8], g[9], max_dis, val, dval);
    }
    val_out = scale * val;
    dval_out = scale * dval;
}

inline void eval_hb_poly_m(float x, const device float* row, thread float& val, thread float& deriv) {
    float low = row[11], high = row[12], ilo = row[13], ihi = row[14];
    if (x < ilo) { val = row[15]; deriv = 0.0f; return; }
    if (x > ihi) { val = row[16]; deriv = 0.0f; return; }
    float inv_span = 1.0f / (high - low);
    float sc = (2.0f * x - low - high) * inv_span;
    float b1 = 0.0f, b2 = 0.0f, db1 = 0.0f, db2 = 0.0f;
    for (int k = 10; k >= 1; --k) {
        float nb1 = 2.0f * sc * b1 - b2 + row[k];
        float ndb1 = 2.0f * b1 + 2.0f * sc * db1 - db2;
        b2 = b1; b1 = nb1;
        db2 = db1; db1 = ndb1;
    }
    val = sc * b1 - b2 + row[0];
    deriv = (b1 + sc * db1 - db2) * (2.0f * inv_span);
}

inline float eval_angle_m(float3 u, float3 v, thread float3& gu, thread float3& gv) {
    float3 c = cross(u, v);
    float cn = length(c), un = length(u), vn = length(v);
    float ang = 2.0f * atan2(cn, un * vn + dot(u, v));
    float cn_s = (cn > 0.0f) ? cn : 1.0f;
    float un_s = (un > 0.0f) ? un : 1.0f;
    float vn_s = (vn > 0.0f) ? vn : 1.0f;
    float3 n = c / cn_s;
    gu = cross(u / un_s, n) / un_s;
    gv = -cross(v / vn_s, n) / vn_s;
    return ang;
}

inline float eval_base_angle_m(float3 b, float3 a, float3 h, const device float* poly,
                               thread float3& gb, thread float3& ga, thread float3& gh) {
    float3 ah = h - a, ba = a - b;
    float ahn = length(ah), ban = length(ba);
    float ahn_s = (ahn > 0.0f) ? ahn : 1.0f;
    float ban_s = (ban > 0.0f) ? ban : 1.0f;
    float cosv = dot(ah, ba) / (ahn_s * ban_s);
    float val, dval;
    eval_hb_poly_m(cosv, poly, val, dval);
    float inv_ab = dval / (ahn_s * ban_s);
    float3 gah = inv_ab * ba - (dval * cosv / (ahn_s * ahn_s)) * ah;
    float3 gba = inv_ab * ah - (dval * cosv / (ban_s * ban_s)) * ba;
    gb = -gba; ga = gba - gah; gh = gah;
    return val;
}

inline float eval_sp2_chi_m(float3 b0, float3 b, float3 a, float3 h, const device float* hg,
                            thread float3& gb0, thread float3& gb, thread float3& ga, thread float3& gh) {
    float3 u = b - a, v = h - a, w = b0 - b;
    float3 gu, gv;
    float ang = eval_angle_m(u, v, gu, gv);
    float3 l = cross(w, u), r = cross(v, u);
    float ln = length(l), rn = length(r), denom = ln * rn;
    float denom_s = (denom > 0.0f) ? denom : 1.0f;
    float raw_cos = dot(l, r) / denom_s;
    float cosv = clamp(raw_cos, -1.0f, 1.0f);
    float planar = cosv * cosv;
    float d = hg[2], m = hg[3], width = hg[4];
    const float pi = 3.141592653589793f;
    float two_thirds = pi * (2.0f / 3.0f);
    float val, d_planar, d_ang;
    if (ang > two_thirds) {
        float inner = 0.5f * d * cos(3.0f * (pi - ang)) + 0.5f * d - 0.5f;
        float dinner = 1.5f * d * sin(3.0f * (pi - ang));
        val = planar * inner + (1.0f - planar) * (d - 0.5f);
        d_planar = inner - (d - 0.5f);
        d_ang = planar * dinner;
    } else if (ang >= pi * (2.0f / 3.0f - width)) {
        float phase = pi - (two_thirds - ang) / width;
        float rise = cos(phase);
        float drise = -sin(phase) / width;
        float of = 0.5f * m * rise + 0.5f * m - 0.5f;
        float og = 0.5f * (m - d) * rise + 0.5f * (m - d) + d - 0.5f;
        val = planar * of + (1.0f - planar) * og;
        d_planar = of - og;
        d_ang = (planar * 0.5f * m + (1.0f - planar) * 0.5f * (m - d)) * drise;
    } else {
        val = m - 0.5f; d_planar = 0.0f; d_ang = 0.0f;
    }
    float d_cos = (raw_cos > -1.0f && raw_cos < 1.0f && denom > 0.0f) ? (d_planar * 2.0f * cosv) : 0.0f;
    float inv_d = d_cos / denom_s;
    float ln2 = (ln > 0.0f) ? (ln * ln) : 1.0f;
    float rn2 = (rn > 0.0f) ? (rn * rn) : 1.0f;
    float3 gl = inv_d * r - (d_cos * raw_cos / ln2) * l;
    float3 gr = inv_d * l - (d_cos * raw_cos / rn2) * r;
    float3 gw = cross(u, gl);
    float3 gu_t = d_ang * gu + cross(gl, w) + cross(gr, v);
    float3 gv_t = d_ang * gv + cross(u, gr);
    gb0 = gw; gb = gu_t - gw; ga = -gu_t - gv_t; gh = gv_t;
    return val;
}

inline float eval_one_hbond_m(float3 D, float3 H, float3 A, float3 B, float3 B0,
                              int hb_idx, const device float* hb_pair, const device float* hb_polys,
                              const device float* hg,
                              thread float3& gD, thread float3& gH, thread float3& gA,
                              thread float3& gB, thread float3& gB0, bool need_grad) {
    float dw = hb_pair[hb_idx * 3 + 0];
    float aw = hb_pair[hb_idx * 3 + 1];
    int hyb = (int)hb_pair[hb_idx * 3 + 2];
    const device float* p_ah = hb_polys + (0 * 168 + hb_idx) * 17;
    const device float* p_ahd = hb_polys + (1 * 168 + hb_idx) * 17;
    const device float* p_bah = hb_polys + (2 * 168 + hb_idx) * 17;

    float3 ah = A - H;
    float r_ah = length(ah);
    float e_ah, de_ah;
    eval_hb_poly_m(r_ah, p_ah, e_ah, de_ah);

    float3 gu, gv;
    float ang_ahd = eval_angle_m(ah, D - H, gu, gv);
    float e_ahd, de_ahd;
    eval_hb_poly_m(ang_ahd, p_ahd, e_ahd, de_ahd);

    float3 base = (hyb == 3) ? (0.5f * (B + B0)) : B;
    float3 pb, pa, ph, sb = float3(0), sa = float3(0), sh = float3(0);
    float e_p = eval_base_angle_m(base, A, H, p_bah, pb, pa, ph);
    float e_bah = e_p;
    float wp = 1.0f, ws = 0.0f;
    if (hyb == 2) {
        float e_s = eval_base_angle_m(B0, A, H, p_bah, sb, sa, sh);
        float fade = hg[1];
        float pf = e_p * fade, sf = e_s * fade;
        float mx = max(pf, sf);
        e_bah = (mx + log(exp(pf - mx) + exp(sf - mx))) / fade;
        wp = 1.0f / (1.0f + exp(sf - pf));
        ws = 1.0f - wp;
    }
    float e_chi = 0.0f;
    float3 c0 = float3(0), cb = float3(0), ca = float3(0), ch = float3(0);
    if (hyb == 1) {
        e_chi = eval_sp2_chi_m(B0, B, A, H, hg, c0, cb, ca, ch);
    }
    float raw = (e_ah + e_ahd + e_bah + e_chi) * (dw * aw);
    float val = (raw > 0.1f) ? 0.0f : ((raw > -0.1f) ? (-0.025f + 0.5f * raw - 2.5f * raw * raw) : raw);
    if (need_grad) {
        float ds = (raw > 0.1f) ? 0.0f : ((raw > -0.1f) ? (0.5f - 5.0f * raw) : 1.0f);
        float wt = ds * dw * aw;
        float f_ah = de_ah / ((r_ah > 0.0f) ? r_ah : 1.0f);
        gD = wt * (de_ahd * gv);
        gA = wt * (f_ah * ah + de_ahd * gu + wp * pa + ws * sa + ca);
        gH = wt * (-f_ah * ah - de_ahd * (gu + gv) + wp * ph + ws * sh + ch);
        float rs = (hyb == 3) ? 0.5f : 1.0f;
        gB = wt * (wp * rs * pb + cb);
        gB0 = wt * ((hyb == 3) ? (0.5f * pb) : (ws * sb + c0));
    }
    return val;
}
inline float3 load3_m(const device float* buf, int idx) {
    int o = idx * 3;
    return float3(buf[o], buf[o + 1], buf[o + 2]);
}

template <int B_MAX, int H_MAX, int P_MAX, int N_TYPES, int N_RES, bool HAS_BETA>
inline void score_pair_fwd_m(
    const device float* xyz1, const device float* xyz2,
    const device float* w1, const device float* w2,
    int p1, int p2, int res1, int res2, int lane,
    const device uint8_t* atom_flags, const device int* atom_types,
    const device float* atom_props, const device uint8_t* water_valid,
    const device int* donors, const device int* acceptors,
    const device int* pair_path_id, const device int* bonded_paths_both,
    const device uint8_t* bonded_hb_both, const device float* lj_pack,
    const device float* lk_pack, const device float* hb_pair,
    const device float* hb_polys, const device float* globals_f,
    thread float (&energies)[9]) {
    bool is_self = (res1 == res2);
    int pid = pair_path_id[res1 * N_RES + res2];
    float max_dis = globals_f[16];
    float water_dist = globals_f[17];

    float e_atr = 0.0f, e_rep = 0.0f, e_sol = 0.0f, e_el = 0.0f;
    if (lane < B_MAX) {
        uint8_t f1 = atom_flags[res1 * B_MAX + lane];
        if (f1 & 1u) {
            int a1 = lane;
            float3 x1 = load3_m(xyz1, p1 * B_MAX + a1);
            int t1 = atom_types[res1 * B_MAX + a1];
            float q1 = atom_props[(res1 * B_MAX + a1) * 2 + 1];
            int j_start = is_self ? (a1 + 1) : 0;
            for (int a2 = j_start; a2 < B_MAX; ++a2) {
                uint8_t f2 = atom_flags[res2 * B_MAX + a2];
                if (!(f2 & 1u)) continue;
                if (!(((f1 & 2u) && (f2 & 4u)) || ((f1 & 4u) && (f2 & 2u)))) continue;
                int path = 5, epath = 5;
                if (pid > 0) {
                    int off = ((pid * B_MAX + a1) * B_MAX + a2) * 2;
                    path = bonded_paths_both[off];
                    epath = bonded_paths_both[off + 1];
                }
                if (path < 4 && epath < 4) continue;
                float3 d = x1 - load3_m(xyz2, p2 * B_MAX + a2);
                float r2 = dot(d, d);
                if (r2 >= max_dis * max_dis) continue;
                float r = sqrt(r2);
                int t2 = atom_types[res2 * B_MAX + a2];
                float atr, rep, da, dr, el, de;
                eval_lj_m(r, path, lj_pack + (t1 * N_TYPES + t2) * 8, max_dis, atr, rep, da, dr);
                e_atr += atr; e_rep += rep;
                eval_elec_m(r, q1 * atom_props[(res2 * B_MAX + a2) * 2 + 1], epath, globals_f, el, de);
                e_el += el;
                if (a1 < H_MAX && a2 < H_MAX && path >= 4) {
                    float s12, s21, ds12, ds21;
                    eval_lk_m(r, path, lk_pack + (t1 * N_TYPES + t2) * 11, max_dis, s12, ds12);
                    eval_lk_m(r, path, lk_pack + (t2 * N_TYPES + t1) * 11, max_dis, s21, ds21);
                    e_sol += s12 + s21;
                }
            }
        }
    }

    // H-bond: 32 donor x acceptor slots mapped 1-to-1 onto 32 SIMD lanes.
    float e_hb = 0.0f;
    {
        int di = lane >> 2, ai = lane & 3;
        float max_ha2 = globals_f[11] * globals_f[11];
        float3 gd, gh, ga, gb, gb0;
        for (int dir = 0; dir < (is_self ? 1 : 2); ++dir) {
            int rd = (dir == 0) ? res1 : res2, ra = (dir == 0) ? res2 : res1;
            int pd = (dir == 0) ? p1 : p2, pa = (dir == 0) ? p2 : p1;
            const device float* xd = (dir == 0) ? xyz1 : xyz2;
            const device float* xa = (dir == 0) ? xyz2 : xyz1;
            int doff = (rd * 8 + di) * 4, aoff = (ra * 4 + ai) * 5;
            if (donors[doff + 3] != 0 && acceptors[aoff + 4] != 0 &&
                bonded_hb_both[((pid * 8 + di) * 4 + ai) * 2 + dir] != 0) {
                int dh = donors[doff], dd = donors[doff + 1], dt = donors[doff + 2];
                int aa = acceptors[aoff], ab = acceptors[aoff + 1];
                int ab0 = acceptors[aoff + 2], at = acceptors[aoff + 3];
                uint8_t fh = atom_flags[rd * B_MAX + dh], fa = atom_flags[ra * B_MAX + aa];
                if (((fh & 2u) && (fa & 4u)) || ((fh & 4u) && (fa & 2u))) {
                    float3 H = load3_m(xd, pd * B_MAX + dh);
                    float3 A = load3_m(xa, pa * B_MAX + aa);
                    float3 diff = H - A;
                    if (dot(diff, diff) < max_ha2) {
                        float3 D = load3_m(xd, pd * B_MAX + dd);
                        float3 B = load3_m(xa, pa * B_MAX + ab);
                        float3 B0 = load3_m(xa, pa * B_MAX + ab0);
                        e_hb += eval_one_hbond_m(
                            D, H, A, B, B0, dt * 14 + at, hb_pair, hb_polys, globals_f + 11,
                            gd, gh, ga, gb, gb0, false);
                    }
                }
            }
        }
    }

    float e_lk_iso = 0.0f, e_lk_ball = 0.0f, e_lk_br = 0.0f, e_lk_bru = 0.0f;
    if (HAS_BETA && lane < H_MAX) {
        const float exp_m3709 = 0.024502059f, exp_m26 = 0.074273578f;
        int a1 = lane;
        uint8_t f1 = atom_flags[res1 * B_MAX + a1];
        if (f1 & 1u) {
            float3 x1 = load3_m(xyz1, p1 * B_MAX + a1);
            int t1 = atom_types[res1 * B_MAX + a1];
            float rad1 = atom_props[(res1 * B_MAX + a1) * 2];
            bool hw1 = false;
            if (a1 < P_MAX) for (int s = 0; s < 4; ++s) hw1 = hw1 || (water_valid[(res1 * P_MAX + a1) * 4 + s] != 0);
            int j_start = is_self ? (a1 + 1) : 0;
            for (int a2 = j_start; a2 < H_MAX; ++a2) {
                uint8_t f2 = atom_flags[res2 * B_MAX + a2];
                if (!(f2 & 1u)) continue;
                if (!(((f1 & 2u) && (f2 & 4u)) || ((f1 & 4u) && (f2 & 2u)))) continue;
                int path = (pid > 0) ? bonded_paths_both[((pid * B_MAX + a1) * B_MAX + a2) * 2] : 5;
                if (path <= 3) continue;
                bool hw2 = false;
                if (a2 < P_MAX) {
                    for (int s = 0; s < 4; ++s) hw2 = hw2 || (water_valid[(res2 * P_MAX + a2) * 4 + s] != 0);
                }
                if (!hw1 && !hw2) continue;
                float3 x2 = load3_m(xyz2, p2 * B_MAX + a2);
                float3 d = x1 - x2;
                float r2 = dot(d, d);
                if (r2 >= max_dis * max_dis) continue;
                float r = sqrt(r2);
                int t2 = atom_types[res2 * B_MAX + a2];
                float iso1 = 0.0f, iso2 = 0.0f, d1, d2;
                if (hw1) {
                    eval_lk_m(r, path, lk_pack + (t1 * N_TYPES + t2) * 11, max_dis, iso1, d1);
                    float rad2 = atom_props[(res2 * B_MAX + a2) * 2];
                    float low = max((1.4f + rad2) * (1.4f + rad2) - 3.709f, 0.0f);
                    float esum = 0.0f;
                    for (int s = 0; s < 4; ++s) {
                        if (water_valid[(res1 * P_MAX + a1) * 4 + s]) {
                            float3 dw = load3_m(w1, (p1 * P_MAX + a1) * 4 + s) - x2;
                            esum += exp(min(low - dot(dw, dw), 0.0f));
                        }
                    }
                    float q = -log(clamp(esum, exp_m3709, 1.0f)) / 3.709f;
                    e_lk_iso += iso1;
                    e_lk_ball += iso1 * (1.0f - q * q) * (1.0f - q * q);
                }
                if (hw2) {
                    eval_lk_m(r, path, lk_pack + (t2 * N_TYPES + t1) * 11, max_dis, iso2, d2);
                    float low = max((1.4f + rad1) * (1.4f + rad1) - 3.709f, 0.0f);
                    float esum = 0.0f;
                    for (int s = 0; s < 4; ++s) {
                        if (water_valid[(res2 * P_MAX + a2) * 4 + s]) {
                            float3 dw = load3_m(w2, (p2 * P_MAX + a2) * 4 + s) - x1;
                            esum += exp(min(low - dot(dw, dw), 0.0f));
                        }
                    }
                    float q = -log(clamp(esum, exp_m3709, 1.0f)) / 3.709f;
                    e_lk_iso += iso2;
                    e_lk_ball += iso2 * (1.0f - q * q) * (1.0f - q * q);
                }
                if (hw1 && hw2) {
                    float u = clamp((r2 - (8.0f / 3.0f) * water_dist * water_dist) / 7.28f, -1.0f, 1.0f);
                    float geom = (1.0f - u * u) * (1.0f - u * u);
                    if (geom > 0.0f) {
                        float esum = 0.0f;
                        for (int s1 = 0; s1 < 4; ++s1) {
                            if (!water_valid[(res1 * P_MAX + a1) * 4 + s1]) continue;
                            float3 wa = load3_m(w1, (p1 * P_MAX + a1) * 4 + s1);
                            for (int s2 = 0; s2 < 4; ++s2) {
                                if (!water_valid[(res2 * P_MAX + a2) * 4 + s2]) continue;
                                float3 dw = wa - load3_m(w2, (p2 * P_MAX + a2) * 4 + s2);
                                esum += exp(min(0.5f - dot(dw, dw), 0.0f));
                            }
                        }
                        float qb = -log(clamp(esum, exp_m26, 1.0f)) / 2.6f;
                        float br = (1.0f - qb * qb) * (1.0f - qb * qb) * geom;
                        e_lk_br += (iso1 + iso2) * br;
                        e_lk_bru += br;
                    }
                }
            }
        }
    }

    energies[0] = simd_sum(e_atr);
    energies[1] = simd_sum(e_rep);
    energies[2] = simd_sum(e_sol);
    energies[3] = simd_sum(e_el);
    energies[4] = simd_sum(e_hb);
    if (HAS_BETA) {
        energies[5] = simd_sum(e_lk_iso);
        energies[6] = simd_sum(e_lk_ball);
        energies[7] = simd_sum(e_lk_br);
        energies[8] = simd_sum(e_lk_bru);
    }
}
"""

_MSL_FWD_SOURCE = r"""
int lane = thread_position_in_threadgroup.x;
int p = threadgroup_position_in_grid.x;
const int n_out = HAS_BETA ? 9 : 5;
if (pair_valid[p] == 0) {
    if (lane == 0) {
        for (int t = 0; t < n_out; ++t) out[p * n_out + t] = 0.0f;
    }
    return;
}
float energies[9];
score_pair_fwd_m<B_MAX, H_MAX, P_MAX, N_TYPES, N_RES, HAS_BETA>(
    xyz1, xyz2, w1, w2, p, p, r1[p], r2[p], lane,
    atom_flags, atom_types, atom_props, water_valid, donors, acceptors,
    pair_path_id, bonded_paths_both, bonded_hb_both, lj_pack, lk_pack,
    hb_pair, hb_polys, globals_f, energies);
if (lane == 0) {
    for (int t = 0; t < n_out; ++t) out[p * n_out + t] = energies[t];
}
"""

_MSL_BWD_SOURCE = r"""
int lane = thread_position_in_threadgroup.x;
int p = threadgroup_position_in_grid.x;
const int n_out = HAS_BETA ? 9 : 5;
threadgroup float tg_g1[32 * 3];
threadgroup float tg_g2[32 * 3];

if (lane < 32) {
    tg_g1[lane * 3 + 0] = 0.0f; tg_g1[lane * 3 + 1] = 0.0f; tg_g1[lane * 3 + 2] = 0.0f;
    tg_g2[lane * 3 + 0] = 0.0f; tg_g2[lane * 3 + 1] = 0.0f; tg_g2[lane * 3 + 2] = 0.0f;
}
if (HAS_BETA && lane < P_MAX) {
    for (int s = 0; s < 4; ++s) {
        int wo = ((p * P_MAX + lane) * 4 + s) * 3;
        gw1[wo + 0] = 0.0f; gw1[wo + 1] = 0.0f; gw1[wo + 2] = 0.0f;
        gw2[wo + 0] = 0.0f; gw2[wo + 1] = 0.0f; gw2[wo + 2] = 0.0f;
    }
}
if (pair_valid[p] == 0) {
    if (lane < B_MAX) {
        int bo = (p * B_MAX + lane) * 3;
        gx1[bo + 0] = 0.0f; gx1[bo + 1] = 0.0f; gx1[bo + 2] = 0.0f;
        gx2[bo + 0] = 0.0f; gx2[bo + 1] = 0.0f; gx2[bo + 2] = 0.0f;
    }
    return;
}

int res1 = r1[p], res2 = r2[p];
bool is_self = (res1 == res2);
int pid = pair_path_id[res1 * N_RES + res2];
float max_dis = globals_f[16];
float water_dist = globals_f[17];
float c0 = cot[p * n_out + 0], c1 = cot[p * n_out + 1], c2 = cot[p * n_out + 2];
float c3 = cot[p * n_out + 3], c4 = cot[p * n_out + 4];
float c5 = HAS_BETA ? cot[p * n_out + 5] : 0.0f;
float c6 = HAS_BETA ? cot[p * n_out + 6] : 0.0f;
float c7 = HAS_BETA ? cot[p * n_out + 7] : 0.0f;
float c8 = HAS_BETA ? cot[p * n_out + 8] : 0.0f;

// Nonbonded gradients: lane a1 computes g1[a1], and lane a2 computes g2[a2] — zero atomics!
if (lane < B_MAX) {
    float3 g1 = float3(0.0f), g2 = float3(0.0f);
    // Accumulate g1[lane] over all a2
    uint8_t f1 = atom_flags[res1 * B_MAX + lane];
    if (f1 & 1u) {
        int a1 = lane;
        float3 x1 = float3(xyz1[(p * B_MAX + a1)*3], xyz1[(p * B_MAX + a1)*3+1], xyz1[(p * B_MAX + a1)*3+2]);
        int t1 = atom_types[res1 * B_MAX + a1];
        float q1 = atom_props[(res1 * B_MAX + a1)*2 + 1];
        int j_start = is_self ? (a1 + 1) : 0;
        for (int a2 = j_start; a2 < B_MAX; ++a2) {
            uint8_t f2 = atom_flags[res2 * B_MAX + a2];
            if (!(f2 & 1u)) continue;
            if (!(((f1 & 2u) && (f2 & 4u)) || ((f1 & 4u) && (f2 & 2u)))) continue;
            int path = 5, epath = 5;
            if (pid > 0) {
                int off = ((pid * B_MAX + a1) * B_MAX + a2) * 2;
                path = bonded_paths_both[off]; epath = bonded_paths_both[off + 1];
            }
            if (path < 4 && epath < 4) continue;
            float3 x2 = float3(xyz2[(p * B_MAX + a2)*3], xyz2[(p * B_MAX + a2)*3+1], xyz2[(p * B_MAX + a2)*3+2]);
            float3 d = x1 - x2;
            float r2 = dot(d, d);
            if (r2 >= max_dis * max_dis || r2 == 0.0f) continue;
            float r = sqrt(r2);
            int t2 = atom_types[res2 * B_MAX + a2];
            float atr, rep, da, dr, el, de;
            eval_lj_m(r, path, lj_pack + (t1 * N_TYPES + t2) * 8, max_dis, atr, rep, da, dr);
            eval_elec_m(r, q1 * atom_props[(res2 * B_MAX + a2)*2 + 1], epath, globals_f, el, de);
            float f_r = c0 * da + c1 * dr + c3 * de;
            if (a1 < H_MAX && a2 < H_MAX && path >= 4) {
                float s12, s21, ds12, ds21;
                eval_lk_m(r, path, lk_pack + (t1 * N_TYPES + t2) * 11, max_dis, s12, ds12);
                eval_lk_m(r, path, lk_pack + (t2 * N_TYPES + t1) * 11, max_dis, s21, ds21);
                f_r += c2 * (ds12 + ds21);
            }
            g1 += (f_r / r) * d;
        }
    }
    // Accumulate g2[lane] over all a1
    uint8_t f2 = atom_flags[res2 * B_MAX + lane];
    if (f2 & 1u) {
        int a2 = lane;
        float3 x2 = float3(xyz2[(p * B_MAX + a2)*3], xyz2[(p * B_MAX + a2)*3+1], xyz2[(p * B_MAX + a2)*3+2]);
        int t2 = atom_types[res2 * B_MAX + a2];
        float q2 = atom_props[(res2 * B_MAX + a2)*2 + 1];
        int i_end = is_self ? a2 : B_MAX;
        for (int a1 = 0; a1 < i_end; ++a1) {
            uint8_t f1_ = atom_flags[res1 * B_MAX + a1];
            if (!(f1_ & 1u)) continue;
            if (!(((f1_ & 2u) && (f2 & 4u)) || ((f1_ & 4u) && (f2 & 2u)))) continue;
            int path = 5, epath = 5;
            if (pid > 0) {
                int off = ((pid * B_MAX + a1) * B_MAX + a2) * 2;
                path = bonded_paths_both[off]; epath = bonded_paths_both[off + 1];
            }
            if (path < 4 && epath < 4) continue;
            float3 x1 = float3(xyz1[(p * B_MAX + a1)*3], xyz1[(p * B_MAX + a1)*3+1], xyz1[(p * B_MAX + a1)*3+2]);
            float3 d = x1 - x2;
            float r2 = dot(d, d);
            if (r2 >= max_dis * max_dis || r2 == 0.0f) continue;
            float r = sqrt(r2);
            int t1 = atom_types[res1 * B_MAX + a1];
            float atr, rep, da, dr, el, de;
            eval_lj_m(r, path, lj_pack + (t1 * N_TYPES + t2) * 8, max_dis, atr, rep, da, dr);
            eval_elec_m(r, atom_props[(res1 * B_MAX + a1)*2 + 1] * q2, epath, globals_f, el, de);
            float f_r = c0 * da + c1 * dr + c3 * de;
            if (a1 < H_MAX && a2 < H_MAX && path >= 4) {
                float s12, s21, ds12, ds21;
                eval_lk_m(r, path, lk_pack + (t1 * N_TYPES + t2) * 11, max_dis, s12, ds12);
                eval_lk_m(r, path, lk_pack + (t2 * N_TYPES + t1) * 11, max_dis, s21, ds21);
                f_r += c2 * (ds12 + ds21);
            }
            g2 -= (f_r / r) * d;
        }
    }
    tg_g1[lane * 3 + 0] = g1.x; tg_g1[lane * 3 + 1] = g1.y; tg_g1[lane * 3 + 2] = g1.z;
    tg_g2[lane * 3 + 0] = g2.x; tg_g2[lane * 3 + 1] = g2.y; tg_g2[lane * 3 + 2] = g2.z;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Lane 0 accumulates sparse H-bond & LKBall forces into threadgroup scratch (zero atomics!)
if (lane == 0) {
    float max_ha2 = globals_f[11] * globals_f[11];
    if (c4 != 0.0f) {
        for (int dir = 0; dir < (is_self ? 1 : 2); ++dir) {
            int rd = (dir == 0) ? res1 : res2;
            int ra = (dir == 0) ? res2 : res1;
            const device float* xd = (dir == 0) ? xyz1 : xyz2;
            const device float* xa = (dir == 0) ? xyz2 : xyz1;
            threadgroup float* gd_buf = (dir == 0) ? tg_g1 : tg_g2;
            threadgroup float* ga_buf = (dir == 0) ? tg_g2 : tg_g1;
            for (int di = 0; di < 8; ++di) {
                int doff = (rd * 8 + di) * 4;
                if (donors[doff + 3] == 0) continue;
                int dh = donors[doff], dd = donors[doff+1], dt = donors[doff+2];
                uint8_t fh = atom_flags[rd * B_MAX + dh];
                float3 H = float3(xd[(p * B_MAX + dh)*3], xd[(p * B_MAX + dh)*3+1], xd[(p * B_MAX + dh)*3+2]);
                float3 D = float3(xd[(p * B_MAX + dd)*3], xd[(p * B_MAX + dd)*3+1], xd[(p * B_MAX + dd)*3+2]);
                for (int ai = 0; ai < 4; ++ai) {
                    int aoff = (ra * 4 + ai) * 5;
                    if (acceptors[aoff + 4] == 0) continue;
                    if (bonded_hb_both[((pid * 8 + di) * 4 + ai) * 2 + dir] == 0) continue;
                    int aa = acceptors[aoff], ab = acceptors[aoff+1], ab0 = acceptors[aoff+2], at = acceptors[aoff+3];
                    uint8_t fa = atom_flags[ra * B_MAX + aa];
                    if (!(((fh & 2u) && (fa & 4u)) || ((fh & 4u) && (fa & 2u)))) continue;
                    float3 A = float3(xa[(p * B_MAX + aa)*3], xa[(p * B_MAX + aa)*3+1], xa[(p * B_MAX + aa)*3+2]);
                    float3 diff = H - A;
                    if (dot(diff, diff) >= max_ha2) continue;
                    float3 B = float3(xa[(p * B_MAX + ab)*3], xa[(p * B_MAX + ab)*3+1], xa[(p * B_MAX + ab)*3+2]);
                    float3 B0 = float3(xa[(p * B_MAX + ab0)*3], xa[(p * B_MAX + ab0)*3+1], xa[(p * B_MAX + ab0)*3+2]);
                    float3 gD, gH, gA, gB, gB0;
                    eval_one_hbond_m(
                        D, H, A, B, B0, dt * 14 + at, hb_pair, hb_polys, globals_f + 11, gD, gH, gA, gB, gB0, true);
                    gd_buf[dd*3] += c4*gD.x; gd_buf[dd*3+1] += c4*gD.y; gd_buf[dd*3+2] += c4*gD.z;
                    gd_buf[dh*3] += c4*gH.x; gd_buf[dh*3+1] += c4*gH.y; gd_buf[dh*3+2] += c4*gH.z;
                    ga_buf[aa*3] += c4*gA.x; ga_buf[aa*3+1] += c4*gA.y; ga_buf[aa*3+2] += c4*gA.z;
                    ga_buf[ab*3] += c4*gB.x; ga_buf[ab*3+1] += c4*gB.y; ga_buf[ab*3+2] += c4*gB.z;
                    ga_buf[ab0*3] += c4*gB0.x; ga_buf[ab0*3+1] += c4*gB0.y; ga_buf[ab0*3+2] += c4*gB0.z;
                }
            }
        }
    }

    if (HAS_BETA && (c5 != 0.0f || c6 != 0.0f || c7 != 0.0f || c8 != 0.0f)) {
        const float exp_m3709 = 0.024502059f;
        const float exp_m26 = 0.074273578f;
        for (int a1 = 0; a1 < H_MAX; ++a1) {
            uint8_t f1 = atom_flags[res1 * B_MAX + a1];
            if (!(f1 & 1u)) continue;
            bool hw1 = false;
            if (a1 < P_MAX) for (int s = 0; s < 4; ++s) hw1 = hw1 || (water_valid[(res1 * P_MAX + a1)*4 + s] != 0);
            float3 x1 = float3(xyz1[(p * B_MAX + a1)*3], xyz1[(p * B_MAX + a1)*3+1], xyz1[(p * B_MAX + a1)*3+2]);
            int t1 = atom_types[res1 * B_MAX + a1];
            float rad1 = atom_props[(res1 * B_MAX + a1)*2];
            int j_start = is_self ? (a1 + 1) : 0;
            for (int a2 = j_start; a2 < H_MAX; ++a2) {
                uint8_t f2 = atom_flags[res2 * B_MAX + a2];
                if (!(f2 & 1u)) continue;
                if (!(((f1 & 2u) && (f2 & 4u)) || ((f1 & 4u) && (f2 & 2u)))) continue;
                int path = (pid > 0) ? bonded_paths_both[((pid * B_MAX + a1) * B_MAX + a2) * 2] : 5;
                if (path <= 3) continue;
                bool hw2 = false;
                if (a2 < P_MAX) for (int s = 0; s < 4; ++s) hw2 = hw2 || (water_valid[(res2 * P_MAX + a2)*4 + s] != 0);
                if (!hw1 && !hw2) continue;
                float3 x2 = float3(xyz2[(p * B_MAX + a2)*3], xyz2[(p * B_MAX + a2)*3+1], xyz2[(p * B_MAX + a2)*3+2]);
                float3 d = x1 - x2;
                float r2 = dot(d, d);
                if (r2 >= max_dis * max_dis || r2 == 0.0f) continue;
                float r = sqrt(r2);
                int t2 = atom_types[res2 * B_MAX + a2];
                float iso1 = 0.0f, d1 = 0.0f, iso2 = 0.0f, d2 = 0.0f;
                float f_r = 0.0f;
                if (hw1) {
                    eval_lk_m(r, path, lk_pack + (t1 * N_TYPES + t2) * 11, max_dis, iso1, d1);
                    float rad2 = atom_props[(res2 * B_MAX + a2)*2];
                    float low = max((1.4f + rad2) * (1.4f + rad2) - 3.709f, 0.0f);
                    float esum = 0.0f, ev[4], tv[4];
                    float3 dwv[4];
                    for (int s = 0; s < 4; ++s) {
                        if (water_valid[(res1 * P_MAX + a1)*4 + s]) {
                            int wo = ((p * P_MAX + a1)*4 + s)*3;
                            dwv[s] = float3(w1[wo], w1[wo+1], w1[wo+2]) - x2;
                            ev[s] = low - dot(dwv[s], dwv[s]);
                            tv[s] = exp(min(ev[s], 0.0f));
                            esum += tv[s];
                        } else { ev[s] = 1.0f; tv[s] = 0.0f; dwv[s] = float3(0); }
                    }
                    float cl = clamp(esum, exp_m3709, 1.0f);
                    float q = -log(cl) / 3.709f;
                    float fr = (1.0f - q * q) * (1.0f - q * q);
                    f_r += (c5 + c6 * fr) * d1;
                    if (esum > exp_m3709 && esum < 1.0f && c6 != 0.0f) {
                        float slp = c6 * iso1 * (4.0f * q * (1.0f - q * q) / (3.709f * cl));
                        for (int s = 0; s < 4; ++s) {
                            if (water_valid[(res1 * P_MAX + a1)*4 + s] && ev[s] < 0.0f) {
                                float3 fw = (-2.0f * slp * tv[s]) * dwv[s];
                                int wo = ((p * P_MAX + a1)*4 + s)*3;
                                gw1[wo] += fw.x; gw1[wo+1] += fw.y; gw1[wo+2] += fw.z;
                                tg_g2[a2*3] -= fw.x; tg_g2[a2*3+1] -= fw.y; tg_g2[a2*3+2] -= fw.z;
                            }
                        }
                    }
                }
                if (hw2) {
                    eval_lk_m(r, path, lk_pack + (t2 * N_TYPES + t1) * 11, max_dis, iso2, d2);
                    float low = max((1.4f + rad1) * (1.4f + rad1) - 3.709f, 0.0f);
                    float esum = 0.0f, ev[4], tv[4];
                    float3 dwv[4];
                    for (int s = 0; s < 4; ++s) {
                        if (water_valid[(res2 * P_MAX + a2)*4 + s]) {
                            int wo = ((p * P_MAX + a2)*4 + s)*3;
                            dwv[s] = float3(w2[wo], w2[wo+1], w2[wo+2]) - x1;
                            ev[s] = low - dot(dwv[s], dwv[s]);
                            tv[s] = exp(min(ev[s], 0.0f));
                            esum += tv[s];
                        } else { ev[s] = 1.0f; tv[s] = 0.0f; dwv[s] = float3(0); }
                    }
                    float cl = clamp(esum, exp_m3709, 1.0f);
                    float q = -log(cl) / 3.709f;
                    float fr = (1.0f - q * q) * (1.0f - q * q);
                    f_r += (c5 + c6 * fr) * d2;
                    if (esum > exp_m3709 && esum < 1.0f && c6 != 0.0f) {
                        float slp = c6 * iso2 * (4.0f * q * (1.0f - q * q) / (3.709f * cl));
                        for (int s = 0; s < 4; ++s) {
                            if (water_valid[(res2 * P_MAX + a2)*4 + s] && ev[s] < 0.0f) {
                                float3 fw = (-2.0f * slp * tv[s]) * dwv[s];
                                int wo = ((p * P_MAX + a2)*4 + s)*3;
                                gw2[wo] += fw.x; gw2[wo+1] += fw.y; gw2[wo+2] += fw.z;
                                tg_g1[a1*3] -= fw.x; tg_g1[a1*3+1] -= fw.y; tg_g1[a1*3+2] -= fw.z;
                            }
                        }
                    }
                }
                if (hw1 && hw2 && (c7 != 0.0f || c8 != 0.0f)) {
                    float ur = (r2 - (8.0f / 3.0f) * water_dist * water_dist) / 7.28f;
                    float u = clamp(ur, -1.0f, 1.0f);
                    float geom = (1.0f - u * u) * (1.0f - u * u);
                    if (geom > 0.0f) {
                        float esum = 0.0f;
                        for (int s1 = 0; s1 < 4; ++s1) {
                            if (!water_valid[(res1 * P_MAX + a1)*4 + s1]) continue;
                            int wo1 = ((p * P_MAX + a1)*4 + s1)*3;
                            float3 wa = float3(w1[wo1], w1[wo1+1], w1[wo1+2]);
                            for (int s2 = 0; s2 < 4; ++s2) {
                                if (!water_valid[(res2 * P_MAX + a2)*4 + s2]) continue;
                                int wo2 = ((p * P_MAX + a2)*4 + s2)*3;
                                float3 dw = wa - float3(w2[wo2], w2[wo2+1], w2[wo2+2]);
                                esum += exp(min(0.5f - dot(dw, dw), 0.0f));
                            }
                        }
                        float cl = clamp(esum, exp_m26, 1.0f);
                        float qb = -log(cl) / 2.6f;
                        float ov = (1.0f - qb * qb) * (1.0f - qb * qb);
                        float dgeom = (ur > -1.0f && ur < 1.0f)
                            ? (-4.0f * u * (1.0f - u * u) * (2.0f * r / 7.28f)) : 0.0f;
                        float w_bt = c7 * (iso1 + iso2) + c8;
                        f_r += c7 * (ov * geom) * (d1 + d2) + w_bt * ov * dgeom;
                        if (esum > exp_m26 && esum < 1.0f) {
                            float slp = w_bt * geom * (4.0f * qb * (1.0f - qb * qb) / (2.6f * cl));
                            for (int s1 = 0; s1 < 4; ++s1) {
                                if (!water_valid[(res1 * P_MAX + a1)*4 + s1]) continue;
                                int wo1 = ((p * P_MAX + a1)*4 + s1)*3;
                                float3 wa = float3(w1[wo1], w1[wo1+1], w1[wo1+2]);
                                for (int s2 = 0; s2 < 4; ++s2) {
                                    if (!water_valid[(res2 * P_MAX + a2)*4 + s2]) continue;
                                    int wo2 = ((p * P_MAX + a2)*4 + s2)*3;
                                    float3 dw = wa - float3(w2[wo2], w2[wo2+1], w2[wo2+2]);
                                    float eb = 0.5f - dot(dw, dw);
                                    if (eb < 0.0f) {
                                        float3 fw = (-2.0f * slp * exp(eb)) * dw;
                                        gw1[wo1] += fw.x; gw1[wo1+1] += fw.y; gw1[wo1+2] += fw.z;
                                        gw2[wo2] -= fw.x; gw2[wo2+1] -= fw.y; gw2[wo2+2] -= fw.z;
                                    }
                                }
                            }
                        }
                    }
                }
                float3 fc = (f_r / r) * d;
                tg_g1[a1*3] += fc.x; tg_g1[a1*3+1] += fc.y; tg_g1[a1*3+2] += fc.z;
                tg_g2[a2*3] -= fc.x; tg_g2[a2*3+1] -= fc.y; tg_g2[a2*3+2] -= fc.z;
            }
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (lane < B_MAX) {
    int bo = (p * B_MAX + lane) * 3;
    gx1[bo + 0] = tg_g1[lane * 3 + 0]; gx1[bo + 1] = tg_g1[lane * 3 + 1]; gx1[bo + 2] = tg_g1[lane * 3 + 2];
    gx2[bo + 0] = tg_g2[lane * 3 + 0]; gx2[bo + 1] = tg_g2[lane * 3 + 1]; gx2[bo + 2] = tg_g2[lane * 3 + 2];
}
"""

_MSL_ROT_SOURCE = r"""
int lane = thread_position_in_threadgroup.x;
int p = threadgroup_position_in_grid.x;
const int n_out = HAS_BETA ? 9 : 5;
float energies[9];
score_pair_fwd_m<B_MAX, H_MAX, P_MAX, N_TYPES, N_RES, HAS_BETA>(
    rot_xyz, rot_xyz, rot_w, rot_w, k1[p], k2[p], r1[p], r2[p], lane,
    atom_flags, atom_types, atom_props, water_valid, donors, acceptors,
    pair_path_id, bonded_paths_both, bonded_hb_both, lj_pack, lk_pack,
    hb_pair, hb_polys, globals_f, energies);
if (lane == 0) {
    float total = 0.0f;
    for (int t = 0; t < n_out; ++t) total += pair_weights[t] * energies[t];
    out[p] = total;
}
"""

_MSL_ANNEAL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline uint64_t splitmix64_m(thread uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float rand_uniform_m(thread uint64_t& state) {
    return float(splitmix64_m(state) >> 40) * (1.0f / 16777216.0f);
}

// Dekker two-sum double-float (hi + lo) for ~48-bit energy precision in float32 Metal.
inline float2 df_add_m(float2 a, float b) {
    float s = a.x + b;
    float v = s - a.x;
    float err = (a.x - (s - v)) + (b - v);
    float lo = a.y + err;
    float hi = s + lo;
    return float2(hi, lo - (hi - s));
}

inline float2 df_add2_m(float2 a, float2 b) {
    float2 t = df_add_m(a, b.x);
    return df_add_m(t, b.y);
}

inline bool df_less_m(float2 a, float2 b) {
    return (a.x < b.x) || (a.x == b.x && a.y < b.y);
}

inline float2 full_energy_m(const threadgroup int* assign,
                            const device float* one,
                            const device float* pairs,
                            const device int* offsets,
                            const device int* layout,
                            int n_res, int max_deg, int lane) {
    float2 acc = float2(0.0f, 0.0f);
    for (int r = lane; r < n_res; r += 32) {
        int a = assign[r];
        acc = df_add_m(acc, one[offsets[r] + a]);
        float pair_sum = 0.0f;
        for (int d = 0; d < max_deg; ++d) {
            int loff = (r * max_deg + d) * 4;
            int poff = layout[loff + 1];
            if (poff >= 0) {
                int nbr = layout[loff + 0];
                int own_s = layout[loff + 2];
                int oth_s = layout[loff + 3];
                pair_sum += pairs[poff + own_s * a + oth_s * assign[nbr]];
            }
        }
        acc = df_add_m(acc, 0.5f * pair_sum);
    }
    float hi_sum = simd_sum(acc.x);
    float lo_sum = simd_sum(acc.y);
    return df_add_m(float2(hi_sum, 0.0f), lo_sum);
}
"""

_MSL_ANNEAL_SOURCE = r"""
int lane = thread_position_in_threadgroup.x;
int traj = threadgroup_position_in_grid.x;
int n_res = meta[0], max_deg = meta[1], n_rot = meta[2];
int outer_iters = meta[3], inner_factor = meta[4];
uint64_t seed_base = (uint64_t(uint(meta[5])) << 32) | uint64_t(uint(meta[6]));
uint64_t rng = seed_base ^ (uint64_t(traj + 1) * 0x9e3779b97f4a7c15ULL);

threadgroup int cur_a[MAX_RES];
threadgroup int best_a[MAX_RES];
threadgroup int prop_buf[3]; // (r, cand, accept_flag)

if (lane == 0) {
    for (int r = 0; r < n_res; ++r) {
        int c = counts[r];
        int choice = (c > 1) ? int(splitmix64_m(rng) % uint64_t(c)) : 0;
        cur_a[r] = choice;
        best_a[r] = choice;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float2 cur_e = full_energy_m(cur_a, one, pairs, offsets, layout, n_res, max_deg, lane);
float2 best_e = cur_e;
int n_accepts = 0;
int inner_steps = inner_factor * n_rot;

for (int it = 0; it <= outer_iters; ++it) {
    bool quench = (it == outer_iters);
    if (quench) {
        for (int r = lane; r < n_res; r += 32) cur_a[r] = best_a[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur_e = full_energy_m(cur_a, one, pairs, offsets, layout, n_res, max_deg, lane);
    }
    float temp = quench ? 1.0f : (99.7f * exp(-float(it)) + 0.3f);
    int n_steps = quench ? n_rot : inner_steps;

    for (int s = 0; s < n_steps; ++s) {
        float u = 0.0f;
        if (lane == 0) {
            int p_idx = quench ? s : int(splitmix64_m(rng) % uint64_t(n_rot));
            prop_buf[0] = all_res[p_idx];
            prop_buf[1] = all_loc[p_idx];
            u = rand_uniform_m(rng);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int r = prop_buf[0];
        int cand = prop_buf[1];
        int prev = cur_a[r];

        float prev_pair = 0.0f;
        float delta_pair = 0.0f;
        for (int d = lane; d < max_deg; d += 32) {
            int loff = (r * max_deg + d) * 4;
            int poff = layout[loff + 1];
            if (poff >= 0) {
                int nbr = layout[loff + 0];
                int own_s = layout[loff + 2];
                int oth_s = layout[loff + 3];
                int oth = cur_a[nbr];
                float old_v = pairs[poff + own_s * prev + oth_s * oth];
                float new_v = pairs[poff + own_s * cand + oth_s * oth];
                prev_pair += old_v;
                delta_pair += (new_v - old_v);
            }
        }
        prev_pair = simd_sum(prev_pair);
        delta_pair = simd_sum(delta_pair);

        int accepted = 0;
        float delta = 0.0f;
        if (lane == 0) {
            float e_old = one[offsets[r] + prev] + prev_pair;
            delta = (one[offsets[r] + cand] - one[offsets[r] + prev]) + delta_pair;
            float norm_d = (e_old > 1.0f) ? (delta / e_old) : delta;
            bool acc = (delta < 0.0f) || (!quench && (u < exp(min(-norm_d / temp, 0.0f))));
            accepted = acc ? 1 : 0;
            prop_buf[2] = accepted;
            if (acc) cur_a[r] = cand;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        accepted = prop_buf[2];
        delta = simd_broadcast(delta, 0);
        if (accepted != 0) {
            cur_e = df_add_m(cur_e, delta);
            n_accepts += 1;
            if (n_accepts > 1000) {
                cur_e = full_energy_m(cur_a, one, pairs, offsets, layout, n_res, max_deg, lane);
                n_accepts = 0;
            }
            if (df_less_m(cur_e, best_e)) {
                best_e = cur_e;
                for (int rr = lane; rr < n_res; rr += 32) best_a[rr] = cur_a[rr];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

float2 final_e = full_energy_m(best_a, one, pairs, offsets, layout, n_res, max_deg, lane);
for (int r = lane; r < n_res; r += 32) {
    best_out[traj * n_res + r] = best_a[r];
}
if (lane == 0) {
    energy_out[traj] = final_e.x + final_e.y;
}
"""

_COMMON_TOPO_NAMES = [
    "atom_flags",
    "atom_types",
    "atom_props",
    "water_valid",
    "donors",
    "acceptors",
    "pair_path_id",
    "bonded_paths_both",
    "bonded_hb_both",
    "lj_pack",
    "lk_pack",
    "hb_pair",
    "hb_polys",
    "globals_f",
]


@cache
def _compiled_metal_kernels() -> tuple[Any, Any, Any]:
    mx = _mlx_module()
    assert mx is not None
    fwd = mx.fast.metal_kernel(
        name="tmol_block_pair_fwd_metal",
        input_names=["xyz1", "xyz2", "w1", "w2", "r1", "r2", "pair_valid", *_COMMON_TOPO_NAMES],
        output_names=["out"],
        header=_MSL_HEADER,
        source=_MSL_FWD_SOURCE,
    )
    bwd = mx.fast.metal_kernel(
        name="tmol_block_pair_bwd_metal",
        input_names=["xyz1", "xyz2", "w1", "w2", "r1", "r2", "pair_valid", "cot", *_COMMON_TOPO_NAMES],
        output_names=["gx1", "gx2", "gw1", "gw2"],
        header=_MSL_HEADER,
        source=_MSL_BWD_SOURCE,
    )
    rot = mx.fast.metal_kernel(
        name="tmol_rotamer_pairs_metal",
        input_names=["rot_xyz", "rot_w", "k1", "k2", "r1", "r2", "pair_weights", *_COMMON_TOPO_NAMES],
        output_names=["out"],
        header=_MSL_HEADER,
        source=_MSL_ROT_SOURCE,
    )
    return fwd, bwd, rot


def _pack_metal_topo_buffers(topo: BlockTopology) -> tuple[Array, ...]:
    """Pack topology + global tables into 14 buffers (keeps total Metal args <= 26 < 31)."""
    lj_pack, lk_pack, elec_g, hb_pair, hb_polys, hb_g = packed_kernel_tables(topo.platform)
    atom_flags = (
        topo.atom_mask.astype(jnp.uint8)
        | (topo.region_a.astype(jnp.uint8) << 1)
        | (topo.region_b.astype(jnp.uint8) << 2)
    )
    atom_props = jnp.stack((topo.lj_radius.astype(jnp.float32), topo.charges.astype(jnp.float32)), axis=-1)
    water_valid = topo.water_valid.astype(jnp.uint8)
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
        water_valid,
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


def _to_mx(*arrays: Any) -> list[Any]:
    mx = _mlx_module()
    assert mx is not None
    return [mx.array(np.ascontiguousarray(np.asarray(a))) for a in arrays]


@cache
def _compiled_anneal_kernel() -> Any:
    mx = _mlx_module()
    assert mx is not None
    return mx.fast.metal_kernel(
        name="tmol_anneal_metal",
        input_names=["one", "pairs", "counts", "offsets", "layout", "all_res", "all_loc", "meta"],
        output_names=["best_out", "energy_out"],
        header=_MSL_ANNEAL_HEADER,
        source=_MSL_ANNEAL_SOURCE,
    )


def metal_anneal(
    one: np.ndarray,
    pairs: np.ndarray,
    counts: np.ndarray,
    layout: np.ndarray,
    all_residues: np.ndarray,
    all_local: np.ndarray,
    *,
    seed: int,
    outer_iterations: int,
    inner_factor: int,
    n_trajectories: int = 1,
) -> np.ndarray | None:
    """Run parallel 32-lane SIMD-group simulated annealing on Apple Silicon Metal GPU."""
    n_res = len(counts)
    n_rot = len(all_local)
    if not metal_available() or n_res == 0 or n_rot == 0 or n_trajectories <= 0 or n_res > 2048:
        return None
    mx = _mlx_module()
    assert mx is not None
    max_res_cap = 1 << max(6, (n_res - 1).bit_length())
    max_deg = int(layout.shape[1]) if layout.ndim >= 2 else 0
    pairs_in = np.asarray(pairs, np.float32) if len(pairs) > 0 else np.zeros((1,), np.float32)
    layout_in = np.asarray(layout, np.int32) if max_deg > 0 else np.full((n_res, 1, 4), -1, np.int32)
    offsets = (np.cumsum(counts, dtype=np.int32) - counts.astype(np.int32)).astype(np.int32)
    seed_u64 = int(seed) & ((1 << 64) - 1)
    meta = np.asarray(
        [
            n_res,
            max_deg,
            n_rot,
            outer_iterations,
            inner_factor,
            (seed_u64 >> 32) & 0xFFFFFFFF,
            seed_u64 & 0xFFFFFFFF,
        ],
        dtype=np.int32,
    )
    kernel = _compiled_anneal_kernel()
    best_out, energy_out = kernel(
        inputs=_to_mx(
            np.asarray(one, np.float32),
            pairs_in,
            np.asarray(counts, np.int32),
            offsets,
            layout_in,
            np.asarray(all_residues, np.int32),
            np.asarray(all_local, np.int32),
            meta,
        ),
        template=[("MAX_RES", max_res_cap)],
        grid=(32 * n_trajectories, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_trajectories, n_res), (n_trajectories,)],
        output_dtypes=[mx.int32, mx.float32],
    )
    mx.eval(best_out, energy_out)
    best_idx = int(np.argmin(np.asarray(energy_out, dtype=np.float32)))
    return np.asarray(best_out[best_idx], dtype=np.int32)


_TOPO_UNBATCHED_NDIMS = (2, 2, 3, 3, 3, 3, 2, 4, 4, 2, 2, 2, 3, 1)


def _flat_pair_idx(mx: Any, arr: Any, bsz: int, n_pairs: int) -> Any:
    return (mx.broadcast_to(arr, (bsz, n_pairs)) if arr.ndim == 1 else arr).reshape(bsz * n_pairs)


def _slice_pose_topo(topo: Sequence[Any], b: int) -> list[Any]:
    return [arr[b] if arr.ndim > nd else arr for arr, nd in zip(topo, _TOPO_UNBATCHED_NDIMS, strict=True)]


def _mx_block_pair_fwd(tmpl: list[tuple[str, Any]], n_out: int, *mx_args: Any) -> Any:
    """Native MLX handler for ``tmol_block_pair_fwd_metal`` (supports unbatched & vmapped inputs)."""
    mx = _mlx_module()
    assert mx is not None
    fwd_k, _, _ = _compiled_metal_kernels()
    xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo = mx_args
    pv = pair_valid.astype(mx.uint8)

    def _run(x1: Any, x2: Any, wa: Any, wb: Any, ra: Any, rb: Any, pva: Any, t_args: Sequence[Any]) -> Any:
        n_p = x1.shape[0]
        (out,) = fwd_k(
            inputs=[x1, x2, wa, wb, ra, rb, pva, *t_args],
            template=tmpl,
            grid=(32 * n_p, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(n_p, n_out)],
            output_dtypes=[mx.float32],
        )
        return out

    if xyz1.ndim == 3:
        return _run(xyz1, xyz2, w1, w2, r1, r2, pv, topo)
    bsz, n_pairs = xyz1.shape[0], xyz1.shape[1]
    if topo[0].ndim == 2:
        bp = bsz * n_pairs
        out = _run(
            xyz1.reshape(bp, *xyz1.shape[2:]),
            xyz2.reshape(bp, *xyz2.shape[2:]),
            w1.reshape(bp, *w1.shape[2:]),
            w2.reshape(bp, *w2.shape[2:]),
            _flat_pair_idx(mx, r1, bsz, n_pairs),
            _flat_pair_idx(mx, r2, bsz, n_pairs),
            _flat_pair_idx(mx, pv, bsz, n_pairs),
            topo,
        )
        return out.reshape(bsz, n_pairs, n_out)
    outs = [
        _run(
            xyz1[b],
            xyz2[b],
            w1[b],
            w2[b],
            r1[b] if r1.ndim > 1 else r1,
            r2[b] if r2.ndim > 1 else r2,
            pv[b] if pv.ndim > 1 else pv,
            _slice_pose_topo(topo, b),
        )
        for b in range(bsz)
    ]
    return mx.stack(outs, axis=0)


def _mx_block_pair_bwd(tmpl: list[tuple[str, Any]], *mx_args: Any) -> tuple[Any, Any, Any, Any]:
    """Native MLX handler for ``tmol_block_pair_bwd_metal`` (supports unbatched & vmapped inputs)."""
    mx = _mlx_module()
    assert mx is not None
    _, bwd_k, _ = _compiled_metal_kernels()
    xyz1, xyz2, w1, w2, r1, r2, pair_valid, cot, *topo = mx_args
    pv = pair_valid.astype(mx.uint8)
    cot_f = cot.astype(mx.float32)

    def _run(
        x1: Any, x2: Any, wa: Any, wb: Any, ra: Any, rb: Any, pva: Any, cf: Any, t_args: Sequence[Any]
    ) -> tuple[Any, Any, Any, Any]:
        n_p = x1.shape[0]
        gx1, gx2, gw1, gw2 = bwd_k(
            inputs=[x1, x2, wa, wb, ra, rb, pva, cf, *t_args],
            template=tmpl,
            grid=(32 * n_p, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[x1.shape, x2.shape, wa.shape, wb.shape],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
        )
        return gx1, gx2, gw1, gw2

    if xyz1.ndim == 3:
        return _run(xyz1, xyz2, w1, w2, r1, r2, pv, cot_f, topo)
    bsz, n_pairs = xyz1.shape[0], xyz1.shape[1]
    if topo[0].ndim == 2:
        bp = bsz * n_pairs
        cot_b = mx.broadcast_to(cot_f, (bsz, n_pairs, cot_f.shape[-1])) if cot_f.ndim == 2 else cot_f
        gx1, gx2, gw1, gw2 = _run(
            xyz1.reshape(bp, *xyz1.shape[2:]),
            xyz2.reshape(bp, *xyz2.shape[2:]),
            w1.reshape(bp, *w1.shape[2:]),
            w2.reshape(bp, *w2.shape[2:]),
            _flat_pair_idx(mx, r1, bsz, n_pairs),
            _flat_pair_idx(mx, r2, bsz, n_pairs),
            _flat_pair_idx(mx, pv, bsz, n_pairs),
            cot_b.reshape(bp, cot_f.shape[-1]),
            topo,
        )
        return gx1.reshape(xyz1.shape), gx2.reshape(xyz2.shape), gw1.reshape(w1.shape), gw2.reshape(w2.shape)
    rows = [
        _run(
            xyz1[b],
            xyz2[b],
            w1[b],
            w2[b],
            r1[b] if r1.ndim > 1 else r1,
            r2[b] if r2.ndim > 1 else r2,
            pv[b] if pv.ndim > 1 else pv,
            cot_f[b] if cot_f.ndim > 2 else cot_f,
            _slice_pose_topo(topo, b),
        )
        for b in range(bsz)
    ]
    return tuple(mx.stack([r[i] for r in rows], axis=0) for i in range(4))  # type: ignore[return-value]


_MLX_STAGE_CACHE: dict[Any, Any] = {}


def run_mlx_stage(cache_key: Any, fn: Callable[..., Any], *args: Any) -> Any:
    """Compile (cached) and execute ``fn(*args)`` entirely on Apple Silicon GPU via highpairformer.jax._mlx."""
    hpf_mlx = _hpf_mlx_module()
    assert hpf_mlx is not None
    leaves, treedef = jax.tree.flatten(args)
    sig = (
        cache_key,
        treedef,
        tuple((leaf.shape, str(leaf.dtype)) if hasattr(leaf, "shape") else type(leaf) for leaf in leaves),
    )
    exe = _MLX_STAGE_CACHE.get(sig)
    if exe is None:
        exe = hpf_mlx.compile_stage(fn, args)
        if len(_MLX_STAGE_CACHE) >= 32:
            _MLX_STAGE_CACHE.clear()
        _MLX_STAGE_CACHE[sig] = exe
    return exe(*args)


@cache
def _cached_metal_block_fn(
    block_size: int, heavy_size: int, polar_size: int, n_types: int, n_res: int, has_beta: bool
) -> Callable[..., Array]:
    n_out = 9 if has_beta else 5
    tmpl = [
        ("B_MAX", block_size),
        ("H_MAX", heavy_size),
        ("P_MAX", polar_size),
        ("N_TYPES", n_types),
        ("N_RES", n_res),
        ("HAS_BETA", has_beta),
    ]
    tag = f"{block_size}_{heavy_size}_{polar_size}_{n_types}_{n_res}_{int(has_beta)}"
    fwd_name = f"tmol_mlx_bp_fwd_{tag}"
    bwd_name = f"tmol_mlx_bp_bwd_{tag}"

    # Register native MLX Metal handlers into highpairformer.jax._mlx (zero CPU<->GPU copies!).
    hpf_mlx = _hpf_mlx_module()
    if hpf_mlx is not None:
        hpf_mlx._register_custom(fwd_name, partial(_mx_block_pair_fwd, tmpl, n_out), nin=21, nout=1)
        hpf_mlx._register_custom(bwd_name, partial(_mx_block_pair_bwd, tmpl), nin=22, nout=4)

    def _fwd_mlx_stub(
        xyz1: Array,
        xyz2: Array,
        w1: Array,
        w2: Array,
        r1: Array,
        r2: Array,
        pair_valid: Array,
        *topo_bufs: Array,
    ) -> Array:
        # Depend on traced xyz1 so partial-eval cannot constant-fold away the named jit node.
        zero = jnp.sum(xyz1, axis=(-2, -1)) * 0.0
        return jnp.broadcast_to(zero[:, None], (len(r1), n_out))

    _fwd_mlx_stub.__name__ = fwd_name
    _fwd_mlx_jit = jax.jit(_fwd_mlx_stub, inline=False, keep_unused=True)

    def _bwd_mlx_stub(
        xyz1: Array,
        xyz2: Array,
        w1: Array,
        w2: Array,
        r1: Array,
        r2: Array,
        pair_valid: Array,
        cot: Array,
        *topo_bufs: Array,
    ) -> tuple[Array, Array, Array, Array]:
        z = jnp.sum(cot) * 0.0
        return xyz1 * z, xyz2 * z, w1 * z, w2 * z

    _bwd_mlx_stub.__name__ = bwd_name
    _bwd_mlx_jit = jax.jit(_bwd_mlx_stub, inline=False, keep_unused=True)

    def _run_fwd_host(
        xyz1: Any,
        xyz2: Any,
        w1: Any,
        w2: Any,
        r1: Any,
        r2: Any,
        pair_valid: Any,
        *topo_bufs: Any,
    ) -> np.ndarray:
        mx = _mlx_module()
        assert mx is not None
        out = _mx_block_pair_fwd(
            tmpl, n_out, *_to_mx(xyz1, xyz2, w1, w2, r1, r2, np.asarray(pair_valid, np.uint8), *topo_bufs)
        )
        mx.eval(out)
        return np.asarray(out, dtype=np.float32)

    def _run_bwd_host(
        xyz1: Any,
        xyz2: Any,
        w1: Any,
        w2: Any,
        r1: Any,
        r2: Any,
        pair_valid: Any,
        cot: Any,
        *topo_bufs: Any,
    ) -> tuple[np.ndarray, ...]:
        mx = _mlx_module()
        assert mx is not None
        outs = _mx_block_pair_bwd(
            tmpl, *_to_mx(xyz1, xyz2, w1, w2, r1, r2, np.asarray(pair_valid, np.uint8), cot, *topo_bufs)
        )
        mx.eval(*outs)
        return tuple(np.asarray(o, dtype=np.float32) for o in outs)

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
        if _is_hpf_tracing():
            return _fwd_mlx_jit(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs)
        return jax.pure_callback(
            _run_fwd_host,
            jax.ShapeDtypeStruct((len(r1), n_out), jnp.float32),
            xyz1,
            xyz2,
            w1,
            w2,
            r1,
            r2,
            pair_valid,
            *topo_bufs,
            vmap_method="sequential",
        )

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
        y = (
            _fwd_mlx_jit(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs)
            if _is_hpf_tracing()
            else _eval(xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs)
        )
        return y, (xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs)

    def _bwd(res: tuple[Array, ...], cotangent: Array) -> tuple[Array | None, ...]:
        xyz1, xyz2, w1, w2, r1, r2, pair_valid, *topo_bufs = res
        cot32 = cotangent.astype(jnp.float32)
        if _is_hpf_tracing():
            gx1, gx2, gw1, gw2 = _bwd_mlx_jit(xyz1, xyz2, w1, w2, r1, r2, pair_valid, cot32, *topo_bufs)
            return (gx1, gx2, gw1, gw2, None, None, None, *((None,) * len(topo_bufs)))
        out_types = (
            jax.ShapeDtypeStruct(xyz1.shape, jnp.float32),
            jax.ShapeDtypeStruct(xyz2.shape, jnp.float32),
            jax.ShapeDtypeStruct(w1.shape, jnp.float32),
            jax.ShapeDtypeStruct(w2.shape, jnp.float32),
        )
        gx1, gx2, gw1, gw2 = jax.pure_callback(
            _run_bwd_host,
            out_types,
            xyz1,
            xyz2,
            w1,
            w2,
            r1,
            r2,
            pair_valid,
            cot32,
            *topo_bufs,
            vmap_method="sequential",
        )
        return (gx1, gx2, gw1, gw2, None, None, None, *((None,) * len(topo_bufs)))

    _eval.defvjp(_fwd, _bwd)
    return _eval


def metal_score_block_pairs(
    topo: BlockTopology,
    xyz1: Array,
    xyz2: Array,
    r1: Array,
    r2: Array,
    pair_valid: Array,
    *,
    w1: Array | None = None,
    w2: Array | None = None,
) -> Array:
    """Evaluate block-pair energies (+ analytic custom_vjp backward) via MLX Metal kernel."""
    p_len = len(r1)
    w1_in = jnp.zeros((p_len, topo.polar_size, 4, 3), jnp.float32) if w1 is None else w1
    w2_in = jnp.zeros((p_len, topo.polar_size, 4, 3), jnp.float32) if w2 is None else w2
    fn = _cached_metal_block_fn(
        topo.block_size, topo.heavy_size, topo.polar_size, topo.radial.n_types, topo.n_res, topo.has_beta2016
    )
    return fn(xyz1, xyz2, w1_in, w2_in, r1, r2, pair_valid, *_pack_metal_topo_buffers(topo))


def metal_score_rotamer_pairs(
    topo: BlockTopology,
    weights: Array,
    rot_xyz: Array,
    rot_waters: Array | None,
    k1: Array,
    k2: Array,
    r1: Array,
    r2: Array,
) -> Array:
    """Evaluate all rotamer pair jobs in one Apple Silicon Metal dispatch (zero gather copies)."""
    n_jobs = len(k1)
    if n_jobs == 0:
        return jnp.zeros((0,), jnp.float32)
    mx = _mlx_module()
    assert mx is not None
    _, _, rot_k = _compiled_metal_kernels()
    pw = jnp.concatenate((weights[:5], weights[10:14])) if topo.has_beta2016 else weights[:5]
    rw = jnp.zeros((1, topo.polar_size, 4, 3), jnp.float32) if rot_waters is None else rot_waters
    tmpl = [
        ("B_MAX", topo.block_size),
        ("H_MAX", topo.heavy_size),
        ("P_MAX", topo.polar_size),
        ("N_TYPES", topo.radial.n_types),
        ("N_RES", topo.n_res),
        ("HAS_BETA", topo.has_beta2016),
    ]
    (out,) = rot_k(
        inputs=_to_mx(rot_xyz, rw, k1, k2, r1, r2, pw, *_pack_metal_topo_buffers(topo)),
        template=tmpl,
        grid=(32 * n_jobs, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_jobs,)],
        output_dtypes=[mx.float32],
    )
    mx.eval(out)
    return jnp.asarray(np.asarray(out, dtype=np.float32))
