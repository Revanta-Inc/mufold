"""Two-level Woodbury-Schur Gaussian process engine and Sylvester marginal likelihood.

Uses static-padded ``[L_pad, T_max]`` buffers so JAX compiles each bucket once:
  1. Single ``V_flat^T @ V_flat`` GEMM for ``P_sum`` (avoids ``[L, T, T]`` allocation).
  2. Exact Sylvester NLL + ``jax.value_and_grad`` with padding-safe double-``where`` and
     singularity-free Matérn-5/2 JVP.
  3. Single batched Woodbury solve producing posterior mean and all Matheron pathwise samples.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

from .basis import matern52_from_sqdist
from .scalar_gp import fit_lml_lbfgs

__all__ = [
    "SFP_THETA_INIT",
    "build_phi_base",
    "channel_totals",
    "compute_d2_tables",
    "compute_g0_base",
    "fit_sfp_lml_analytical",
    "local_mean_proj",
    "local_prior_proj",
    "sylvester_nll",
    "sylvester_nll_and_grad",
    "unpack_sfp_theta",
    "woodbury_apply_batch",
    "woodbury_factorize",
    "woodbury_posterior_and_matheron",
]

_PREC = jax.lax.Precision.HIGHEST

# Log-space LogNormal MAP priors: [log_s1, log_s_ctx, log_s2, log_s_g, log_ell_g, log_s_loc, log_s_gind, log_s_gkey].
SFP_THETA_INIT = jnp.array([-0.3, -1.0, -1.2, -0.3, 0.0, -2.5, -3.5, -4.0], dtype=jnp.float32)
_SFP_ALT_INIT = jnp.array([-0.3, -1.0, -1.2, -0.3, 0.4, -1.5, -1.5, -1.5], dtype=jnp.float32)
_SFP_PRIOR_SIG = jnp.array([1.2, 1.2, 1.2, 1.2, 0.70, 1.5, 1.5, 1.5], dtype=jnp.float32)


def unpack_sfp_theta(theta: jax.Array) -> tuple[jax.Array, ...]:
    """Unpack 8 log-space hyperparameters into positive kernel and noise scales."""
    v = jnp.exp(jnp.clip(theta, -10.0, 4.0))
    return (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])


def _col_scales(
    s1: jax.Array, s_ctx: jax.Array, s2: jax.Array, r1: int, d_max: int, re: int, dtype: jnp.dtype
) -> jax.Array:
    return jnp.concatenate(
        [
            jnp.full((r1,), s1, dtype=dtype),
            jnp.full((d_max * re,), s_ctx, dtype=dtype),
            jnp.full((d_max * re * re,), s2, dtype=dtype),
        ]
    )


@jax.jit
def build_phi_base(
    seqs_pad: jax.Array,  # int32[T_max, L_pad]
    phi1: jax.Array,  # float32[20, r1]
    phie: jax.Array,  # float32[20, re]
    neighbors: jax.Array,  # int32[L_pad, d_max]
    nb_weights: jax.Array,  # float32[L_pad, d_max]
    free_mask: jax.Array,  # bool[L_pad]
    valid_mask: jax.Array,  # bool[T_max]
) -> jax.Array:
    """Assemble unscaled primal star features ``Phi_base[L_pad, T_max, p]``."""
    T_max, L_pad = seqs_pad.shape
    re, d_max = phie.shape[1], neighbors.shape[1]
    fm = free_mask.astype(phi1.dtype)[None, :, None]
    vm = valid_mask.astype(phi1.dtype)[:, None, None]
    U_m = phi1[seqs_pad] * fm * vm
    E_m = phie[seqs_pad] * fm * vm

    self_blk = jnp.swapaxes(U_m, 0, 1)
    E_nb = jnp.swapaxes(E_m[:, neighbors, :], 0, 1)
    w_nb = nb_weights[:, None, :, None]
    site_ok = free_mask.astype(phi1.dtype)[:, None, None, None]

    ctx_blk = (E_nb * w_nb * site_ok).reshape(L_pad, T_max, d_max * re)
    E_self = jnp.swapaxes(E_m, 0, 1)[:, :, None, :, None]
    pair_blk = (E_self * E_nb[:, :, :, None, :] * w_nb[..., None] * site_ok[..., None]).reshape(
        L_pad, T_max, d_max * re * re
    )
    return jnp.concatenate([self_blk, ctx_blk, pair_blk], axis=-1)


@jax.jit
def compute_g0_base(
    Phi_base: jax.Array,  # [L_pad, T_max, p]
    mismatch_mult: jax.Array,  # [T_max]
    valid_mask: jax.Array,  # bool[T_max]
    site_mask: jax.Array,  # bool[L_pad]
    site_het_inv: jax.Array | None = None,
) -> jax.Array:
    """Compute unscaled local Gram ``G0_base[L_pad, p, p] = sum_t Phi_i[t]^T Phi_i[t] / (m_t * het_i)``."""
    inv_m = jnp.where(valid_mask, 1.0 / jnp.maximum(mismatch_mult, 1e-6), 0.0)
    site_w = site_mask.astype(Phi_base.dtype)
    if site_het_inv is not None:
        site_w = site_het_inv * site_w
    w = inv_m[None, :] * site_w[:, None]
    return jnp.einsum("ltp,ltq->lpq", Phi_base * w[:, :, None], Phi_base, precision=_PREC)


def woodbury_factorize(
    Phi_base: jax.Array,  # [L_pad, T_max, p]
    G0_weighted: jax.Array,  # [L_pad, p, p]
    col_scales: jax.Array,  # [p]
    K_glob_raw: jax.Array,  # [T_max, T_max]
    inv_d: jax.Array,  # [L_pad, T_max]
    valid_mask: jax.Array,  # bool[T_max]
    site_mask: jax.Array,  # bool[L_pad]
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Two-level Woodbury-Schur factorization using a single ``V_flat^T @ V_flat`` GEMM."""
    L_pad, T_max, p = Phi_base.shape
    dtype = Phi_base.dtype
    eye_p, eye_T = jnp.eye(p, dtype=dtype), jnp.eye(T_max, dtype=dtype)

    A_all = eye_p[None, :, :] + (col_scales[None, :, None] * G0_weighted) * col_scales[None, None, :]
    A_all = 0.5 * (A_all + jnp.swapaxes(A_all, -1, -2))
    a_jit = jnp.where(site_mask, 1e-5 * jnp.sum(jnp.diagonal(A_all, axis1=-2, axis2=-1), axis=-1), 0.0)
    L_A = jnp.linalg.cholesky(A_all + a_jit[:, None, None] * eye_p[None, :, :])

    Phi_Dinv_T = jnp.swapaxes(Phi_base * (inv_d[:, :, None] * col_scales[None, None, :]), 1, 2)
    V_all = jax.scipy.linalg.solve_triangular(L_A, Phi_Dinv_T, lower=True)

    V_flat = V_all.reshape(L_pad * p, T_max)
    d_sum = jnp.sum(inv_d, axis=0)
    P_sum = jnp.diag(d_sum * (1.0 + 1e-5)) - jnp.matmul(V_flat.T, V_flat, precision=_PREC)
    P_sum = 0.5 * (P_sum + P_sum.T)

    pair_valid = valid_mask[:, None] & valid_mask[None, :]
    K_glob_safe = jnp.where(pair_valid, K_glob_raw + 1e-6 * eye_T, eye_T)
    L_g = jnp.linalg.cholesky(K_glob_safe) * valid_mask.astype(dtype)[:, None]

    M = eye_T + jnp.matmul(L_g.T, jnp.matmul(P_sum, L_g, precision=_PREC), precision=_PREC)
    M = 0.5 * (M + M.T)
    n_valid = jnp.maximum(jnp.sum(valid_mask.astype(dtype)), 1.0)
    m_diag_mean = jnp.sum(jnp.where(valid_mask, jnp.diag(M), 0.0)) / n_valid
    m_jit = 1e-5 * jnp.maximum(m_diag_mean, 1.0)
    L_M = jnp.linalg.cholesky(M + jnp.diag(jnp.where(valid_mask, m_jit, 0.0)))

    active_it = site_mask[:, None] & valid_mask[None, :]
    logdet_D = -jnp.sum(jnp.where(active_it, jnp.log(jnp.where(active_it, inv_d, 1.0)), 0.0))
    logdet_A = 2.0 * jnp.sum(
        jnp.where(site_mask[:, None], jnp.log(jnp.maximum(jnp.diagonal(L_A, axis1=-2, axis2=-1), 1e-30)), 0.0)
    )
    logdet_M = 2.0 * jnp.sum(jnp.where(valid_mask, jnp.log(jnp.maximum(jnp.diag(L_M), 1e-30)), 0.0))
    return V_all, L_g, L_M, logdet_D + logdet_A + logdet_M


def woodbury_apply_batch(
    R_batch: jax.Array,  # [K, L_pad, T_max]
    V_all: jax.Array,  # [L_pad, p, T_max]
    L_g: jax.Array,  # [T_max, T_max]
    L_M: jax.Array,  # [T_max, T_max]
    inv_d: jax.Array,  # [L_pad, T_max]
) -> jax.Array:
    """Apply exact ``C^{-1}`` to ``K`` right-hand sides ``[K, L_pad, T_max]`` in one batched pass."""
    VR = jnp.einsum("lpt,klt->klp", V_all, R_batch, precision=_PREC)
    Z = inv_d[None, :, :] * R_batch - jnp.einsum("lpt,klp->klt", V_all, VR, precision=_PREC)
    tmp = jax.scipy.linalg.cho_solve((L_M, True), jnp.matmul(L_g.T, jnp.sum(Z, axis=1).T, precision=_PREC))
    u = jnp.matmul(L_g, tmp, precision=_PREC).T
    Vu = jnp.einsum("lpt,kt->klp", V_all, u, precision=_PREC)
    return Z - (inv_d[None, :, :] * u[:, None, :] - jnp.einsum("lpt,klp->klt", V_all, Vu, precision=_PREC))


def sylvester_nll(
    theta: jax.Array,  # [8]
    Phi_base: jax.Array,  # [L_pad, T_max, p]
    G0_base_unit: jax.Array,  # [L_pad, p, p]
    R_res: jax.Array,  # [L_pad, T_max]
    d2_global: jax.Array,  # [T_max, T_max]
    crn_mat: jax.Array,  # [T_max, T_max]
    mismatch_mult: jax.Array,  # [T_max]
    valid_mask: jax.Array,  # bool[T_max]
    site_mask: jax.Array,  # bool[L_pad]
    r1: int,
    d_max: int,
    re: int,
    site_het: jax.Array | None = None,
) -> jax.Array:
    """Exact Sylvester negative log marginal likelihood + LogNormal MAP prior."""
    L_pad, T_max, _ = Phi_base.shape
    dtype = Phi_base.dtype
    s1, s_ctx, s2, s_g, ell_g, s_loc, s_gind, s_gkey = unpack_sfp_theta(theta)
    col_scales = _col_scales(s1, s_ctx, s2, r1, d_max, re, dtype)

    s_loc2 = s_loc * s_loc
    het = jnp.ones((L_pad,), dtype=dtype) if site_het is None else site_het.astype(dtype)
    active_it = site_mask[:, None] & valid_mask[None, :]
    D_it = s_loc2 * het[:, None] * jnp.maximum(mismatch_mult[None, :], 1e-6)
    inv_d = jnp.where(active_it, 1.0 / D_it, 0.0)

    K_mat = matern52_from_sqdist(d2_global / (ell_g * ell_g))
    K_glob_raw = (s_g * s_g) * K_mat + (s_gind * s_gind) * jnp.eye(T_max, dtype=dtype) + (s_gkey * s_gkey) * crn_mat

    V_all, L_g, L_M, logdet = woodbury_factorize(
        Phi_base, G0_base_unit / s_loc2, col_scales, K_glob_raw, inv_d, valid_mask, site_mask
    )
    alpha = woodbury_apply_batch(R_res[None, :, :], V_all, L_g, L_M, inv_d)[0]
    n_obs = jnp.sum(active_it.astype(dtype))
    nll = 0.5 * (jnp.sum(R_res * alpha) + logdet + n_obs * jnp.log(2.0 * jnp.pi))
    prior = 0.5 * jnp.sum(((theta - SFP_THETA_INIT.astype(dtype)) / _SFP_PRIOR_SIG.astype(dtype)) ** 2)
    return nll + prior


sylvester_nll_and_grad = jax.value_and_grad(sylvester_nll)
_sylvester_nll_and_grad_jit = functools.partial(jax.jit, static_argnames=("r1", "d_max", "re"))(sylvester_nll_and_grad)


def fit_sfp_lml_analytical(
    theta_init: jax.Array,
    Phi_base: jax.Array,
    G0_base_unit: jax.Array,
    R_res: jax.Array,
    d2_global: jax.Array,
    crn_mat: jax.Array,
    mismatch_mult: jax.Array,
    valid_mask: jax.Array,
    site_mask: jax.Array,
    *,
    r1: int,
    d_max: int,
    re: int,
    n_steps: int,
    site_het: jax.Array | None = None,
    multi_start: bool = False,
    n_free: int | None = None,
) -> tuple[jax.Array, float]:
    """Bounded L-BFGS-B Sylvester LML optimizer calling a single JIT-compiled value_and_grad."""
    L_free = max(float(jnp.sum(site_mask) if n_free is None else n_free), 1.0)
    ell_min = float(np.clip(np.sqrt(2.0 / L_free), 0.10, 0.50))
    bounds = [
        (-6.0, 2.0),
        (-6.0, 2.0),
        (-6.0, 2.0),
        (-6.0, 2.0),
        (float(np.log(ell_min)), float(np.log(10.0))),
        (-3.0, 1.5),
        (-6.0, 1.0),
        (-6.0, 1.0),
    ]
    return fit_lml_lbfgs(
        lambda th: _sylvester_nll_and_grad_jit(
            th,
            Phi_base,
            G0_base_unit,
            R_res,
            d2_global,
            crn_mat,
            mismatch_mult,
            valid_mask,
            site_mask,
            r1=r1,
            d_max=d_max,
            re=re,
            site_het=site_het,
        ),
        theta_init,
        bounds,
        maxiter=n_steps,
        alt_start=_SFP_ALT_INIT if multi_start else None,
    )


@functools.partial(jax.jit, static_argnames=("r1", "d_max", "re"))
def woodbury_posterior_and_matheron(
    theta: jax.Array,
    Phi_base: jax.Array,  # [L_pad, T_max, p]
    G0_base_unit: jax.Array,  # [L_pad, p, p]
    R_res: jax.Array,  # [L_pad, T_max]
    d2_global: jax.Array,  # [T_max, T_max]
    crn_mat: jax.Array,  # [T_max, T_max]
    mismatch_mult: jax.Array,  # [T_max]
    valid_mask: jax.Array,  # bool[T_max]
    site_mask: jax.Array,  # bool[L_pad]
    R_math_rhs: jax.Array,  # [B_m, L_pad, T_max]
    w_prior: jax.Array,  # [B_m, L_pad, p]
    *,
    r1: int,
    d_max: int,
    re: int,
    site_het: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single batched Woodbury pass returning posterior mean and Matheron draws."""
    L_pad, T_max, _ = Phi_base.shape
    dtype = Phi_base.dtype
    s1, s_ctx, s2, s_g, ell_g, s_loc, s_gind, s_gkey = unpack_sfp_theta(theta)
    col_scales = _col_scales(s1, s_ctx, s2, r1, d_max, re, dtype)

    het = jnp.ones((L_pad,), dtype=dtype) if site_het is None else site_het.astype(dtype)
    active_it = site_mask[:, None] & valid_mask[None, :]
    D_it = (s_loc * s_loc) * het[:, None] * jnp.maximum(mismatch_mult[None, :], 1e-6)
    inv_d = jnp.where(active_it, 1.0 / D_it, 0.0)

    K_mat = matern52_from_sqdist(d2_global / (ell_g * ell_g))
    K_glob_raw = (s_g * s_g) * K_mat + (s_gind * s_gind) * jnp.eye(T_max, dtype=dtype) + (s_gkey * s_gkey) * crn_mat

    V_all, L_g, L_M, _ = woodbury_factorize(
        Phi_base, G0_base_unit / (s_loc * s_loc), col_scales, K_glob_raw, inv_d, valid_mask, site_mask
    )
    alphas = woodbury_apply_batch(jnp.concatenate([R_res[None, :, :], R_math_rhs], axis=0), V_all, L_g, L_M, inv_d)
    alpha_mean, alpha_samp = alphas[0], alphas[1:]

    w_mean = col_scales[None, :] * jnp.einsum("ltp,lt->lp", Phi_base, alpha_mean, precision=_PREC)
    w_samp = w_prior + col_scales[None, None, :] * jnp.einsum("ltp,klt->klp", Phi_base, alpha_samp, precision=_PREC)
    sg2 = s_g * s_g
    return w_mean, sg2 * jnp.sum(alpha_mean, axis=0), w_samp, sg2 * jnp.sum(alpha_samp, axis=1)


@jax.jit
def compute_d2_tables(
    seqs_pad: jax.Array,  # int32[T_max, L_pad]
    phi1: jax.Array,  # [20, r1]
    dist_aa: jax.Array,  # [20, 20]
    free_mask: jax.Array,  # bool[L_pad]
    valid_mask: jax.Array,  # bool[T_max]
) -> tuple[jax.Array, jax.Array]:
    """Compute ``d2_global[T_max, T_max]`` and per-site distance table ``d2_table[L_pad, 20, T_max]``."""
    dtype = phi1.dtype
    inv_Lf = 1.0 / jnp.maximum(jnp.sum(free_mask.astype(dtype)), 1.0)
    raw_t = jnp.swapaxes((dist_aa * dist_aa)[:, seqs_pad.T], 0, 1)
    d2_table = raw_t * (free_mask.astype(dtype) * inv_Lf)[:, None, None] * valid_mask.astype(dtype)[None, None, :]

    U = (phi1[seqs_pad] * free_mask.astype(dtype)[None, :, None] * valid_mask.astype(dtype)[:, None, None]).reshape(
        seqs_pad.shape[0], -1
    )
    n2 = jnp.sum(U * U, axis=1)
    d2_g = jnp.maximum(n2[:, None] + n2[None, :] - 2.0 * jnp.matmul(U, U.T, precision=_PREC), 0.0) * inv_Lf
    d2_g = jnp.where(jnp.eye(seqs_pad.shape[0], dtype=jnp.bool_), 0.0, d2_g)
    return jnp.where(valid_mask[:, None] & valid_mask[None, :], d2_g, 0.0), d2_table


@jax.jit
def local_prior_proj(Phi_base: jax.Array, w_prior: jax.Array, col_scales: jax.Array) -> jax.Array:
    """Compute local Matheron prior projections ``[B_m, L_pad, T_max]`` on device."""
    return jnp.einsum("ltp,klp->klt", Phi_base, w_prior * col_scales[None, None, :], precision=_PREC)


@jax.jit
def local_mean_proj(Phi_base: jax.Array, w_mean: jax.Array, col_scales: jax.Array) -> jax.Array:
    """Compute local posterior mean projections ``[L_pad, T_max]`` on device."""
    return jnp.einsum("ltp,lp->lt", Phi_base, w_mean * col_scales[None, :], precision=_PREC)


@jax.jit
def channel_totals(
    Phi_query: jax.Array,  # [L_pad, N, p]
    w_draws: jax.Array,  # [S, L_pad, p]
    col_scales: jax.Array,  # [p]
    global_draws: jax.Array,  # [S, N]
    site_mean: jax.Array,  # [L_pad]
    site_mask: jax.Array,  # bool[L_pad]
    q50: jax.Array,
    scale: jax.Array,
    kappa: jax.Array,
) -> jax.Array:
    """Pathwise draws ``[S, N]`` of a channel's sum over sites, unwarped residue by residue."""

    def one_draw(draw: tuple[jax.Array, jax.Array]) -> jax.Array:
        w, g = draw
        z = site_mean[:, None] + jnp.einsum("lnp,lp->ln", Phi_query, w * col_scales, precision=_PREC) + g
        u = jnp.where(z <= 0.0, z, kappa * jnp.sinh(jnp.clip(z / kappa, -5.5, 5.5)))
        return jnp.sum(jnp.where(site_mask[:, None], q50 + scale * u, 0.0), axis=0)

    return jax.lax.map(one_draw, (w_draws, global_draws), batch_size=8)
