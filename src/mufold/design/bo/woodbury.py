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

from .basis import matern52_from_sqdist

__all__ = [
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


def unpack_sfp_theta(theta: jax.Array) -> tuple[jax.Array, ...]:
    """Unpack 8 unconstrained hyperparameters into positive kernel and noise scales."""
    s1 = jax.nn.softplus(theta[0]) + 1e-4
    s_ctx = jax.nn.softplus(theta[1]) + 1e-4
    s2 = jax.nn.softplus(theta[2]) + 1e-4
    s_g = jax.nn.softplus(theta[3]) + 1e-4
    ell_g = jax.nn.softplus(theta[4]) + 0.25
    s_loc = jax.nn.softplus(theta[5]) + 1e-3
    s_gind = jax.nn.softplus(theta[6]) + 1e-4
    s_gkey = jax.nn.softplus(theta[7]) + 1e-5
    return s1, s_ctx, s2, s_g, ell_g, s_loc, s_gind, s_gkey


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
    return jnp.einsum("ltp,ltq->lpq", Phi_base * w[:, :, None], Phi_base)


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
    L_A = jnp.linalg.cholesky(A_all)

    Phi_Dinv_T = jnp.swapaxes(Phi_base * (inv_d[:, :, None] * col_scales[None, None, :]), 1, 2)
    V_all = jax.scipy.linalg.solve_triangular(L_A, Phi_Dinv_T, lower=True)

    V_flat = V_all.reshape(L_pad * p, T_max)
    P_sum = jnp.diag(jnp.sum(inv_d, axis=0)) - (V_flat.T @ V_flat)
    P_sum = 0.5 * (P_sum + P_sum.T)

    pair_valid = valid_mask[:, None] & valid_mask[None, :]
    K_glob_safe = jnp.where(pair_valid, K_glob_raw + 1e-6 * eye_T, eye_T)
    L_g = jnp.linalg.cholesky(K_glob_safe) * valid_mask.astype(dtype)[:, None]

    M = eye_T + L_g.T @ (P_sum @ L_g)
    L_M = jnp.linalg.cholesky(0.5 * (M + M.T))

    active_it = site_mask[:, None] & valid_mask[None, :]
    logdet_D = -jnp.sum(jnp.where(active_it, jnp.log(jnp.where(active_it, inv_d, 1.0)), 0.0))
    logdet_A = 2.0 * jnp.sum(jnp.log(jnp.maximum(jnp.diagonal(L_A, axis1=-2, axis2=-1), 1e-30)))
    logdet_M = 2.0 * jnp.sum(jnp.log(jnp.maximum(jnp.diag(L_M), 1e-30)))
    return V_all, L_g, L_M, logdet_D + logdet_A + logdet_M


def woodbury_apply_batch(
    R_batch: jax.Array,  # [K, L_pad, T_max]
    V_all: jax.Array,  # [L_pad, p, T_max]
    L_g: jax.Array,  # [T_max, T_max]
    L_M: jax.Array,  # [T_max, T_max]
    inv_d: jax.Array,  # [L_pad, T_max]
) -> jax.Array:
    """Apply exact ``C^{-1}`` to ``K`` right-hand sides ``[K, L_pad, T_max]`` in one batched pass."""
    VR = jnp.einsum("lpt,klt->klp", V_all, R_batch)
    Z = inv_d[None, :, :] * R_batch - jnp.einsum("lpt,klp->klt", V_all, VR)
    tmp = jax.scipy.linalg.cho_solve((L_M, True), L_g.T @ jnp.sum(Z, axis=1).T)
    u = (L_g @ tmp).T
    Vu = jnp.einsum("lpt,kt->klp", V_all, u)
    return Z - (inv_d[None, :, :] * u[:, None, :] - jnp.einsum("lpt,klp->klt", V_all, Vu))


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
    """Exact Sylvester negative log marginal likelihood + MAP prior."""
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
    prior = (
        0.04 * jnp.sum(theta[:5] ** 2)
        + 0.15 * (jnp.log(s_loc + 1e-4) + 1.2) ** 2
        + 0.15 * (jnp.log(s_gind + 1e-4) + 2.0) ** 2
        + 0.04 * (theta[7] ** 2)
    )
    return nll + prior


sylvester_nll_and_grad = jax.value_and_grad(sylvester_nll)


@functools.partial(jax.jit, static_argnames=("r1", "d_max", "re"))
def fit_sfp_lml_analytical(
    theta_init: jax.Array,
    m_adam_init: jax.Array,
    v_adam_init: jax.Array,
    step_count_init: jax.Array,
    Phi_base: jax.Array,
    G0_base_unit: jax.Array,
    R_res: jax.Array,
    d2_global: jax.Array,
    crn_mat: jax.Array,
    mismatch_mult: jax.Array,
    valid_mask: jax.Array,
    site_mask: jax.Array,
    lr: float,
    *,
    r1: int,
    d_max: int,
    re: int,
    n_steps: int,
    site_het: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Persistent-Adam online Sylvester LML optimizer (dynamic ``n_steps``, single XLA compile)."""

    def body(
        _: jax.Array,
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        th, m, v, step_c, best_th, best_val = carry
        val, g = sylvester_nll_and_grad(
            th,
            Phi_base,
            G0_base_unit,
            R_res,
            d2_global,
            crn_mat,
            mismatch_mult,
            valid_mask,
            site_mask,
            r1,
            d_max,
            re,
            site_het=site_het,
        )
        ok = jnp.isfinite(val) & jnp.all(jnp.isfinite(g))
        g_safe = jnp.where(ok, jnp.clip(g, -20.0, 20.0), 0.0)
        improved = ok & (val < best_val)
        best_val = jnp.where(improved, val, best_val)
        best_th = jnp.where(improved, th, best_th)

        step_next = step_c + 1.0
        m_next = jnp.where(ok, 0.9 * m + 0.1 * g_safe, m)
        v_next = jnp.where(ok, 0.999 * v + 0.001 * (g_safe * g_safe), v)
        m_hat = m_next / (1.0 - 0.9**step_next)
        v_hat = v_next / (1.0 - 0.999**step_next)
        th_next = jnp.where(ok, jnp.clip(th - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8), -6.0, 6.0), th)
        return (th_next, m_next, v_next, step_next, best_th, best_val)

    init_carry = (theta_init, m_adam_init, v_adam_init, step_count_init, theta_init, jnp.asarray(jnp.inf))
    th_fin, m_fin, v_fin, step_fin, best_th, best_val = jax.lax.fori_loop(0, n_steps, body, init_carry)
    return jnp.where(jnp.isfinite(best_val) & (n_steps > 1), best_th, th_fin), m_fin, v_fin, step_fin, best_val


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

    w_mean = col_scales[None, :] * jnp.einsum("ltp,lt->lp", Phi_base, alpha_mean)
    w_samp = w_prior + col_scales[None, None, :] * jnp.einsum("ltp,klt->klp", Phi_base, alpha_samp)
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
    d2_g = jnp.maximum(n2[:, None] + n2[None, :] - 2.0 * (U @ U.T), 0.0) * inv_Lf
    return jnp.where(valid_mask[:, None] & valid_mask[None, :], d2_g, 0.0), d2_table


@jax.jit
def local_prior_proj(Phi_base: jax.Array, w_prior: jax.Array, col_scales: jax.Array) -> jax.Array:
    """Compute local Matheron prior projections ``[B_m, L_pad, T_max]`` on device."""
    return jnp.einsum("ltp,klp->klt", Phi_base, w_prior * col_scales[None, None, :])


@jax.jit
def local_mean_proj(Phi_base: jax.Array, w_mean: jax.Array, col_scales: jax.Array) -> jax.Array:
    """Compute local posterior mean projections ``[L_pad, T_max]`` on device."""
    return jnp.einsum("ltp,lp->lt", Phi_base, w_mean * col_scales[None, :])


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
        z = site_mean[:, None] + jnp.einsum("lnp,lp->ln", Phi_query, w * col_scales) + g
        u = jnp.where(z <= 0.0, z, kappa * jnp.sinh(jnp.clip(z / kappa, -5.5, 5.5)))
        return jnp.sum(jnp.where(site_mask[:, None], q50 + scale * u, 0.0), axis=0)

    return jax.lax.map(one_draw, (w_draws, global_draws), batch_size=8)
