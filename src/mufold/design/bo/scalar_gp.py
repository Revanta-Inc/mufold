"""Warped 1-body + Matérn-5/2 + CRN scalar Gaussian process for residuals, black-box objectives, and constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize

from .acquisition import sample_gaussian_qmc
from .basis import AABasis, asinh_warp, invert_asinh_warp, matern52, matern52_from_sqdist

__all__ = [
    "SCALAR_THETA_INIT",
    "GramBlocks",
    "ScalarGPPosterior",
    "draw_scalar_gp",
    "fit_and_sample_scalar_gp",
    "fit_lml_lbfgs",
    "scalar_gp_joint",
    "unpack_scalar_theta",
]

# Log-space LogNormal MAP priors: [log_s0, log_s1, log_s3, log_ell, log_sind, log_skey].
SCALAR_THETA_INIT = np.array([-0.3, -0.3, -0.3, 0.0, -3.5, -4.0], dtype=np.float32)
_SCALAR_ALT_INIT = np.array([-0.3, -0.3, -0.3, 0.4, -1.5, -1.5], dtype=np.float32)
_SCALAR_PRIOR_SIG = np.array([1.2, 1.2, 1.2, 0.70, 1.5, 1.5], dtype=np.float32)


def unpack_scalar_theta(theta: jax.Array) -> tuple[jax.Array, ...]:
    """Unpack 6 log-space hyperparameters into positive ``(s0, s1, s3, ell, sind, skey)``."""
    v = jnp.exp(jnp.clip(theta, -10.0, 4.0))
    return tuple(v[i] for i in range(6))


@jax.jit
def _scalar_nll_and_grad(
    theta: jax.Array,
    k1: jax.Array,
    d2_global: jax.Array,
    crn_mat: jax.Array,
    y_warp: jax.Array,
    valid_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    dtype, eye_M = k1.dtype, jnp.eye(k1.shape[0], dtype=k1.dtype)
    pair_valid = valid_mask[:, None] & valid_mask[None, :]

    def nll_fn(th: jax.Array) -> jax.Array:
        s0, s1, s3, ell, sind, skey = unpack_scalar_theta(th)
        K_raw = (s0 * s0) + (s1 * s1) * k1 + (s3 * s3) * matern52_from_sqdist(d2_global / (ell * ell))
        C = jnp.where(pair_valid, K_raw + (sind * sind + 1e-5) * eye_M + (skey * skey) * crn_mat, eye_M)
        y_m = jnp.where(valid_mask, y_warp, 0.0)
        L_C = jnp.linalg.cholesky(C)
        alpha = jax.scipy.linalg.cho_solve((L_C, True), y_m)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.maximum(jnp.diag(L_C), 1e-12)))
        nll = 0.5 * (jnp.dot(y_m, alpha) + logdet + jnp.sum(valid_mask.astype(dtype)) * jnp.log(2.0 * jnp.pi))
        prior = 0.5 * jnp.sum(
            ((th - jnp.asarray(SCALAR_THETA_INIT, dtype=dtype)) / jnp.asarray(_SCALAR_PRIOR_SIG, dtype=dtype)) ** 2
        )
        return nll + prior

    return jax.value_and_grad(nll_fn)(theta)


def fit_lml_lbfgs(
    val_and_grad_fn: Any,
    theta_init: jax.Array | np.ndarray,
    bounds: list[tuple[float, float]],
    *,
    maxiter: int,
    alt_start: jax.Array | np.ndarray | None = None,
) -> jax.Array:
    """Bounded L-BFGS-B optimization of a JIT-compiled GP marginal likelihood."""

    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = val_and_grad_fn(jnp.asarray(x, dtype=jnp.float32))
        vf, gn = float(v), np.asarray(g, dtype=np.float64)
        return (vf, gn) if (np.isfinite(vf) and np.all(np.isfinite(gn))) else (1e30, np.zeros_like(x))

    lo, hi = np.array([b[0] for b in bounds], dtype=np.float64), np.array([b[1] for b in bounds], dtype=np.float64)
    starts = [np.clip(np.asarray(theta_init, dtype=np.float64), lo, hi)]
    if alt_start is not None:
        alt = np.clip(np.asarray(alt_start, dtype=np.float64), lo, hi)
        if float(np.max(np.abs(alt - starts[0]))) > 0.25:
            starts.append(alt)

    best_x, best_f = starts[0], float("inf")
    opts = {"maxiter": int(maxiter), "maxfun": int(maxiter) + 6, "maxls": 6, "ftol": 1e-4, "gtol": 1e-3}
    for x0 in starts:
        res = minimize(_obj, x0, jac=True, method="L-BFGS-B", bounds=bounds, options=opts)
        if np.isfinite(res.fun) and float(res.fun) < 1e29 and float(res.fun) < best_f:
            best_x, best_f = np.asarray(res.x, dtype=np.float64), float(res.fun)
    return jnp.asarray(best_x if np.isfinite(best_f) else theta_init, dtype=jnp.float32)


class ScalarGPPosterior(NamedTuple):
    """Fitted warped scalar GP posterior collapsed into 1-body Potts + Matérn-5/2 global terms."""

    theta: jax.Array
    y_warp: np.ndarray  # [T]
    L_C: np.ndarray  # [T, T] cached Cholesky of C(X_train, X_train)
    q50: float
    scale: float
    kappa: float
    H_slots: jax.Array  # [B, L_pad, 20]
    alpha_mat_slots: jax.Array  # [B, T_max]
    inv_ell2: jax.Array  # scalar
    obs_noise_raw: float


def _scalar_kernel_np(theta: jax.Array, k1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    s0, s1, s3, ell = (float(v) for v in unpack_scalar_theta(theta)[:4])
    return s0 * s0 + s1 * s1 * k1 + s3 * s3 * matern52(d2 / (ell * ell))


def fit_and_sample_scalar_gp(
    *,
    theta_init: jax.Array,
    seqs_pad: jax.Array,
    y_raw_valid: np.ndarray,
    T: int,
    L_pad: int,
    basis: AABasis,
    k1_global: jax.Array,
    d2_global: jax.Array,
    crn_mat: jax.Array,
    free_mask: jax.Array,
    valid_mask: jax.Array,
    B: int,
    rng: np.random.Generator,
    asinh_kappa: float = 1.5,
    lml_steps: int = 12,
    multi_start: bool = False,
) -> ScalarGPPosterior:
    """Fit warped scalar GP and emit posterior mean (slot 0) + ``B - 1`` linear-prior Matheron draws for Gibbs."""
    T_max = seqs_pad.shape[0]
    y_w_sub, q50, scale = asinh_warp(y_raw_valid, kappa=asinh_kappa)
    y_warp_full = np.zeros(T_max, dtype=np.float32)
    y_warp_full[:T] = y_w_sub.astype(np.float32)

    fm_np = np.asarray(free_mask, dtype=bool)
    L_free = max(float(np.sum(fm_np)), 1.0)
    if lml_steps <= 0:
        best_th = theta_init
    else:
        ell_min = float(np.clip(np.sqrt(2.0 / L_free), 0.10, 0.50))
        bounds = [
            (-6.0, 2.0),
            (-6.0, 2.0),
            (-6.0, 2.0),
            (float(np.log(ell_min)), float(np.log(10.0))),
            (-6.0, 1.0),
            (-6.0, 1.0),
        ]
        best_th = fit_lml_lbfgs(
            lambda th: _scalar_nll_and_grad(th, k1_global, d2_global, crn_mat, jnp.asarray(y_warp_full), valid_mask),
            theta_init,
            bounds,
            maxiter=lml_steps,
            alt_start=_SCALAR_ALT_INIT if multi_start else None,
        )
    s0, s1, s3, ell, sind, skey = (float(v) for v in unpack_scalar_theta(best_th))
    obs_noise_raw = scale * float(np.sqrt(sind * sind + skey * skey))

    k1_sub = np.asarray(k1_global, dtype=np.float64)[:T, :T]
    d2_sub = np.asarray(d2_global, dtype=np.float64)[:T, :T]
    crn_sub = np.asarray(crn_mat, dtype=np.float64)[:T, :T]
    R_sub = (sind * sind) * np.eye(T) + (skey * skey) * crn_sub
    L_C_sub = np.linalg.cholesky(_scalar_kernel_np(best_th, k1_sub, d2_sub) + R_sub + 1e-5 * np.eye(T))
    L_R_sub = np.linalg.cholesky(R_sub + 1e-8 * np.eye(T))

    U_tr = basis.phi1[np.asarray(seqs_pad, dtype=np.int32)[:T]] * fm_np[None, :, None]
    eff_scale = float(scale)
    rhs_all = np.empty((T, B), dtype=np.float64)
    rhs_all[:, 0] = y_w_sub
    w1_priors = (
        rng.standard_normal((max(B - 1, 0), L_pad, basis.r1)) * (s1 / np.sqrt(L_free)) * fm_np[None, :, None]
    ).astype(np.float32)
    if B > 1:
        y0_lin = (s0 * rng.standard_normal(B - 1))[None, :] + np.einsum("tlr,blr->tb", U_tr, w1_priors)
        rhs_all[:, 1:] = y_w_sub[:, None] - (y0_lin + L_R_sub @ rng.standard_normal((T, B - 1)))

    alphas = cho_solve((L_C_sub, True), rhs_all).T.astype(np.float32)  # [B, T]
    w1_post = ((s1 * s1 / L_free) * fm_np[None, :, None]) * np.einsum("bt,tlr->blr", alphas, U_tr)
    if B > 1:
        w1_post[1:] += w1_priors
    H_slots = (eff_scale * (w1_post @ basis.phi1.T)).astype(np.float32)
    alpha_mat_slots = np.zeros((B, T_max), dtype=np.float32)
    alpha_mat_slots[:, :T] = (eff_scale * (s3 * s3)) * alphas

    return ScalarGPPosterior(
        theta=best_th,
        y_warp=y_w_sub,
        L_C=L_C_sub,
        q50=q50,
        scale=scale,
        kappa=asinh_kappa,
        H_slots=jnp.asarray(H_slots),
        alpha_mat_slots=jnp.asarray(alpha_mat_slots),
        inv_ell2=jnp.asarray(1.0 / (ell * ell), dtype=jnp.float32),
        obs_noise_raw=obs_noise_raw,
    )


@dataclass(frozen=True)
class GramBlocks:
    """Per-site inner products and squared distances between ``T`` observed and ``N`` query sequences."""

    k1_qt: np.ndarray
    k1_qq: np.ndarray
    d2_qt: np.ndarray
    d2_qq: np.ndarray

    @classmethod
    def build(cls, U_t: np.ndarray, U_q: np.ndarray, n_free: int) -> GramBlocks:
        """From flattened free-site features ``U_t[T, D]`` and ``U_q[N, D]``."""
        inv_nf = 1.0 / max(n_free, 1)
        U_t, U_q = U_t.astype(np.float64), U_q.astype(np.float64)
        sq_t = np.einsum("nd,nd->n", U_t, U_t) * inv_nf
        sq_q = np.einsum("nd,nd->n", U_q, U_q) * inv_nf
        k1_qt = (U_q @ U_t.T) * inv_nf
        k1_qq = (U_q @ U_q.T) * inv_nf
        return cls(
            k1_qt=k1_qt,
            k1_qq=k1_qq,
            d2_qt=np.maximum(sq_q[:, None] + sq_t[None, :] - 2.0 * k1_qt, 0.0),
            d2_qq=np.maximum(sq_q[:, None] + sq_q[None, :] - 2.0 * k1_qq, 0.0),
        )

    def subset(self, idx: np.ndarray) -> GramBlocks:
        """Slice query rows/columns to ``idx`` without recomputing dot products."""
        return GramBlocks(self.k1_qt[idx], self.k1_qq[np.ix_(idx, idx)], self.d2_qt[idx], self.d2_qq[np.ix_(idx, idx)])


def scalar_gp_joint(gp: ScalarGPPosterior, gram: GramBlocks) -> tuple[np.ndarray, np.ndarray]:
    """Exact joint posterior ``(mean[N], cov[N, N])`` of the warped latent function at the query sequences."""
    V = solve_triangular(gp.L_C, _scalar_kernel_np(gp.theta, gram.k1_qt, gram.d2_qt).T, lower=True)
    mean = V.T @ solve_triangular(gp.L_C, gp.y_warp, lower=True)
    return mean, _scalar_kernel_np(gp.theta, gram.k1_qq, gram.d2_qq) - V.T @ V


def draw_scalar_gp(
    gp: ScalarGPPosterior, gram: GramBlocks, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """``[S, N]`` joint posterior draws at the query sequences, in the units of the observations."""
    mean, cov = scalar_gp_joint(gp, gram)
    return invert_asinh_warp(sample_gaussian_qmc(mean, cov, n_draws, rng), gp.q50, gp.scale, gp.kappa)
