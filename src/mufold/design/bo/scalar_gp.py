"""Warped 1-body + Matérn-5/2 + CRN scalar Gaussian process and shared scout GP helper.

Serves three roles:
  1. Residual surrogate for non-decomposable scalar terms alongside structured Woodbury channels.
  2. Standalone surrogate for black-box scalar objectives without per-residue telemetry.
  3. One surrogate per constraint, fitted to its raw metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular

from .basis import (
    AABasis,
    asinh_warp,
    inv_asinh_deriv,
    invert_asinh_warp,
    matern52_from_sqdist,
    sample_matern52_rff,
)

__all__ = [
    "GramBlocks",
    "ScalarGPPosterior",
    "draw_scalar_gp",
    "fit_and_sample_scalar_gp",
    "fit_scalar_gp",
    "scalar_gp_joint",
    "unpack_scalar_theta",
]


def unpack_scalar_theta(theta: jax.Array) -> tuple[jax.Array, ...]:
    """Unpack 6 unconstrained hyperparameters ``(s0, s1, s3, ell, sind, skey)``."""
    return (
        jax.nn.softplus(theta[0]) + 1e-4,
        jax.nn.softplus(theta[1]) + 1e-4,
        jax.nn.softplus(theta[2]) + 1e-4,
        jax.nn.softplus(theta[3]) + 0.25,
        jax.nn.softplus(theta[4]) + 1e-4,
        jax.nn.softplus(theta[5]) + 1e-5,
    )


def _scalar_gram_and_nll(
    theta: jax.Array,
    k1: jax.Array,
    d2_global: jax.Array,
    crn_mat: jax.Array,
    y: jax.Array,
    valid_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    M, dtype = k1.shape[0], k1.dtype
    s0, s1, s3, ell, sind, skey = unpack_scalar_theta(theta)
    K_raw = (s0 * s0) + (s1 * s1) * k1 + (s3 * s3) * matern52_from_sqdist(d2_global / (ell * ell))
    eye_M = jnp.eye(M, dtype=dtype)
    R_raw = (sind * sind) * eye_M + (skey * skey) * crn_mat

    pair_valid = valid_mask[:, None] & valid_mask[None, :]
    K = jnp.where(pair_valid, K_raw, 0.0)
    R = jnp.where(pair_valid, R_raw, 0.0)
    C = jnp.where(pair_valid, K + R + 1e-5 * eye_M, eye_M)
    y_m = jnp.where(valid_mask, y, 0.0)

    L_C = jnp.linalg.cholesky(C)
    alpha = jax.scipy.linalg.cho_solve((L_C, True), y_m)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.maximum(jnp.diag(L_C), 1e-12)))
    nll = 0.5 * (jnp.dot(y_m, alpha) + logdet + jnp.sum(valid_mask.astype(dtype)) * jnp.log(2.0 * jnp.pi))
    prior = 0.04 * jnp.sum(theta[:4] ** 2) + 0.03 * (theta[4] ** 2 + theta[5] ** 2)
    return nll + prior, K, R


@jax.jit
def fit_scalar_gp(
    theta_init: jax.Array,
    seqs_pad: jax.Array,
    phi1: jax.Array,
    d2_global: jax.Array,
    crn_mat: jax.Array,
    y_warp: jax.Array,
    free_mask: jax.Array,
    valid_mask: jax.Array,
    lr: float,
    *,
    n_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fixed-shape warped scalar GP LML fit returning ``(theta, L_C, K_train, R_train)``."""
    dtype = phi1.dtype
    L_free = jnp.maximum(jnp.sum(free_mask.astype(dtype)), 1.0)
    U = (phi1[seqs_pad] * free_mask.astype(dtype)[None, :, None] * valid_mask.astype(dtype)[:, None, None]).reshape(
        seqs_pad.shape[0], -1
    )
    k1 = (U @ U.T) / L_free
    val_and_grad = jax.value_and_grad(
        lambda th: _scalar_gram_and_nll(th, k1, d2_global, crn_mat, y_warp, valid_mask)[0]
    )

    def adam_step(step_i: jax.Array, carry: tuple) -> tuple:
        th, m, v, best_th, best_val = carry
        t = (step_i + 1).astype(jnp.float32)
        val, g = val_and_grad(th)
        ok = jnp.isfinite(val) & jnp.all(jnp.isfinite(g))
        g_safe = jnp.where(ok, jnp.clip(g, -15.0, 15.0), 0.0)
        improved = ok & (val < best_val)
        best_val, best_th = jnp.where(improved, val, best_val), jnp.where(improved, th, best_th)
        m, v = 0.9 * m + 0.1 * g_safe, 0.999 * v + 0.001 * (g_safe * g_safe)
        th_next = jnp.where(
            ok, jnp.clip(th - lr * (m / (1.0 - 0.9**t)) / (jnp.sqrt(v / (1.0 - 0.999**t)) + 1e-8), -6.0, 6.0), th
        )
        return (th_next, m, v, best_th, best_val)

    zeros = jnp.zeros_like(theta_init)
    _, _, _, best_th, best_val = jax.lax.fori_loop(
        0, n_steps, adam_step, (theta_init, zeros, zeros, theta_init, jnp.asarray(jnp.inf))
    )
    best_th = jnp.where(jnp.isfinite(best_val), best_th, theta_init)
    _, K_j, R_j = _scalar_gram_and_nll(best_th, k1, d2_global, crn_mat, y_warp, valid_mask)
    pair_valid = valid_mask[:, None] & valid_mask[None, :]
    eye_M = jnp.eye(seqs_pad.shape[0], dtype=K_j.dtype)
    return best_th, jnp.linalg.cholesky(jnp.where(pair_valid, K_j + R_j + 1e-5 * eye_M, eye_M)), K_j, R_j


class ScalarGPPosterior(NamedTuple):
    """Fitted warped scalar GP posterior collapsed into 1-body Potts + Matérn-5/2 global terms."""

    theta: jax.Array
    y_warp: np.ndarray  # [T]
    q50: float
    scale: float
    kappa: float
    H_slots: jax.Array  # [B, L_pad, 20]
    alpha_mat_slots: jax.Array  # [B, T_max]
    inv_ell2: jax.Array  # scalar
    rff_w_aa_slots: jax.Array  # [B, L_pad, 20, F]
    rff_b_slots: jax.Array  # [B, F]
    rff_coef_slots: jax.Array  # [B, F]
    pred_mean_train_raw: np.ndarray  # [T]
    pred_std_train_raw: np.ndarray  # [T]
    obs_noise_raw: float


def fit_and_sample_scalar_gp(
    *,
    theta_init: jax.Array,
    seqs_pad: jax.Array,
    y_raw_valid: np.ndarray,
    T: int,
    L_pad: int,
    basis: AABasis,
    d2_global: jax.Array,
    crn_mat: jax.Array,
    free_mask: jax.Array,
    valid_mask: jax.Array,
    B: int,
    n_rff: int,
    rng: np.random.Generator,
    asinh_kappa: float = 1.5,
    lml_steps: int = 8,
    lml_lr: float = 0.08,
    energy_weight: float = 1.0,
) -> ScalarGPPosterior:
    """Fit warped scalar GP and emit posterior mean (slot 0) + ``B - 1`` Matheron draws."""
    T_max = seqs_pad.shape[0]
    phi1_j = jnp.asarray(basis.phi1, dtype=jnp.float32)

    y_w_sub, q50, scale = asinh_warp(y_raw_valid, kappa=asinh_kappa)
    y_warp_full = np.zeros(T_max, dtype=np.float32)
    y_warp_full[:T] = y_w_sub.astype(np.float32)
    y_warp_j = jnp.asarray(y_warp_full)

    best_th, L_C, K_j, R_j = fit_scalar_gp(
        theta_init, seqs_pad, phi1_j, d2_global, crn_mat, y_warp_j, free_mask, valid_mask, lml_lr, n_steps=lml_steps
    )
    s0, s1, s3, ell, sind, skey = (float(v) for v in unpack_scalar_theta(best_th))
    fm_np = np.asarray(free_mask, dtype=bool)
    free_idx = np.flatnonzero(fm_np)
    L_free = max(float(len(free_idx)), 1.0)

    alpha_mean = jax.scipy.linalg.cho_solve((L_C, True), jnp.where(valid_mask, y_warp_j, 0.0))
    mu_train_w = np.asarray(K_j @ alpha_mean, dtype=np.float64)[:T]
    K_sub, L_C_sub = np.asarray(K_j, dtype=np.float64)[:T, :T], np.asarray(L_C, dtype=np.float64)[:T, :T]
    V_tr = np.linalg.solve(L_C_sub, K_sub)
    std_train_w = np.sqrt(np.maximum(np.diag(K_sub) - np.sum(V_tr * V_tr, axis=0), 1e-8))
    pred_mean_train_raw = invert_asinh_warp(mu_train_w, q50, scale, asinh_kappa)
    pred_std_train_raw = inv_asinh_deriv(mu_train_w, scale, asinh_kappa) * std_train_w
    obs_noise_raw = scale * float(np.sqrt(sind * sind + skey * skey))

    U_tr = basis.phi1[np.asarray(seqs_pad, dtype=np.int32)[:T]] * fm_np[None, :, None]
    eff_scale = float(scale * energy_weight)
    H_slots = np.zeros((B, L_pad, 20), dtype=np.float32)
    alpha_mat_slots = np.zeros((B, T_max), dtype=np.float32)
    rff_W_aa_slots = np.zeros((B, L_pad, 20, n_rff), dtype=np.float32)
    rff_b_slots = np.zeros((B, n_rff), dtype=np.float32)
    rff_coef_slots = np.zeros((B, n_rff), dtype=np.float32)

    L_R_sub = np.linalg.cholesky(np.asarray(R_j, dtype=np.float64)[:T, :T] + 1e-8 * np.eye(T))
    alphas_all = np.zeros((B, T_max), dtype=np.float32)
    alphas_all[0] = np.asarray(alpha_mean, dtype=np.float32)
    r1, dim_free = basis.r1, len(free_idx) * basis.r1

    w1_priors: list[np.ndarray] = []
    for b in range(1, B):
        y0 = float(s0 * rng.standard_normal()) * np.ones(T, dtype=np.float64)
        w1_0 = (rng.standard_normal((L_pad, r1)) * (s1 / np.sqrt(L_free)) * fm_np[:, None]).astype(np.float32)
        y0 += np.einsum("tlr,lr->t", U_tr, w1_0)
        w1_priors.append(w1_0)

        if n_rff > 0 and dim_free > 0:
            W_rff, b_rff = sample_matern52_rff(rng, dim_free, n_rff, ell * np.sqrt(L_free))
            W_full = np.zeros((L_pad, r1, n_rff), dtype=np.float32)
            W_full[free_idx] = W_rff.reshape(len(free_idx), r1, n_rff)
            c_rff = (s3 * np.sqrt(2.0 / n_rff) * rng.standard_normal(n_rff)).astype(np.float32)
            y0 += np.cos(np.einsum("tlr,lrf->tf", U_tr, W_full) + b_rff[None, :]) @ c_rff
            rff_W_aa_slots[b] = np.einsum("ar,lrf->laf", basis.phi1, W_full)
            rff_b_slots[b], rff_coef_slots[b] = b_rff, c_rff * eff_scale

        rhs = (y_w_sub - (y0 + L_R_sub @ rng.standard_normal(T))).astype(np.float64)
        alphas_all[b, :T] = np.linalg.solve(L_C_sub.T, np.linalg.solve(L_C_sub, rhs)).astype(np.float32)

    for b in range(B):
        ab = alphas_all[b, :T]
        w1_post = ((s1 * s1 / L_free) * fm_np[:, None]) * np.einsum("t,tlr->lr", ab, U_tr)
        if b > 0:
            w1_post = w1_post + w1_priors[b - 1]
        H_slots[b] = (eff_scale * (w1_post @ basis.phi1.T)).astype(np.float32)
        alpha_mat_slots[b, :T] = (eff_scale * (s3 * s3)) * ab

    return ScalarGPPosterior(
        theta=best_th,
        y_warp=y_w_sub,
        q50=q50,
        scale=scale,
        kappa=asinh_kappa,
        H_slots=jnp.asarray(H_slots),
        alpha_mat_slots=jnp.asarray(alpha_mat_slots),
        inv_ell2=jnp.asarray(1.0 / (ell * ell), dtype=jnp.float32),
        rff_w_aa_slots=jnp.asarray(rff_W_aa_slots),
        rff_b_slots=jnp.asarray(rff_b_slots),
        rff_coef_slots=jnp.asarray(rff_coef_slots),
        pred_mean_train_raw=pred_mean_train_raw,
        pred_std_train_raw=pred_std_train_raw,
        obs_noise_raw=obs_noise_raw,
    )


def matern52(d2: np.ndarray) -> np.ndarray:
    """Matérn-5/2 kernel from squared scaled distances, on the host."""
    s5r = np.sqrt(5.0 * np.maximum(d2, 0.0))
    return (1.0 + s5r + s5r * s5r / 3.0) * np.exp(-s5r)


@dataclass(frozen=True)
class GramBlocks:
    """Per-site inner products and squared distances between ``T`` observed and ``N`` query sequences."""

    k1_tt: np.ndarray
    k1_qt: np.ndarray
    k1_qq: np.ndarray
    d2_tt: np.ndarray
    d2_qt: np.ndarray
    d2_qq: np.ndarray

    @classmethod
    def build(cls, U_t: np.ndarray, U_q: np.ndarray, n_free: int) -> GramBlocks:
        """From flattened free-site features ``U_t[T, D]`` and ``U_q[N, D]``."""

        def pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            k1 = (a @ b.T) / max(n_free, 1)
            sq_a, sq_b = (np.einsum("nd,nd->n", u, u) / max(n_free, 1) for u in (a, b))
            return k1, np.maximum(sq_a[:, None] + sq_b[None, :] - 2.0 * k1, 0.0)

        U_t, U_q = U_t.astype(np.float64), U_q.astype(np.float64)
        (k1_tt, d2_tt), (k1_qt, d2_qt), (k1_qq, d2_qq) = pair(U_t, U_t), pair(U_q, U_t), pair(U_q, U_q)
        return cls(k1_tt, k1_qt, k1_qq, d2_tt, d2_qt, d2_qq)


def scalar_gp_joint(gp: ScalarGPPosterior, gram: GramBlocks, crn_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact joint posterior ``(mean[N], cov[N, N])`` of the warped latent function at the query sequences."""
    s0, s1, s3, ell, sind, skey = (float(v) for v in unpack_scalar_theta(gp.theta))

    def kernel(k1: np.ndarray, d2: np.ndarray) -> np.ndarray:
        return s0 * s0 + s1 * s1 * k1 + s3 * s3 * matern52(d2 / (ell * ell))

    T = gram.k1_tt.shape[0]
    noise = (sind * sind + 1e-5) * np.eye(T) + skey * skey * crn_mat
    L = np.linalg.cholesky(kernel(gram.k1_tt, gram.d2_tt) + noise)
    V = solve_triangular(L, kernel(gram.k1_qt, gram.d2_qt).T, lower=True)
    mean = V.T @ solve_triangular(L, gp.y_warp, lower=True)
    return mean, kernel(gram.k1_qq, gram.d2_qq) - V.T @ V


def draw_scalar_gp(
    gp: ScalarGPPosterior, gram: GramBlocks, crn_mat: np.ndarray, n_draws: int, rng: np.random.Generator
) -> np.ndarray:
    """``[S, N]`` joint posterior draws at the query sequences, in the units of the observations."""
    mean, cov = scalar_gp_joint(gp, gram, crn_mat)
    top = max(float(np.max(np.diag(cov))), 1e-12)
    for jitter in (1e-6, 1e-4, 1e-2):  # copies of a sequence leave the covariance singular
        try:
            L = np.linalg.cholesky(cov + jitter * top * np.eye(len(mean)))
            break
        except np.linalg.LinAlgError:
            if jitter == 1e-2:
                raise
    return invert_asinh_warp(mean + rng.standard_normal((n_draws, len(mean))) @ L.T, gp.q50, gp.scale, gp.kappa)
