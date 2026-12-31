"""Greedy batch selection by log-space Monte Carlo improvement (qLogNEI / qLogNEHVI) and joint constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri
from scipy.stats.qmc import Sobol

__all__ = ["ConstraintPosterior", "antithetic_normals", "sample_gaussian_qmc", "select_batch"]

_TAU_HVI = 1e-2  # smooth log-softplus temperature for qLogNEI / qLogNEHVI (in normalized objective units)
_TAU_CON = 5e-2  # smooth log-sigmoid temperature for constraint feasibility (in warped GP units)


def antithetic_normals(rng: np.random.Generator, shape: tuple[int, ...], *, dtype: Any = np.float64) -> np.ndarray:
    """Draw standard normals paired antithetically along axis 0 to reduce Monte Carlo variance."""
    n = shape[0]
    if n <= 1:
        return rng.standard_normal(shape).astype(dtype)
    z = rng.standard_normal((n // 2, *shape[1:])).astype(dtype)
    parts = [z, -z, *([rng.standard_normal((1, *shape[1:])).astype(dtype)] if n % 2 else [])]
    return np.concatenate(parts, axis=0)


def _qmc_antithetic_normals(n_draws: int, dim: int, rng: np.random.Generator, *, max_qmc_dim: int = 32) -> np.ndarray:
    """Sobol QMC normals on leading variance modes + antithetic normals on tail modes."""
    if dim == 0 or n_draws == 0:
        return np.zeros((n_draws, dim), dtype=np.float64)
    q_dim = min(dim, max_qmc_dim)
    m = int(np.ceil(np.log2(max(n_draws, 1))))
    u = Sobol(q_dim, scramble=True, seed=rng).random_base2(m)[:n_draws]
    z_qmc = ndtri(np.clip(u, 1e-6, 1.0 - 1e-6))
    if q_dim == dim:
        return z_qmc
    return np.concatenate([z_qmc, antithetic_normals(rng, (n_draws, dim - q_dim))], axis=1)


def sample_gaussian_qmc(mean: np.ndarray, cov: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``[S, N]`` joint Gaussian samples using descending-eigenvalue Sobol QMC."""
    vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
    top = max(float(vals[-1]) if len(vals) else 0.0, 1e-12)
    keep = np.flatnonzero(vals > 1e-10 * top)[::-1]
    if len(keep) == 0:
        return np.broadcast_to(mean[None], (n_draws, len(mean))).copy()
    z = _qmc_antithetic_normals(n_draws, len(keep), rng)
    return mean + (z * np.sqrt(vals[keep])) @ vecs[:, keep].T


def _log_softplus(x: np.ndarray, tau: float = _TAU_HVI) -> np.ndarray:
    """Stable ``log(tau * log(1 + exp(x / tau)))``; linear in ``x`` for ``x << 0`` so it never underflows."""
    z = np.clip(x / tau, -1e100, 1e100)
    mid = np.log(tau) + np.log(np.maximum(np.logaddexp(0.0, np.clip(z, -30.0, 30.0)), 1e-300))
    return np.where(z > 30.0, np.log(np.maximum(x, 1e-300)), np.where(z < -30.0, np.log(tau) + z, mid))


@dataclass
class ConstraintPosterior:
    """Independent Gaussian posteriors of ``K`` constraint metrics over ``P`` designs; feasible at ``<= upper``."""

    mean: np.ndarray  # [K, P]
    cov: np.ndarray  # [K, P, P]
    upper: np.ndarray  # [K]
    warp_slope: np.ndarray | None = None  # [K] d(warped)/d(normalized) at upper, in (0, 1]

    def log_met(self) -> np.ndarray:
        """Log probability ``[K, P]`` that each design's latent value meets each constraint."""
        variance = np.diagonal(self.cov, axis1=1, axis2=2)
        return log_ndtr((self.upper[:, None] - self.mean) / np.sqrt(np.maximum(variance, 1e-18)))

    def sample_joint(self, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``[S, K, P]`` joint latent samples across all designs using descending-eigenvalue QMC."""
        return np.stack(
            [sample_gaussian_qmc(self.mean[k], self.cov[k], n_draws, rng) for k in range(self.mean.shape[0])], axis=1
        )


def _dominated(points: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """``[S, N, Z]``: whether each of ``points[S, N, M]`` is at or below each probe on every axis."""
    out = np.ones((*points.shape[:2], probes.shape[0]), dtype=bool)
    for m in range(points.shape[2]):
        out &= points[..., m, None] <= probes[None, None, :, m]
    return out


def _probes(candidates: np.ndarray, front: np.ndarray, n_probes: int, rng: np.random.Generator) -> np.ndarray:
    """Sobol QMC points over what candidates can add: the box they reach, less what every front covers."""
    corner = np.clip(np.quantile(candidates, 0.05, axis=0).min(axis=0), -1.0, 1.0)
    m = int(np.ceil(np.log2(max(8 * n_probes, 1))))
    u = Sobol(candidates.shape[2], scramble=True, seed=rng).random_base2(m)[: 8 * n_probes]
    probes = 1.0 - u * np.maximum(1.0 - corner, 1e-9)
    useful = np.flatnonzero(~_dominated(front, probes).any(axis=1).all(axis=0))
    return probes[useful[:n_probes]] if len(useful) else probes[:n_probes]


def _log_hvi_2d(candidates: np.ndarray, front: np.ndarray, tau: float = _TAU_HVI) -> np.ndarray:
    """Smooth log-space ``[S, P]`` 2D hypervolume improvement below ``(1, 1)`` (qLogNEHVI)."""
    order = np.argsort(front[..., 0], axis=1)
    x = np.minimum(np.take_along_axis(front[..., 0], order, axis=1), 1.0)
    y = np.minimum.accumulate(np.minimum(np.take_along_axis(front[..., 1], order, axis=1), 1.0), axis=1)
    ends = np.full((front.shape[0], 1), 1.0)
    left = np.concatenate([np.full_like(ends, -np.inf), x], axis=1)
    right = np.concatenate([x, ends], axis=1)
    ceiling = np.concatenate([ends, y], axis=1)
    valid = right > left + 1e-12
    w_raw = right[:, None, :] - np.maximum(left[:, None, :], candidates[..., 0, None])
    h_raw = ceiling[:, None, :] - candidates[..., 1, None]
    log_area = np.where(valid[:, None, :], _log_softplus(w_raw, tau) + _log_softplus(h_raw, tau), -np.inf)
    return logsumexp(log_area, axis=-1)


def _log_hvi_nd(
    candidates: np.ndarray,
    front: np.ndarray,
    covered: np.ndarray,
    open_probes: np.ndarray,
    tau: float = _TAU_HVI,
) -> np.ndarray:
    """Smooth log-space ``[S, P]`` hypervolume improvement for ``M >= 3`` via Sobol probes + per-draw fallback."""
    S = candidates.shape[0]
    n_probes = max(open_probes.shape[1], 1)
    hvi = np.mean(covered & open_probes[:, None], axis=-1)
    need = hvi <= 0.0
    out = np.where(need, 0.0, np.log(np.maximum(hvi, 1e-300)))
    if np.any(need):
        log_z = np.log(float(n_probes))
        for s in range(S):
            miss = np.flatnonzero(need[s])
            if not len(miss):
                continue
            c_s, f_s = candidates[s, miss], front[s]
            in_box = np.min(1.0 - c_s, axis=1)
            fin = np.all(np.isfinite(f_s), axis=1)
            margin = (
                np.minimum(np.min(np.max(f_s[fin][None] - c_s[:, None], axis=-1), axis=1), in_box)
                if np.any(fin)
                else in_box
            )
            out[s, miss] = -np.logaddexp(0.0, -_log_softplus(margin, tau)) - log_z
    return out


def _best_open(
    score: np.ndarray, open_: np.ndarray, capped: np.ndarray | None, max_capped: int | None, n_cap: int
) -> int:
    pool = open_ & ~capped if (capped is not None and max_capped is not None and n_cap >= max_capped) else open_
    allowed = np.flatnonzero(pool if np.any(pool) else open_)
    return int(allowed[np.argmax(score[allowed])])


def select_batch(
    candidates: np.ndarray | None,  # [S, P, M] normalized draws
    front: np.ndarray | None,  # [S, N, M] draws at the feasible incumbents, on the same axes
    constraints: ConstraintPosterior | None,
    *,
    eligible: np.ndarray,  # bool[P]
    n_select: int,
    rng: np.random.Generator,
    n_probes: int = 512,
    capped: np.ndarray | None = None,
    max_capped: int | None = None,
    n_inc: int = 0,  # leading incumbent rows in constraints when candidates is None (SCBO violation qLogNEI)
    n_draws: int = 64,
) -> tuple[list[int], np.ndarray]:
    """Greedily pick ``n_select`` candidates by qLogNEI / qLogNEHVI with joint correlated constraints."""
    if candidates is None or front is None:
        if constraints is None:
            raise ValueError("a pool without objectives needs constraints to rank it")
        c_draws = constraints.sample_joint(n_draws, rng)
        excess = np.maximum(c_draws - constraints.upper[None, :, None], 0.0)
        if constraints.warp_slope is not None:
            excess = excess / np.maximum(constraints.warp_slope, 1e-6)[None, :, None]
        viol = np.mean(excess, axis=1)
        v_pool = viol[:, n_inc:]
        v_best = np.min(viol[:, :n_inc], axis=1) if n_inc > 0 else np.max(v_pool, axis=1) + 1.0
        candidates, front, constraints = v_pool[:, :, None], v_best[:, None, None], None
        clip_ref = False
    else:
        clip_ref = True

    S, P, M = candidates.shape
    N = front.shape[1]
    c_pool: np.ndarray | None = None
    log_feas_s = np.zeros((S, P), dtype=np.float64)
    if constraints is not None:
        c_draws = constraints.sample_joint(S, rng)
        upper = constraints.upper[None, :, None]
        if c_draws.shape[2] == N + P:
            inc_ok = np.all(c_draws[:, :, :N] <= upper, axis=1)
            front = np.where(inc_ok[:, :, None], front, np.inf)
            c_pool = c_draws[:, :, N:]
        else:
            c_pool = c_draws
        tau_c = (
            _TAU_CON
            if constraints.warp_slope is None
            else (_TAU_CON * np.maximum(constraints.warp_slope, 1e-6))[None, :, None]
        )
        log_feas_s = -np.sum(np.logaddexp(0.0, np.clip((c_pool - upper) / tau_c, -1e100, 1e100)), axis=1)

    probes = _probes(candidates[:, eligible], front, n_probes, rng) if M >= 3 and np.any(eligible) else None
    covered = None if probes is None else _dominated(candidates, probes)
    open_probes = None if probes is None else ~_dominated(front, probes).any(axis=1)
    log_s = np.log(float(S))

    open_, picks, first, n_capped = eligible.copy(), [], np.zeros(P), 0
    for _ in range(min(n_select, int(eligible.sum()))):
        if M == 1:
            best = front[..., 0].min(axis=1, initial=1.0)
            if clip_ref:
                best = np.minimum(best, 1.0)
            log_hvi = _log_softplus(best[:, None] - candidates[..., 0], _TAU_HVI)
        elif M == 2:
            log_hvi = _log_hvi_2d(candidates, front, _TAU_HVI)
        else:
            assert covered is not None
            assert open_probes is not None
            log_hvi = _log_hvi_nd(candidates, front, covered, open_probes, _TAU_HVI)

        score = logsumexp(log_hvi + log_feas_s, axis=0) - log_s
        first = score if not picks else first
        j = _best_open(score, open_, capped, max_capped, n_capped)
        picks.append(j)
        open_[j] = False
        if capped is not None and bool(capped[j]):
            n_capped += 1
        if c_pool is not None and constraints is not None:
            lands = np.all(c_pool[:, :, j] <= constraints.upper[None, :], axis=1)
            if not np.any(lands):
                lands = log_feas_s[:, j] >= float(np.median(log_feas_s[:, j]))
        else:
            lands = np.ones(S, dtype=bool)
        front = np.concatenate([front, np.where(lands[:, None], candidates[:, j], np.inf)[:, None]], axis=1)
        if covered is not None and open_probes is not None:
            open_probes &= ~(covered[:, j] & lands[:, None])
    return picks, first
