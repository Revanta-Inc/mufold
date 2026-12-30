"""Greedy batch selection by log-space Monte Carlo improvement (qLogNEI / qLogNEHVI) and joint constraints.

Objectives enter as joint posterior draws over the pool and incumbents, normalized so improvement is measured below
``1`` on every axis: exact 2D box decomposition for ``M = 2``, Sobol QMC probes for ``M >= 3``, and the plain gap for
``M = 1``, all evaluated smoothly in log space so dominated regions still retain posterior variance. Constraints enter
as joint Gaussian posteriors sampled jointly across incumbents and candidates (correlated feasibility per draw), or
ranked by SCBO violation qLogNEI while no feasible design has been found.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri
from scipy.stats.qmc import Sobol

__all__ = ["ConstraintPosterior", "hypervolume_improvement", "leader_evsi", "select_batch"]

_TAU_HVI = 1e-2  # smooth log-softplus temperature for qLogNEI / qLogNEHVI (in normalized objective units)
_TAU_CON = 5e-2  # smooth log-sigmoid temperature for constraint feasibility (in warped GP units)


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
    rem = dim - q_dim
    half = n_draws // 2
    z_half = rng.standard_normal((half, rem))
    parts = [z_half, -z_half]
    if n_draws % 2:
        parts.append(rng.standard_normal((1, rem)))
    return np.concatenate([z_qmc, np.concatenate(parts, axis=0)], axis=1)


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
    noise_var: np.ndarray  # [K]
    upper: np.ndarray  # [K]
    tau_con: np.ndarray | None = None  # [K] per-constraint smoothing width in warped GP units

    def log_met(self, *, include_noise: bool = True) -> np.ndarray:
        """Log probability ``[K, P]`` that an evaluation (or latent value) meets each constraint."""
        variance = np.diagonal(self.cov, axis1=1, axis2=2) + (self.noise_var[:, None] if include_noise else 0.0)
        return log_ndtr((self.upper[:, None] - self.mean) / np.sqrt(np.maximum(variance, 1e-18)))

    def log_feasible(self) -> np.ndarray:
        """Log probability ``[P]`` that an evaluation meets all of them."""
        return self.log_met().sum(axis=0)

    def sample_joint(self, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``[S, K, P]`` joint latent samples across all designs using descending-eigenvalue QMC."""
        K, P = self.mean.shape
        out = np.empty((n_draws, K, P), dtype=np.float64)
        for k in range(K):
            vals, vecs = np.linalg.eigh(0.5 * (self.cov[k] + self.cov[k].T))
            top = max(float(vals[-1]) if len(vals) else 0.0, 1e-12)
            keep = np.flatnonzero(vals > 1e-10 * top)[::-1]
            if len(keep) == 0:
                out[:, k, :] = self.mean[k][None, :]
            else:
                z = _qmc_antithetic_normals(n_draws, len(keep), rng)
                out[:, k, :] = self.mean[k] + (z * np.sqrt(vals[keep])) @ vecs[:, keep].T
        return out

    def believe(self, j: int) -> ConstraintPosterior:
        """Condition on candidate ``j`` landing on its mean, or on its bounds where that would make it feasible.

        Only a pick that fails leaves anything to look for, and its neighbours are then less likely to succeed.
        """
        column = self.cov[:, :, j]
        gain = column / np.maximum(column[:, j] + self.noise_var, 1e-18)[:, None]
        short = self.upper - self.mean[:, j]
        shift = gain * (short if np.all(short > 0.0) else np.zeros_like(short))[:, None]
        cov = self.cov - gain[:, :, None] * column[:, None, :]
        return ConstraintPosterior(self.mean + shift, cov, self.noise_var, self.upper, self.tau_con)


def _improvement_2d(candidates: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Exact ``[S, P]`` area below ``(1, 1)`` that each candidate adds to its draw's front."""
    order = np.argsort(front[..., 0], axis=1)
    x = np.minimum(np.take_along_axis(front[..., 0], order, axis=1), 1.0)
    y = np.minimum.accumulate(np.minimum(np.take_along_axis(front[..., 1], order, axis=1), 1.0), axis=1)
    ends = np.full((front.shape[0], 1), 1.0)
    left, right = np.concatenate([np.full_like(ends, -np.inf), x], axis=1), np.concatenate([x, ends], axis=1)
    ceiling = np.concatenate([ends, y], axis=1)
    width = np.maximum(right[:, None] - np.maximum(left[:, None], candidates[..., 0, None]), 0.0)
    return np.sum(width * np.maximum(ceiling[:, None] - candidates[..., 1, None], 0.0), axis=-1)


def _dominated(points: np.ndarray, probes: np.ndarray) -> np.ndarray:
    """``[S, N, Z]``: whether each of ``points[S, N, M]`` is at or below each probe on every axis."""
    out = np.ones((*points.shape[:2], probes.shape[0]), dtype=bool)
    for m in range(points.shape[2]):
        out &= points[..., m, None] <= probes[None, None, :, m]
    return out


def _probes(candidates: np.ndarray, front: np.ndarray, n_probes: int, rng: np.random.Generator) -> np.ndarray:
    """Sobol QMC points over what candidates can add: the box they reach, less what every front covers."""
    # Observed designs lie between 0 and 1, so -1 leaves room without one wild posterior taking every probe.
    corner = np.clip(np.quantile(candidates, 0.05, axis=0).min(axis=0), -1.0, 1.0)
    m = int(np.ceil(np.log2(max(8 * n_probes, 1))))
    u = Sobol(candidates.shape[2], scramble=True, seed=rng).random_base2(m)[: 8 * n_probes]
    probes = 1.0 - u * np.maximum(1.0 - corner, 1e-9)
    useful = np.flatnonzero(~_dominated(front, probes).any(axis=1).all(axis=0))
    return probes[useful[:n_probes]] if len(useful) else probes[:n_probes]


def hypervolume_improvement(
    candidates: np.ndarray,  # [S, P, M]
    front: np.ndarray,  # [S, N, M]
    *,
    probes: np.ndarray | None = None,  # [Z, M]
) -> np.ndarray:
    """``[S, P]`` hypervolume below the all-ones reference point that each candidate adds to its draw's ``front``.

    Exact for ``M <= 2``. Above that it is the share of ``probes`` newly dominated, which is proportional to it.
    """
    M = candidates.shape[2]
    if M == 1:
        best = np.minimum(front[..., 0].min(axis=1, initial=1.0), 1.0)
        return np.maximum(best[:, None] - candidates[..., 0], 0.0)
    if M == 2:
        return _improvement_2d(candidates, front)
    assert probes is not None
    open_probes = ~_dominated(front, probes).any(axis=1)
    return np.mean(_dominated(candidates, probes) & open_probes[:, None], axis=-1)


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
    log_area = _log_softplus(w_raw, tau) + _log_softplus(h_raw, tau)
    log_area = np.where(valid[:, None, :], log_area, -np.inf)
    return logsumexp(log_area, axis=-1)


def _log_hvi_nd(
    candidates: np.ndarray,
    front: np.ndarray,
    covered: np.ndarray,
    open_probes: np.ndarray,
    tau: float = _TAU_HVI,
) -> np.ndarray:
    """Smooth log-space ``[S, P]`` hypervolume improvement for ``M >= 3`` via Sobol probes + per-draw fallback."""
    S, _P, _ = candidates.shape
    n_probes = max(open_probes.shape[1], 1)
    hvi = np.mean(covered & open_probes[:, None], axis=-1)  # [S, P]
    need = hvi <= 0.0
    out = np.where(need, 0.0, np.log(np.maximum(hvi, 1e-300)))
    if np.any(need):
        # Compute per-draw front clearance only for draws/candidates that missed every open probe.
        log_z = np.log(float(n_probes))
        for s in range(S):
            miss = np.flatnonzero(need[s])
            if not len(miss):
                continue
            c_s = candidates[s, miss]  # [p_miss, M]
            f_s = front[s]  # [N, M]
            in_box = np.min(1.0 - c_s, axis=1)
            fin = np.all(np.isfinite(f_s), axis=1)
            if np.any(fin):
                clears = np.min(np.max(f_s[fin][None] - c_s[:, None], axis=-1), axis=1)
                margin = np.minimum(clears, in_box)
            else:
                margin = in_box
            # Strictly bounded below log(1 / n_probes) = -log_z so probe-missing candidates never outrank hits.
            out[s, miss] = -np.logaddexp(0.0, -_log_softplus(margin, tau)) - log_z
    return out


def _best(score: np.ndarray, open_: np.ndarray) -> int:
    allowed = np.flatnonzero(open_)
    return int(allowed[np.argmax(score[allowed])])


def _open_with_cap(
    open_: np.ndarray, capped: np.ndarray | None, max_capped: int | None, n_capped: int
) -> np.ndarray:
    if capped is not None and max_capped is not None and n_capped >= max_capped:
        pool_open = open_ & ~capped
        if np.any(pool_open):
            return pool_open
    return open_


def _select_feasible_first(
    constraints: ConstraintPosterior,
    eligible: np.ndarray,
    n_select: int,
    *,
    capped: np.ndarray | None = None,
    max_capped: int | None = None,
) -> tuple[list[int], np.ndarray]:
    P = constraints.mean.shape[1]
    open_, picks, first, n_capped = eligible.copy(), [], np.zeros(P), 0
    for _ in range(min(n_select, int(eligible.sum()))):
        score = constraints.log_feasible()
        first = score if not picks else first
        j = _best(score, _open_with_cap(open_, capped, max_capped, n_capped))
        picks.append(j)
        open_[j] = False
        if capped is not None and bool(capped[j]):
            n_capped += 1
        constraints = constraints.believe(j)
    return picks, first


def _select_min_violation(
    constraints: ConstraintPosterior,
    eligible: np.ndarray,
    n_select: int,
    *,
    n_inc: int,
    n_draws: int,
    rng: np.random.Generator,
    capped: np.ndarray | None = None,
    max_capped: int | None = None,
) -> tuple[list[int], np.ndarray]:
    """SCBO-style batch qLogNEI minimizing mean scale-normalized constraint violation over joint posterior draws."""
    P = constraints.mean.shape[1] - n_inc
    c_draws = constraints.sample_joint(n_draws, rng)  # [S, K, n_inc + P]
    # Divide each constraint's excess by its local warp slope (tau_con / _TAU_CON) so linear and asinh-compressed
    # constraints share the same scale-normalized units before averaging across K.
    excess = np.maximum(c_draws - constraints.upper[None, :, None], 0.0)
    if constraints.tau_con is not None:
        slope = np.maximum(constraints.tau_con / _TAU_CON, 1e-6)
        excess = excess / slope[None, :, None]
    viol = np.mean(excess, axis=1)  # [S, n_inc + P]
    v_best = np.min(viol[:, :n_inc], axis=1)  # [S]
    v_pool = viol[:, n_inc:]  # [S, P]
    log_s = np.log(float(n_draws))
    open_, picks, first, n_capped = eligible.copy(), [], np.zeros(P), 0
    for _ in range(min(n_select, int(eligible.sum()))):
        score = logsumexp(_log_softplus(v_best[:, None] - v_pool, _TAU_HVI), axis=0) - log_s
        first = score if not picks else first
        j = _best(score, _open_with_cap(open_, capped, max_capped, n_capped))
        picks.append(j)
        open_[j] = False
        if capped is not None and bool(capped[j]):
            n_capped += 1
        v_best = np.minimum(v_best, v_pool[:, j])
    return picks, first


def leader_evsi(
    u_star: float,
    u_alt: float,
    *,
    con_mean: np.ndarray | None = None,
    con_var: np.ndarray | None = None,
    con_noise_var: np.ndarray | None = None,
    con_upper: np.ndarray | None = None,
    obj_gap: float = 0.0,
    obj_post_var: float = 0.0,
    obj_noise_var: float = 0.0,
    obj_scale_jac: float = 1.0,
) -> float:
    """1-step Expected Value of Sample Information (Knowledge Gradient) of re-evaluating the current leader ``x*``.

    Returns the expected gain in utility (in normalized ``[0, 1]^M`` units matching ``exp(qLogNEI / qLogNEHVI)``) from
    observing one additional noisy evaluation at ``x*`` before committing between ``x*`` (utility ``u_star`` if
    feasible) and the best alternative ``x_alt`` (expected feasible utility ``u_alt``). Reduces to ``0.0`` when
    observation noise is zero or when the decision is already confident.
    """
    evsi_con, p_now = 0.0, 1.0
    if con_mean is not None and con_var is not None and con_noise_var is not None and con_upper is not None:
        K = len(con_mean)
        if K > 0:
            v_post = np.maximum(np.asarray(con_var, dtype=np.float64), 0.0)
            v_noise = np.maximum(np.asarray(con_noise_var, dtype=np.float64), 0.0)
            denom = v_post + v_noise
            v_after = np.where(
                (v_noise > 1e-18) & (denom > 1e-18), (v_post * v_noise) / np.maximum(denom, 1e-18), v_post
            )
            sig_upd = np.sqrt(np.maximum(v_post - v_after, 0.0))
            sig_now = np.sqrt(np.maximum(v_post, 1e-18))
            sig_after = np.sqrt(np.maximum(v_after, 1e-18))
            p_now = float(np.exp(np.sum(log_ndtr((con_upper - con_mean) / sig_now))))
            if float(np.max(sig_upd)) > 1e-12 and u_star > 0.0 and u_alt > 0.0:
                if K == 1:
                    z = ndtri((np.arange(32, dtype=np.float64) + 0.5) / 32.0)[None, :]
                else:
                    u_qmc = Sobol(K, scramble=False).random_base2(6).T  # [K, 64]
                    z = ndtri(np.clip(u_qmc, 1e-6, 1.0 - 1e-6))
                mu_after = con_mean[:, None] + sig_upd[:, None] * z
                p_after = np.exp(np.sum(log_ndtr((con_upper[:, None] - mu_after) / sig_after[:, None]), axis=0))
                evsi_con = max(float(np.mean(np.maximum(p_after * u_star, u_alt))) - max(p_now * u_star, u_alt), 0.0)

    evsi_obj = 0.0
    if obj_post_var > 1e-18 and obj_noise_var > 1e-18 and obj_scale_jac > 0.0:
        v_obj_after = (obj_post_var * obj_noise_var) / (obj_post_var + obj_noise_var)
        sig_obj_upd = float(np.sqrt(max(obj_post_var - v_obj_after, 0.0)))
        if sig_obj_upd > 1e-12:
            u = abs(float(obj_gap)) / sig_obj_upd
            # Exact Gaussian linear-loss integral E[max(Delta - sig*Z, 0)] - max(Delta, 0) = sig*(phi(u) - u*Phi(-u)).
            phi = float(np.exp(-0.5 * u * u) / np.sqrt(2.0 * np.pi))
            tail = float(np.exp(log_ndtr(-u)))
            evsi_obj = obj_scale_jac * sig_obj_upd * max(phi - u * tail, 0.0)
    return evsi_con + p_now * evsi_obj


def select_batch(
    candidates: np.ndarray | None,  # [S, P, M] normalized draws
    front: np.ndarray | None,  # [S, N, M] draws at the feasible incumbents, on the same axes
    constraints: ConstraintPosterior | None,
    *,
    eligible: np.ndarray,  # bool[P]
    n_select: int,
    rng: np.random.Generator,
    n_probes: int = 512,
    capped: np.ndarray | None = None,  # bool[P] optional group limited to at most max_capped picks
    max_capped: int | None = None,
    n_inc: int = 0,  # leading incumbent rows in constraints when candidates is None (SCBO violation qLogNEI)
    n_draws: int = 64,
    pick_scores_out: list[float] | None = None,
) -> tuple[list[int], np.ndarray]:
    """Greedily pick ``n_select`` candidates by qLogNEI / qLogNEHVI with joint correlated constraints.

    Returns ``(picks, first_pick_log_scores[P])``. When ``candidates`` or ``front`` is None, ranks by SCBO violation
    qLogNEI if ``n_inc > 0`` else by joint log feasibility probability.
    """
    if candidates is None or front is None:
        if constraints is None:
            raise ValueError("a pool without objectives needs constraints to rank it")
        if n_inc > 0:
            return _select_min_violation(
                constraints,
                eligible,
                n_select,
                n_inc=n_inc,
                n_draws=n_draws,
                rng=rng,
                capped=capped,
                max_capped=max_capped,
            )
        return _select_feasible_first(constraints, eligible, n_select, capped=capped, max_capped=max_capped)

    S, P, M = candidates.shape
    N = front.shape[1]
    c_pool: np.ndarray | None = None
    log_feas_s = np.zeros((S, P), dtype=np.float64)
    if constraints is not None:
        c_draws = constraints.sample_joint(S, rng)  # [S, K, P_c]
        upper = constraints.upper[None, :, None]
        if c_draws.shape[2] == N + P:
            # Drop incumbents that violate any constraint in draw s (exact noisy-incumbent qLogNEHVI).
            inc_ok = np.all(c_draws[:, :, :N] <= upper, axis=1)  # [S, N]
            front = np.where(inc_ok[:, :, None], front, np.inf)
            c_pool = c_draws[:, :, N:]
        else:
            c_pool = c_draws
        tau_c = (
            _TAU_CON
            if constraints.tau_con is None
            else np.maximum(constraints.tau_con, 1e-6)[None, :, None]
        )
        z_c = np.clip((c_pool - upper) / tau_c, -1e100, 1e100)
        log_feas_s = -np.sum(np.logaddexp(0.0, z_c), axis=1)  # [S, P]

    probes = _probes(candidates[:, eligible], front, n_probes, rng) if M >= 3 and np.any(eligible) else None
    covered = None if probes is None else _dominated(candidates, probes)
    open_probes = None if probes is None else ~_dominated(front, probes).any(axis=1)
    log_s = np.log(float(S))

    open_, picks, first, n_capped = eligible.copy(), [], np.zeros(P), 0
    for _ in range(min(n_select, int(eligible.sum()))):
        if M == 1:
            best = np.minimum(front[..., 0].min(axis=1, initial=1.0), 1.0)
            log_hvi = _log_softplus(best[:, None] - candidates[..., 0], _TAU_HVI)
        elif M == 2:
            log_hvi = _log_hvi_2d(candidates, front, _TAU_HVI)
        else:
            assert covered is not None
            assert open_probes is not None
            log_hvi = _log_hvi_nd(candidates, front, covered, open_probes, _TAU_HVI)

        score = logsumexp(log_hvi + log_feas_s, axis=0) - log_s
        first = score if not picks else first
        j = _best(score, _open_with_cap(open_, capped, max_capped, n_capped))
        picks.append(j)
        if pick_scores_out is not None:
            pick_scores_out.append(float(score[j]))
        open_[j] = False
        if capped is not None and bool(capped[j]):
            n_capped += 1
        # Correlated feasibility indicator: pick j joins draw s's front iff j is feasible in draw s.
        # If marginally infeasible in every draw, land j on the top half of draws closest to feasible so picks 2..B
        # still diversify rather than collapsing onto duplicates of j.
        if c_pool is not None and constraints is not None:
            lands = np.all(c_pool[:, :, j] <= constraints.upper[None, :], axis=1)
            if not np.any(lands):
                lands = log_feas_s[:, j] >= float(np.median(log_feas_s[:, j]))
        else:
            lands = np.ones(S, dtype=bool)
        point = np.where(lands[:, None], candidates[:, j], np.inf)
        front = np.concatenate([front, point[:, None]], axis=1)
        if covered is not None and open_probes is not None:
            open_probes &= ~(covered[:, j] & lands[:, None])
    return picks, first
