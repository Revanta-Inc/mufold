"""Greedy batch selection from a discrete candidate pool by feasibility-weighted Monte Carlo improvement.

Objectives enter as joint posterior draws over the pool and the incumbents, normalized so that improvement is
measured below ``1`` on every axis: hypervolume for ``M >= 2`` (qEHVI) and the plain gap for ``M = 1`` (qEI).
Constraints enter as Gaussian posteriors, whose feasibility is summed in log space so that a pool far from feasible
is still ranked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr
from scipy.stats.qmc import Sobol

__all__ = ["ConstraintPosterior", "hypervolume_improvement", "select_batch"]

# Ranks candidates by their distance to the front where no draw improves on it.
_TIE_BREAK = 1e-6


@dataclass
class ConstraintPosterior:
    """Independent Gaussian posteriors of ``K`` constraint metrics over ``P`` candidates; feasible at ``<= upper``."""

    mean: np.ndarray  # [K, P]
    cov: np.ndarray  # [K, P, P]
    noise_var: np.ndarray  # [K]
    upper: np.ndarray  # [K]

    def log_met(self, *, include_noise: bool = True) -> np.ndarray:
        """Log probability ``[K, P]`` that an evaluation (or latent value) meets each constraint."""
        variance = np.diagonal(self.cov, axis1=1, axis2=2) + (self.noise_var[:, None] if include_noise else 0.0)
        return log_ndtr((self.upper[:, None] - self.mean) / np.sqrt(np.maximum(variance, 1e-18)))

    def log_feasible(self) -> np.ndarray:
        """Log probability ``[P]`` that an evaluation meets all of them."""
        return self.log_met().sum(axis=0)

    def believe(self, j: int) -> ConstraintPosterior:
        """Condition on candidate ``j`` landing on its mean, or on its bounds where that would make it feasible.

        Only a pick that fails leaves anything to look for, and its neighbours are then less likely to succeed.
        """
        column = self.cov[:, :, j]
        gain = column / np.maximum(column[:, j] + self.noise_var, 1e-18)[:, None]
        short = self.upper - self.mean[:, j]
        shift = gain * (short if np.all(short > 0.0) else np.zeros_like(short))[:, None]
        cov = self.cov - gain[:, :, None] * column[:, None, :]
        return ConstraintPosterior(self.mean + shift, cov, self.noise_var, self.upper)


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
    """Sobol QMC points spread evenly over what the candidates could add: the box they reach, less what every front covers."""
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


def _front_margin(candidates: np.ndarray, front: np.ndarray) -> np.ndarray:
    """How far each candidate mean ``[P, M]`` clears the front ``[N, M]``; negative when dominated or out of the box."""
    clears_front = np.min(np.max(front[None] - candidates[:, None], axis=-1), axis=1)
    return np.minimum(clears_front, np.min(1.0 - candidates, axis=1))


def _best(score: np.ndarray, open_: np.ndarray) -> int:
    allowed = np.flatnonzero(open_)
    return int(allowed[np.argmax(score[allowed])])


def _select_feasible_first(
    constraints: ConstraintPosterior, eligible: np.ndarray, n_select: int
) -> tuple[list[int], np.ndarray]:
    P = constraints.mean.shape[1]
    open_, picks, first = eligible.copy(), [], np.zeros(P)
    for _ in range(min(n_select, int(eligible.sum()))):
        score = constraints.log_feasible()
        first = score if not picks else first
        j = _best(score, open_)
        picks.append(j)
        open_[j] = False
        constraints = constraints.believe(j)
    return picks, first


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
) -> tuple[list[int], np.ndarray]:
    """Greedily pick ``n_select`` candidates; also returns every candidate's log score ``[P]`` for the first pick.

    A candidate scores the improvement it adds to the front and the picks before it, times its probability of being
    feasible. Without objectives, or with no feasible incumbent (``front`` is None), that probability is the score.
    """
    if candidates is None or front is None:
        if constraints is None:
            raise ValueError("a pool without objectives needs constraints to rank it")
        return _select_feasible_first(constraints, eligible, n_select)

    S, P, M = candidates.shape
    probes = _probes(candidates[:, eligible], front, n_probes, rng) if M >= 3 and np.any(eligible) else None
    mean, front_mean = candidates.mean(axis=0), front.mean(axis=0)
    covered = None if probes is None else _dominated(candidates, probes)
    open_probes = None if probes is None else ~_dominated(front, probes).any(axis=1)

    open_, picks, first, n_capped = eligible.copy(), [], np.zeros(P), 0
    for _ in range(min(n_select, int(eligible.sum()))):
        log_feasible = np.zeros(P) if constraints is None else constraints.log_feasible()
        if covered is None:
            improvement = hypervolume_improvement(candidates, front).mean(axis=0)
        else:
            assert open_probes is not None
            improvement = np.mean(covered & open_probes[:, None], axis=(0, 2))
        margin = _front_margin(mean, front_mean)
        tie = _TIE_BREAK * np.exp(np.clip(margin / 0.2, -300.0, 20.0))
        score = np.log(improvement + tie) + log_feasible
        first = score if not picks else first
        if capped is not None and max_capped is not None and n_capped >= max_capped:
            pool_open = open_ & ~capped
            if not np.any(pool_open):
                pool_open = open_
        else:
            pool_open = open_
        j = _best(score, pool_open)
        picks.append(j)
        open_[j] = False
        if capped is not None and bool(capped[j]):
            n_capped += 1
        # The pick joins the front only in the draws where it turns out feasible, and conditions
        # subsequent correlated candidates on its constraint outcome.
        lands = np.log(rng.random(S)) < log_feasible[j]
        point = np.where(lands[:, None], candidates[:, j], np.inf)
        if covered is None:
            front = np.concatenate([front, point[:, None]], axis=1)
        else:
            assert open_probes is not None
            open_probes &= ~(covered[:, j] & lands[:, None])
        front_mean = np.vstack([front_mean, mean[j]])
        if constraints is not None:
            constraints = constraints.believe(j)
    return picks, first
