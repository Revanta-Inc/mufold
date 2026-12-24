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

    def log_feasible(self) -> np.ndarray:
        """Log probability ``[P]`` that an evaluation meets every constraint."""
        variance = np.diagonal(self.cov, axis1=1, axis2=2) + self.noise_var[:, None]
        z = (self.upper[:, None] - self.mean) / np.sqrt(np.maximum(variance, 1e-18))
        return log_ndtr(z).sum(axis=0)

    def believe(self, j: int) -> ConstraintPosterior:
        """Condition on candidate ``j`` landing on its mean, which leaves less to gain from its neighbours."""
        column = self.cov[:, :, j]
        gain = column / np.maximum(column[:, j] + self.noise_var, 1e-18)[:, None]
        return ConstraintPosterior(
            self.mean, self.cov - gain[:, :, None] * column[:, None, :], self.noise_var, self.upper
        )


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
    corner = np.minimum(np.quantile(candidates, 0.01, axis=(0, 1)), np.quantile(front, 0.05, axis=(0, 1)))
    return 1.0 - rng.random((n_probes, candidates.shape[2])) * np.maximum(1.0 - corner, 1e-9)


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
    """How far each candidate mean ``[P, M]`` clears the front ``[N, M]``; negative when it is dominated."""
    reference = np.vstack([front, np.ones((1, front.shape[1]))])
    return np.min(np.max(reference[None] - candidates[:, None], axis=-1), axis=1)


def _select_feasible_first(
    constraints: ConstraintPosterior, eligible: np.ndarray, n_select: int
) -> tuple[list[int], np.ndarray]:
    open_, picks, first = eligible.copy(), [], np.empty(0)
    for _ in range(min(n_select, int(eligible.sum()))):
        score = constraints.log_feasible()
        first = score if not picks else first
        j = int(np.argmax(np.where(open_, score, -np.inf)))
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
    log_feasible = np.zeros(P) if constraints is None else constraints.log_feasible()
    probes = _probes(candidates, front, n_probes, rng) if M >= 3 else None
    mean, front_mean = candidates.mean(axis=0), front.mean(axis=0)
    covered = None if probes is None else _dominated(candidates, probes)
    open_probes = None if probes is None else ~_dominated(front, probes).any(axis=1)

    open_, picks, first = eligible.copy(), [], np.zeros(P)
    for _ in range(min(n_select, int(eligible.sum()))):
        if covered is None:
            improvement = hypervolume_improvement(candidates, front).mean(axis=0)
        else:
            assert open_probes is not None
            improvement = np.mean(covered & open_probes[:, None], axis=(0, 2))
        tie = _TIE_BREAK * np.exp(np.clip(_front_margin(mean, front_mean) / 0.2, -300.0, 0.0))
        score = np.log(improvement + tie) + log_feasible
        first = score if not picks else first
        j = int(np.argmax(np.where(open_, score, -np.inf)))
        picks.append(j)
        open_[j] = False
        # The pick joins the front only in the draws where it turns out feasible.
        lands = np.log(rng.random(S)) < log_feasible[j]
        point = np.where(lands[:, None], candidates[:, j], np.inf)
        if covered is None:
            front = np.concatenate([front, point[:, None]], axis=1)
        else:
            assert open_probes is not None
            open_probes &= ~(covered[:, j] & lands[:, None])
        front_mean = np.vstack([front_mean, mean[j]])
    return picks, first
