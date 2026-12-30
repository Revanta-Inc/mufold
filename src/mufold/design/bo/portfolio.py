"""Unified M-objective trust-region basin portfolio, Pareto frontier, scout pool, and CRN incumbent tracker.

Supports both scalar optimization (``M = 1``) and arbitrary multi-objective Pareto optimization
(``M = 2`` binder ``(Fold, Interface)`` with exact 2D HV; ``M >= 3`` cross-species or on/off-target
with additive epsilon-dominance) inside one ``Portfolio``. Under constraints both rank designs by
:func:`constrained_merit`, so every feasible design beats every infeasible one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats.qmc import Sobol

from .basis import AABasis

__all__ = [
    "Basin",
    "IncumbentTracker",
    "ParetoPoint",
    "Portfolio",
    "build_scout_pool",
    "compute_objective_scales",
    "constrained_merit",
    "constraint_scales",
    "deduplicate_batch",
    "hypervolume_2d",
    "norm_chem_dist",
    "normalize_objectives",
    "pareto_front_indices",
    "raw_chem_dist",
    "sample_pareto_slot_weights",
    "seq_hash_pair",
    "utopia_distance",
]


def seq_hash_pair(seq: np.ndarray, L: int) -> tuple[int, int]:
    """Dual 32-bit polynomial rolling hash for O(L) sequence identity."""
    s = np.asarray(seq[:L], dtype=np.uint64) + np.uint64(1)
    idx = np.arange(L, dtype=np.uint64)
    p1 = (idx * np.uint64(31) + np.uint64(17)) * np.uint64(1315423911)
    p2 = (idx * np.uint64(131) + np.uint64(53)) * np.uint64(2654435761)
    h1 = int((np.uint64(2166136261) ^ np.bitwise_xor.reduce(s * p1 + (s << np.uint64(7)))) & np.uint64(0xFFFFFFFF))
    h2 = int((np.uint64(1469598103) ^ np.bitwise_xor.reduce(s * p2 + (s << np.uint64(13)))) & np.uint64(0xFFFFFFFF))
    h1 = (h1 ^ int(np.sum(s * (idx + np.uint64(1))) & np.uint64(0xFFFFFFFF))) & 0xFFFFFFFF
    h2 = (h2 ^ int(np.sum(s * (idx * idx + np.uint64(3))) & np.uint64(0xFFFFFFFF))) & 0xFFFFFFFF
    return (h1, h2)


def norm_chem_dist(seq_a: np.ndarray, seq_b: np.ndarray, dist_aa: np.ndarray, free_mask_L: np.ndarray) -> float:
    """Normalized chemical-edit distance over free positions."""
    L = len(free_mask_L)
    return float(np.sum(dist_aa[seq_a[:L], seq_b[:L]][free_mask_L]) / max(float(np.sum(free_mask_L)), 1.0))


def raw_chem_dist(seq_a: np.ndarray, seq_b: np.ndarray, dist_aa: np.ndarray, free_mask_L: np.ndarray) -> float:
    """Unnormalized chemical-edit distance over free positions."""
    L = len(free_mask_L)
    return float(np.sum(dist_aa[seq_a[:L], seq_b[:L]][free_mask_L]))


@dataclass(frozen=True)
class ParetoPoint:
    """Single non-dominated solution on the multi-objective Pareto frontier (all objectives minimized)."""

    tokens: np.ndarray  # int32[L]
    objectives: tuple[float, ...]
    total: float
    eval_idx: int
    feasible: bool = True
    constraint_values: tuple[float, ...] = ()  # mean raw value of each constraint over the design's evaluations


def constraint_scales(margins: np.ndarray) -> np.ndarray:
    """Robust spread ``[K]`` of the margins ``raw - upper`` ``[T, K]``, to compare violations across units."""
    q25, q75 = np.percentile(margins, [25, 75], axis=0)
    spread = np.maximum(q75 - q25, 0.25 * np.std(margins, axis=0))
    size = np.max(np.abs(margins), axis=0)
    return np.where(spread > 1e-9 * size, spread, np.where(size > 0.0, size, 1.0))


def constrained_merit(objs: np.ndarray, violation: np.ndarray) -> np.ndarray:
    """Objectives ``[T, M]`` with each infeasible row replaced by one worse than every design, in order of violation.

    Constant objectives stay constant, unless all are: then the first one carries the violation.
    """
    bad = violation > 0.0
    if not np.any(bad):
        return objs
    _, scale, _ = compute_objective_scales(objs)
    if not np.any(scale > 0.0):
        scale = np.eye(len(scale))[0]
    worse = np.max(objs, axis=0) + scale * (0.1 + violation[:, None])
    return np.where(bad[:, None] & (scale > 0.0), worse, objs)


def pareto_front_indices(objs: np.ndarray) -> np.ndarray:
    """Return indices of non-dominated points (minimization) sorted by ascending objective 0."""
    arr = np.asarray(objs, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.empty((0,), dtype=np.int32)
    tol = 1e-12 * np.maximum(np.ptp(arr, axis=0), 1e-300)
    if arr.shape[1] == 2:
        front: list[int] = []
        best_y = float("inf")
        for idx in np.lexsort((arr[:, 1], arr[:, 0])):
            if float(arr[idx, 1]) < best_y - float(tol[1]):
                front.append(int(idx))
                best_y = float(arr[idx, 1])
        return np.asarray(front, dtype=np.int32)

    is_dom = np.zeros(n, dtype=bool)
    for i in range(n):
        if not is_dom[i] and np.any(np.all(arr <= arr[i] + tol, axis=1) & np.any(arr < arr[i] - tol, axis=1)):
            is_dom[i] = True
    keep = np.flatnonzero(~is_dom)
    return keep[np.argsort(arr[keep, 0])].astype(np.int32)


def hypervolume_2d(front_objs: np.ndarray, ref_point: np.ndarray) -> float:
    """Exact 2D dominated hypervolume (minimization) below ``ref_point[2]``."""
    if front_objs.shape[0] == 0:
        return 0.0
    valid = (front_objs[:, 0] < ref_point[0]) & (front_objs[:, 1] < ref_point[1])
    if not np.any(valid):
        return 0.0
    pts = front_objs[valid][np.argsort(front_objs[valid, 0])]
    hv, cur_y = 0.0, float(ref_point[1])
    for x, y in pts:
        if float(y) < cur_y:
            hv += (float(ref_point[0]) - float(x)) * (cur_y - float(y))
            cur_y = float(y)
    return float(hv)


def compute_objective_scales(objs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return robust ``(lo[M], scale[M], ref[M])`` for scale-invariant Pareto normalization.

    Constant objectives have ``scale[c] == 0.0`` so downstream weighting can ignore them cleanly.
    """
    arr = np.asarray(objs, dtype=np.float64)
    lo = np.min(arr, axis=0)
    q25, q75, q90 = np.percentile(arr, 25, axis=0), np.percentile(arr, 75, axis=0), np.percentile(arr, 90, axis=0)
    span = np.ptp(arr, axis=0)
    raw_scale = np.maximum(q75 - q25, 0.5 * (q90 - lo))
    scale = np.where(span > 0.0, np.maximum(raw_scale, 1e-12 * np.maximum(span, 1e-12)), 0.0)
    return lo, scale, q90 + 0.25 * np.maximum(scale, 1e-12)


def normalize_objectives(objs: np.ndarray, lo: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Map objectives into normalized ``[0, 1]`` coordinates relative to ``(lo, ref)``."""
    return (np.asarray(objs, dtype=np.float64) - lo[None, :]) / np.maximum(ref - lo, 1e-12)[None, :]


def utopia_distance(objs: np.ndarray, lo: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Distance of each row from the ideal point, unchanged when any objective is rescaled."""
    return np.linalg.norm(normalize_objectives(objs, lo, ref), axis=1)


def _knee_score(norm_objs: np.ndarray) -> np.ndarray:
    return np.max(norm_objs, axis=-1) + 0.05 * np.mean(norm_objs, axis=-1)


def _front_hvc(front_norm: np.ndarray) -> np.ndarray:
    """Hypervolume contribution of each point on a normalized Pareto front ``[n, M]`` below ``1``."""
    n, M = front_norm.shape
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    f = np.minimum(front_norm, 1.0)
    if M == 2:
        # front_norm arrives sorted ascending by objective 0 from pareto_front_indices.
        x_next = np.append(f[1:, 0], 1.0)
        y_prev = np.concatenate([[1.0], f[:-1, 1]])
        return np.maximum(x_next - f[:, 0], 0.0) * np.maximum(y_prev - f[:, 1], 0.0)
    probes = Sobol(M, scramble=False).random_base2(8)
    dom = np.all(f[:, None, :] <= probes[None, :, :], axis=-1)  # [n, Z]
    return (dom & (dom.sum(axis=0, keepdims=True) == 1)).mean(axis=1)


def sample_pareto_slot_weights(
    B: int, rng: np.random.Generator, *, scales: np.ndarray, step: int = 0, has_fold: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(raw_ch_weights[B, M], norm_weights[B, M])`` for scale-invariant M-objective Pareto.

    Constant objectives (relative scale ``<= 1e-10 * max(scales)``) are excluded from the geometric
    mean and assigned zero weight so they cannot attenuate active objectives. Active weights are
    normalized so equal-scale active channels carry mean weight ``1.0`` (matching additive scalar
    and gradient fields).
    """
    s_raw = np.maximum(np.asarray(scales, dtype=np.float64), 0.0)
    M = len(s_raw)
    s_max = float(np.max(s_raw)) if M > 0 else 0.0
    active = (s_raw > 0.0) & (s_raw > 1e-10 * s_max)
    act_idx = np.flatnonzero(active)
    M_act = len(act_idx)

    if M_act == 0:
        return np.ones((B, M), dtype=np.float64), np.full((B, M), 1.0 / max(M, 1), dtype=np.float64)
    if M_act == 1:
        norm_w = np.zeros((B, M), dtype=np.float64)
        norm_w[:, act_idx[0]] = 1.0
        return norm_w.copy(), norm_w

    norm_act = np.zeros((B, M_act), dtype=np.float64)
    w_min = 0.05 / max(M_act - 1, 1)
    fold_present = has_fold and int(act_idx[0]) == 0
    # Order extremes so slot 1 prioritizes interface when fold is present, and slots 1..M_act cover every extreme once.
    extreme_order = [*range(1, M_act), 0] if fold_present else list(range(M_act))
    for b in range(B):
        if b == 0:
            norm_act[b] = np.full(M_act, 1.0 / M_act)
        elif b <= M_act:
            focus = extreme_order[(b - 1 + (step if M_act > B - 1 else 0)) % M_act]
            hi = 0.92 if (b == 1 and fold_present and M_act == 2) else 0.85
            norm_act[b] = np.full(M_act, (1.0 - hi) / (M_act - 1))
            norm_act[b, focus] = hi
        else:
            w = np.clip(rng.dirichlet(np.ones(M_act)), w_min, 0.95)
            norm_act[b] = w / w.sum()

    s_act = s_raw[act_idx]
    geo = float(np.exp(np.mean(np.log(s_act))))
    norm_w = np.zeros((B, M), dtype=np.float64)
    raw_w = np.zeros((B, M), dtype=np.float64)
    norm_w[:, act_idx] = norm_act
    raw_w[:, act_idx] = float(M_act) * norm_act * (geo / s_act)[None, :]
    return raw_w, norm_w


@dataclass
class Basin:
    """Single trust-region basin state."""

    anchor: np.ndarray  # int32[L_pad]
    rho: float
    best_y: float
    n_succ: int = 0
    n_fail: int = 0
    last_improve_step: int = 0
    tunnel_steps_left: int = 0


@dataclass
class Portfolio:
    """Unified K-basin trust-region portfolio for both scalar (``M=1``) and Pareto (``M>=2``) BO."""

    L: int
    L_pad: int
    free_mask: np.ndarray
    dist_aa: np.ndarray
    K_max: int = 3
    delta_sep: float = 0.25
    basins: list[Basin] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    basin_objs: list[np.ndarray] = field(default_factory=list)

    @property
    def n_free(self) -> float:
        return max(float(np.sum(self.free_mask)), 1.0)

    @property
    def _d_step(self) -> float:
        nz = self.dist_aa[self.dist_aa > 1e-6]
        return float(np.median(nz)) if len(nz) else 1.4

    @property
    def _d_min_pos(self) -> float:
        nz = self.dist_aa[self.dist_aa > 1e-6]
        return float(np.min(nz)) if len(nz) else 1.4

    @property
    def _chem_diam(self) -> float:
        return self._d_step * self.n_free

    @property
    def sep_dist(self) -> float:
        return max(min(self.delta_sep, 10.0 / self.n_free), min(1.5 * self._d_step / self.n_free, 0.75))

    @property
    def rho_min(self) -> float:
        return max(1.05 * self._d_min_pos, min(max(1.5 * self._d_step, 0.03 * self._chem_diam), 0.25 * self._chem_diam))

    @property
    def rho_init(self) -> float:
        return max(
            self.rho_min,
            min(max(3.2 * self._d_step, 0.80 * np.sqrt(self.n_free) * self._d_step), 0.45 * self._chem_diam),
        )

    @property
    def rho_max(self) -> float:
        return max(self.rho_init, min(max(8.5 * self._d_step, 0.60 * self._chem_diam), 0.90 * self._chem_diam))

    def seed_from_initial(self, seqs_pad: np.ndarray, ys: np.ndarray) -> None:
        order = np.argsort(ys)
        self.basins = []
        for idx in order:
            seq = seqs_pad[idx].copy()
            if all(
                norm_chem_dist(seq, b.anchor, self.dist_aa, self.free_mask) >= self.sep_dist * 0.6 for b in self.basins
            ):
                self.basins.append(Basin(anchor=seq, rho=self.rho_init, best_y=float(ys[idx])))
            if len(self.basins) >= self.K_max:
                break
        if not self.basins:
            self.basins.append(Basin(anchor=seqs_pad[order[0]].copy(), rho=self.rho_init, best_y=float(ys[order[0]])))

    def sync_primary_anchor(self, best_anchor: np.ndarray, best_y: float, step: int) -> None:
        if not self.basins:
            self.basins.append(
                Basin(anchor=best_anchor.copy(), rho=self.rho_init, best_y=best_y, last_improve_step=step)
            )
            return
        d_move = norm_chem_dist(best_anchor, self.basins[0].anchor, self.dist_aa, self.free_mask)
        if d_move > 1e-6:
            self.basins[0].anchor = best_anchor.copy()
            if best_y < self.basins[0].best_y:
                self.basins[0].best_y, self.basins[0].n_fail, self.basins[0].last_improve_step = best_y, 0, step
            if d_move >= self.sep_dist:
                self.basins[0].rho = max(self.basins[0].rho, self.rho_init)
                self.basins[0].n_fail = self.basins[0].n_succ = 0

    def try_admit_basin(self, seq_pad: np.ndarray, y: float, step: int) -> bool:
        if any(norm_chem_dist(seq_pad, b.anchor, self.dist_aa, self.free_mask) < self.sep_dist for b in self.basins):
            return False
        if len(self.basins) < self.K_max:
            self.basins.append(Basin(anchor=seq_pad.copy(), rho=self.rho_init, best_y=y, last_improve_step=step))
            return True
        if self.K_max >= 2:
            worst_i = 1 + int(np.argmax([b.best_y for b in self.basins[1:]]))
            if y < self.basins[worst_i].best_y or self.basins[worst_i].n_fail >= 5:
                self.basins[worst_i] = Basin(anchor=seq_pad.copy(), rho=self.rho_init, best_y=y, last_improve_step=step)
                return True
        return False

    def restate(self, merit_of: Callable[[np.ndarray], np.ndarray | None]) -> None:
        """Restate each basin's incumbent after :func:`constrained_merit` has moved with the history."""
        for k, basin in enumerate(self.basins):
            merit = merit_of(basin.anchor)
            if merit is None:
                continue
            if self.basin_objs:
                self.basin_objs[k] = merit.copy()
                basin.best_y = float(np.sum(merit))
            else:
                basin.best_y = float(merit[0])

    def sync_pareto_from_history(
        self,
        seqs_hist_pad: np.ndarray,
        objs_hist: np.ndarray,
        step: int,
        *,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        bridge_idx: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Refresh the M-D Pareto frontier and pick MORBO max-HVC trust-region centers (plus optional bridge basin).

        ``bounds`` gives the ``(lo, ref)`` normalization when ``objs_hist`` holds constrained merits.
        """
        by_hash: dict[tuple[int, int], list[int]] = {}
        for i in range(objs_hist.shape[0]):
            by_hash.setdefault(seq_hash_pair(seqs_hist_pad[i], self.L), []).append(i)
        rep_indices = np.array([idxs[0] for idxs in by_hash.values()], dtype=np.int32)
        rep_objs = np.array([np.mean(objs_hist[idxs], axis=0) for idxs in by_hash.values()], dtype=np.float64)

        front_local = pareto_front_indices(rep_objs)
        front_idx, front_objs = rep_indices[front_local], rep_objs[front_local]
        if bounds is None:
            lo, _, ref = compute_objective_scales(rep_objs)
        else:
            lo, ref = bounds
        front_norm = normalize_objectives(front_objs, lo, ref)

        # MORBO center selection: rank frontier points by descending hypervolume contribution (tie-broken by knee
        # score) and greedily accept separated centers, reserving the final slot for bridge_idx when present.
        hvc = _front_hvc(front_norm)
        knee = _knee_score(front_norm)
        order = np.lexsort((knee, -hvc))
        n_front_slots = self.K_max - 1 if (bridge_idx is not None and self.K_max >= 2) else self.K_max
        chosen_pos: list[int] = []
        for pos in order:
            p = int(pos)
            if len(chosen_pos) >= n_front_slots:
                break
            seq_p = seqs_hist_pad[int(front_idx[p])]
            if all(
                norm_chem_dist(seq_p, seqs_hist_pad[int(front_idx[c])], self.dist_aa, self.free_mask) >= self.sep_dist
                for c in chosen_pos
            ):
                chosen_pos.append(p)
        for pos in order:
            p = int(pos)
            if len(chosen_pos) >= n_front_slots:
                break
            if p not in chosen_pos:
                chosen_pos.append(p)

        desired: list[tuple[str, int, np.ndarray]] = [
            ("hvc", int(front_idx[p]), front_objs[p]) for p in chosen_pos
        ]
        # If the Pareto front has fewer than n_front_slots points (e.g. early in a run or when one strong design
        # dominates), keep remaining trust regions active on the next-best chemically separated designs in history.
        if len(desired) < n_front_slots and len(rep_indices) > len(desired):
            used_rows = {idx for _, idx, _ in desired}
            if bridge_idx is not None:
                used_rows.add(int(bridge_idx))
            rep_norm = normalize_objectives(rep_objs, lo, ref)
            rep_order = np.argsort(_knee_score(rep_norm), kind="stable")
            for require_sep in (True, False):
                for r in rep_order:
                    if len(desired) >= n_front_slots:
                        break
                    r_idx = int(rep_indices[int(r)])
                    if r_idx in used_rows:
                        continue
                    seq_r = seqs_hist_pad[r_idx]
                    if require_sep and any(
                        norm_chem_dist(seq_r, seqs_hist_pad[idx], self.dist_aa, self.free_mask) < self.sep_dist
                        for _, idx, _ in desired
                    ):
                        continue
                    desired.append(("hvc", r_idx, rep_objs[int(r)]))
                    used_rows.add(r_idx)
        if bridge_idx is not None and self.K_max >= 2:
            b_hash = seq_hash_pair(seqs_hist_pad[bridge_idx], self.L)
            b_obj = np.mean(objs_hist[by_hash[b_hash]], axis=0)
            desired.append(("bridge", int(bridge_idx), b_obj))

        # Match desired centers to existing basins by nearest chemical anchor (< sep_dist) so TuRBO state
        # (rho, n_fail, n_succ, tunnel_steps_left) stays attached to its basin when HVC rank order permutes.
        new_basins: list[Basin] = []
        new_roles: list[str] = []
        new_objs: list[np.ndarray] = []
        used_old: set[int] = set()
        for role, idx, cand_obj in desired:
            cand_seq = seqs_hist_pad[idx]
            best_old, best_d = -1, float("inf")
            for j, old_b in enumerate(self.basins):
                if j in used_old:
                    continue
                d = norm_chem_dist(cand_seq, old_b.anchor, self.dist_aa, self.free_mask)
                if d < best_d:
                    best_old, best_d = j, d
            if best_old >= 0 and best_d < self.sep_dist:
                used_old.add(best_old)
                basin = self.basins[best_old]
                if best_d > 1e-6:
                    old_obj = self.basin_objs[best_old]
                    better = (
                        float(_knee_score(normalize_objectives(cand_obj[None, :], lo, ref))[0])
                        < float(_knee_score(normalize_objectives(old_obj[None, :], lo, ref))[0]) - 1e-4
                    )
                    basin.anchor = cand_seq.copy()
                    basin.best_y = float(np.sum(cand_obj))
                    if better:
                        basin.n_fail, basin.last_improve_step = 0, step
                new_basins.append(basin)
            else:
                new_basins.append(
                    Basin(
                        anchor=cand_seq.copy(),
                        rho=self.rho_init,
                        best_y=float(np.sum(cand_obj)),
                        last_improve_step=step,
                    )
                )
            new_roles.append(role)
            new_objs.append(cand_obj.copy())
        self.basins, self.roles, self.basin_objs = new_basins, new_roles, new_objs
        return front_idx, lo, ref

    def update_basin(
        self,
        basin_idx: int,
        *,
        slot_seqs_pad: np.ndarray,
        y_obs: np.ndarray,
        sigma_obs: float,
        step: int,
        y_scale: float | None = None,
        objs_obs: np.ndarray | None = None,
        lo: np.ndarray | None = None,
        ref: np.ndarray | None = None,
        prev_front_objs: np.ndarray | None = None,
    ) -> None:
        """TuRBO / MORBO trust-region update for scalar (``objs_obs=None``) or M-objective Pareto basins."""
        if basin_idx >= len(self.basins) or len(y_obs) == 0:
            return
        b = self.basins[basin_idx]
        ys = max(y_scale if y_scale is not None else max(sigma_obs, float(np.std(y_obs))), 1e-12)

        if objs_obs is None:
            best_slot = int(np.argmin(y_obs))
            improved = float(y_obs[best_slot]) < b.best_y - max(0.05 * sigma_obs, 1e-4 * ys)
        else:
            assert lo is not None
            assert ref is not None
            M = objs_obs.shape[1]
            norm_cand = normalize_objectives(objs_obs, lo, ref)
            norm_cur = normalize_objectives(self.basin_objs[basin_idx][None, :], lo, ref)[0]
            scores_cand = _knee_score(norm_cand)
            hv_gains = np.zeros(len(objs_obs), dtype=np.float64)
            if prev_front_objs is not None and prev_front_objs.shape[0] > 0:
                prev_norm = normalize_objectives(prev_front_objs, lo, ref)
                if M == 2:
                    ref_unit = np.ones(2, dtype=np.float64)
                    base_hv = hypervolume_2d(prev_norm[pareto_front_indices(prev_norm)], ref_unit)
                    for i, cand_p in enumerate(norm_cand):
                        aug = np.vstack([prev_norm, cand_p[None, :]])
                        hv_gains[i] = hypervolume_2d(aug[pareto_front_indices(aug)], ref_unit) - base_hv
                else:
                    for i, cand_p in enumerate(norm_cand):
                        if bool(np.all(cand_p < 1.0)):
                            hv_gains[i] = max(float(np.min(np.max(prev_norm - cand_p[None, :], axis=1))), 0.0)
            max_gain = float(np.max(hv_gains))
            if max_gain > (1e-4 if M == 2 else 1e-3):
                best_slot = int(np.argmax(hv_gains))
                improved = True
            else:
                best_slot = int(np.argmin(scores_cand))
                improved = float(scores_cand[best_slot]) < float(_knee_score(norm_cur[None, :])[0]) - 1e-3

        if improved:
            realized = raw_chem_dist(slot_seqs_pad[best_slot], b.anchor, self.dist_aa, self.free_mask)
            b.anchor = slot_seqs_pad[best_slot].copy()
            if objs_obs is not None:
                self.basin_objs[basin_idx] = objs_obs[best_slot].copy()
                b.best_y = float(np.sum(objs_obs[best_slot]))
            else:
                b.best_y = float(y_obs[best_slot])
            b.n_fail, b.n_succ, b.last_improve_step, b.tunnel_steps_left = 0, b.n_succ + 1, step, 0
            b.rho = float(
                np.clip(
                    np.exp(0.75 * np.log(max(b.rho, self.rho_min)) + 0.25 * np.log(max(1.25 * realized, self.rho_min))),
                    self.rho_min,
                    self.rho_max,
                )
            )
            if b.n_succ >= 3:
                b.rho, b.n_succ = float(min(1.5 * b.rho, self.rho_max)), 0
        else:
            b.n_succ, b.n_fail = 0, b.n_fail + 1
            if b.tunnel_steps_left > 0:
                b.tunnel_steps_left -= 1
                if b.tunnel_steps_left == 0:
                    b.rho = self.rho_init
                    if objs_obs is not None:
                        b.n_fail = 0
            elif b.n_fail > 0 and b.n_fail % 3 == 0:
                b.rho = float(max(self.rho_min, 0.65 * b.rho))

        tunnel_fail = 7 if objs_obs is not None else 8
        if (objs_obs is not None or basin_idx == 0) and b.n_fail >= tunnel_fail and b.tunnel_steps_left == 0:
            b.rho, b.tunnel_steps_left = float(min(2.5 * self.rho_init, self.rho_max)), 2
        if objs_obs is None and basin_idx == 0 and b.n_fail >= 12 and len(self.basins) >= 2:
            sec = self.basins[1]
            if (step - sec.last_improve_step) <= 6 and sec.best_y < b.best_y + 0.5 * ys:
                self.basins[0], self.basins[1] = self.basins[1], self.basins[0]
                self.basins[0].n_fail = 0

    def maybe_restart_secondary(self, scout_pool: np.ndarray, scout_lcb: np.ndarray, step: int) -> None:
        for k in range(1, len(self.basins)):
            b = self.basins[k]
            if not (b.n_fail >= 6 or (b.rho <= 1.1 * self.rho_min and b.n_fail >= 4)):
                continue
            for idx in np.argsort(scout_lcb):
                cand = scout_pool[idx]
                if all(
                    norm_chem_dist(cand, o.anchor, self.dist_aa, self.free_mask) >= self.sep_dist
                    for j, o in enumerate(self.basins)
                    if j != k
                ):
                    self.basins[k] = Basin(
                        anchor=cand.copy(), rho=self.rho_init, best_y=float("inf"), last_improve_step=step
                    )
                    break


class IncumbentTracker:
    """Three-layer noise-robust incumbent tracker (``UCB_inc`` + CRN replication + final tournament).

    A design is feasible while its mean evaluation meets every bound. Rankings put feasible designs first, then the rest
    by violation in units of ``constraint_scale``, and go by loss within each group.
    """

    def __init__(self, L: int, L_pad: int) -> None:
        self.L, self.L_pad = L, L_pad
        self.constraint_scale: np.ndarray = np.ones(0)
        self.by_hash: dict[tuple[int, int], dict[str, Any]] = {}
        self.pending_verify_seq: np.ndarray | None = None
        self.pending_verify_hash: tuple[int, int] | None = None

    def record(
        self,
        seqs_pad: np.ndarray,
        ys: np.ndarray,
        start_idx: int,
        sigma_obs: float,
        iqr_y: float,
        enable_layer2: bool = True,
        constraints: tuple[np.ndarray, np.ndarray] | None = None,  # (raw, upper), each [len(ys), K]
        noisy_constraint: bool = False,
    ) -> None:
        best_new_y = min((self._score(v) for v in self.by_hash.values() if self._violation(v) == 0.0), default=np.inf)
        best_new_seq: np.ndarray | None = None
        best_new_hash: tuple[int, int] | None = None
        y_ref = max(iqr_y, sigma_obs, 1e-12)
        for b in range(len(ys)):
            seq, y = np.asarray(seqs_pad[b], dtype=np.int32).copy(), float(ys[b])
            h = seq_hash_pair(seq, self.L)
            raw, upper = (np.zeros(0), np.zeros(0)) if constraints is None else (v[b] for v in constraints)
            margin = raw - upper
            if h not in self.by_hash:
                self.by_hash[h] = {
                    "seq": seq,
                    "ys": [y],
                    "indices": [start_idx + b],
                    "raws": [np.array(raw, dtype=np.float64)],
                    "uppers": [np.array(upper, dtype=np.float64)],
                }
                score = self._score(self.by_hash[h])
                if score < best_new_y - 0.25 * max(sigma_obs, 0.02 * y_ref) and np.all(margin <= 0.0):
                    best_new_y, best_new_seq, best_new_hash = score, seq, h
            else:
                self.by_hash[h]["raws"].append(np.array(raw, dtype=np.float64))
                self.by_hash[h]["uppers"].append(np.array(upper, dtype=np.float64))
                self.by_hash[h]["ys"].append(y)
                self.by_hash[h]["indices"].append(start_idx + b)
                if self.pending_verify_hash == h:
                    self.pending_verify_seq = self.pending_verify_hash = None

        if enable_layer2 and best_new_seq is not None and len(self.by_hash) >= 8:
            obj_noisy = sigma_obs > 0.12 * max(iqr_y, 1e-12) and (
                (emp_noise := self.empirical_noise()) is None or emp_noise > 0.02 * y_ref
            )
            if obj_noisy or noisy_constraint:
                self.pending_verify_seq, self.pending_verify_hash = best_new_seq, best_new_hash

    def constraint_values(self, seq_pad: np.ndarray) -> tuple[float, ...]:
        """Each constraint's mean raw metric across the design's evaluations."""
        return tuple(float(v) for v in np.mean(self.by_hash[seq_hash_pair(seq_pad, self.L)]["raws"], axis=0))

    def constraint_upper(self, seq_pad: np.ndarray) -> tuple[float, ...]:
        """The mean bounds those constraint values are held to."""
        return tuple(float(v) for v in np.mean(self.by_hash[seq_hash_pair(seq_pad, self.L)]["uppers"], axis=0))

    def _violation(self, info: dict[str, Any]) -> float:
        margin = np.mean(info["raws"], axis=0) - np.mean(info["uppers"], axis=0)
        over = np.maximum(margin, 0.0)
        # A unit scale stands in until enough of the history is known to measure one.
        scale = self.constraint_scale if len(self.constraint_scale) == len(over) else np.ones(len(over))
        return float(np.sum(over / scale))

    def violation(self, seq_pad: np.ndarray) -> float:
        """Normalized constraint violation of an evaluated design; zero when it is feasible."""
        return self._violation(self.by_hash[seq_hash_pair(seq_pad, self.L)])

    def _score(self, info: dict[str, Any]) -> float:
        return float(np.mean(info["ys"]))

    def empirical_noise(self) -> float | None:
        repeats = [info["ys"] for info in self.by_hash.values() if len(info["ys"]) >= 2]
        sq_errs = [(float(v) - float(np.mean(values))) ** 2 for values in repeats for v in values]
        if not sq_errs:
            return None
        n_rep = sum(1 for info in self.by_hash.values() if len(info["ys"]) >= 2)
        return float(np.sqrt(sum(sq_errs) / max(len(sq_errs) - n_rep, 1)))

    def empirical_constraint_noise(self) -> np.ndarray | None:
        repeats = [
            info["raws"] for info in self.by_hash.values() if len(info["raws"]) >= 2 and len(info["raws"][0]) > 0
        ]
        if not repeats:
            return None
        sq_sum = np.zeros_like(repeats[0][0], dtype=np.float64)
        dof = 0
        for vals in repeats:
            arr = np.asarray(vals, dtype=np.float64)
            sq_sum += np.sum((arr - np.mean(arr, axis=0, keepdims=True)) ** 2, axis=0)
            dof += len(vals) - 1
        return np.sqrt(sq_sum / max(dof, 1))

    def has_seen(self, seq_pad: np.ndarray) -> bool:
        return seq_hash_pair(seq_pad, self.L) in self.by_hash

    def rank_ucb_inc(
        self,
        pred_mean_train_raw: np.ndarray,
        pred_std_train_raw: np.ndarray,
        sigma_obs_raw: float,
        active_seqs_pad: np.ndarray | None = None,
    ) -> list[tuple[float, float, int, tuple[int, int], np.ndarray]]:
        T = len(pred_mean_train_raw)
        idx_by_hash: dict[tuple[int, int], list[int]] = {}
        if active_seqs_pad is not None:
            for t in range(T):
                idx_by_hash.setdefault(seq_hash_pair(active_seqs_pad[t], self.L), []).append(t)
        rows = []
        for h, info in self.by_hash.items():
            idxs = (
                idx_by_hash.get(h, []) if active_seqs_pad is not None else [idx for idx in info["indices"] if idx < T]
            )
            if not idxs:
                continue
            y_bar, n_u = float(np.mean(info["ys"])), len(info["ys"])
            ucb = max(float(np.mean(pred_mean_train_raw[idxs])), y_bar - sigma_obs_raw / np.sqrt(n_u)) + 0.5 * float(
                np.mean(pred_std_train_raw[idxs])
            )
            rows.append((ucb, y_bar, n_u, h, info["seq"]))
        rows.sort(key=lambda r: (self._violation(self.by_hash[r[3]]), r[0]))
        return rows

    def _raw_rank(self, info: dict[str, Any]) -> tuple[float, float]:
        return self._violation(info), self._score(info)

    def leader(self, *, prefer_repeated: bool = True) -> np.ndarray:
        """The best design, preferring repeated ones when noisy: a single evaluation can meet a bound by luck."""
        if prefer_repeated:
            best = min(self.by_hash.values(), key=lambda v: (self._violation(v), len(v["ys"]) < 2, self._score(v)))
        else:
            best = min(self.by_hash.values(), key=self._raw_rank)
        return best["seq"].copy()

    def mean_loss(self, seq_pad: np.ndarray) -> float:
        return self._score(self.by_hash[seq_hash_pair(seq_pad, self.L)])

    def best_raw(self) -> tuple[float, tuple[int, int], np.ndarray]:
        best_h = min(self.by_hash, key=lambda h: self._raw_rank(self.by_hash[h]))
        return float(np.mean(self.by_hash[best_h]["ys"])), best_h, self.by_hash[best_h]["seq"].copy()

    def build_final_tournament(
        self,
        B: int,
        ranked_ucb: list,
        dist_aa: np.ndarray,
        free_mask_L: np.ndarray,
        polish_cand: np.ndarray | None = None,
    ) -> np.ndarray:
        finalists, chosen = [], set()

        def _add(seq: np.ndarray) -> bool:
            h = seq_hash_pair(seq, self.L)
            if h not in chosen:
                chosen.add(h)
                finalists.append(seq.copy())
                return True
            return False

        by_raw = sorted(self.by_hash.items(), key=lambda kv: self._raw_rank(kv[1]))
        if by_raw:
            _add(by_raw[0][1]["seq"])
        if ranked_ucb:
            _add(ranked_ucb[0][4])
            if finalists:
                for _, _, _, _, seq in ranked_ucb:
                    if norm_chem_dist(seq, finalists[0], dist_aa, free_mask_L) >= 0.15 and _add(seq):
                        break
        if polish_cand is not None and len(finalists) < B:
            _add(polish_cand)
        for seq in [info["seq"] for _, info in by_raw] + [r[4] for r in ranked_ucb]:
            if len(finalists) >= B:
                break
            _add(seq)
        while len(finalists) < B and finalists:
            finalists.append(finalists[0].copy())
        return np.stack(finalists[:B], axis=0).astype(np.int32)

    def select_final_winner(
        self, finalists_pad: np.ndarray, y_ver: np.ndarray, sigma_obs_raw: float, *, already_recorded: bool = True
    ) -> tuple[np.ndarray, float]:
        best_score, best_seq = float("inf"), finalists_pad[0].copy()
        for b, yv_raw in enumerate(y_ver):
            seq, yv = finalists_pad[b], float(yv_raw)
            h = seq_hash_pair(seq, self.L)
            prev_ys = (
                (self.by_hash[h]["ys"][:-1] if already_recorded else self.by_hash[h]["ys"]) if h in self.by_hash else []
            )
            if prev_ys:
                y_bar, n_u = float(np.mean(prev_ys)), len(prev_ys)
                score = (n_u * y_bar + yv) / (n_u + 1.0) if yv <= y_bar + 2.0 * max(sigma_obs_raw, 1e-12) else yv
            else:
                score = yv
            if score < best_score:
                best_score, best_seq = score, seq.copy()
        return best_seq[: self.L].copy(), best_score


def build_scout_pool(
    *,
    portfolio: Portfolio,
    h_fields: Sequence[np.ndarray],  # posterior mean 1-body field per objective
    basis: AABasis,
    free_mask_L: np.ndarray,
    template_seq_pad: np.ndarray,
    rng: np.random.Generator,
    n_pool: int = 512,
    has_fold: bool = True,
) -> np.ndarray:
    """Global scout candidates ``[n_pool, L_pad]``: field-guided, background, recombined and heavily mutated draws."""
    L, L_pad = portfolio.L, portfolio.L_pad
    free_idx = np.flatnonzero(free_mask_L)
    allowed_idx = np.flatnonzero(basis.allowed_mask)
    pi_a = basis.pi0[allowed_idx].astype(np.float64)
    pi_a /= max(pi_a.sum(), 1e-12)

    pool = np.broadcast_to(template_seq_pad[None, :], (n_pool, L_pad)).copy()
    if len(free_idx) == 0:
        return pool

    h_norms = [
        hf[free_idx][:, allowed_idx] / max(float(np.std(hf[free_idx][:, allowed_idx])), 1e-12) for hf in h_fields
    ]

    def boltzmann(rows: np.ndarray, field_mat: np.ndarray, tau: float) -> None:
        logits = np.log(pi_a[None, :] + 1e-8) - field_mat / tau
        probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs /= np.sum(probs, axis=1, keepdims=True)
        u = rng.random((len(rows), len(free_idx), 1))
        picks = np.minimum(np.sum(u >= np.cumsum(probs, axis=1)[None], axis=-1), len(allowed_idx) - 1)
        pool[rows[:, None], free_idx] = allowed_idx[picks]

    def mutate(row: int, anchor: np.ndarray, n_mut: int) -> None:
        sites = rng.choice(free_idx, size=min(n_mut, len(free_idx)), replace=False)
        pool[row] = anchor
        pool[row, sites] = rng.choice(allowed_idx, size=len(sites), p=pi_a)

    anchors = [b.anchor for b in portfolio.basins]
    guided, background, middle, far = np.array_split(np.arange(n_pool), 4)
    guided_field = np.mean(h_norms[1:], axis=0) if (has_fold and len(h_norms) >= 2) else np.mean(h_norms, axis=0)
    boltzmann(guided, guided_field, 0.75)
    pool[background[:, None], free_idx] = rng.choice(allowed_idx, size=(len(background), len(free_idx)), p=pi_a)
    max_mut = max(2, int(min(0.50 * len(free_idx), 3.0 * np.sqrt(len(free_idx)))))
    min_mut = max(2, int(min(0.20 * len(free_idx), 1.5 * np.sqrt(len(free_idx)))))
    if len(h_norms) >= 2:
        boltzmann(middle, np.mean(h_norms, axis=0), 0.85)
    else:
        for c in middle.tolist():
            mutate(c, anchors[c % len(anchors)], int(rng.integers(min_mut, max(min_mut + 1, max_mut + 1))))
    for c in far.tolist():
        if len(h_norms) == 1 and len(anchors) >= 2:
            start, end = np.sort(rng.integers(0, L, size=2))
            segment = free_mask_L & (np.arange(L) >= start) & (np.arange(L) <= end)
            child = anchors[c % len(anchors)].copy()
            child[:L] = np.where(segment, anchors[(c + 1) % len(anchors)][:L], child[:L])
            mutate(c, child, int(rng.integers(2, max(4, min(len(free_idx) // 10, 12)))))
        else:
            mutate(c, anchors[c % len(anchors)], int(rng.integers(min_mut, max(min_mut + 1, max_mut + 1))))
    return pool


def deduplicate_batch(
    seqs_pad: np.ndarray,
    seen_tracker: IncumbentTracker,
    basis: AABasis,
    free_mask_L: np.ndarray,
    rng: np.random.Generator,
    allow_duplicate_slots: set[int] | None = None,
) -> np.ndarray:
    """Ensure every non-verification slot in the batch is unseen and mutually distinct."""
    out = seqs_pad.copy()
    L, free_idx, allowed_idx = len(free_mask_L), np.flatnonzero(free_mask_L), np.flatnonzero(basis.allowed_mask)
    if len(free_idx) == 0 or len(allowed_idx) <= 1:
        return out
    pi_a = basis.pi0[allowed_idx].astype(np.float64)
    pi_a /= max(pi_a.sum(), 1e-12)
    batch_hashes: set[tuple[int, int]] = set()
    allow_set = allow_duplicate_slots or set()
    for b in range(out.shape[0]):
        h = seq_hash_pair(out[b], L)
        if b in allow_set:
            batch_hashes.add(h)
            continue
        for tries in range(24):
            if not (seen_tracker.has_seen(out[b]) or h in batch_hashes):
                break
            n_flip = 1 if tries < 8 else (2 if tries < 16 else 4)
            for s in rng.choice(free_idx, size=min(n_flip, len(free_idx)), replace=False):
                cur = out[b, s]
                alt = rng.choice(allowed_idx, p=pi_a)
                out[b, s] = (
                    allowed_idx[(int(np.searchsorted(allowed_idx, cur)) + 1) % len(allowed_idx)] if alt == cur else alt
                )
            h = seq_hash_pair(out[b], L)
        batch_hashes.add(h)
    return out
