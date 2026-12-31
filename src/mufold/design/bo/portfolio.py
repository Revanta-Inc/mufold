"""Stateless M-objective anchor portfolio, Pareto utilities, scout pool, and noise-robust incumbent tracker."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats.qmc import Sobol

from .basis import AABasis

__all__ = [
    "IncumbentTracker",
    "ParetoPoint",
    "Portfolio",
    "active_scale_mask",
    "build_scout_pool",
    "compute_objective_scales",
    "constrained_merit",
    "constraint_scales",
    "deduplicate_batch",
    "group_by_seq",
    "hypervolume_2d",
    "mutate_seqs",
    "norm_chem_dist",
    "normalize_objectives",
    "pareto_front_indices",
    "sample_pareto_slot_weights",
    "seq_key",
]


def seq_key(seq: np.ndarray, L: int) -> bytes:
    """Exact collision-free hashable key for the first ``L`` residues of ``seq``."""
    return np.asarray(seq[:L], dtype=np.uint8).tobytes()


def group_by_seq(seqs_pad: np.ndarray, L: int, rows: np.ndarray | None = None) -> list[list[int]]:
    """Group row indices of ``seqs_pad`` by exact sequence identity, preserving first-seen order."""
    idx_iter = range(len(seqs_pad)) if rows is None else rows.tolist()
    groups: dict[bytes, list[int]] = {}
    for i in idx_iter:
        groups.setdefault(seq_key(seqs_pad[i], L), []).append(int(i))
    return list(groups.values())


def norm_chem_dist(seq_a: np.ndarray, seq_b: np.ndarray, dist_aa: np.ndarray, free_mask_L: np.ndarray) -> float:
    """Normalized chemical-edit distance over free positions."""
    L = len(free_mask_L)
    return float(np.sum(dist_aa[seq_a[:L], seq_b[:L]][free_mask_L]) / max(float(np.sum(free_mask_L)), 1.0))


def active_scale_mask(scales: np.ndarray) -> np.ndarray:
    """Boolean mask of objectives with non-negligible spread relative to the largest active objective."""
    s = np.maximum(np.asarray(scales, dtype=np.float64), 0.0)
    return (s > 0.0) & (s > 1e-10 * (float(np.max(s)) if len(s) else 0.0))


def mutate_seqs(
    anchors: Sequence[np.ndarray],
    n_seqs: int,
    free_idx: np.ndarray,
    allowed_idx: np.ndarray,
    pi_a: np.ndarray,
    n_mut_range: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate ``n_seqs`` random mutations of ``anchors`` with ``n_mut`` drawn from ``[lo, hi]``."""
    out = np.stack([anchors[i % len(anchors)].copy() for i in range(n_seqs)], axis=0)
    n_free = len(free_idx)
    if n_free == 0:
        return out
    lo, hi = min(n_mut_range[0], n_free), min(max(n_mut_range[1], n_mut_range[0]), n_free)
    for i in range(n_seqs):
        n_mut = lo if lo >= hi else int(rng.integers(lo, hi + 1))
        if n_mut > 0:
            sites = rng.choice(free_idx, size=n_mut, replace=False)
            out[i, sites] = rng.choice(allowed_idx, size=n_mut, p=pi_a)
    return out


@dataclass(frozen=True)
class ParetoPoint:
    """Single non-dominated solution on the multi-objective Pareto frontier (all objectives minimized)."""

    tokens: np.ndarray  # int32[L]
    objectives: tuple[float, ...]
    total: float
    eval_idx: int
    feasible: bool = True
    constraint_values: tuple[float, ...] = ()


def constraint_scales(margins: np.ndarray) -> np.ndarray:
    """Robust spread ``[K]`` of the margins ``raw - upper`` ``[T, K]``, to compare violations across units."""
    q25, q75 = np.percentile(margins, [25, 75], axis=0)
    spread = np.maximum(q75 - q25, 0.25 * np.std(margins, axis=0))
    size = np.max(np.abs(margins), axis=0)
    return np.where(spread > 1e-9 * size, spread, np.where(size > 0.0, size, 1.0))


def constrained_merit(objs: np.ndarray, violation: np.ndarray) -> np.ndarray:
    """Objectives ``[T, M]`` with each infeasible row replaced by one worse than every design, in order of violation."""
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
    is_dom = np.array(
        [bool(np.any(np.all(arr <= arr[i] + tol, axis=1) & np.any(arr < arr[i] - tol, axis=1))) for i in range(n)],
        dtype=bool,
    )
    keep = np.flatnonzero(~is_dom)
    return keep[np.argsort(arr[keep, 0])].astype(np.int32)


def hypervolume_2d(front_objs: np.ndarray, ref_point: np.ndarray) -> float:
    """Exact 2D dominated hypervolume (minimization) below ``ref_point[2]``."""
    if front_objs.shape[0] == 0:
        return 0.0
    valid = (front_objs[:, 0] < ref_point[0]) & (front_objs[:, 1] < ref_point[1])
    if not np.any(valid):
        return 0.0
    hv, cur_y = 0.0, float(ref_point[1])
    for x, y in front_objs[valid][np.argsort(front_objs[valid, 0])]:
        if float(y) < cur_y:
            hv += (float(ref_point[0]) - float(x)) * (cur_y - float(y))
            cur_y = float(y)
    return float(hv)


def compute_objective_scales(objs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return robust ``(lo[M], scale[M], ref[M])`` for scale-invariant Pareto normalization."""
    arr = np.asarray(objs, dtype=np.float64)
    lo = np.min(arr, axis=0)
    q25, q75, q90 = np.percentile(arr, [25, 75, 90], axis=0)
    span = np.ptp(arr, axis=0)
    raw_scale = np.maximum(q75 - q25, 0.5 * (q90 - lo))
    scale = np.where(span > 0.0, np.maximum(raw_scale, 1e-12 * np.maximum(span, 1e-12)), 0.0)
    return lo, scale, q90 + 0.25 * np.maximum(scale, 1e-12)


def normalize_objectives(objs: np.ndarray, lo: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Map objectives into normalized ``[0, 1]`` coordinates relative to ``(lo, ref)``."""
    return (np.asarray(objs, dtype=np.float64) - lo[None, :]) / np.maximum(ref - lo, 1e-12)[None, :]


def _knee_score(norm_objs: np.ndarray) -> np.ndarray:
    return np.max(norm_objs, axis=-1) + 0.05 * np.mean(norm_objs, axis=-1)


def _front_hvc(front_norm: np.ndarray) -> np.ndarray:
    """Hypervolume contribution of each point on a normalized Pareto front ``[n, M]`` below ``1``."""
    n, M = front_norm.shape
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    f = np.minimum(front_norm, 1.0)
    if M == 2:
        x_next = np.append(f[1:, 0], 1.0)
        y_prev = np.concatenate([[1.0], f[:-1, 1]])
        return np.maximum(x_next - f[:, 0], 0.0) * np.maximum(y_prev - f[:, 1], 0.0)
    probes = Sobol(M, scramble=False).random_base2(8)
    dom = np.all(f[:, None, :] <= probes[None, :, :], axis=-1)
    return (dom & (dom.sum(axis=0, keepdims=True) == 1)).mean(axis=1)


def sample_pareto_slot_weights(
    B: int, rng: np.random.Generator, *, scales: np.ndarray, step: int = 0, has_fold: bool = True
) -> np.ndarray:
    """Return scale-invariant channel weights ``raw_ch_weights[B, M]`` for M-objective Pareto."""
    s_raw = np.maximum(np.asarray(scales, dtype=np.float64), 0.0)
    M = len(s_raw)
    act_idx = np.flatnonzero(active_scale_mask(s_raw))
    M_act = len(act_idx)
    if M_act == 0:
        return np.ones((B, M), dtype=np.float64)
    if M_act == 1:
        raw_w = np.zeros((B, M), dtype=np.float64)
        raw_w[:, act_idx[0]] = 1.0
        return raw_w

    norm_act = np.zeros((B, M_act), dtype=np.float64)
    w_min = 0.05 / max(M_act - 1, 1)
    fold_present = has_fold and int(act_idx[0]) == 0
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
    raw_w = np.zeros((B, M), dtype=np.float64)
    raw_w[:, act_idx] = float(M_act) * norm_act * (geo / s_act)[None, :]
    return raw_w


@dataclass
class Portfolio:
    """Stateless multi-anchor selector and chemical trust-radius geometry for scalar and Pareto BO."""

    L: int
    free_mask: np.ndarray
    dist_aa: np.ndarray
    K_max: int = 3
    delta_sep: float = 0.25
    anchors: list[np.ndarray] = field(default_factory=list)
    sep_dist: float = field(init=False)
    rho_min: float = field(init=False)
    rho_init: float = field(init=False)
    rho_max: float = field(init=False)

    def __post_init__(self) -> None:
        n_free = max(float(np.sum(self.free_mask)), 1.0)
        nz = self.dist_aa[self.dist_aa > 1e-6]
        d_step = float(np.median(nz)) if len(nz) else 1.4
        d_min = float(np.min(nz)) if len(nz) else 1.4
        diam = d_step * n_free
        self.sep_dist = max(min(self.delta_sep, 10.0 / n_free), min(1.5 * d_step / n_free, 0.75))
        self.rho_min = max(1.05 * d_min, min(max(1.5 * d_step, 0.03 * diam), 0.25 * diam))
        self.rho_init = max(self.rho_min, min(max(3.2 * d_step, 0.80 * np.sqrt(n_free) * d_step), 0.45 * diam))
        self.rho_max = max(self.rho_init, min(max(8.5 * d_step, 0.60 * diam), 0.90 * diam))

    def _pick_separated(
        self, seqs_pad: np.ndarray, ranked_rows: Sequence[int], n_want: int, *, min_sep: float
    ) -> list[int]:
        chosen: list[int] = []
        for require_sep in (True, False):
            for r in ranked_rows:
                if len(chosen) >= n_want:
                    return chosen
                if r in chosen:
                    continue
                if require_sep and any(
                    norm_chem_dist(seqs_pad[r], seqs_pad[c], self.dist_aa, self.free_mask) < min_sep for c in chosen
                ):
                    continue
                chosen.append(int(r))
        return chosen

    def select_anchors(
        self,
        seqs_pad: np.ndarray,
        merits: np.ndarray,
        *,
        pareto: bool = False,
        bounds: tuple[np.ndarray, np.ndarray] | None = None,
        bridge_idx: int | None = None,
    ) -> list[np.ndarray]:
        """Select up to ``K_max`` chemically separated anchors (MORBO HVC centers in Pareto mode, merit in 1D)."""
        groups = group_by_seq(seqs_pad, self.L)
        rep_rows = np.array([g[0] for g in groups], dtype=np.int32)
        if not pareto:
            rep_y = np.array([float(np.mean(merits[g])) for g in groups], dtype=np.float64)
            ranked = rep_rows[np.argsort(rep_y, kind="stable")].tolist()
            picked = self._pick_separated(seqs_pad, ranked, self.K_max, min_sep=self.sep_dist)
            self.anchors = [seqs_pad[r].copy() for r in picked]
            return self.anchors

        rep_objs = np.array([np.mean(merits[g], axis=0) for g in groups], dtype=np.float64)
        lo, ref = bounds if bounds is not None else compute_objective_scales(rep_objs)[::2]
        front_local = pareto_front_indices(rep_objs)
        front_rows = rep_rows[front_local]
        front_norm = normalize_objectives(rep_objs[front_local], lo, ref)
        front_order = np.lexsort((_knee_score(front_norm), -_front_hvc(front_norm)))
        ranked = front_rows[front_order].tolist()
        rep_order = np.argsort(_knee_score(normalize_objectives(rep_objs, lo, ref)), kind="stable")
        ranked.extend(int(r) for r in rep_rows[rep_order] if int(r) not in ranked and int(r) != bridge_idx)
        n_front = self.K_max - 1 if (bridge_idx is not None and self.K_max >= 2) else self.K_max
        picked = self._pick_separated(seqs_pad, ranked, n_front, min_sep=self.sep_dist)
        if bridge_idx is not None and self.K_max >= 2:
            picked.append(int(bridge_idx))
        self.anchors = [seqs_pad[r].copy() for r in picked]
        return self.anchors


def _pooled_repeat_std(groups: list[list[Any]]) -> np.ndarray | None:
    if not groups:
        return None
    sq_sum = np.zeros_like(np.asarray(groups[0][0], dtype=np.float64))
    dof = 0
    for vals in groups:
        arr = np.asarray(vals, dtype=np.float64)
        sq_sum += np.sum((arr - np.mean(arr, axis=0, keepdims=True)) ** 2, axis=0)
        dof += len(vals) - 1
    return np.sqrt(sq_sum / max(dof, 1))


class IncumbentTracker:
    """Noise-robust incumbent tracker (repeat-averaged objectives and constraints + final tournament)."""

    def __init__(self, L: int) -> None:
        self.L = L
        self.constraint_scale: np.ndarray = np.ones(0)
        self.by_hash: dict[bytes, dict[str, Any]] = {}

    def record(
        self,
        seqs_pad: np.ndarray,
        ys: np.ndarray,
        constraints: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        for b in range(len(ys)):
            seq, y = np.asarray(seqs_pad[b], dtype=np.int32).copy(), float(ys[b])
            info = self.by_hash.setdefault(seq_key(seq, self.L), {"seq": seq, "ys": [], "raws": [], "uppers": []})
            info["ys"].append(y)
            if constraints is not None:
                info["raws"].append(np.array(constraints[0][b], dtype=np.float64))
                info["uppers"].append(np.array(constraints[1][b], dtype=np.float64))

    def constraint_values(self, seq_pad: np.ndarray) -> tuple[float, ...]:
        raws = self.by_hash[seq_key(seq_pad, self.L)]["raws"]
        return tuple(float(v) for v in np.mean(raws, axis=0)) if raws else ()

    def constraint_upper(self, seq_pad: np.ndarray) -> tuple[float, ...]:
        uppers = self.by_hash[seq_key(seq_pad, self.L)]["uppers"]
        return tuple(float(v) for v in np.mean(uppers, axis=0)) if uppers else ()

    def _violation(self, info: dict[str, Any]) -> float:
        if not info["raws"]:
            return 0.0
        over = np.maximum(np.mean(info["raws"], axis=0) - np.mean(info["uppers"], axis=0), 0.0)
        scale = self.constraint_scale if len(self.constraint_scale) == len(over) else np.ones(len(over))
        return float(np.sum(over / scale))

    def violation(self, seq_pad: np.ndarray) -> float:
        return self._violation(self.by_hash[seq_key(seq_pad, self.L)])

    def _score(self, info: dict[str, Any]) -> float:
        return float(np.mean(info["ys"]))

    def _raw_rank(self, info: dict[str, Any]) -> tuple[float, float]:
        return self._violation(info), self._score(info)

    def ranked_seqs(self, *, feasible_only: bool = False, limit: int | None = None) -> list[np.ndarray]:
        items = (v for v in self.by_hash.values() if (not feasible_only or self._violation(v) == 0.0))
        ordered = sorted(items, key=self._score if feasible_only else self._raw_rank)
        return [v["seq"].copy() for v in (ordered if limit is None else ordered[:limit])]

    def empirical_noise(self) -> float | None:
        res = _pooled_repeat_std([info["ys"] for info in self.by_hash.values() if len(info["ys"]) >= 2])
        return None if res is None else float(res)

    def empirical_constraint_noise(self) -> np.ndarray | None:
        return _pooled_repeat_std([info["raws"] for info in self.by_hash.values() if len(info["raws"]) >= 2])

    def has_seen(self, seq_pad: np.ndarray) -> bool:
        return seq_key(seq_pad, self.L) in self.by_hash

    def mean_loss(self, seq_pad: np.ndarray) -> float:
        return self._score(self.by_hash[seq_key(seq_pad, self.L)])

    def best_raw(self) -> tuple[float, np.ndarray]:
        best = min(self.by_hash.values(), key=self._raw_rank)
        return self._score(best), best["seq"].copy()

    def build_final_tournament(self, B: int, dist_aa: np.ndarray, free_mask_L: np.ndarray) -> np.ndarray:
        ranked = self.ranked_seqs()
        finalists = [ranked[0]]
        chosen = {seq_key(ranked[0], self.L)}
        for seq in ranked[1:]:
            if len(finalists) >= B:
                break
            if norm_chem_dist(seq, finalists[0], dist_aa, free_mask_L) >= 0.15:
                finalists.append(seq)
                chosen.add(seq_key(seq, self.L))
                break
        for seq in ranked[1:]:
            if len(finalists) >= B:
                break
            if (h := seq_key(seq, self.L)) not in chosen:
                finalists.append(seq)
                chosen.add(h)
        while len(finalists) < B:
            finalists.append(finalists[0].copy())
        return np.stack(finalists[:B], axis=0).astype(np.int32)

    def select_final_winner(
        self, finalists_pad: np.ndarray, y_ver: np.ndarray, sigma_obs_raw: float
    ) -> tuple[np.ndarray, float]:
        grouped: dict[bytes, tuple[np.ndarray, list[float]]] = {}
        for seq, yv in zip(finalists_pad, y_ver, strict=True):
            grouped.setdefault(seq_key(seq, self.L), (seq, []))[1].append(float(yv))
        best_score, best_seq = float("inf"), finalists_pad[0].copy()
        for h, (seq, batch_ys) in grouped.items():
            yv = float(np.mean(batch_ys))
            all_ys = self.by_hash[h]["ys"] if h in self.by_hash else []
            prev_ys = all_ys[: max(len(all_ys) - len(batch_ys), 0)]
            if prev_ys:
                y_bar, n_u, n_v = float(np.mean(prev_ys)), len(prev_ys), len(batch_ys)
                score = (n_u * y_bar + n_v * yv) / (n_u + n_v) if yv <= y_bar + 2.0 * max(sigma_obs_raw, 1e-12) else yv
            else:
                score = yv
            if score < best_score:
                best_score, best_seq = score, seq.copy()
        return best_seq[: self.L].copy(), best_score


def build_scout_pool(
    *,
    portfolio: Portfolio,
    h_fields: Sequence[np.ndarray],
    basis: AABasis,
    free_mask_L: np.ndarray,
    template_seq_pad: np.ndarray,
    rng: np.random.Generator,
    n_pool: int = 512,
) -> np.ndarray:
    """Global scout candidates ``[n_pool, L_pad]``: field-guided Boltzmann, background ``pi0``, and anchor mutations."""
    L_pad = len(template_seq_pad)
    free_idx, allowed_idx = np.flatnonzero(free_mask_L), np.flatnonzero(basis.allowed_mask)
    pool = np.broadcast_to(template_seq_pad[None, :], (n_pool, L_pad)).copy()
    if len(free_idx) == 0:
        return pool
    pi_a = basis.pi0[allowed_idx].astype(np.float64)
    pi_a /= np.sum(pi_a)

    guided, background, mutated = np.array_split(np.arange(n_pool), 3)
    h_mean = np.mean(
        [hf[free_idx][:, allowed_idx] / max(float(np.std(hf[free_idx][:, allowed_idx])), 1e-12) for hf in h_fields],
        axis=0,
    )
    logits = np.log(pi_a[None, :] + 1e-8) - h_mean / 0.75
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= np.sum(probs, axis=1, keepdims=True)
    picks = np.minimum(
        np.sum(rng.random((len(guided), len(free_idx), 1)) >= np.cumsum(probs, axis=1)[None], axis=-1),
        len(allowed_idx) - 1,
    )
    pool[guided[:, None], free_idx] = allowed_idx[picks]
    pool[background[:, None], free_idx] = rng.choice(allowed_idx, size=(len(background), len(free_idx)), p=pi_a)
    min_mut = max(2, int(min(0.20 * len(free_idx), 1.5 * np.sqrt(len(free_idx)))))
    max_mut = max(min_mut, int(min(0.50 * len(free_idx), 3.0 * np.sqrt(len(free_idx)))))
    pool[mutated] = mutate_seqs(portfolio.anchors, len(mutated), free_idx, allowed_idx, pi_a, (min_mut, max_mut), rng)
    return pool


def deduplicate_batch(
    seqs_pad: np.ndarray,
    seen_tracker: IncumbentTracker,
    basis: AABasis,
    free_mask_L: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Ensure every slot in the batch is unseen and mutually distinct."""
    out = seqs_pad.copy()
    L, free_idx, allowed_idx = len(free_mask_L), np.flatnonzero(free_mask_L), np.flatnonzero(basis.allowed_mask)
    if len(free_idx) == 0 or len(allowed_idx) <= 1:
        return out
    pi_a = basis.pi0[allowed_idx].astype(np.float64)
    pi_a /= np.sum(pi_a)
    batch_hashes: set[bytes] = set()
    for b in range(out.shape[0]):
        h = seq_key(out[b], L)
        for tries in range(24):
            if not (seen_tracker.has_seen(out[b]) or h in batch_hashes):
                break
            n_flip = 1 if tries < 8 else (2 if tries < 16 else 4)
            for s in rng.choice(free_idx, size=min(n_flip, len(free_idx)), replace=False):
                cur, alt = out[b, s], rng.choice(allowed_idx, p=pi_a)
                out[b, s] = (
                    allowed_idx[(int(np.searchsorted(allowed_idx, cur)) + 1) % len(allowed_idx)] if alt == cur else alt
                )
            h = seq_key(out[b], L)
        batch_hashes.add(h)
    return out
