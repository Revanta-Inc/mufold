"""Entropy-targeted dual averaging on the sequence simplex for Phase-1 gradient-accelerated BO."""

from __future__ import annotations

from typing import Any

import numpy as np

from .basis import AABasis
from .portfolio import seq_key

__all__ = ["SoftSimplexContinuation"]


def _masked_softmax(z: np.ndarray, allowed_idx: np.ndarray) -> np.ndarray:
    """Row-wise softmax restricted to ``allowed_idx``, returning zeros on forbidden letters."""
    if len(allowed_idx) == 0:
        return np.zeros_like(z, dtype=np.float64)
    u = np.asarray(z[..., allowed_idx], dtype=np.float64)
    e = np.exp(u - np.max(u, axis=-1, keepdims=True))
    out = np.zeros_like(z, dtype=np.float64)
    out[..., allowed_idx] = e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-30)
    return out


def _norm_entropy(p: np.ndarray, free_idx: np.ndarray, allowed_idx: np.ndarray) -> np.ndarray:
    """Mean normalized Shannon entropy ``H(P) / log(A) in [0, 1]`` over free sites (0 = discrete, 1 = uniform)."""
    n_allow = len(allowed_idx)
    if len(free_idx) == 0 or n_allow <= 1:
        return np.zeros(p.shape[:-2], dtype=np.float64)
    pf = np.clip(p[..., free_idx, :][..., allowed_idx], 1e-30, 1.0)
    return np.mean(-np.sum(pf * np.log(pf), axis=-1) / np.log(float(n_allow)), axis=-1)


def _project_entropy_cap(
    z: np.ndarray, free_idx: np.ndarray, allowed_idx: np.ndarray, h_target: float
) -> np.ndarray:
    """Return ``softmax(beta * z)`` with ``beta in [1, 64]`` via bisection so normalized entropy ``<= h_target``."""
    p1 = _masked_softmax(z, allowed_idx)
    if len(free_idx) == 0 or len(allowed_idx) <= 1 or float(_norm_entropy(p1, free_idx, allowed_idx)) <= h_target:
        return p1
    lo, hi = 1.0, 64.0
    p_hi = _masked_softmax(hi * z, allowed_idx)
    if float(_norm_entropy(p_hi, free_idx, allowed_idx)) > h_target:
        return p_hi
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if float(_norm_entropy(_masked_softmax(mid * z, allowed_idx), free_idx, allowed_idx)) > h_target:
            lo = mid
        else:
            hi = mid
    return _masked_softmax(hi * z, allowed_idx)


class SoftSimplexContinuation:
    """Entropy-targeted dual averaging on the sequence simplex with directional abort and discrete handoff."""

    def __init__(
        self,
        init_seqs_L: np.ndarray,
        init_soft_x: np.ndarray | None,
        free_mask_L: np.ndarray,
        basis: AABasis,
        *,
        n_soft_steps: int,
        step_size: float = 0.65,
        momentum: float = 0.35,
        rng: np.random.Generator,
    ) -> None:
        B, L = init_seqs_L.shape
        if B < 2:
            raise ValueError("SoftSimplexContinuation requires batch_size >= 2")
        self.B, self.L, self.K = B, L, B - 1
        self.n_soft_steps = max(1, int(n_soft_steps))
        self.min_soft_steps = min(max(3, round(0.30 * self.n_soft_steps)), 10, self.n_soft_steps)
        self.step_size, self.momentum = float(step_size), float(momentum)
        self.free_mask_L, self.allowed_mask = free_mask_L.copy(), basis.allowed_mask.copy()
        self.free_idx = np.flatnonzero(self.free_mask_L)
        self.allowed_idx = np.flatnonzero(self.allowed_mask)

        self.fixed_oh = np.zeros((L, 20), dtype=np.float64)
        self.fixed_oh[np.arange(L), init_seqs_L[0]] = 1.0
        pi_allow = basis.pi0.astype(np.float64)

        self.logits = np.zeros((self.K, L, 20), dtype=np.float64)
        self.state = np.zeros((self.K, L, 20), dtype=np.float64)
        for k in range(self.K):
            if init_soft_x is not None:
                p_k = np.where(self.allowed_mask[None, :], np.maximum(init_soft_x[k], 0.0), 0.0)
                p_k /= np.maximum(np.sum(p_k, axis=-1, keepdims=True), 1e-12)
                z_k = self._to_logits(p_k)
                if k > 0 and any(np.allclose(z_k, self.logits[j], atol=1e-6) for j in range(k)):
                    z_k = z_k + 0.20 * rng.standard_normal((L, 20))
            else:
                oh_k = np.zeros((L, 20), dtype=np.float64)
                oh_k[np.arange(L), init_seqs_L[k]] = 1.0
                z_k = (
                    0.25 * self._to_logits(np.broadcast_to(pi_allow[None, :], (L, 20)))
                    + 0.35 * oh_k
                    + (0.20 * rng.standard_normal((L, 20)) if k > 0 else 0.0)
                )
            self.logits[k], self.state[k] = self._finalize_track(z_k)

        self.vel = np.zeros_like(self.logits)
        self.init_entropy = self.track_entropies()
        self.prev_P, self.prev_grad, self.prev_y, self.has_prev = (
            self.state.copy(),
            np.zeros_like(self.state),
            np.zeros(self.K, dtype=np.float64),
            False,
        )
        self.best_soft_y = np.full(self.K, float("inf"), dtype=np.float64)
        self.best_soft_P = self.state.copy()
        self.soft_stall = np.zeros(self.K, dtype=np.int32)
        self.best_disc_overall, self.disc_stall = float("inf"), 0
        self._obs_ys: list[float] = []
        self._hermite_win: list[tuple[float, float, float]] = []
        self.uphill_streak, self.r_soft = 0, 0.0

    def _to_logits(self, p: np.ndarray) -> np.ndarray:
        z = np.zeros_like(p, dtype=np.float64)
        if len(self.allowed_idx) > 0:
            lp = np.log(np.clip(p[..., self.allowed_idx], 1e-12, 1.0))
            z[..., self.allowed_idx] = lp - np.mean(lp, axis=-1, keepdims=True)
        return z

    def _finalize_track(self, z: np.ndarray, h_target: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        z_c = np.zeros_like(z, dtype=np.float64)
        if len(self.allowed_idx) > 0:
            u = z[:, self.allowed_idx]
            z_c[:, self.allowed_idx] = u - np.mean(u, axis=-1, keepdims=True)
        p = (
            _masked_softmax(z_c, self.allowed_idx)
            if h_target is None
            else _project_entropy_cap(z_c, self.free_idx, self.allowed_idx, h_target)
        )
        if not np.all(self.free_mask_L):
            p[~self.free_mask_L, :] = self.fixed_oh[~self.free_mask_L, :]
            z_c[~self.free_mask_L, :] = 0.0
        return z_c, p

    def _loss_scale(self) -> float:
        if len(self._obs_ys) < 2:
            return 1.0
        arr = np.asarray(self._obs_ys, dtype=np.float64)
        iqr = float(np.subtract(*np.percentile(arr, [75, 25]))) if len(arr) >= 4 else 0.0
        return max(iqr, float(np.std(arr)), 0.25 * float(np.ptp(arr)), 1e-12)

    def track_entropies(self) -> np.ndarray:
        return _norm_entropy(self.state, self.free_idx, self.allowed_idx)

    def _track_horizon(self, k: int) -> int:
        q = 0.5 if self.K == 1 else k / (self.K - 1)
        return max(self.min_soft_steps, round((0.90 - 0.35 * q) * self.n_soft_steps))

    def _discretize_unique(
        self, p_L20: np.ndarray, template_pad: np.ndarray, has_seen_fn: Any, rng: np.random.Generator
    ) -> np.ndarray:
        tok = np.argmax(np.where(self.allowed_mask[None, :], p_L20, -1e9), axis=-1).astype(np.int32)
        if not np.all(self.free_mask_L):
            tok = np.where(self.free_mask_L, tok, template_pad[: self.L])
        cand = template_pad.copy()
        cand[: self.L] = tok
        if not has_seen_fn(cand) or len(self.free_idx) == 0 or len(self.allowed_idx) <= 1:
            return cand
        p_f = np.maximum(p_L20[self.free_idx][:, self.allowed_idx], 0.0)
        p_f /= np.maximum(np.sum(p_f, axis=-1, keepdims=True), 1e-12)
        cdf = np.cumsum(p_f, axis=-1)
        for _ in range(6):
            alt = cand.copy()
            picks = np.minimum(np.sum(rng.random((len(self.free_idx), 1)) >= cdf, axis=-1), len(self.allowed_idx) - 1)
            alt[self.free_idx] = self.allowed_idx[picks].astype(np.int32)
            if not has_seen_fn(alt):
                return alt
        return cand

    def build_batch(
        self, step_idx: int, *, template_pad: np.ndarray, has_seen_fn: Any, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        k_best = (
            int(np.argmin(self.best_soft_y))
            if (np.any(np.isfinite(self.best_soft_y)) and step_idx % max(self.K + 1, 3) != self.K)
            else step_idx % self.K
        )
        disc_pad = self._discretize_unique(self.state[k_best], template_pad, has_seen_fn, rng)
        eval_x = np.zeros((self.B, self.L, 20), dtype=np.float32)
        eval_x[: self.K] = self.state.astype(np.float32)
        eval_x[self.K, np.arange(self.L), disc_pad[: self.L]] = 1.0
        return eval_x, disc_pad

    def update(
        self, step_idx: int, ys_soft: np.ndarray, grads_soft: np.ndarray, *, y_disc: float | None = None
    ) -> bool:
        y_s, g_s = np.asarray(ys_soft, dtype=np.float64), np.asarray(grads_soft, dtype=np.float64)
        self._obs_ys.extend(float(v) for v in y_s if np.isfinite(v))
        if y_disc is not None and np.isfinite(y_disc):
            self._obs_ys.append(float(y_disc))
        ys_sc = self._loss_scale()

        if y_disc is not None and np.isfinite(y_disc):
            if float(y_disc) < self.best_disc_overall - 0.02 * ys_sc:
                self.best_disc_overall, self.disc_stall = float(y_disc), 0
            else:
                self.best_disc_overall = min(self.best_disc_overall, float(y_disc))
                self.disc_stall += 1

        for k in range(self.K):
            if y_s[k] < self.best_soft_y[k]:
                improved = y_s[k] < self.best_soft_y[k] - 0.02 * ys_sc
                self.best_soft_y[k] = float(y_s[k])
                self.best_soft_P[k] = self.state[k].copy()
                self.soft_stall[k] = 0 if improved else self.soft_stall[k] + 1
            else:
                self.soft_stall[k] += 1

        all_stall = int(np.min(self.soft_stall))
        if self.has_prev:
            pred_dy = 0.5 * np.sum((self.prev_grad + g_s) * (self.state - self.prev_P), axis=(1, 2))
            real_dy = y_s - self.prev_y
            self._hermite_win.append(
                (float(np.sum(pred_dy * real_dy)), float(np.sum(pred_dy**2)), float(np.sum(real_dy**2)))
            )
            if len(self._hermite_win) > 4:
                self._hermite_win.pop(0)
            w_sy, w_ss, w_yy = (sum(x[i] for x in self._hermite_win) for i in range(3))
            w_den = float(np.sqrt(max(w_ss, 0.0)) * np.sqrt(max(w_yy, 0.0)))
            self.r_soft = float(np.clip(w_sy / w_den, -1.0, 1.0)) if w_den > 1e-30 else 0.0
            self.uphill_streak = (self.uphill_streak + 1) if float(np.min(real_dy)) > 1e-4 * ys_sc else 0
            if (
                len(self._hermite_win) >= 3
                and ((self.r_soft < -0.25 and all_stall >= 2) or (self.uphill_streak >= 3 and self.r_soft < 0.0))
            ) or (len(self._hermite_win) >= 4 and step_idx >= 4 and self.r_soft < 0.05 and all_stall >= 3):
                return False

        # Tangent-center and normalize gradients to unit RMS letter-std over free sites, with a per-site cap.
        n_allow = max(len(self.allowed_idx), 1)
        mean_g = np.sum(np.where(self.allowed_mask[None, None, :], g_s, 0.0), axis=-1, keepdims=True) / n_allow
        eff_g = np.where(self.allowed_mask[None, None, :], g_s - mean_g, 0.0)
        if not np.all(self.free_mask_L):
            eff_g[:, ~self.free_mask_L, :] = 0.0
        g_rms = (
            np.sqrt(np.mean(np.sum(eff_g[:, self.free_idx, :] ** 2, axis=-1) / n_allow, axis=-1))
            if len(self.free_idx) > 0
            else np.zeros(self.K, dtype=np.float64)
        )
        bounded_g = eff_g * np.where(g_rms > 1e-15, 1.0 / np.maximum(g_rms, 1e-15), 0.0)[:, None, None]
        site_std = np.sqrt(np.sum(bounded_g * bounded_g, axis=-1, keepdims=True) / n_allow)
        bounded_g = bounded_g * np.minimum(1.0, 2.5 / np.maximum(site_std, 1e-15))

        self.prev_P, self.prev_grad, self.prev_y, self.has_prev = self.state.copy(), g_s.copy(), y_s.copy(), True
        self.vel = self.momentum * self.vel + bounded_g
        for k in range(self.K):
            h_target = float(self.init_entropy[k]) * max(0.0, 1.0 - (step_idx + 1) / float(self._track_horizon(k)))
            self.logits[k], self.state[k] = self._finalize_track(
                self.logits[k] - self.step_size * self.vel[k], h_target=h_target
            )

        if (step_idx + 1) >= self.min_soft_steps:
            min_soft = float(np.min(self.best_soft_y))
            post_ent = self.track_entropies()
            lead = np.flatnonzero(self.best_soft_y <= min_soft + 0.25 * ys_sc)
            lead_ent = float(np.min(post_ent[lead if len(lead) else np.arange(self.K)]))
            if lead_ent <= 0.08 or (all_stall >= 2 and self.disc_stall >= 3):
                return False
        return True

    def build_handoff_batch(self, template_pad: np.ndarray, has_seen_fn: Any, rng: np.random.Generator) -> np.ndarray:
        seen_local: set[bytes] = set()

        def _seen_any(seq_pad: np.ndarray) -> bool:
            return (seq_key(seq_pad, self.L) in seen_local) or bool(has_seen_fn(seq_pad))

        handoff = np.zeros((self.B, len(template_pad)), dtype=np.int32)
        for slot, k in enumerate(np.argsort(self.best_soft_y)):
            seq_s = self._discretize_unique(self.state[int(k)], template_pad, _seen_any, rng)
            handoff[slot] = seq_s
            seen_local.add(seq_key(seq_s, self.L))
        handoff[self.K] = self._discretize_unique(
            self.best_soft_P[int(np.argmin(self.best_soft_y))], template_pad, _seen_any, rng
        )
        return handoff
