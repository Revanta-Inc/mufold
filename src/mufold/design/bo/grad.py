"""Self-calibrating Hermite gradient counterfactual-field GP and adaptive Soft-to-Hard continuation.

1. ``preprocess_struct_grad`` strips the exact MPNN gradient, ``pi_0``-centers over allowed letters,
   and zeroes fixed/forbidden entries.
2. ``fit_and_sample_grad_field`` estimates basin-local reliability ``beta in [0, beta_max]`` via
   exact pairwise Hermite (trapezoidal) directional integrals, turning off cleanly on noisy or
   misaligned gradients, and emits Universal Kriging 1-body Potts priors + Thompson draws.
3. ``SoftSimplexContinuation`` runs ``K = B - 1`` staggered entropy-annealed simplex trajectories
   alongside one strictly discrete one-hot slot, with sliding-window Hermite abort, decoy exit,
   and automatic Phase 1 -> Phase 2 handoff.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .basis import AABasis
from .mpnn import FieldPosterior, _basin_weights

__all__ = [
    "BasinGradFit",
    "GradFieldResult",
    "SoftSimplexContinuation",
    "fit_and_sample_grad_field",
    "preprocess_struct_grad",
    "propose_grad_step0",
]


@dataclass
class BasinGradFit:
    """Basin-local gradient counterfactual-field fit."""

    g_bar_loc: np.ndarray  # float32[L, 20]
    g_bar_cal: np.ndarray  # float32[L, 20]
    alpha_cal: np.ndarray  # float64[T]
    beta: float
    r_loo: float
    t_eff: float


@dataclass
class GradFieldResult:
    """Per-slot calibrated gradient 1-body Potts fields and Universal Kriging prior terms."""

    H_grad_slots: np.ndarray  # float32[B, L_pad, 20]
    prior_per_res_train: np.ndarray  # float64[T, L]
    prior_tot_train: np.ndarray  # float64[T]
    pred_std_train: np.ndarray  # float64[T]
    betas: list[float]
    r_loos: list[float]
    primary_fit: BasinGradFit
    posterior: FieldPosterior | None = None  # of the prior total, around the primary basin


def preprocess_struct_grad(
    grad_total: np.ndarray,
    basis: AABasis,
    free_mask_L: np.ndarray,
    *,
    mpnn_target: np.ndarray | None = None,
    mpnn_weight: float = 0.0,
) -> np.ndarray:
    """Strip exact MPNN IF gradient, ``pi_0``-center over allowed letters, and zero fixed/forbidden entries."""
    g = np.asarray(grad_total, dtype=np.float64).copy()
    if mpnn_target is not None and mpnn_weight > 0.0:
        g = g + (float(mpnn_weight) / max(g.shape[1], 1)) * np.asarray(mpnn_target, dtype=np.float64)
    g = g - np.sum(g * basis.pi0.astype(np.float64)[None, None, :], axis=-1, keepdims=True)
    g[:, :, ~basis.allowed_mask] = 0.0
    g[:, ~free_mask_L, :] = 0.0
    return g.astype(np.float32)


def _clip_grad_spikes(grads_hist: np.ndarray) -> np.ndarray:
    g = grads_hist.astype(np.float64)
    if g.shape[0] < 4:
        return g
    norms = np.sqrt(np.sum(g * g, axis=(1, 2)))
    pos = norms[norms > 1e-18]
    if len(pos) < 3:
        return g
    cap = 3.0 * float(np.median(pos))
    return g * np.where(norms > cap, cap / np.maximum(norms, 1e-18), 1.0)[:, None, None]


def _fit_single_basin_grad(
    seqs_hist: np.ndarray,
    grads_clean: np.ndarray,
    y_struct_hist: np.ndarray,
    anchor_L: np.ndarray,
    basis: AABasis,
    free_mask_L: np.ndarray,
    *,
    ell_cal: float = 0.60,
    ell_loc: float = 0.35,
    beta_prior: float = 0.65,
    beta_max: float = 1.5,
    n_prior: float = 3.0,
) -> BasinGradFit:
    T, L = seqs_hist.shape
    alpha_cal, t_eff = _basin_weights(seqs_hist, y_struct_hist, anchor_L, basis.dist_aa, free_mask_L, ell_b=ell_cal)
    alpha_loc, _ = _basin_weights(seqs_hist, y_struct_hist, anchor_L, basis.dist_aa, free_mask_L, ell_b=ell_loc)
    g_bar_cal = np.tensordot(alpha_cal, grads_clean, axes=(0, 0))
    g_bar_loc = np.tensordot(alpha_loc, grads_clean, axes=(0, 0))
    i_idx = np.arange(L)[None, :]

    if not np.any(free_mask_L) or float(np.linalg.norm(g_bar_cal[free_mask_L])) < 1e-15:
        return BasinGradFit(
            np.zeros((L, 20), np.float32),
            np.zeros((L, 20), np.float32),
            alpha_cal,
            0.0,
            0.0,
            t_eff,
        )

    r_loo, beta = 0.0, float(np.clip(beta_prior, 0.0, beta_max))
    if T >= 2:
        act = np.argsort(alpha_cal)[-64:] if T > 64 else np.arange(T, dtype=np.int32)
        seqs_m, g_m, y_m = seqs_hist[act], grads_clean[act], y_struct_hist[act]
        a_m = alpha_cal[act] / max(float(np.sum(alpha_cal[act])), 1e-12)

        G_ab = np.sum(g_m[:, i_idx, seqs_m], axis=2)
        g_diag = np.diag(G_ab)
        ds_ab = 0.5 * ((G_ab - g_diag[:, None]) + (g_diag[None, :] - G_ab.T))
        dy_ab = y_m[None, :] - y_m[:, None]

        d_pair = basis.dist_aa[seqs_m[:, None, :], seqs_m[None, :, :]][:, :, free_mask_L].astype(np.float64)
        d2_ab = np.sum(d_pair * d_pair, axis=2) / max(float(np.sum(free_mask_L)), 1.0)
        w_pair = (a_m[:, None] * a_m[None, :]) * np.exp(-0.5 * d2_ab / max(ell_cal * ell_cal, 1e-4))
        np.fill_diagonal(w_pair, 0.0)
        w_sum = float(np.sum(w_pair))
        if w_sum > 1e-12:
            w_pair /= w_sum
            s_sy = float(np.sum(w_pair * ds_ab * dy_ab))
            s_ss = float(np.sum(w_pair * ds_ab * ds_ab))
            s_yy = float(np.sum(w_pair * dy_ab * dy_ab))
            denom_r = float(np.sqrt(max(s_ss, 0.0)) * np.sqrt(max(s_yy, 0.0)))
            r_loo = float(np.clip(s_sy / denom_r, -1.0, 1.0)) if denom_r > 1e-30 else 0.0
            if s_ss <= 1e-30 or (s_sy <= 0.0 and len(act) >= 3):
                beta = 0.0
            else:
                shrink = (n_prior / max(t_eff, 1.0)) * s_ss
                prior_target = beta_prior * float(np.exp(-max(t_eff - 2.0, 0.0) / 8.0))
                beta = float(np.clip((s_sy + shrink * prior_target) / (s_ss + shrink), 0.0, beta_max))

    return BasinGradFit(
        g_bar_loc.astype(np.float32),
        g_bar_cal.astype(np.float32),
        alpha_cal,
        beta,
        r_loo,
        t_eff,
    )


def fit_and_sample_grad_field(
    *,
    seqs_hist: np.ndarray,
    grads_hist: np.ndarray,
    y_struct_hist: np.ndarray,
    basin_anchors: Sequence[np.ndarray],
    slot_to_basin: Sequence[int],
    basis: AABasis,
    free_mask_L: np.ndarray,
    L_pad: int,
    loss_is_mean: bool,
    rng: np.random.Generator,
    ell_cal: float = 0.60,
    ell_loc: float = 0.35,
    beta_prior: float = 0.65,
    beta_max: float = 1.5,
    ts_scale: float = 0.65,
    eval_seqs: np.ndarray | None = None,
    uk_mode: bool = False,
) -> GradFieldResult:
    """Fit per-basin Hermite-calibrated gradient fields and emit Potts 1-body fields + UK prior."""
    T, L = seqs_hist.shape
    B = len(slot_to_basin)
    seqs_eval = seqs_hist if eval_seqs is None else eval_seqs
    N_eval = seqs_eval.shape[0]
    grads_clean = _clip_grad_spikes(grads_hist)

    fits = [
        _fit_single_basin_grad(
            seqs_hist,
            grads_clean,
            y_struct_hist,
            np.asarray(anc[:L], dtype=np.int32),
            basis,
            free_mask_L,
            ell_cal=ell_cal,
            ell_loc=ell_loc,
            beta_prior=beta_prior,
            beta_max=beta_max,
        )
        for anc in basin_anchors
    ]
    p0 = fits[0]
    H_grad = np.zeros((B, L_pad, 20), dtype=np.float32)

    # Under Universal Kriging the GP is residualized globally against Basin 0's linear field g_0(x),
    # so every Potts slot must add back p0 (not a secondary basin's g_k) to preserve y(x) = g_0(x) + f_res(x).
    use_primary = uk_mode and p0.beta > 1e-6
    for b in range(B):
        fit = p0 if use_primary else fits[min(max(int(slot_to_basin[b]), 0), len(fits) - 1)]
        if fit.beta <= 1e-6:
            continue
        if b == 0:
            h_site = fit.beta * fit.g_bar_loc.astype(np.float64)
        else:
            c_w = ts_scale * np.sqrt(fit.alpha_cal) * rng.standard_normal(T)
            delta_g = np.tensordot(c_w, grads_clean, axes=(0, 0)) - float(np.sum(c_w)) * fit.g_bar_cal.astype(
                np.float64
            )
            beta_b = float(
                np.clip(
                    fit.beta + (0.20 * fit.beta / np.sqrt(max(fit.t_eff, 1.0))) * rng.standard_normal(), 0.0, beta_max
                )
            )
            h_site = beta_b * (fit.g_bar_loc.astype(np.float64) + delta_g)
        h_site[~free_mask_L, :] = 0.0
        h_site[:, ~basis.allowed_mask] = 0.0
        H_grad[b, :L, :] = h_site.astype(np.float32)

    i_idx = np.arange(L)[None, :]
    g0_obs = p0.g_bar_loc.astype(np.float64)[i_idx, seqs_eval]
    prior_per_res = (p0.beta * (float(L) if loss_is_mean else 1.0)) * g0_obs
    prior_tot = p0.beta * np.sum(g0_obs, axis=1)

    posterior = None
    pred_std = np.zeros(N_eval, dtype=np.float64)
    if p0.beta > 1e-6 and N_eval > 0:
        act = np.flatnonzero(p0.alpha_cal > 1e-4)
        act = act if len(act) > 0 else np.array([int(np.argmax(p0.alpha_cal))], dtype=np.int32)
        g_act = grads_clean[act]
        g_cal_sum = np.sum(p0.g_bar_cal[i_idx, seqs_eval].astype(np.float64), axis=1)
        sqrt_a = np.sqrt(p0.alpha_cal[act])
        posterior = FieldPosterior(
            p0.beta * p0.g_bar_loc.astype(np.float64),
            p0.beta * sqrt_a[:, None, None] * (g_act - p0.g_bar_cal.astype(np.float64)[None]),
        )
        for start in range(0, N_eval, 64):
            end = min(start + 64, N_eval)
            diff = np.sum(g_act[:, i_idx, seqs_eval[start:end]], axis=2).T - g_cal_sum[start:end, None]
            z = (p0.beta * diff) * sqrt_a[None, :]
            pred_std[start:end] = np.sqrt(np.maximum(np.sum(z * z, axis=1), 1e-18))

    return GradFieldResult(
        H_grad_slots=H_grad,
        prior_per_res_train=prior_per_res,
        prior_tot_train=prior_tot,
        pred_std_train=pred_std,
        betas=[f.beta for f in fits],
        r_loos=[f.r_loo for f in fits],
        primary_fit=p0,
        posterior=posterior,
    )


def propose_grad_step0(
    *,
    grads_step0: np.ndarray,  # float32[B, L, 20]
    seqs_step0: np.ndarray,  # int32[B, L_pad]
    ys_step0: np.ndarray,  # float64[B]
    basis: AABasis,
    free_mask_L: np.ndarray,
    B: int,
    rng: np.random.Generator,
    slot_srcs: Sequence[int] | None = None,
) -> np.ndarray | None:
    """Multi-radius discrete trust-ball gradient warmup for Step 0 (handles 1D and split Pareto grads)."""
    L_pad = seqs_step0.shape[1]
    free_idx = np.flatnonzero(free_mask_L)
    if len(free_idx) == 0:
        return None
    norms = np.sqrt(np.sum(grads_step0[:, free_idx, :] ** 2, axis=(1, 2)))
    valid_srcs = np.flatnonzero(norms > 1e-15)
    if len(valid_srcs) == 0:
        return None

    allowed_idx = np.flatnonzero(basis.allowed_mask)
    order = valid_srcs[np.argsort(ys_step0[valid_srcs])]
    best_b = int(order[0])
    n_free = len(free_idx)
    lo_f = min(max(1.0 / n_free, 0.05), 0.24)
    hi_f = max(lo_f, min(0.24, 15.0 / n_free))
    fracs = np.geomspace(lo_f, hi_f, B) if B >= 2 else np.array([min(0.12, hi_f)])
    next_seqs = np.zeros((B, L_pad), dtype=np.int32)

    for slot in range(B):
        if slot_srcs is not None:
            src = int(slot_srcs[slot])
            g_src = grads_step0[src]
        else:
            src = int(order[slot % min(len(order), max(B // 2, 1))]) if slot >= 2 else best_b
            g_src = grads_step0[src]
        anc = seqs_step0[src].copy()
        g = g_src.astype(np.float64)
        if slot_srcs is None and slot >= 2 and src == best_b:
            g = g + (0.25 * (float(np.std(g[free_idx][:, allowed_idx])) + 1e-15)) * rng.standard_normal(g.shape)

        gains = g[free_idx, anc[free_idx]][:, None] - g[free_idx][:, allowed_idx]
        dists = basis.dist_aa[anc[free_idx]][:, allowed_idx].astype(np.float64)
        scores = np.where(dists > 1e-6, gains / np.maximum(dists, 0.5), -1e9)
        best_pos = np.argmax(scores, axis=1)
        best_score = scores[np.arange(n_free), best_pos]
        best_a = allowed_idx[best_pos]

        n_mut = max(1 if n_free < 12 else 2, round(float(fracs[slot]) * n_free))
        pos_order = np.argsort(-best_score)
        chosen = [idx for idx in pos_order[:n_mut] if best_score[idx] > 0.0] or list(
            pos_order[: min(2, len(pos_order))]
        )
        for idx in chosen:
            anc[free_idx[idx]] = int(best_a[idx])
        next_seqs[slot] = anc
    return next_seqs


def _project_simplex_np(v: np.ndarray, allowed_mask: np.ndarray) -> np.ndarray:
    allowed_idx = np.flatnonzero(allowed_mask)
    if len(allowed_idx) == 0:
        return np.zeros_like(v, dtype=np.float64)
    u = np.asarray(v[..., allowed_idx], dtype=np.float64)
    s = np.sort(u, axis=-1)[..., ::-1]
    cssv = np.cumsum(s, axis=-1) - 1.0
    k = np.arange(1, len(allowed_idx) + 1, dtype=np.float64)
    rho = np.maximum(np.sum((s - cssv / k) > 0.0, axis=-1, keepdims=True) - 1, 0)
    theta = np.take_along_axis(cssv, rho, axis=-1) / (rho + 1.0)
    out = np.zeros_like(v, dtype=np.float64)
    out[..., allowed_idx] = np.maximum(u - theta, 0.0)
    return out


class SoftSimplexContinuation:
    """Self-calibrated soft-to-hard simplex continuation phase with adaptive sharpening and handoff."""

    def __init__(
        self,
        init_seqs_L: np.ndarray,
        init_soft_x: np.ndarray | None,
        free_mask_L: np.ndarray,
        basis: AABasis,
        *,
        n_soft_slots: int,
        n_soft_steps: int,
        soft_stepsize: float = 0.12,
        sharpen_frac: float = 0.38,
        momentum: float = 0.35,
        rng: np.random.Generator,
    ) -> None:
        B, L = init_seqs_L.shape
        if B < 2:
            raise ValueError("SoftSimplexContinuation requires batch_size >= 2")
        self.B, self.L = B, L
        self.K = max(1, min(n_soft_slots, B - 1))
        self.n_soft_steps = max(1, int(n_soft_steps))
        self.sharpen_frac = float(sharpen_frac)
        self.soft_explore_steps = max(1, round((1.0 - self.sharpen_frac) * self.n_soft_steps))
        self.min_soft_steps = min(max(3, round(0.30 * self.n_soft_steps)), 10, self.n_soft_steps)
        self.soft_stepsize, self.momentum = float(soft_stepsize), float(momentum)
        self.free_mask_L, self.allowed_mask = free_mask_L.copy(), basis.allowed_mask.copy()
        self.max_grad_norm = float(np.sqrt(max(int(np.sum(free_mask_L)), 1)))

        self.fixed_oh = np.zeros((L, 20), dtype=np.float64)
        self.fixed_oh[np.arange(L), init_seqs_L[0]] = 1.0
        pi_allow = np.where(self.allowed_mask, basis.pi0.astype(np.float64), 0.0)
        pi_allow /= max(float(np.sum(pi_allow)), 1e-12)

        state = np.zeros((self.K, L, 20), dtype=np.float64)
        for k in range(self.K):
            if init_soft_x is not None:
                p_k = init_soft_x[k % B]
            else:
                oh_k = np.zeros((L, 20), dtype=np.float64)
                oh_k[np.arange(L), init_seqs_L[k % B]] = 1.0
                p_k = 0.20 * oh_k + 0.80 * pi_allow[None, :] + (0.03 * rng.standard_normal((L, 20)) if k > 0 else 0.0)
            state[k] = self._project_free(p_k)

        self.state, self.prev_state = state, state.copy()
        self.last_eval_P, self.prev_eval_P = state.copy(), state.copy()
        self.prev_grad, self.prev_y = np.zeros_like(state), np.zeros(self.K, dtype=np.float64)
        self.has_prev = False
        self.best_soft_y = np.full(self.K, float("inf"), dtype=np.float64)
        self.best_soft_P = state.copy()
        self.init_soft_y = np.full(self.K, float("inf"), dtype=np.float64)
        self.soft_stall = np.zeros(self.K, dtype=np.int32)
        self.sharpen_active = np.zeros(self.K, dtype=bool)
        self.sharpen_conc_hist: list[list[float]] = [[] for _ in range(self.K)]
        self.last_probe_step = np.zeros(self.K, dtype=np.int32)
        self.disc_best_y = np.full(self.K, float("inf"), dtype=np.float64)
        self.last_disc_track, self.best_disc_overall, self.disc_stall = 0, float("inf"), 0
        self.rounding_gap, self._obs_ys = float("inf"), []
        self._hermite_win: list[tuple[float, float, float]] = []
        self.uphill_streak, self.r_soft = 0, 0.0

    def _loss_scale(self) -> float:
        if len(self._obs_ys) < 2:
            return 1.0
        arr = np.asarray(self._obs_ys, dtype=np.float64)
        iqr = float(np.subtract(*np.percentile(arr, [75, 25]))) if len(arr) >= 4 else 0.0
        return max(iqr, float(np.std(arr)), 0.25 * float(np.max(arr) - np.min(arr)), 1e-12)

    def _project_free(self, p: np.ndarray) -> np.ndarray:
        out = _project_simplex_np(p, self.allowed_mask)
        if not np.all(self.free_mask_L):
            out[..., ~self.free_mask_L, :] = self.fixed_oh[~self.free_mask_L, :]
        return out

    def track_concentrations(self) -> np.ndarray:
        if not np.any(self.free_mask_L):
            return np.ones(self.K, dtype=np.float64)
        return np.mean(
            np.max(np.where(self.allowed_mask[None, None, :], self.state[:, self.free_mask_L, :], 0.0), axis=-1),
            axis=-1,
        )

    def _norm_conc(self, raw_conc: np.ndarray) -> np.ndarray:
        """Map raw concentration ``[1/A, 1]`` to alphabet-invariant ``[0, 1]``."""
        n_allow = int(np.sum(self.allowed_mask))
        if n_allow <= 1:
            return np.ones_like(raw_conc)
        floor = 1.0 / n_allow
        return np.clip((raw_conc - floor) / (1.0 - floor), 0.0, 1.0)

    def _discretize_unique(
        self, p_L20: np.ndarray, template_pad: np.ndarray, has_seen_fn: Any, rng: np.random.Generator
    ) -> np.ndarray:
        masked = np.where(self.allowed_mask[None, :], p_L20, -1e9)
        tok = np.argmax(masked, axis=-1).astype(np.int32)
        if not np.all(self.free_mask_L):
            tok = np.where(self.free_mask_L, tok, template_pad[: self.L])
        cand = template_pad.copy()
        cand[: self.L] = tok
        if not has_seen_fn(cand):
            return cand

        free_idx = np.flatnonzero(self.free_mask_L)
        if len(free_idx) == 0 or int(np.sum(self.allowed_mask)) <= 1:
            return cand
        order_aa = np.argsort(-masked[free_idx], axis=-1)
        ambig = np.argsort(masked[free_idx, order_aa[:, 0]] - masked[free_idx, order_aa[:, 1]])
        for attempt in range(8):
            alt = cand.copy()
            if attempt < 4:
                for j in range(min(len(free_idx), attempt + 1)):
                    pos_f = int(ambig[(attempt * 2 + j) % len(free_idx)])
                    alt[free_idx[pos_f]] = int(order_aa[pos_f, 1])
            else:
                allowed_idx = np.flatnonzero(self.allowed_mask)
                p_f = np.maximum(p_L20[free_idx][:, allowed_idx], 0.0)
                p_f /= np.maximum(np.sum(p_f, axis=-1, keepdims=True), 1e-12)
                u = rng.random((len(free_idx), 1))
                picks = np.minimum(np.sum(u >= np.cumsum(p_f, axis=-1), axis=-1), len(allowed_idx) - 1)
                alt[free_idx] = allowed_idx[picks].astype(np.int32)
            if not has_seen_fn(alt):
                return alt
        return cand

    def build_batch(
        self, step_idx: int, *, template_pad: np.ndarray, has_seen_fn: Any, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        probe = self.state.copy()
        if step_idx > 0 and self.momentum > 0.0:
            for k in range(self.K):
                if not self.sharpen_active[k]:
                    probe[k] = self._project_free(self.state[k] + self.momentum * (self.state[k] - self.prev_state[k]))
        self.last_eval_P = probe.copy()

        if np.any(np.isfinite(self.best_soft_y)):
            concs = self._norm_conc(self.track_concentrations())
            ys_sc = self._loss_scale()
            age = step_idx - self.last_probe_step
            starve = max(self.K + 2, 5)
            if step_idx >= starve and int(np.max(age)) >= starve:
                k_best = int(np.argmax(age))
            else:
                cur_y = self.prev_y if self.has_prev else self.best_soft_y
                scores = np.array(
                    [
                        0.5 * cur_y[k]
                        + 0.5 * self.best_soft_y[k]
                        - 0.25 * ys_sc * concs[k]
                        - 0.10 * ys_sc * min(int(age[k]), starve)
                        for k in range(self.K)
                    ]
                )
                k_best = int(np.argmin(scores))
        else:
            k_best = 0
        self.last_disc_track = k_best
        self.last_probe_step[k_best] = step_idx
        disc_pad = self._discretize_unique(probe[k_best], template_pad, has_seen_fn, rng)

        eval_x = np.zeros((self.B, self.L, 20), dtype=np.float32)
        eval_x[: self.K] = probe.astype(np.float32)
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

        if not self.has_prev:
            self.init_soft_y = y_s.copy()
        if y_disc is not None and np.isfinite(y_disc):
            kd = self.last_disc_track % self.K
            self.disc_best_y[kd] = min(self.disc_best_y[kd], float(y_disc))
            if float(y_disc) < self.best_disc_overall - 0.02 * ys_sc:
                self.best_disc_overall, self.disc_stall = float(y_disc), 0
            else:
                self.best_disc_overall = min(self.best_disc_overall, float(y_disc))
                self.disc_stall += 1

        for k in range(self.K):
            if y_s[k] < self.best_soft_y[k] - 0.02 * ys_sc:
                self.best_soft_y[k], self.best_soft_P[k], self.soft_stall[k] = (
                    float(y_s[k]),
                    self.last_eval_P[k].copy(),
                    0,
                )
            else:
                if y_s[k] < self.best_soft_y[k]:
                    self.best_soft_y[k], self.best_soft_P[k] = float(y_s[k]), self.last_eval_P[k].copy()
                self.soft_stall[k] += 1

        all_stall = int(np.min(self.soft_stall))
        if self.has_prev:
            pred_dy = 0.5 * np.sum((self.prev_grad + g_s) * (self.last_eval_P - self.prev_eval_P), axis=(1, 2))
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
            # Exit 1: gradients are anti-correlated or uninformative and no track is descending.
            if (
                len(self._hermite_win) >= 3
                and ((self.r_soft < -0.25 and all_stall >= 2) or (self.uphill_streak >= 3 and self.r_soft < 0.0))
            ) or (len(self._hermite_win) >= 4 and step_idx >= 4 and self.r_soft < 0.05 and all_stall >= 3):
                return False

        min_soft = float(np.min(self.best_soft_y))
        lead_all = np.flatnonzero(self.best_soft_y <= min_soft + 0.25 * ys_sc)
        lead_idx = lead_all if len(lead_all) else np.arange(self.K)
        if np.isfinite(self.best_disc_overall) and np.isfinite(min_soft):
            self.rounding_gap = self.best_disc_overall - min_soft

        # Tangent-center, normalize nonzero gradients to sqrt(L_free), and cap per-site norms so sparse active
        # sites on long chains cannot explode by sqrt(L_free / k).
        n_allow = max(int(np.sum(self.allowed_mask)), 1)
        mean_g = np.sum(np.where(self.allowed_mask[None, None, :], g_s, 0.0), axis=-1, keepdims=True) / n_allow
        eff_g = np.where(self.allowed_mask[None, None, :], g_s - mean_g, 0.0)
        if not np.all(self.free_mask_L):
            eff_g[:, ~self.free_mask_L, :] = 0.0
        norms = np.sqrt(np.sum(eff_g * eff_g, axis=(1, 2)))
        bounded_g = eff_g * np.where(norms > 1e-15, self.max_grad_norm / np.maximum(norms, 1e-15), 0.0)[:, None, None]
        site_norms = np.sqrt(np.sum(bounded_g * bounded_g, axis=-1, keepdims=True))
        bounded_g = bounded_g * np.minimum(1.0, 2.5 / np.maximum(site_norms, 1e-15))

        n_concs = self._norm_conc(self.track_concentrations())
        gap_boost = (
            float(np.clip(self.rounding_gap / (1.5 * ys_sc), 0.0, 1.0)) if np.isfinite(self.rounding_gap) else 0.3
        )

        # Continuous quantile schedule across tracks q in [0, 1] with budget-bounded sharpening horizons.
        next_state = np.zeros_like(self.state)
        for k in range(self.K):
            q = 0.5 if self.K == 1 else k / (self.K - 1)
            was_sharp = bool(self.sharpen_active[k])
            drop_k = self.init_soft_y[k] - self.best_soft_y[k]
            t_start = min(max(1, round((0.50 - 0.28 * q) * self.n_soft_steps)), 12)
            t_force = max(t_start + 1, min(round((1.0 - self.sharpen_frac) * (1.0 - 0.55 * q) * self.n_soft_steps), 20))
            drop_trig = (0.60 - 0.35 * q) * ys_sc
            stall_trig = 3 if q < 0.35 else 2
            self.sharpen_active[k] |= (
                step_idx >= t_start and (drop_k >= drop_trig or self.soft_stall[k] >= stall_trig)
            ) or step_idx >= t_force

            if self.sharpen_active[k]:
                # Shorter target sharpening horizon for higher-q tracks so fast tracks sharpen faster than patient ones.
                target_len = min(max(round((0.55 - 0.15 * q) * self.n_soft_steps), 3), 16)
                base_sc = float(np.clip(np.exp(1.35 / target_len), 1.05, 1.35))
                lr = self.soft_stepsize * (1.15 - 0.35 * n_concs[k])
                sc = base_sc + (0.03 * gap_boost if n_concs[k] < 0.85 else 0.0)
                if n_concs[k] >= 0.92:
                    sc = min(sc, 1.06)
            else:
                lr, sc = self.soft_stepsize, 1.0

            if (not was_sharp) and self.sharpen_active[k] and y_s[k] > self.best_soft_y[k] + 0.05 * ys_sc:
                next_state[k] = self._project_free(sc * self.best_soft_P[k])
            else:
                next_state[k] = self._project_free(sc * (self.last_eval_P[k] - lr * bounded_g[k]))

        self.prev_state, self.state = self.state.copy(), next_state
        self.prev_eval_P, self.prev_grad, self.prev_y, self.has_prev = (
            self.last_eval_P.copy(),
            g_s.copy(),
            y_s.copy(),
            True,
        )

        post_nconcs = self._norm_conc(self.track_concentrations())
        for k in range(self.K):
            if self.sharpen_active[k]:
                self.sharpen_conc_hist[k].append(float(post_nconcs[k]))
        # Exit 2: after min_soft_steps, hand off once settled/sharpened or stuck at an interior decoy.
        if (step_idx + 1) >= self.min_soft_steps:
            lag = max(2, min(5, round(0.15 * self.n_soft_steps)))
            tried = [k for k in range(self.K) if len(self.sharpen_conc_hist[k]) >= lag + 1]
            stuck_interior = (
                len(tried) >= max(1, (self.K + 1) // 2)
                and float(
                    np.median([self.sharpen_conc_hist[k][-1] - self.sharpen_conc_hist[k][-1 - lag] for k in tried])
                )
                < 0.04
                and float(np.median(post_nconcs[tried])) < 0.65
            )
            decoy_exit = (
                stuck_interior
                and all_stall >= 2
                and np.isfinite(self.rounding_gap)
                and self.rounding_gap > 1.2 * ys_sc
                and self.disc_stall >= 4
                and float(np.max(post_nconcs)) < 0.75
            )
            best_conc = float(np.max(post_nconcs[lead_idx]))
            settled = all_stall >= 2 or (step_idx + 1) >= self.soft_explore_steps
            converged_exit = (best_conc >= 0.92 and settled) or (
                np.isfinite(self.rounding_gap)
                and self.rounding_gap <= 0.10 * ys_sc
                and (best_conc >= 0.75 or all_stall >= 2)
            )
            if decoy_exit or converged_exit:
                return False
        return True

    def build_handoff_batch(self, template_pad: np.ndarray, has_seen_fn: Any, rng: np.random.Generator) -> np.ndarray:
        seen_local: set[tuple[int, ...]] = set()
        ys_sc = self._loss_scale()

        def _seen_any(seq_pad: np.ndarray) -> bool:
            return (tuple(seq_pad[: self.L].tolist()) in seen_local) or bool(has_seen_fn(seq_pad))

        order_k = sorted(
            range(self.K),
            key=lambda k: (
                self.disc_best_y[k] if np.isfinite(self.disc_best_y[k]) else self.best_soft_y[k] + 0.5 * ys_sc,
                self.best_soft_y[k],
            ),
        )
        handoff = np.zeros((self.B, len(template_pad)), dtype=np.int32)
        for slot, k in enumerate(order_k):
            seq_s = self._discretize_unique(self.state[k], template_pad, _seen_any, rng)
            handoff[slot] = seq_s
            seen_local.add(tuple(seq_s[: self.L].tolist()))
        handoff[self.K] = self._discretize_unique(
            self.best_soft_P[int(np.argmin(self.best_soft_y))], template_pad, _seen_any, rng
        )
        return handoff
