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
            c_w = ts_scale * fit.alpha_cal * rng.standard_normal(T)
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
        a_act = p0.alpha_cal[act]
        posterior = FieldPosterior(
            p0.beta * p0.g_bar_loc.astype(np.float64),
            p0.beta * a_act[:, None, None] * (g_act - p0.g_bar_cal.astype(np.float64)[None]),
        )
        for start in range(0, N_eval, 64):
            end = min(start + 64, N_eval)
            diff = np.sum(g_act[:, i_idx, seqs_eval[start:end]], axis=2).T - g_cal_sum[start:end, None]
            z = (p0.beta * diff) * a_act[None, :]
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


def _masked_softmax(z: np.ndarray, allowed_idx: np.ndarray) -> np.ndarray:
    """Row-wise softmax restricted to ``allowed_idx``, returning zeros on forbidden letters."""
    if len(allowed_idx) == 0:
        return np.zeros_like(z, dtype=np.float64)
    u = np.asarray(z[..., allowed_idx], dtype=np.float64)
    u = u - np.max(u, axis=-1, keepdims=True)
    e = np.exp(u)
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
    """Return ``softmax(beta * z)`` with ``beta >= 1`` via 1D bisection so normalized entropy ``<= h_target``."""
    p1 = _masked_softmax(z, allowed_idx)
    if len(free_idx) == 0 or len(allowed_idx) <= 1 or float(_norm_entropy(p1, free_idx, allowed_idx)) <= h_target:
        return p1
    lo, hi = 1.0, 2.0
    p_hi = _masked_softmax(hi * z, allowed_idx)
    while hi < 64.0 and float(_norm_entropy(p_hi, free_idx, allowed_idx)) > h_target:
        lo, hi = hi, hi * 2.0
        p_hi = _masked_softmax(hi * z, allowed_idx)
    if float(_norm_entropy(p_hi, free_idx, allowed_idx)) > h_target:
        return p_hi
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if float(_norm_entropy(_masked_softmax(mid * z, allowed_idx), free_idx, allowed_idx)) > h_target:
            lo = mid
        else:
            hi = mid
    return _masked_softmax(hi * z, allowed_idx)


class SoftSimplexContinuation:
    """Entropy-targeted mirror descent on the sequence simplex with Hermite guard and discrete handoff."""

    def __init__(
        self,
        init_seqs_L: np.ndarray,
        init_soft_x: np.ndarray | None,
        free_mask_L: np.ndarray,
        basis: AABasis,
        *,
        n_soft_slots: int,
        n_soft_steps: int,
        step_size: float = 0.65,
        momentum: float = 0.35,
        rng: np.random.Generator,
    ) -> None:
        B, L = init_seqs_L.shape
        if B < 2:
            raise ValueError("SoftSimplexContinuation requires batch_size >= 2")
        self.B, self.L = B, L
        self.K = max(1, min(n_soft_slots, B - 1))
        self.n_soft_steps = max(1, int(n_soft_steps))
        self.min_soft_steps = min(max(3, round(0.30 * self.n_soft_steps)), 10, self.n_soft_steps)
        self.step_size, self.momentum = float(step_size), float(momentum)
        self.free_mask_L, self.allowed_mask = free_mask_L.copy(), basis.allowed_mask.copy()
        self.free_idx = np.flatnonzero(self.free_mask_L)
        self.allowed_idx = np.flatnonzero(self.allowed_mask)

        self.fixed_oh = np.zeros((L, 20), dtype=np.float64)
        self.fixed_oh[np.arange(L), init_seqs_L[0]] = 1.0
        pi_allow = np.where(self.allowed_mask, basis.pi0.astype(np.float64), 0.0)
        pi_allow /= max(float(np.sum(pi_allow)), 1e-12)

        state = np.zeros((self.K, L, 20), dtype=np.float64)
        logits = np.zeros((self.K, L, 20), dtype=np.float64)
        for k in range(self.K):
            if init_soft_x is not None:
                p_k = np.where(self.allowed_mask[None, :], np.maximum(init_soft_x[k % B], 0.0), 0.0)
                p_k /= np.maximum(np.sum(p_k, axis=-1, keepdims=True), 1e-12)
                z_k = self._to_logits(p_k)
            else:
                oh_k = np.zeros((L, 20), dtype=np.float64)
                oh_k[np.arange(L), init_seqs_L[k % B]] = 1.0
                z_k = (
                    0.25 * self._to_logits(np.broadcast_to(pi_allow[None, :], (L, 20)))
                    + 0.35 * oh_k
                    + (0.20 * rng.standard_normal((L, 20)) if k > 0 else 0.0)
                )
            logits[k], state[k] = self._finalize_track(z_k)

        self.logits, self.prev_logits = logits, logits.copy()
        self.state = state
        self.last_eval_P, self.prev_eval_P = state.copy(), state.copy()
        self.last_eval_Z = logits.copy()
        self.init_entropy = self.track_entropies()
        self.prev_grad, self.prev_y = np.zeros_like(state), np.zeros(self.K, dtype=np.float64)
        self.has_prev = False
        self.best_soft_y = np.full(self.K, float("inf"), dtype=np.float64)
        self.best_soft_P = state.copy()
        self.best_soft_Z = logits.copy()
        self.soft_stall = np.zeros(self.K, dtype=np.int32)
        self.last_probe_step = np.zeros(self.K, dtype=np.int32)
        self.disc_best_y = np.full(self.K, float("inf"), dtype=np.float64)
        self.last_disc_track, self.best_disc_overall, self.disc_stall = 0, float("inf"), 0
        self.rounding_gap, self._obs_ys = float("inf"), []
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
        if h_target is None:
            p = _masked_softmax(z_c, self.allowed_idx)
        else:
            # Dual averaging: keep unscaled dual vector z_c so sharpening never locks out future gradients.
            p = _project_entropy_cap(z_c, self.free_idx, self.allowed_idx, h_target)
        if not np.all(self.free_mask_L):
            p[~self.free_mask_L, :] = self.fixed_oh[~self.free_mask_L, :]
            z_c[~self.free_mask_L, :] = 0.0
        return z_c, p

    def _loss_scale(self) -> float:
        if len(self._obs_ys) < 2:
            return 1.0
        arr = np.asarray(self._obs_ys, dtype=np.float64)
        iqr = float(np.subtract(*np.percentile(arr, [75, 25]))) if len(arr) >= 4 else 0.0
        return max(iqr, float(np.std(arr)), 0.25 * float(np.max(arr) - np.min(arr)), 1e-12)

    def track_concentrations(self) -> np.ndarray:
        if len(self.free_idx) == 0:
            return np.ones(self.K, dtype=np.float64)
        return np.mean(
            np.max(np.where(self.allowed_mask[None, None, :], self.state[:, self.free_idx, :], 0.0), axis=-1),
            axis=-1,
        )

    def track_entropies(self) -> np.ndarray:
        return _norm_entropy(self.state, self.free_idx, self.allowed_idx)

    def _track_horizon(self, k: int) -> int:
        q = 0.5 if self.K == 1 else k / (self.K - 1)
        return max(self.min_soft_steps, round((0.90 - 0.35 * q) * self.n_soft_steps))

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

        if len(self.free_idx) == 0 or len(self.allowed_idx) <= 1:
            return cand
        order_aa = np.argsort(-masked[self.free_idx], axis=-1)
        ambig = np.argsort(masked[self.free_idx, order_aa[:, 0]] - masked[self.free_idx, order_aa[:, 1]])
        for attempt in range(8):
            alt = cand.copy()
            if attempt < 4:
                for j in range(min(len(self.free_idx), attempt + 1)):
                    pos_f = int(ambig[(attempt * 2 + j) % len(self.free_idx)])
                    alt[self.free_idx[pos_f]] = int(order_aa[pos_f, 1])
            else:
                p_f = np.maximum(p_L20[self.free_idx][:, self.allowed_idx], 0.0)
                p_f /= np.maximum(np.sum(p_f, axis=-1, keepdims=True), 1e-12)
                u = rng.random((len(self.free_idx), 1))
                picks = np.minimum(np.sum(u >= np.cumsum(p_f, axis=-1), axis=-1), len(self.allowed_idx) - 1)
                alt[self.free_idx] = self.allowed_idx[picks].astype(np.int32)
            if not has_seen_fn(alt):
                return alt
        return cand

    def build_batch(
        self, step_idx: int, *, template_pad: np.ndarray, has_seen_fn: Any, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        ents = self.track_entropies()
        probe_P = self.state.copy()
        probe_Z = self.logits.copy()
        if step_idx > 0 and self.momentum > 0.0:
            for k in range(self.K):
                if ents[k] > 0.25:
                    T_k = self._track_horizon(k)
                    h_cur = float(self.init_entropy[k]) * max(0.0, 1.0 - step_idx / float(T_k))
                    z_mom = self.logits[k] + self.momentum * (self.logits[k] - self.prev_logits[k])
                    probe_Z[k], probe_P[k] = self._finalize_track(z_mom, h_target=h_cur)
        self.last_eval_P = probe_P.copy()
        self.last_eval_Z = probe_Z.copy()

        if np.any(np.isfinite(self.best_soft_y)):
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
                        + 0.25 * ys_sc * ents[k]
                        - 0.10 * ys_sc * min(int(age[k]), starve)
                        for k in range(self.K)
                    ]
                )
                k_best = int(np.argmin(scores))
        else:
            k_best = 0
        self.last_disc_track = k_best
        self.last_probe_step[k_best] = step_idx
        disc_pad = self._discretize_unique(probe_P[k_best], template_pad, has_seen_fn, rng)

        eval_x = np.zeros((self.B, self.L, 20), dtype=np.float32)
        eval_x[: self.K] = probe_P.astype(np.float32)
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
            kd = self.last_disc_track % self.K
            self.disc_best_y[kd] = min(self.disc_best_y[kd], float(y_disc))
            if float(y_disc) < self.best_disc_overall - 0.02 * ys_sc:
                self.best_disc_overall, self.disc_stall = float(y_disc), 0
            else:
                self.best_disc_overall = min(self.best_disc_overall, float(y_disc))
                self.disc_stall += 1

        for k in range(self.K):
            if y_s[k] < self.best_soft_y[k] - 0.02 * ys_sc:
                self.best_soft_y[k] = float(y_s[k])
                self.best_soft_P[k] = self.last_eval_P[k].copy()
                self.best_soft_Z[k] = self.last_eval_Z[k].copy()
                self.soft_stall[k] = 0
            else:
                if y_s[k] < self.best_soft_y[k]:
                    self.best_soft_y[k] = float(y_s[k])
                    self.best_soft_P[k] = self.last_eval_P[k].copy()
                    self.best_soft_Z[k] = self.last_eval_Z[k].copy()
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

        # Tangent-center and normalize gradients to unit RMS letter-std over free sites (scale-free in L, A, loss),
        # with a per-site cap so sparse active sites on long chains cannot overshoot.
        n_allow = max(len(self.allowed_idx), 1)
        mean_g = np.sum(np.where(self.allowed_mask[None, None, :], g_s, 0.0), axis=-1, keepdims=True) / n_allow
        eff_g = np.where(self.allowed_mask[None, None, :], g_s - mean_g, 0.0)
        if not np.all(self.free_mask_L):
            eff_g[:, ~self.free_mask_L, :] = 0.0
        if len(self.free_idx) > 0:
            site_var = np.sum(eff_g[:, self.free_idx, :] ** 2, axis=-1) / n_allow
            g_rms = np.sqrt(np.mean(site_var, axis=-1))
        else:
            g_rms = np.zeros(self.K, dtype=np.float64)
        bounded_g = eff_g * np.where(g_rms > 1e-15, 1.0 / np.maximum(g_rms, 1e-15), 0.0)[:, None, None]
        site_std = np.sqrt(np.sum(bounded_g * bounded_g, axis=-1, keepdims=True) / n_allow)
        bounded_g = bounded_g * np.minimum(1.0, 2.5 / np.maximum(site_std, 1e-15))

        # Logit-space mirror descent followed by exact 1D-bisected entropy cap H(P) <= h_target(k, t).
        next_logits = np.zeros_like(self.logits)
        next_state = np.zeros_like(self.state)
        for k in range(self.K):
            T_k = self._track_horizon(k)
            h_target = float(self.init_entropy[k]) * max(0.0, 1.0 - (step_idx + 1) / float(T_k))
            base_z = (
                self.best_soft_Z[k]
                if (h_target <= 0.5 * float(self.init_entropy[k]) and y_s[k] > self.best_soft_y[k] + 0.05 * ys_sc)
                else self.last_eval_Z[k]
            )
            z_step = base_z - self.step_size * bounded_g[k]
            next_logits[k], next_state[k] = self._finalize_track(z_step, h_target=h_target)

        self.prev_logits, self.logits, self.state = self.logits.copy(), next_logits, next_state
        self.prev_eval_P, self.prev_grad, self.prev_y, self.has_prev = (
            self.last_eval_P.copy(),
            g_s.copy(),
            y_s.copy(),
            True,
        )

        # Exit 2: after min_soft_steps, hand off once a leading track has annealed or hit an interior decoy.
        if (step_idx + 1) >= self.min_soft_steps:
            post_ent = self.track_entropies()
            lead_ent = float(np.min(post_ent[lead_idx]))
            t_mid = self._track_horizon(self.K // 2)
            decoy_exit = (
                float(np.min(post_ent)) > 0.35
                and all_stall >= 2
                and np.isfinite(self.rounding_gap)
                and self.rounding_gap > 1.2 * ys_sc
                and self.disc_stall >= 4
            )
            converged_exit = (lead_ent <= 0.08 and (all_stall >= 2 or (step_idx + 1) >= t_mid)) or (
                np.isfinite(self.rounding_gap)
                and self.rounding_gap <= 0.10 * ys_sc
                and (lead_ent <= 0.25 or all_stall >= 2)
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
