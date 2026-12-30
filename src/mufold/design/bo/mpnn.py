"""Pure derivative-free MPNN counterfactual-field Gaussian process channel.

Combines both outputs computed in a single forward pass of ``InverseFoldingSequenceRecovery``:
  - ``T_hard[L, 20]``: ensemble hard recovery probabilities.
  - ``logP[L, 20]``: dense final-iteration ``decode_parallel`` log-probabilities (full 20-AA ranking).

Fits basin-local consensus fields ``(T_bar, L_tilde_bar)``, learns ``(beta_hard, beta_logp)`` via
2-feature leave-one-out Empirical Bayes, and emits correlated posterior Thompson draws gated by SNR.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .basis import AABasis

__all__ = [
    "BasinMPNNFit",
    "FieldPosterior",
    "MPNNFieldResult",
    "fit_and_sample_mpnn_field",
]

_LOGP_CLIP = 8.0


def _norm_logp(logp: np.ndarray) -> np.ndarray:
    """Clip and normalize dense ``log_softmax`` into ``[-1, 0]`` preserving tail resolution."""
    return np.clip(logp, -_LOGP_CLIP, 0.0) / _LOGP_CLIP


@dataclass
class FieldPosterior:
    """1-body field whose uncertainty is the weighted spread of the evaluations that it averages."""

    mean: np.ndarray  # float64[L, 20]
    spread: np.ndarray  # float64[A, L, 20]
    offset: float = 0.0

    def draw(self, seqs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """``[S, N]`` draws of the field's total over sequences ``[N, L]``."""
        sites = np.arange(seqs.shape[1])[None, :]
        total = self.offset + np.sum(self.mean[sites, seqs], axis=1)
        spread = np.stack([np.sum(part[sites, seqs], axis=1) for part in self.spread])
        return total + rng.standard_normal((n_draws, spread.shape[0])) @ spread


@dataclass
class BasinMPNNFit:
    """Basin-local MPNN counterfactual-field fit."""

    T_bar: np.ndarray  # float32[L, 20]
    L_tilde_bar: np.ndarray | None  # float32[L, 20]
    alpha: np.ndarray  # float64[T]
    beta: float
    beta_logp: float
    c0: float
    sigma_res: float
    t_eff: float


@dataclass
class MPNNFieldResult:
    """Per-slot MPNN 1-body Potts fields and calibrated training predictions."""

    H_if_slots: np.ndarray  # float32[B, L_pad, 20]
    pred_mean_train: np.ndarray  # float64[T]
    pred_std_train: np.ndarray  # float64[T]
    obs_noise_tot: float
    betas: list[float]
    beta_logps: list[float]
    primary_fit: BasinMPNNFit
    posterior: FieldPosterior | None = None  # of the recovery term's total, around the primary basin


def _basin_weights(
    seqs_hist: np.ndarray,
    y_tot_hist: np.ndarray,
    anchor_L: np.ndarray,
    dist_aa: np.ndarray,
    free_mask_L: np.ndarray,
    ell_b: float = 0.60,
) -> tuple[np.ndarray, float]:
    T = seqs_hist.shape[0]
    free_idx = np.flatnonzero(free_mask_L)
    if len(free_idx) > 0:
        d_mat = dist_aa[seqs_hist[:, free_idx], anchor_L[None, free_idx]].astype(np.float64)
        d2 = np.mean(d_mat * d_mat, axis=1)
    else:
        d2 = np.zeros(T, dtype=np.float64)

    n_elite = max(4, min(T, int(np.ceil(0.15 * T))))
    y_top = np.sort(y_tot_hist)[:n_elite]
    y_iqr = float(np.subtract(*np.percentile(y_tot_hist, [75, 25]))) if T >= 4 else 0.0
    tau_y = max(float(np.std(y_top)), 0.15 * max(y_iqr, float(np.std(y_tot_hist)), 1e-12), 1e-12)
    log_w = -0.5 * d2 / max(ell_b * ell_b, 0.04) - (y_tot_hist - float(np.min(y_tot_hist))) / tau_y
    w = np.exp(log_w - np.max(log_w))
    w_sum = float(np.sum(w))
    alpha = np.full(T, 1.0 / max(T, 1), dtype=np.float64) if (w_sum <= 1e-12 or not np.isfinite(w_sum)) else w / w_sum
    return alpha, float(1.0 / max(float(np.sum(alpha * alpha)), 1e-12))


def _fit_single_basin_mpnn(
    seqs_hist: np.ndarray,
    mpnn_targets_hist: np.ndarray,
    mpnn_logp_hist: np.ndarray | None,
    y_tot_hist: np.ndarray,
    anchor_L: np.ndarray,
    w_if: float,
    basis: AABasis,
    free_mask_L: np.ndarray,
    *,
    ell_b: float = 0.60,
    beta_min: float = 0.0,
    beta_prior: float = 0.40,
    beta_logp_min: float = 0.0,
    beta_logp_prior: float = 0.25,
    n_prior: float = 3.0,
) -> BasinMPNNFit:
    T, L = seqs_hist.shape
    alpha, t_eff = _basin_weights(seqs_hist, y_tot_hist, anchor_L, basis.dist_aa, free_mask_L, ell_b=ell_b)
    T_bar = np.tensordot(alpha, mpnn_targets_hist.astype(np.float64), axes=(0, 0))
    L_hist = None if mpnn_logp_hist is None else _norm_logp(mpnn_logp_hist.astype(np.float64))
    L_bar = None if L_hist is None else np.tensordot(alpha, L_hist, axes=(0, 0))

    t_idx, i_idx = np.arange(T)[:, None], np.arange(L)[None, :]
    p_obs = mpnn_targets_hist[t_idx, i_idx, seqs_hist].astype(np.float64)
    p_bar_obs = T_bar[i_idx, seqs_hist]
    l_obs = None if L_hist is None else L_hist[t_idx, i_idx, seqs_hist]
    l_bar_obs = None if L_bar is None else L_bar[i_idx, seqs_hist]

    free_idx = np.flatnonzero(free_mask_L)
    valid_loo = alpha < 0.98
    beta, beta_logp = float(beta_prior), (float(beta_logp_prior) if L_bar is not None else 0.0)

    if int(np.sum(valid_loo)) >= 2 and len(free_idx) > 0:
        a_v = alpha[valid_loo]
        w_v = (a_v / np.sum(a_v))[:, None] / len(free_idx)
        p_v = p_obs[valid_loo][:, free_idx]
        p_loo = (p_bar_obs[valid_loo][:, free_idx] - a_v[:, None] * p_v) / (1.0 - a_v[:, None])
        mu_y, mu_1 = float(np.sum(w_v * p_v)), float(np.sum(w_v * p_loo))
        dy, d1 = p_v - mu_y, p_loo - mu_1
        shrink = (n_prior / max(t_eff, 1.0)) * 0.04

        if l_obs is None or l_bar_obs is None:
            v11, c1y = float(np.sum(w_v * d1 * d1)), float(np.sum(w_v * d1 * dy))
            beta = float(np.clip((c1y + shrink * beta_prior) / (v11 + shrink + 1e-12), beta_min, 1.0))
            c0 = float(mu_y - beta * mu_1)
        else:
            l_v = l_obs[valid_loo][:, free_idx]
            l_loo = (l_bar_obs[valid_loo][:, free_idx] - a_v[:, None] * l_v) / (1.0 - a_v[:, None])
            mu_2 = float(np.sum(w_v * l_loo))
            d2 = l_loo - mu_2
            A2 = np.array(
                [
                    [float(np.sum(w_v * d1 * d1)) + shrink + 1e-8, float(np.sum(w_v * d1 * d2))],
                    [float(np.sum(w_v * d1 * d2)), float(np.sum(w_v * d2 * d2)) + shrink + 1e-8],
                ]
            )
            b2 = np.array(
                [
                    float(np.sum(w_v * d1 * dy)) + shrink * beta_prior,
                    float(np.sum(w_v * d2 * dy)) + shrink * beta_logp_prior,
                ]
            )
            sol = np.linalg.solve(A2, b2)
            beta = float(np.clip(sol[0], beta_min, 1.0))
            beta_logp = float(np.clip(sol[1], beta_logp_min, 0.65))
            c0 = float(mu_y - beta * mu_1 - beta_logp * mu_2)
    else:
        mu_y = float(np.mean(p_obs[:, free_idx])) if len(free_idx) > 0 else 0.0
        mu_1 = float(np.mean(p_bar_obs[:, free_idx])) if len(free_idx) > 0 else 0.0
        mu_2 = float(np.mean(l_bar_obs[:, free_idx])) if (l_bar_obs is not None and len(free_idx) > 0) else 0.0
        c0 = float(mu_y - beta * mu_1 - beta_logp * mu_2)

    prior_pred = c0 + beta * p_bar_obs + (beta_logp * l_bar_obs if l_bar_obs is not None else 0.0)
    r_tl = -w_if * (p_obs - prior_pred)
    sigma_res = float(np.sqrt(max(float(np.sum(alpha[:, None] * r_tl * r_tl) / max(L, 1)), 0.04 * w_if * w_if, 1e-18)))
    return BasinMPNNFit(
        T_bar=T_bar.astype(np.float32),
        L_tilde_bar=None if L_bar is None else L_bar.astype(np.float32),
        alpha=alpha,
        beta=beta,
        beta_logp=beta_logp,
        c0=c0,
        sigma_res=sigma_res,
        t_eff=t_eff,
    )


def fit_and_sample_mpnn_field(
    *,
    seqs_hist: np.ndarray,
    mpnn_targets_hist: np.ndarray,
    y_tot_hist: np.ndarray,
    basin_anchors: Sequence[np.ndarray],
    slot_to_basin: Sequence[int],
    w_if: float,
    basis: AABasis,
    free_mask_L: np.ndarray,
    L_pad: int,
    rng: np.random.Generator,
    mpnn_logp_hist: np.ndarray | None = None,
    ell_b: float = 0.60,
    beta_min: float = 0.20,
    ts_scale: float = 0.75,
    slot_gains: Sequence[float] | None = None,
    struct_h_std: float | None = None,
    max_if_to_struct_ratio: float = 1.15,
) -> MPNNFieldResult:
    """Fit per-basin MPNN counterfactual fields and emit per-slot 1-body Potts energies."""
    T, L = seqs_hist.shape
    B, inv_L = len(slot_to_basin), 1.0 / max(L, 1)

    if w_if <= 0.0 or T == 0:
        empty_T = np.full((L, 20), 0.05, dtype=np.float32)
        dummy = BasinMPNNFit(empty_T, None, np.ones(max(T, 1)) / max(T, 1), 0.0, 0.0, 0.0, 0.0, 1.0)
        return MPNNFieldResult(
            np.zeros((B, L_pad, 20), dtype=np.float32),
            np.zeros(T, dtype=np.float64),
            np.zeros(T, dtype=np.float64),
            0.0,
            [0.0],
            [0.0],
            dummy,
        )

    fits = [
        _fit_single_basin_mpnn(
            seqs_hist,
            mpnn_targets_hist,
            mpnn_logp_hist,
            y_tot_hist,
            np.asarray(anc[:L], dtype=np.int32),
            w_if,
            basis,
            free_mask_L,
            ell_b=ell_b,
            beta_min=beta_min,
        )
        for anc in basin_anchors
    ]
    L_hist_np = None if mpnn_logp_hist is None else _norm_logp(mpnn_logp_hist.astype(np.float64))
    H_if = np.zeros((B, L_pad, 20), dtype=np.float32)

    for b in range(B):
        fit = fits[min(max(int(slot_to_basin[b]), 0), len(fits) - 1)]
        if b == 0:
            h_site = (-w_if * fit.beta) * fit.T_bar.astype(np.float64)
            if fit.L_tilde_bar is not None and fit.beta_logp > 0.0:
                h_site = h_site + (-w_if * fit.beta_logp) * fit.L_tilde_bar.astype(np.float64)
        else:
            c_w = ts_scale * np.sqrt(fit.alpha) * rng.standard_normal(T)
            c_sum = float(np.sum(c_w))
            T_samp = np.clip(
                fit.T_bar.astype(np.float64)
                + np.tensordot(c_w, mpnn_targets_hist.astype(np.float64), axes=(0, 0))
                - c_sum * fit.T_bar.astype(np.float64),
                -0.15,
                1.15,
            )
            h_site = (-w_if * fit.beta) * T_samp
            if fit.L_tilde_bar is not None and L_hist_np is not None and fit.beta_logp > 0.0:
                L_samp = np.clip(
                    fit.L_tilde_bar.astype(np.float64)
                    + np.tensordot(c_w, L_hist_np, axes=(0, 0))
                    - c_sum * fit.L_tilde_bar.astype(np.float64),
                    -1.15,
                    0.05,
                )
                h_site = h_site + (-w_if * fit.beta_logp) * L_samp

        h_site[~free_mask_L, :] = 0.0
        h_scaled = inv_L * h_site
        if struct_h_std is not None and struct_h_std > 0.0 and np.any(free_mask_L):
            if_std = float(np.std(h_scaled[free_mask_L]))
            cap = max_if_to_struct_ratio * struct_h_std
            if if_std > cap and if_std > 1e-12:
                h_scaled = h_scaled * (cap / if_std)
        H_if[b, :L, :] = ((1.0 if slot_gains is None else float(slot_gains[b])) * h_scaled).astype(np.float32)

    # Calibrated training mean & empirical epistemic std for incumbent UCB ranking.
    p0 = fits[0]
    i_idx = np.arange(L)[None, :]
    eff_bar = p0.beta * p0.T_bar[i_idx, seqs_hist].astype(np.float64)
    if p0.L_tilde_bar is not None and p0.beta_logp > 0.0:
        eff_bar = eff_bar + p0.beta_logp * p0.L_tilde_bar[i_idx, seqs_hist].astype(np.float64)
    pred_tr = np.mean((-w_if) * (p0.c0 + eff_bar), axis=1)

    act = np.flatnonzero(p0.alpha > 1e-4)
    act = act if len(act) > 0 else np.array([int(np.argmax(p0.alpha))], dtype=np.int32)
    eff_act = p0.beta * mpnn_targets_hist[act].astype(np.float64)
    if p0.L_tilde_bar is not None and L_hist_np is not None and p0.beta_logp > 0.0:
        eff_act = eff_act + p0.beta_logp * L_hist_np[act]
    eff_sum = np.sum(eff_bar, axis=1)
    sqrt_a = np.sqrt(p0.alpha[act])
    ep_var = np.zeros(T, dtype=np.float64)
    for start in range(0, T, 64):
        end = min(start + 64, T)
        diff = np.sum(eff_act[:, i_idx, seqs_hist[start:end]], axis=2).T - eff_sum[start:end, None]
        z = ((-w_if * inv_L) * diff) * sqrt_a[None, :]
        ep_var[start:end] = np.maximum(np.sum(z * z, axis=1), 1e-18)

    return MPNNFieldResult(
        H_if_slots=H_if,
        pred_mean_train=pred_tr,
        pred_std_train=np.sqrt(ep_var),
        obs_noise_tot=float(p0.sigma_res / np.sqrt(max(L, 1))),
        betas=[f.beta for f in fits],
        beta_logps=[f.beta_logp for f in fits],
        primary_fit=p0,
        posterior=_mpnn_posterior(p0, act, eff_act, -w_if * inv_L, -w_if * p0.c0),
    )


def _mpnn_posterior(
    fit: BasinMPNNFit, act: np.ndarray, eff_act: np.ndarray, scale: float, offset: float
) -> FieldPosterior:
    mean = fit.beta * fit.T_bar.astype(np.float64)
    if fit.L_tilde_bar is not None and fit.beta_logp > 0.0:
        mean = mean + fit.beta_logp * fit.L_tilde_bar.astype(np.float64)
    spread = np.sqrt(fit.alpha[act])[:, None, None] * (eff_act - mean[None])
    return FieldPosterior(scale * mean, scale * spread, offset)
