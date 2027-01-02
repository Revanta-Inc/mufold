"""Gaussian Bayesian optimization for discrete protein sequence design.

Unified entry point (:func:`bayesian_optimize`) supporting ``"pareto"`` (M-objective Woodbury-Schur GPs),
``"structured"`` (1-channel per-residue Woodbury GP), and ``"scalar"`` (warped 1-body + Matérn-5/2 GP), with
optional entropy-targeted Phase-1 soft-to-hard gradient continuation (``use_gradients=True``) and joint correlated
constraint GPs.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design.optimizers import validate_sequence_inputs

from .acquisition import ConstraintPosterior, antithetic_normals, select_batch
from .basis import (
    AABasis,
    apply_asinh_warp,
    asinh_warp,
    build_aa_basis,
    matern52,
    pad_length_bucket,
    sample_matern52_rff,
)
from .gibbs import GraphLayout, build_contact_graph_and_layout, collapse_weights_to_potts, solve_potts_batch
from .grad import SoftSimplexContinuation
from .portfolio import (
    IncumbentTracker,
    ParetoPoint,
    Portfolio,
    active_scale_mask,
    build_scout_pool,
    compute_objective_scales,
    constrained_merit,
    constraint_scales,
    deduplicate_batch,
    group_by_seq,
    hypervolume_2d,
    mutate_seqs,
    normalize_objectives,
    pareto_front_indices,
    sample_pareto_slot_weights,
    seq_key,
)
from .scalar_gp import (
    SCALAR_THETA_INIT,
    GramBlocks,
    ScalarGPPosterior,
    draw_scalar_gp,
    fit_and_sample_scalar_gp,
    scalar_gp_joint,
)
from .telemetry import TelemetryBatch, adapt_objective, constraint_labels, infer_design_length
from .woodbury import (
    SFP_THETA_INIT,
    build_phi_base,
    channel_totals,
    col_scales,
    compute_d2_tables,
    compute_g0_base,
    fit_sfp_lml,
    unpack_sfp_theta,
    woodbury_posterior_and_matheron,
)

__all__ = ["BOConfig", "BOResult", "ParetoPoint", "bayesian_optimize", "stop_on_convergence"]

_N_INCUMBENTS = 16
_N_WAVES = 3
_MC_FEATURES = 256
_ASINH_KAPPA = 1.5
_R_EPISTASIS = 4
_D_MAX = 4
_N_RESTARTS = 4
_N_GIBBS_SWEEPS = 5
_FIT_EVERY = 2
_GRAPH_REBUILD_EVERY = 6
_CONVERGE_EI = 1e-3  # normalized qEI / qEHVI below 0.1% of observed range
_CONVERGE_STREAK = 5  # consecutive low-EI, no-improvement discrete steps before declaring convergence
_LML_STEPS = 10
_LML_INIT_STEPS = 16
_N_MC_SAMPLES = 32
_N_SCOUTS = 512
_N_HV_PROBES = 512
_CONSTRAINT_STRENGTH = 2.0


def _infer_loss_is_mean(batch: TelemetryBatch, disc_slots: slice, L: int) -> bool:
    """Infer whether per-residue losses are averaged (True) or summed (False) into channel/total losses."""
    if L <= 1:
        return True
    if_tot = (
        batch.interface_total[:, 0]
        if (batch.interface_total is not None and batch.interface_total.ndim == 2)
        else batch.interface_total
    )
    if_pr = (
        batch.interface_per_residue[:, 0]
        if (batch.interface_per_residue is not None and batch.interface_per_residue.ndim == 3)
        else batch.interface_per_residue
    )
    for tot_arr, pr_arr in (
        (batch.fold_total, batch.fold_per_residue),
        (if_tot, if_pr),
        (batch.total, batch.per_residue),
    ):
        if tot_arr is None or pr_arr is None:
            continue
        t, p = np.asarray(tot_arr[disc_slots], dtype=np.float64), np.asarray(pr_arr[disc_slots], dtype=np.float64)
        err_mean = float(np.mean(np.abs(t - np.mean(p, axis=1))))
        err_sum = float(np.mean(np.abs(t - np.sum(p, axis=1))))
        mag = max(float(np.mean(np.abs(t))), float(np.mean(np.abs(np.sum(p, axis=1)))), 1e-12)
        if min(err_mean, err_sum) < 0.1 * mag and abs(err_sum - err_mean) > 1e-6 * mag:
            return err_mean <= err_sum
    return True


def _is_rounding(part: np.ndarray, whole: np.ndarray) -> bool:
    """Whether ``part`` of ``whole`` differs between designs by no more than float32 rounding noise."""
    spread = float(np.subtract(*np.percentile(whole, [75, 25])))
    rounding = 4.0 * float(np.finfo(np.float32).eps) * max(float(np.max(np.abs(part))), float(np.max(np.abs(whole))))
    return float(np.max(np.ptp(part, axis=0))) <= max(1e-4 * spread, rounding)


@dataclass(frozen=True)
class BOConfig:
    """Configuration for Gaussian Bayesian sequence optimization."""

    use_gradients: bool = True
    soft_max_frac: float = 0.45  # longest share of steps that the adaptive soft gradient phase may take
    verify_final: bool = True  # run final check/tournament on fresh draws
    T_max: int = 384

    def __post_init__(self) -> None:
        if not isinstance(self.use_gradients, bool):
            raise ValueError("use_gradients must be a boolean")
        if (
            isinstance(self.soft_max_frac, bool)
            or not np.isfinite(self.soft_max_frac)
            or not 0.0 <= self.soft_max_frac <= 0.85
        ):
            raise ValueError("soft_max_frac must be in [0, 0.85]")
        if not isinstance(self.verify_final, bool):
            raise ValueError("verify_final must be a boolean")
        if not isinstance(self.T_max, int) or isinstance(self.T_max, bool) or self.T_max < 1:
            raise ValueError("T_max must be a positive integer")


@dataclass(frozen=True)
class BOResult:
    """Result of :func:`bayesian_optimize`."""

    best_one_hot: jax.Array
    best_tokens: np.ndarray
    best_sequence: str
    best_loss: float
    final_batch: jax.Array
    history_best: tuple[float, ...]
    history_wall_s: tuple[float, ...]
    eval_time_s: float
    bo_overhead_s: float
    n_steps_completed: int
    n_evals: int
    mode: Literal["pareto", "structured", "scalar"]
    trajectory: tuple[Any, ...] = ()
    pareto_front: tuple[ParetoPoint, ...] = ()
    feasible: bool = True
    constraint_values: tuple[float, ...] = ()
    constraint_upper: tuple[float, ...] = ()
    constraint_names: tuple[str, ...] = ()


class _ChannelSample(NamedTuple):
    H: jax.Array
    J: jax.Array
    ag_all: jax.Array
    inv_ell2: jax.Array
    sig_obs: float
    draw: Callable[[_Query], np.ndarray]


@dataclass
class _StepSurrogate:
    h_all: jax.Array
    j_adj_all: jax.Array
    alpha_g_all: jax.Array
    inv_ell2_all: jax.Array
    sigma_obs_tot: float
    h_ch_mean: list[np.ndarray] = field(default_factory=list)
    parts: list[tuple[int | None, Callable[[_Query], np.ndarray]]] = field(default_factory=list)
    h_con: jax.Array | None = None
    n_con_terms: int = 0


@dataclass(frozen=True)
class _Query:
    seqs_pad: np.ndarray  # int32[N, L_pad]
    U: np.ndarray  # [N, D]
    gram: GramBlocks
    Phi: jax.Array | None


@dataclass(frozen=True)
class _Judgement:
    feasible: np.ndarray  # bool[T]
    violation: np.ndarray  # float64[T]
    merit: np.ndarray  # float64[T]


def _compute_elite_contacts(
    contacts_hist: np.ndarray, y_tot_hist: np.ndarray, T: int, min_elites: int = 4
) -> tuple[np.ndarray, float]:
    n_el = min(T, max(min_elites, int(np.ceil(0.15 * T))))
    el_idx = np.argsort(y_tot_hist[:T])[:n_el]
    y_el = y_tot_hist[el_idx]
    y_iqr = float(np.subtract(*np.percentile(y_tot_hist[:T], [75, 25]))) if T >= 4 else 0.0
    tau = max(float(np.std(y_el)), 0.15 * max(y_iqr, float(np.std(y_tot_hist[:T])), 1e-12), 1e-12)
    w = np.exp(-(y_el - np.min(y_el)) / tau)
    w /= max(float(np.sum(w)), 1e-12)

    c_el = contacts_hist[el_idx].astype(np.float64)
    c_raw = np.tensordot(w, c_el, axes=(0, 0))
    c_bar = 0.5 * (c_raw + c_raw.T)
    np.fill_diagonal(c_bar, 0.0)
    num = float(np.sum(w[:, None, None] * ((c_el - c_bar[None]) ** 2)))
    den = float(np.sum(w[:, None, None] * (c_el**2))) + 1e-8
    return c_bar.astype(np.float32), float(np.clip(1.0 - num / den, 0.0, 1.0))


def _validate_and_init_sequences(
    x: jax.Array | np.ndarray | None,
    *,
    length: int | None,
    batch_size: int,
    fixed_mask: jax.Array | np.ndarray | None,
    letter_mask: jax.Array | np.ndarray | None,
    basis: AABasis,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    allowed_idx = np.flatnonzero(basis.allowed_mask)
    pi_a = basis.pi0[allowed_idx].astype(np.float64)
    pi_a /= np.sum(pi_a)

    if x is None:
        if length is None or isinstance(length, bool) or not isinstance(length, int) or length < 1:
            raise ValueError("either x or a positive integer length (or StructureDesignLoss) must be provided")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if fixed_mask is not None:
            fm_raw = np.asarray(fixed_mask)
            if fm_raw.dtype != np.bool_ or fm_raw.shape not in ((length,), (batch_size, length)):
                raise ValueError("fixed_mask must be bool [L] or [B,L]")
            if np.any(fm_raw):
                raise ValueError("fixed_mask requires an initial x carrying the fixed one-hot identities")
        return (
            rng.choice(allowed_idx, size=(batch_size, length), p=pi_a).astype(np.int32),
            np.ones(length, dtype=bool),
            None,
        )

    x_val, fm_j, _ = validate_sequence_inputs(x, fixed_mask=fixed_mask, letter_mask=letter_mask)
    x_np = np.asarray(x_val, dtype=np.float64)
    B, L, _ = x_np.shape
    if length is not None and length != L:
        raise ValueError(f"x has length {L}, which contradicts expected length {length}")
    if fm_j is not None:
        fm_np = np.asarray(fm_j, dtype=bool)
        if not np.all(fm_np == fm_np[0:1]):
            raise ValueError("fixed_mask rows must match across the batch for Bayesian optimization")
        fixed_L = fm_np[0].copy()
        if np.any(fixed_L):
            fixed_toks = x_np[:, fixed_L, :].argmax(-1)
            if not np.all(fixed_toks == fixed_toks[0:1]):
                raise ValueError("fixed positions must carry the same residue identity across the batch")
    else:
        fixed_L = np.zeros(L, dtype=bool)

    free_mask_L = ~fixed_L
    p_sub = np.maximum(x_np[:, :, allowed_idx], 0.0)
    p_sum = np.sum(p_sub, axis=-1, keepdims=True)
    is_flat = (p_sum[..., 0] <= 1e-12) | (np.ptp(p_sub, axis=-1) < 1e-4)
    probs = np.where(is_flat[..., None], pi_a[None, None, :], p_sub / np.maximum(p_sum, 1e-12))
    sampled = allowed_idx[
        np.minimum(np.sum(rng.random((B, L, 1)) >= np.cumsum(probs, axis=-1), axis=-1), len(allowed_idx) - 1)
    ]
    av = np.where(basis.allowed_mask[None, None, :], x_np, -np.inf)
    is_oh = (np.max(av, axis=-1) >= 0.999) & (np.sum(np.maximum(x_np, 0.0), axis=-1) <= 1.001)
    free_tok = np.where(is_oh, np.argmax(av, axis=-1), sampled)
    seqs = np.where(fixed_L[None, :], np.argmax(x_np, axis=-1), free_tok).astype(np.int32)
    init_soft_x = x_np.copy() if (np.any(free_mask_L) and float(np.max(x_np[:, free_mask_L, :])) < 0.999) else None
    return seqs, free_mask_L, init_soft_x


def _pack_global(
    components: list[tuple[jax.Array, jax.Array]], B: int, T_max: int, min_terms: int = 1
) -> tuple[jax.Array, jax.Array]:
    n_pad = max(min_terms, 1) - len(components)
    if n_pad > 0:
        pad = (jnp.zeros((B, T_max), jnp.float32), jnp.ones((), jnp.float32))
        components = [*components, *(pad for _ in range(n_pad))]
    return jnp.stack([c[0] for c in components], axis=1), jnp.stack([c[1] for c in components], axis=0)


def _resolve_mode(pareto: bool, batch: TelemetryBatch) -> tuple[Literal["pareto", "structured", "scalar"], int, bool]:
    has_struct = any(x is not None for x in (batch.per_residue, batch.fold_per_residue, batch.interface_per_residue))
    has_fold = batch.fold_total is not None or batch.fold_per_residue is not None
    if_tot, if_pr = batch.interface_total, batch.interface_per_residue
    if if_tot is not None and if_tot.ndim == 2:
        n_if = if_tot.shape[1]
    elif if_pr is not None and if_pr.ndim == 3:
        n_if = if_pr.shape[1]
    else:
        n_if = int(if_tot is not None or if_pr is not None)
    n_ch = int(has_fold) + n_if
    if pareto and n_ch >= 2:
        return "pareto", n_ch, has_fold
    return ("structured", 1, has_fold) if has_struct else ("scalar", 1, False)


class _Runner:
    """Stateful engine executing one ``bayesian_optimize`` run."""

    def __init__(
        self,
        loss: Any,
        x: jax.Array | np.ndarray | None,
        *,
        n_steps: int,
        key: jax.Array,
        length: int | None,
        batch_size: int,
        fixed_mask: jax.Array | np.ndarray | None,
        letter_mask: jax.Array | np.ndarray | None,
        cfg: BOConfig,
        pareto: bool,
        eval_device: jax.Device | None = None,
        cpu_device: jax.Device | None = None,
    ) -> None:
        self.cfg, self.pareto, self.n_steps = cfg, pareto, n_steps
        self.eval_device, self.cpu_device = eval_device, cpu_device
        with self._eval_ctx():
            self.evaluator = adapt_objective(loss, with_grad=cfg.use_gradients)
        self.basis = build_aa_basis(letter_mask=letter_mask, r_epistasis=_R_EPISTASIS)
        if cpu_device is not None:
            key = jax.device_put(key, cpu_device)
        self.rng = np.random.default_rng(int(jax.random.bits(key, dtype=jnp.uint32)))
        self.jax_key = key

        init_L, self.free_mask_L, init_soft_x = _validate_and_init_sequences(
            x,
            length=infer_design_length(loss) if length is None else length,
            batch_size=batch_size,
            fixed_mask=fixed_mask,
            letter_mask=letter_mask,
            basis=self.basis,
            rng=self.rng,
        )
        self.B, self.L = init_L.shape
        self.L_pad = pad_length_bucket(self.L)
        raw_t = (n_steps + 2) * self.B
        t_bucket = next((cap for cap in (64, 128, 256, 384, 512, 768, 1024) if raw_t <= cap), raw_t)
        self.T_max = max(min(cfg.T_max, t_bucket), max(2 * self.B, 16))
        self.loss_is_mean = True
        self.active_mode: Literal["pareto", "structured", "scalar"] = "scalar"
        self.n_objs, self.pareto_has_fold = 1, False
        self.B_gen = max(self.B, 4)

        self.free_mask_pad = np.zeros(self.L_pad, dtype=bool)
        self.free_mask_pad[: self.L] = self.free_mask_L
        site_mask_pad = np.zeros(self.L_pad, dtype=bool)
        site_mask_pad[: self.L] = True
        self.free_idx = np.flatnonzero(self.free_mask_pad)
        self.template_pad = np.zeros(self.L_pad, dtype=np.int32)
        self.template_pad[: self.L] = init_L[0]
        self.cur_seqs_pad = np.broadcast_to(self.template_pad[None], (self.B, self.L_pad)).copy()
        self.cur_seqs_pad[:, : self.L] = init_L

        self.phi1_j = jnp.asarray(self.basis.phi1, jnp.float32)
        self.phie_j = jnp.asarray(self.basis.phie, jnp.float32)
        self.dist_aa_j = jnp.asarray(self.basis.dist_aa, jnp.float32)
        self.free_mask_j = jnp.asarray(self.free_mask_pad, jnp.bool_)
        self.site_mask_j = jnp.asarray(site_mask_pad, jnp.bool_)
        self.allowed_mask_j = jnp.asarray(self.basis.allowed_mask, jnp.bool_)
        self.site_weights_j = self.free_mask_j.astype(jnp.float32)

        self.T = 0
        self.seqs_hist_pad = np.zeros((self.T_max, self.L_pad), dtype=np.int32)
        self.y_tot_hist = np.zeros(self.T_max, dtype=np.float64)
        self.y_ch_hist = np.zeros((self.T_max, 0, self.L), dtype=np.float64)
        self.objs_hist = np.zeros((self.T_max, 0), dtype=np.float64)
        self.contacts_hist: np.ndarray | None = None
        self.key_ids_hist = np.zeros(self.T_max, dtype=np.int32)
        self.crn_mat_np = np.zeros((self.T_max, self.T_max), dtype=np.float32)
        self.constraint_raw_hist = np.zeros((self.T_max, 0), dtype=np.float64)
        self.constraint_upper_hist = np.zeros((self.T_max, 0), dtype=np.float64)

        self.thetas_ch: list[jax.Array] = []
        self.thetas_extra_ch: list[jax.Array] = []
        self.thetas_constraint: list[jax.Array] = []
        self.theta_scalar = jnp.asarray(SCALAR_THETA_INIT)

        self.portfolio = Portfolio(
            L=self.L, free_mask=self.free_mask_L, dist_aa=self.basis.dist_aa, K_max=min(3, max(self.B, 2))
        )
        self.tracker = IncumbentTracker(L=self.L)
        self.layout: GraphLayout | None = None
        self.layout_j: tuple[jax.Array, ...] = ()
        self.seqs_pad_j = jnp.zeros((self.T_max, self.L_pad), jnp.int32)
        self.k1_global_j = jnp.zeros((self.T_max, self.T_max), jnp.float32)
        self.d2_global_j = jnp.zeros((self.T_max, self.T_max), jnp.float32)
        self.d2_table_j = jnp.zeros((self.L_pad, 20, self.T_max), jnp.float32)
        self.crn_j = jnp.zeros((self.T_max, self.T_max), jnp.float32)
        self.valid_mask_j = jnp.zeros((self.T_max,), jnp.bool_)

        has_grad = bool(getattr(self.evaluator, "with_grad", cfg.use_gradients))
        self.soft_steps = (
            min(max(round(cfg.soft_max_frac * n_steps), 0), 30, max(n_steps - 3, 0))
            if (cfg.use_gradients and has_grad and self.B >= 2 and n_steps >= 6 and np.any(self.free_mask_L))
            else 0
        )
        self.soft_cont: SoftSimplexContinuation | None = (
            SoftSimplexContinuation(
                init_L, init_soft_x, self.free_mask_L, self.basis, n_soft_steps=self.soft_steps, rng=self.rng
            )
            if self.soft_steps > 0
            else None
        )
        self.in_soft_phase = self.soft_cont is not None
        self.constraint_gps: list[ScalarGPPosterior] = []
        self.checked: np.ndarray | None = None
        self.last_ei: float | None = None
        self.low_ei_streak = 0
        self.next_key_id = self.B
        self.cur_key_ids = np.arange(self.B, dtype=np.int32)
        self.jax_key, k0 = jax.random.split(self.jax_key)
        self.cur_eval_keys = jax.random.split(k0, self.B)

    def _eval_ctx(self) -> AbstractContextManager[Any]:
        return nullcontext() if self.eval_device is None else jax.default_device(self.eval_device)

    def _ensure_channel_buffers(self, n_ch: int) -> None:
        if n_ch > self.y_ch_hist.shape[1]:
            self.y_ch_hist = np.zeros((self.T_max, n_ch, self.L), dtype=np.float64)
            self.objs_hist = np.zeros((self.T_max, n_ch), dtype=np.float64)
        while len(self.thetas_ch) < n_ch:
            self.thetas_ch.append(jnp.asarray(SFP_THETA_INIT))
        while len(self.thetas_extra_ch) < n_ch:
            self.thetas_extra_ch.append(jnp.asarray(SCALAR_THETA_INIT))

    @property
    def n_constraints(self) -> int:
        return self.constraint_raw_hist.shape[1]

    def _constraints_of(self, batch: TelemetryBatch) -> tuple[np.ndarray, np.ndarray] | None:
        if batch.constraint_values is None:
            if self.n_constraints:
                raise ValueError("every evaluation must report the same constraints")
            return None
        raw = np.asarray(batch.constraint_values, dtype=np.float64)
        if batch.constraint_upper is None or raw.ndim != 2 or raw.shape[0] != self.B:
            raise ValueError(f"constraint_values must have shape ({self.B}, K) and come with constraint_upper")
        upper = np.broadcast_to(np.asarray(batch.constraint_upper, dtype=np.float64), raw.shape)
        if not np.isfinite(raw).all() or not np.isfinite(upper).all():
            raise FloatingPointError("nonfinite constraint value")
        if self.T == 0:
            self.constraint_raw_hist = np.zeros((self.T_max, raw.shape[1]), dtype=np.float64)
            self.constraint_upper_hist = np.zeros((self.T_max, raw.shape[1]), dtype=np.float64)
        elif raw.shape[1] != self.n_constraints:
            raise ValueError("every evaluation must report the same constraints")
        return raw, upper

    def _judge(self) -> _Judgement:
        loss = self.y_tot_hist[: self.T]
        if not self.n_constraints:
            return _Judgement(np.ones(self.T, dtype=bool), np.zeros(self.T), loss)
        self.tracker.constraint_scale = constraint_scales(
            self.constraint_raw_hist[: self.T] - self.constraint_upper_hist[: self.T]
        )
        violation = np.array([self.tracker.violation(seq) for seq in self.seqs_hist_pad[: self.T]])
        return _Judgement(violation == 0.0, violation, constrained_merit(loss[:, None], violation)[:, 0])

    def _pareto_objs(self) -> np.ndarray:
        objs = self.objs_hist[: self.T, : self.n_objs]
        shared = self.y_tot_hist[: self.T] - objs.sum(axis=1)
        return objs if _is_rounding(shared, self.y_tot_hist[: self.T]) else objs + (shared / self.n_objs)[:, None]

    def _merit_objs(self, judged: _Judgement) -> np.ndarray:
        return constrained_merit(self._pareto_objs(), judged.violation)

    def _select_anchors(self, judged: _Judgement) -> list[np.ndarray]:
        if self.active_mode != "pareto":
            return self.portfolio.select_anchors(self.seqs_hist_pad[: self.T], judged.merit, pareto=False)
        bounds = compute_objective_scales(self._pareto_objs())[::2] if self.n_constraints else None
        bridge_idx: int | None = None
        if self.n_constraints and np.any(judged.feasible) and not np.all(judged.feasible):
            infeas = np.flatnonzero(~judged.feasible)
            best_f = float(np.min(self.y_tot_hist[: self.T][judged.feasible]))
            best_i = int(infeas[int(np.argmin(self.y_tot_hist[: self.T][infeas]))])
            if float(self.y_tot_hist[best_i]) < best_f:
                bridge_idx = best_i
        return self.portfolio.select_anchors(
            self.seqs_hist_pad[: self.T], self._merit_objs(judged), pareto=True, bounds=bounds, bridge_idx=bridge_idx
        )

    def _front_aggregated(self, judged: _Judgement) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        groups = group_by_seq(self.seqs_hist_pad[: self.T], self.L)
        rep_rows = np.array([g[0] for g in groups], dtype=np.int32)
        objs = self._pareto_objs()
        mean_objs = np.array([np.mean(objs[g], axis=0) for g in groups], dtype=np.float64)
        mean_totals = np.array([float(np.mean(self.y_tot_hist[g])) for g in groups], dtype=np.float64)
        feas = np.array([bool(judged.feasible[g[0]]) for g in groups], dtype=bool)
        if not np.any(feas):
            pick = np.array([int(np.argmin([judged.violation[r] for r in rep_rows]))], dtype=np.int32)
        else:
            ok = np.flatnonzero(feas)
            pick = ok[pareto_front_indices(mean_objs[ok])]
        return rep_rows[pick], mean_objs[pick], mean_totals[pick], feas[pick]

    def _is_noisy(self, sigma_obs: float, y_scale: float, *, thresh: float = 0.05) -> bool:
        emp_n = self.tracker.empirical_noise()
        obj_noisy = (sigma_obs > thresh * max(y_scale, 1e-12)) and (
            emp_n is None or emp_n > 0.02 * max(y_scale, 1e-12)
        )
        emp_c = self.tracker.empirical_constraint_noise()
        con_noisy = any(
            gp.obs_noise_raw > thresh * max(gp.scale, 1e-12)
            and (emp_c is None or k >= len(emp_c) or float(emp_c[k]) > 0.02 * max(gp.scale, 1e-12))
            for k, gp in enumerate(self.constraint_gps)
        )
        return obj_noisy or con_noisy

    def _posterior_feasibility(self, seqs_pad: np.ndarray) -> np.ndarray:
        """Posterior probability ``P(all latent constraints <= upper | D)`` for each row of ``seqs_pad``."""
        cp = self._constraint_posterior(seqs_pad)
        return np.ones(len(seqs_pad), dtype=np.float64) if cp is None else np.exp(cp.log_met().sum(0))

    def _pick_leader(self) -> np.ndarray:
        feas_seqs = self.tracker.ranked_seqs(feasible_only=True, limit=32)
        if feas_seqs:
            p_feas = self._posterior_feasibility(np.stack(feas_seqs, axis=0))
            for thresh in (0.70, 0.50):
                if len(ok := np.flatnonzero(p_feas >= thresh)):
                    return feas_seqs[int(ok[0])]
            return feas_seqs[int(np.argmax(p_feas))]
        infeas_seqs = self.tracker.ranked_seqs(limit=32)
        p_feas = self._posterior_feasibility(np.stack(infeas_seqs, axis=0))
        return infeas_seqs[int(np.argmax(p_feas)) if float(np.max(p_feas)) > 1e-6 else 0]

    def _compact_history(self, n_rec: int) -> None:
        keep_cap = max(self.T_max - n_rec, 1)
        if keep_cap >= self.T:
            return
        judged = self._judge()
        keep_set: set[int] = {int(np.argmin(judged.merit))}
        if self.active_mode == "pareto":
            for idx in pareto_front_indices(self._merit_objs(judged))[: max(keep_cap // 2, 1)]:
                if len(keep_set) >= max(keep_cap // 2, 1):
                    break
                keep_set.add(int(idx))
        elite_target = max(keep_cap // 2, len(keep_set))
        for idx in np.argsort(judged.merit):
            if len(keep_set) >= elite_target:
                break
            keep_set.add(int(idx))
        for idx in range(self.T - 1, -1, -1):
            if len(keep_set) >= keep_cap:
                break
            keep_set.add(idx)
        keep = np.array(sorted(keep_set)[:keep_cap], dtype=np.int32)
        K = len(keep)
        bufs: list[tuple[np.ndarray, float | int]] = [
            (self.seqs_hist_pad, 0),
            (self.y_tot_hist, 0.0),
            (self.y_ch_hist, 0.0),
            (self.objs_hist, 0.0),
            (self.constraint_raw_hist, 0.0),
            (self.constraint_upper_hist, 0.0),
            (self.key_ids_hist, 0),
        ]
        if self.contacts_hist is not None:
            bufs.append((self.contacts_hist, 0.0))
        for arr, fill in bufs:
            arr[:K] = arr[keep]
            arr[K:] = fill
        self.crn_mat_np.fill(0.0)
        kids = self.key_ids_hist[:K]
        self.crn_mat_np[:K, :K] = (kids[:, None] == kids[None, :]).astype(np.float32)
        self.T = K

    def _next_keys(self, crn_pairs: bool) -> None:
        self.jax_key, k_b = jax.random.split(self.jax_key)
        if crn_pairs and self.B >= 2:
            n_keys = (self.B + 1) // 2
            raw = jax.random.split(k_b, n_keys)
            idx = np.arange(self.B) // 2
            self.cur_eval_keys = raw[jnp.asarray(idx, jnp.int32)]
            self.cur_key_ids = (self.next_key_id + idx).astype(np.int32)
            self.next_key_id += n_keys
        else:
            self.cur_eval_keys = jax.random.split(k_b, self.B)
            self.cur_key_ids = np.arange(self.next_key_id, self.next_key_id + self.B, dtype=np.int32)
            self.next_key_id += self.B

    def _run_potts(self, surr: _StepSurrogate, anchors: jax.Array, rhos: jax.Array) -> jax.Array:
        self.jax_key, k_g = jax.random.split(self.jax_key)
        return solve_potts_batch(
            anchors,
            surr.h_all,
            surr.j_adj_all,
            self.d2_table_j,
            surr.alpha_g_all,
            surr.inv_ell2_all,
            *self.layout_j,
            self.dist_aa_j,
            self.site_weights_j,
            self.free_mask_j,
            self.allowed_mask_j,
            self.valid_mask_j,
            rhos,
            k_g,
            n_restarts=_N_RESTARTS,
            n_sweeps=_N_GIBBS_SWEEPS,
        )

    def _sample_channel(
        self,
        theta: jax.Array,
        Phi_base_j: jax.Array,
        G0_base_j: jax.Array,
        R_c_np: np.ndarray,
        U_tr_flat: np.ndarray,
        sm_j: jax.Array,
        n_var: int,
        mu_site: np.ndarray,
        mu_raw_sum: float,
        q50: float,
        scale_c: float,
    ) -> _ChannelSample:
        assert self.layout is not None
        r1, re, d_max, D_adj = self.basis.r1, self.basis.re, _D_MAX, 2 * _D_MAX
        B_gen, n_mc, L, T = self.B_gen, _N_MC_SAMPLES, self.L, self.T
        per_site = 1.0 / max(L, 1) if self.loss_is_mean else 1.0
        energy_scale = float(per_site * scale_c)
        p_dim, B_m, L_free = r1 + d_max * re + d_max * re * re, B_gen - 1, max(len(self.free_idx), 1)
        s1, s_ctx, s2, s_g, ell_g, s_loc, s_gind, s_gkey = (float(v) for v in unpack_sfp_theta(theta))
        cs_j = col_scales(
            jnp.asarray(s1, jnp.float32),
            jnp.asarray(s_ctx, jnp.float32),
            jnp.asarray(s2, jnp.float32),
            r1,
            d_max,
            re,
            jnp.float32,
        )

        w_prior_np = np.concatenate(
            [
                self.rng.standard_normal((B_m, self.L_pad, p_dim), dtype=np.float32),
                antithetic_normals(self.rng, (n_mc, self.L_pad, p_dim), dtype=np.float32),
            ],
            axis=0,
        )
        w_prior_np[:, ~self.free_mask_pad, :] = 0.0

        # Global prior RFF only for exact qLogNEI/qLogNEHVI scoring draws (Gibbs uses exact conditional Matérn-5/2).
        mc_W, mc_b = sample_matern52_rff(self.rng, max(L_free * r1, 1), _MC_FEATURES, ell_g * np.sqrt(L_free))
        mc_coef = s_g * np.sqrt(2.0 / _MC_FEATURES) * antithetic_normals(self.rng, (n_mc, _MC_FEATURES)).T

        def prior_global(U: np.ndarray) -> np.ndarray:
            return (np.cos(U @ mc_W + mc_b) @ mc_coef).T if U.shape[1] else np.zeros((n_mc, len(U)))

        crn_sub = self.crn_mat_np[:T, :T].astype(np.float64)
        L_Rg = np.linalg.cholesky((s_gind**2) * np.eye(T) + (s_gkey**2) * crn_sub + 1e-8 * np.eye(T))
        Y_extra = np.zeros((B_m + n_mc, self.L_pad, self.T_max), dtype=np.float32)
        eps_loc = np.concatenate(
            [
                self.rng.standard_normal((B_m, L, T), dtype=np.float32),
                antithetic_normals(self.rng, (n_mc, L, T), dtype=np.float32),
            ],
            axis=0,
        ) * np.float32(s_loc)
        eps_g = np.concatenate(
            [
                self.rng.standard_normal((B_m, T)) @ L_Rg.T,
                prior_global(U_tr_flat) + antithetic_normals(self.rng, (n_mc, T)) @ L_Rg.T,
            ],
            axis=0,
        ).astype(np.float32)
        Y_extra[:, :L, :T] = eps_loc + eps_g[:, None, :]

        w_mean, ag_mean, w_samp, ag_samp = woodbury_posterior_and_matheron(
            theta,
            Phi_base_j,
            G0_base_j,
            jnp.asarray(R_c_np, jnp.float32),
            self.d2_global_j,
            self.crn_j,
            self.valid_mask_j,
            sm_j,
            jnp.asarray(Y_extra),
            jnp.asarray(w_prior_np),
            r1=r1,
            d_max=d_max,
            re=re,
        )
        mc_w, mc_ag = w_samp[B_m:], np.asarray(ag_samp[B_m:], dtype=np.float64)[:, :T]
        site_mean = np.zeros(self.L_pad, dtype=np.float32)
        site_mean[:L] = mu_site
        site_mean_j, q50_j, scale_j, kappa_j = (
            jnp.asarray(site_mean),
            jnp.asarray(q50, jnp.float32),
            jnp.asarray(scale_c, jnp.float32),
            jnp.asarray(_ASINH_KAPPA, jnp.float32),
        )

        def draw(q: _Query) -> np.ndarray:
            assert q.Phi is not None
            shared = mc_ag @ matern52(q.gram.d2_qt / ell_g**2).T + prior_global(q.U)
            tot = np.asarray(
                channel_totals(
                    q.Phi, mc_w, cs_j, jnp.asarray(shared, jnp.float32), site_mean_j, sm_j, q50_j, scale_j, kappa_j
                ),
                dtype=np.float64,
            )
            return per_site * (tot + mu_raw_sum)

        H_j, J_j = collapse_weights_to_potts(
            jnp.concatenate([w_mean[None], w_samp[:B_m]], axis=0),
            cs_j,
            self.phi1_j,
            self.phie_j,
            jnp.asarray(self.layout.neighbors, jnp.int32),
            jnp.asarray(self.layout.nb_weights, jnp.float32),
            jnp.asarray(self.layout.dir_to_adj_fwd, jnp.int32),
            jnp.asarray(self.layout.dir_to_adj_rev, jnp.int32),
            sm_j,
            jnp.asarray(energy_scale, jnp.float32),
            r1=r1,
            d_max=d_max,
            re=re,
            D_adj=D_adj,
        )
        ag_all = jnp.concatenate([ag_mean[None], ag_samp[:B_m]], axis=0) * float(max(n_var, 1) * energy_scale)
        frac_var = float(n_var) / max(L, 1)
        sig_obs = (
            scale_c
            * float(np.sqrt((frac_var**2) * (s_gind**2 + s_gkey**2) + (s_loc**2) * frac_var / max(L, 1)))
            * (1.0 if self.loss_is_mean else L)
        )
        return _ChannelSample(H_j, J_j, ag_all, jnp.asarray(1.0 / (ell_g * ell_g), jnp.float32), sig_obs, draw)

    def _fit_scalar(
        self, theta_init: jax.Array, y_raw: np.ndarray, lml_steps: int, *, multi_start: bool = False
    ) -> ScalarGPPosterior:
        return fit_and_sample_scalar_gp(
            theta_init=theta_init,
            seqs_pad=self.seqs_pad_j,
            y_raw_valid=y_raw,
            T=self.T,
            L_pad=self.L_pad,
            basis=self.basis,
            k1_global=self.k1_global_j,
            d2_global=self.d2_global_j,
            crn_mat=self.crn_j,
            free_mask=self.free_mask_j,
            valid_mask=self.valid_mask_j,
            B=self.B_gen,
            rng=self.rng,
            asinh_kappa=_ASINH_KAPPA,
            lml_steps=lml_steps,
            multi_start=multi_start,
        )

    def _fit_surrogate(self, slot_ch_w: np.ndarray | None, step: int) -> _StepSurrogate:
        T, L, B_gen, D_adj = self.T, self.L, self.B_gen, 2 * _D_MAX
        y_tot_fit = self.y_tot_hist[:T]
        lml_main = _LML_INIT_STEPS if step <= 2 else (_LML_STEPS if step % _FIT_EVERY == 0 else 0)
        ms = step <= 4 or step % 4 == 0
        if self.active_mode == "scalar":
            gp = self._fit_scalar(
                self.theta_scalar, y_tot_fit, _LML_INIT_STEPS if step <= 2 else _LML_STEPS, multi_start=ms
            )
            self.theta_scalar = gp.theta
            ag, ie = _pack_global([(gp.alpha_mat_slots, gp.inv_ell2)], B_gen, self.T_max)
            return _StepSurrogate(
                gp.H_slots,
                jnp.zeros((B_gen, self.L_pad, D_adj, 20, 20), jnp.float32),
                ag,
                ie,
                gp.obs_noise_raw,
                [np.asarray(gp.H_slots[0], np.float32)],
                [(None, self._scalar_part(gp))],
            )

        assert self.layout is not None
        Phi_base_j = build_phi_base(
            self.seqs_pad_j,
            self.phi1_j,
            self.phie_j,
            jnp.asarray(self.layout.neighbors, jnp.int32),
            jnp.asarray(self.layout.nb_weights, jnp.float32),
            self.free_mask_j,
            self.valid_mask_j,
        )
        G0_full_j: jax.Array | None = None
        U_tr_flat = self._site_features(self.seqs_hist_pad[:T])
        n_ch = self.n_objs
        agg = np.mean if self.loss_is_mean else np.sum
        h_all = jnp.zeros((B_gen, self.L_pad, 20), jnp.float32)
        j_all = jnp.zeros((B_gen, self.L_pad, D_adj, 20, 20), jnp.float32)
        sig_sq = 0.0
        h_ch_mean = [np.zeros((self.L_pad, 20), np.float32) for _ in range(n_ch)]
        g_parts: list[tuple[jax.Array, jax.Array]] = []
        parts: list[tuple[int | None, Callable[[_Query], np.ndarray]]] = []

        objs_cur = self.objs_hist[:T, :n_ch] if self.active_mode == "pareto" else y_tot_fit[:, None]
        for c in range(n_ch):
            yc = self.y_ch_hist[:T, c]
            if _is_rounding(yc, objs_cur[:, c]):
                continue
            w_b = jnp.ones((B_gen,), jnp.float32) if slot_ch_w is None else jnp.asarray(slot_ch_w[:, c], jnp.float32)
            mu_site_raw = np.mean(yc, axis=0)
            yc_centered = yc - mu_site_raw[None, :]
            site_std_c = np.std(yc_centered, axis=0)
            var_sites = site_std_c > 1e-12 * max(float(np.max(site_std_c)), 1e-30)
            if not np.any(var_sites):
                var_sites = np.ones(L, dtype=bool)
            _, q50_c, scale_c = asinh_warp(yc_centered[:, var_sites].reshape(-1), kappa=_ASINH_KAPPA)
            yc_w = np.where(var_sites[None, :], apply_asinh_warp(yc_centered, q50_c, scale_c, _ASINH_KAPPA), 0.0)
            mu_site = np.mean(yc_w, axis=0)
            R_c = np.zeros((self.L_pad, self.T_max), dtype=np.float32)
            R_c[:L, :T] = (yc_w - mu_site[None]).T.astype(np.float32)
            n_var = int(np.sum(var_sites))
            if n_var == L:
                if G0_full_j is None:
                    G0_full_j = compute_g0_base(Phi_base_j, self.valid_mask_j, self.site_mask_j)
                sm_c_j, g0_c_j = self.site_mask_j, G0_full_j
            else:
                sm_c = np.zeros(self.L_pad, dtype=bool)
                sm_c[:L] = var_sites
                sm_c_j = jnp.asarray(sm_c, jnp.bool_)
                g0_c_j = compute_g0_base(Phi_base_j, self.valid_mask_j, sm_c_j)

            if lml_main > 0:
                self.thetas_ch[c] = fit_sfp_lml(
                    self.thetas_ch[c],
                    Phi_base_j,
                    g0_c_j,
                    jnp.asarray(R_c),
                    self.d2_global_j,
                    self.crn_j,
                    self.valid_mask_j,
                    sm_c_j,
                    r1=self.basis.r1,
                    d_max=_D_MAX,
                    re=self.basis.re,
                    n_steps=lml_main,
                    multi_start=ms,
                    n_free=len(self.free_idx),
                )

            ch = self._sample_channel(
                self.thetas_ch[c],
                Phi_base_j,
                g0_c_j,
                R_c,
                U_tr_flat,
                sm_c_j,
                n_var,
                mu_site,
                float(np.sum(mu_site_raw)),
                q50_c,
                scale_c,
            )
            parts.append((c, ch.draw))
            h_ch_mean[c] = np.asarray(ch.H[0], dtype=np.float32)
            h_all = h_all + ch.H * w_b[:, None, None]
            j_all = j_all + ch.J * w_b[:, None, None, None, None]
            g_parts.append((ch.ag_all * w_b[:, None], ch.inv_ell2))
            sig_sq += ch.sig_obs**2

        def _fit_and_accum(theta_init: jax.Array, resid: np.ndarray, ch_idx: int | None) -> jax.Array:
            nonlocal h_all, sig_sq
            ex = self._fit_scalar(theta_init, resid, _LML_STEPS if lml_main > 0 else 0, multi_start=ms)
            w = (
                jnp.ones((B_gen,), jnp.float32)
                if (ch_idx is None or slot_ch_w is None)
                else jnp.asarray(slot_ch_w[:, ch_idx], jnp.float32)
            )
            h_all = h_all + ex.H_slots * w[:, None, None]
            g_parts.append((ex.alpha_mat_slots * w[:, None], ex.inv_ell2))
            sig_sq += ex.obs_noise_raw**2
            if ch_idx is not None:
                h_ch_mean[ch_idx] = h_ch_mean[ch_idx] + np.asarray(ex.H_slots[0], dtype=np.float32)
            parts.append((ch_idx, self._scalar_part(ex)))
            return ex.theta

        if self.active_mode == "pareto":
            for c in range(n_ch):
                extra_c = objs_cur[:, c] - agg(self.y_ch_hist[:T, c], axis=1)
                if not _is_rounding(extra_c, objs_cur[:, c]):
                    self.thetas_extra_ch[c] = _fit_and_accum(self.thetas_extra_ch[c], extra_c, c)
            extra = y_tot_fit - np.sum(objs_cur, axis=1)
        else:
            extra = y_tot_fit - agg(self.y_ch_hist[:T, 0], axis=1)

        if not _is_rounding(extra, y_tot_fit):
            self.theta_scalar = _fit_and_accum(self.theta_scalar, extra, None)

        g_cap = 2 * n_ch + 1 if self.active_mode == "pareto" else 2
        ag, ie = _pack_global(g_parts, B_gen, self.T_max, min_terms=g_cap)
        return _StepSurrogate(h_all, j_all, ag, ie, float(np.sqrt(max(sig_sq, 1e-18))), h_ch_mean, parts)

    def _scalar_part(self, gp: ScalarGPPosterior) -> Callable[[_Query], np.ndarray]:
        return lambda q: draw_scalar_gp(gp, q.gram, _N_MC_SAMPLES, self.rng)

    def _site_features(self, seqs_pad: np.ndarray) -> np.ndarray:
        return self.basis.phi1[seqs_pad][:, self.free_idx].reshape(len(seqs_pad), -1)

    def _gram(self, U: np.ndarray) -> GramBlocks:
        return GramBlocks.build(self._site_features(self.seqs_hist_pad[: self.T]), U, len(self.free_idx))

    def _query(self, seqs_pad: np.ndarray) -> _Query:
        U = self._site_features(seqs_pad)
        Phi = None
        if self.active_mode != "scalar" and self.layout is not None:
            Phi = build_phi_base(
                jnp.asarray(seqs_pad, jnp.int32),
                self.phi1_j,
                self.phie_j,
                jnp.asarray(self.layout.neighbors, jnp.int32),
                jnp.asarray(self.layout.nb_weights, jnp.float32),
                self.free_mask_j,
                jnp.ones(len(seqs_pad), jnp.bool_),
            )
        return _Query(seqs_pad, U, self._gram(U), Phi)

    def _fit_constraints(self, step: int) -> None:
        if not self.n_constraints:
            self.constraint_gps = []
            return
        while len(self.thetas_constraint) < self.n_constraints:
            self.thetas_constraint.append(jnp.asarray(SCALAR_THETA_INIT))
        lml_steps = _LML_INIT_STEPS if step <= 2 else (_LML_STEPS if step % _FIT_EVERY == 0 else 0)
        ms = step <= 4 or step % 4 == 0
        gps = []
        for k in range(self.n_constraints):
            margin = self.constraint_raw_hist[: self.T, k] - self.constraint_upper_hist[: self.T, k]
            gp = self._fit_scalar(self.thetas_constraint[k], margin, lml_steps, multi_start=ms)
            self.thetas_constraint[k] = gp.theta
            gps.append(gp)
        self.constraint_gps = gps

    def _constraint_posterior(
        self, seqs_pad: np.ndarray, *, gram: GramBlocks | None = None
    ) -> ConstraintPosterior | None:
        if not self.constraint_gps:
            return None
        g = self._gram(self._site_features(seqs_pad)) if gram is None else gram
        n = len(seqs_pad)
        means, covs, upper, slopes = [], [], [], []
        for k, gp in enumerate(self.constraint_gps):
            if np.ptp(gp.y_warp) == 0.0:
                margin = self.constraint_raw_hist[: self.T, k] - self.constraint_upper_hist[: self.T, k]
                means.append(np.zeros(n, dtype=np.float64))
                covs.append(np.zeros((n, n), dtype=np.float64))
                upper.append(-1.0 if float(margin[0]) > 0.0 else 1.0)
                slopes.append(1.0)
            else:
                m, c = scalar_gp_joint(gp, g)
                means.append(m)
                covs.append(c)
                z_up = float(apply_asinh_warp(0.0, gp.q50, gp.scale, gp.kappa))
                upper.append(z_up)
                slopes.append(1.0 if z_up <= 0.0 else 1.0 / float(np.cosh(min(z_up / gp.kappa, 5.5))))
        return ConstraintPosterior(
            np.stack(means), np.stack(covs), np.array(upper, dtype=np.float64), np.array(slopes, dtype=np.float64)
        )

    def _steer_to_feasible(
        self,
        surr: _StepSurrogate,
        slot_anchors: np.ndarray,
        loss_scale: np.ndarray,
        channel_scales: np.ndarray,
        any_feasible: bool,
    ) -> None:
        if not self.constraint_gps:
            return
        posterior = self._constraint_posterior(slot_anchors)
        assert posterior is not None
        violated = -np.expm1(posterior.log_met())
        inv_sqrt_k = 1.0 / np.sqrt(len(self.constraint_gps))
        h_con = jnp.zeros_like(surr.h_all)
        a_list, e_list = [], []
        for k, gp in enumerate(self.constraint_gps):
            active = np.ptp(gp.y_warp) > 0.0
            v_k = violated[k]
            if active and bool(np.any(self.constraint_raw_hist[: self.T, k] > self.constraint_upper_hist[: self.T, k])):
                v_k = np.maximum(v_k, 0.05)
            pull = (_CONSTRAINT_STRENGTH * inv_sqrt_k * v_k) if active else np.zeros(self.B_gen, dtype=np.float64)
            if not any_feasible:
                pull = pull * np.where(np.arange(self.B_gen) % 2 == 0, 2.0, 1.0)
            w = jnp.asarray(pull * loss_scale / gp.scale, jnp.float32)
            h_con = h_con + gp.H_slots * w[:, None, None]
            a_list.append((gp.alpha_mat_slots * w[:, None])[:, None])
            e_list.append(gp.inv_ell2[None])
            mean_pull = np.asarray(gp.H_slots[0], dtype=np.float64) * (pull[0] / gp.scale)
            surr.h_ch_mean = [h + scale * mean_pull for h, scale in zip(surr.h_ch_mean, channel_scales, strict=False)]
        surr.h_all = surr.h_all + h_con
        surr.alpha_g_all = jnp.concatenate([surr.alpha_g_all, *a_list], axis=1)
        surr.inv_ell2_all = jnp.concatenate([surr.inv_ell2_all, *e_list])
        surr.h_con = h_con
        surr.n_con_terms = len(self.constraint_gps)

    def _wave_surrogate(self, surr: _StepSurrogate, con_mult: float) -> _StepSurrogate:
        if con_mult == 1.0 or surr.h_con is None or surr.n_con_terms <= 0:
            return surr
        k, s = surr.n_con_terms, jnp.asarray(con_mult, jnp.float32)
        return replace(
            surr,
            h_all=surr.h_all + (s - jnp.asarray(1.0, jnp.float32)) * surr.h_con,
            alpha_g_all=jnp.concatenate([surr.alpha_g_all[:, :-k], surr.alpha_g_all[:, -k:] * s], axis=1),
        )

    def _generate_candidates(self, surr: _StepSurrogate) -> tuple[np.ndarray, np.ndarray]:
        """Potts-Gibbs chains from selected anchors across multi-scale radii & constraint waves, plus scouts."""
        B_gen, anchors = self.B_gen, self.portfolio.anchors
        rhos = jnp.asarray(
            np.clip(
                self.portfolio.rho_init * np.geomspace(0.45, 1.5, B_gen),
                self.portfolio.rho_min,
                self.portfolio.rho_max,
            ),
            jnp.float32,
        )
        wave_mults = (1.0, 0.35, 2.0)
        pools = []
        for wave in range(_N_WAVES):
            of_slot = (np.arange(B_gen) + wave) % len(anchors)
            chains = self._run_potts(
                self._wave_surrogate(surr, wave_mults[wave % len(wave_mults)]),
                jnp.asarray(np.stack([anchors[b] for b in of_slot]), jnp.int32),
                rhos,
            )
            pools.append(np.asarray(chains, dtype=np.int32).reshape(-1, self.L_pad))
        fields = (
            surr.h_ch_mean
            if self.active_mode == "pareto" and surr.h_ch_mean
            else [np.asarray(surr.h_all[0], np.float32)]
        )
        scouts = build_scout_pool(
            portfolio=self.portfolio,
            h_fields=fields,
            basis=self.basis,
            free_mask_L=self.free_mask_L,
            template_seq_pad=self.template_pad,
            rng=self.rng,
            n_pool=_N_SCOUTS,
        )
        n_potts = sum(len(p) for p in pools)
        return np.concatenate([*pools, scouts]), np.concatenate(
            [np.zeros(n_potts, dtype=bool), np.ones(len(scouts), dtype=bool)]
        )

    def _incumbents(
        self, judged: _Judgement, targets: np.ndarray, lo: np.ndarray, scale: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        groups = group_by_seq(self.seqs_hist_pad[: self.T], self.L, np.flatnonzero(judged.feasible))
        rows = np.array([g[0] for g in groups], dtype=np.int64)
        mean_targets = np.array([np.mean(targets[g], axis=0) for g in groups], dtype=np.float64)
        z = (mean_targets - lo) / np.where(scale > 0.0, scale, np.inf)
        front = z[pareto_front_indices(z)] if z.shape[1] >= 2 else z[[int(np.argmin(z[:, 0]))]]
        order = np.argsort(np.min(np.max(z[:, None] - front[None], axis=-1), axis=1), kind="stable")[:_N_INCUMBENTS]
        return rows[order], mean_targets[order]

    def _score_pool(
        self,
        surr: _StepSurrogate,
        pool: np.ndarray,
        eligible: np.ndarray,
        judged: _Judgement,
        n_select: int,
        scouts: np.ndarray,
    ) -> list[int]:
        pareto = self.active_mode == "pareto"
        targets = self._pareto_objs() if pareto else self.y_tot_hist[: self.T, None]
        lo, scale, ref = compute_objective_scales(targets)
        active = np.flatnonzero(active_scale_mask(scale))
        max_scouts = max(1, n_select // 3) if (self.constraint_gps and n_select >= 2) else None

        if not np.any(judged.feasible) or (len(active) == 0 and self.constraint_gps):
            viol_ord = np.argsort(judged.violation, kind="stable")
            inc_rows = (
                np.array([g[0] for g in group_by_seq(self.seqs_hist_pad[: self.T], self.L, viol_ord)[:8]], np.int64)
                if not np.any(judged.feasible)
                else np.empty(0, dtype=np.int64)
            )
            q_seqs = np.concatenate([self.seqs_hist_pad[inc_rows], pool]) if len(inc_rows) else pool
            picks, _ = select_batch(
                None,
                None,
                self._constraint_posterior(q_seqs),
                eligible=eligible,
                n_select=n_select,
                rng=self.rng,
                capped=scouts,
                max_capped=max_scouts,
                n_inc=len(inc_rows),
                n_draws=_N_MC_SAMPLES,
            )
            self.last_ei = None
            return picks

        rows, inc_targets = self._incumbents(judged, targets, lo, scale)
        n_inc = len(rows)
        query = self._query(np.concatenate([self.seqs_hist_pad[np.resize(rows, _N_INCUMBENTS)], pool]))
        draws = np.zeros((_N_MC_SAMPLES, targets.shape[1], len(query.seqs_pad)))
        for c, draw in surr.parts:
            vals = draw(query)[:, None]
            draws[:, slice(None) if c is None else [c]] += vals / targets.shape[1] if c is None else vals
        if len(active) == 0:
            active = np.arange(1)
        inc_draws, pool_draws = draws[:, :, :n_inc], draws[:, :, _N_INCUMBENTS:]
        shift = (inc_targets.mean(axis=0) - inc_draws.mean(axis=(0, 2)))[None, :, None]
        ref = np.maximum(ref, inc_targets.max(axis=0) + 0.1 * scale)
        denom = np.maximum(ref - lo, 1e-300)[:, None]
        inc_norm = np.moveaxis(((inc_draws + shift - lo[:, None]) / denom)[:, active], 1, 2)
        pool_norm = np.moveaxis(((pool_draws + shift - lo[:, None]) / denom)[:, active], 1, 2)
        constraints = None
        if self.constraint_gps:
            con_idx = np.concatenate([np.arange(n_inc), np.arange(_N_INCUMBENTS, len(query.seqs_pad))])
            constraints = self._constraint_posterior(query.seqs_pad[con_idx], gram=query.gram.subset(con_idx))
        picks, first = select_batch(
            pool_norm,
            inc_norm,
            constraints,
            eligible=eligible,
            n_select=n_select,
            rng=self.rng,
            n_probes=_N_HV_PROBES,
            capped=scouts,
            max_capped=max_scouts,
        )
        self.last_ei = float(np.exp(first[picks[0]])) if picks else 0.0
        return picks

    def _propose_batch(self, surr: _StepSurrogate, judged: _Judgement) -> np.ndarray:
        pool, is_scout = self._generate_candidates(surr)
        seen_local: set[bytes] = set()
        eligible = np.array(
            [
                (h := seq_key(seq, self.L)) not in seen_local
                and h not in self.tracker.by_hash
                and (seen_local.add(h) is None)
                for seq in pool
            ],
            dtype=bool,
        )
        next_seqs = np.stack([self.portfolio.anchors[s % len(self.portfolio.anchors)] for s in range(self.B)])
        if np.any(eligible):
            for s, j in enumerate(self._score_pool(surr, pool, eligible, judged, self.B, is_scout)):
                next_seqs[s] = pool[j]
        else:
            self.last_ei = 0.0
        return deduplicate_batch(next_seqs, self.tracker, self.basis, self.free_mask_L, self.rng)

    def _record_batch(
        self,
        batch: TelemetryBatch,
        rec_seqs_pad: np.ndarray,
        tot_y_rec: np.ndarray,
        disc_slots: slice,
        constraints: tuple[np.ndarray, np.ndarray] | None,
    ) -> None:
        T, n_rec = self.T, len(tot_y_rec)
        self.seqs_hist_pad[T : T + n_rec], self.y_tot_hist[T : T + n_rec] = rec_seqs_pad, tot_y_rec
        constraints_rec = None if constraints is None else (constraints[0][disc_slots], constraints[1][disc_slots])
        if constraints_rec is not None:
            self.constraint_raw_hist[T : T + n_rec], self.constraint_upper_hist[T : T + n_rec] = constraints_rec
        if self.active_mode == "structured":
            if batch.per_residue is not None:
                self.y_ch_hist[T : T + n_rec, 0] = batch.per_residue[disc_slots]
            self.objs_hist[T : T + n_rec, 0] = tot_y_rec
        elif self.active_mode == "pareto":
            agg = np.mean if self.loss_is_mean else np.sum
            fold_off = int(self.pareto_has_fold)
            if self.pareto_has_fold:
                if batch.fold_per_residue is not None:
                    self.y_ch_hist[T : T + n_rec, 0] = batch.fold_per_residue[disc_slots]
                self.objs_hist[T : T + n_rec, 0] = (
                    batch.fold_total[disc_slots]
                    if batch.fold_total is not None
                    else agg(self.y_ch_hist[T : T + n_rec, 0], axis=1)
                )
            if_tot, if_pr = batch.interface_total, batch.interface_per_residue
            if if_tot is not None or if_pr is not None:
                t2 = None if if_tot is None else (if_tot[disc_slots, None] if if_tot.ndim == 1 else if_tot[disc_slots])
                p3 = None if if_pr is None else (if_pr[disc_slots, None, :] if if_pr.ndim == 2 else if_pr[disc_slots])
                n_raw = t2.shape[1] if t2 is not None else (p3.shape[1] if p3 is not None else 0)
                n_if = min(n_raw, self.n_objs - fold_off)
                for s_k in range(n_if):
                    if p3 is not None:
                        self.y_ch_hist[T : T + n_rec, fold_off + s_k] = p3[:, s_k]
                    self.objs_hist[T : T + n_rec, fold_off + s_k] = (
                        t2[:, s_k] if t2 is not None else agg(self.y_ch_hist[T : T + n_rec, fold_off + s_k], axis=1)
                    )
        if batch.contacts is not None and self.active_mode != "scalar":
            if self.contacts_hist is None:
                self.contacts_hist = np.zeros((self.T_max, self.L, self.L), dtype=np.float32)
            self.contacts_hist[T : T + n_rec] = batch.contacts[disc_slots]
        self.key_ids_hist[T : T + n_rec] = self.cur_key_ids[disc_slots]
        T_next = T + n_rec
        eq = (self.key_ids_hist[:T_next, None] == self.key_ids_hist[T:T_next][None, :]).astype(np.float32)
        self.crn_mat_np[:T_next, T:T_next], self.crn_mat_np[T:T_next, :T_next] = eq, eq.T
        self.T = T_next
        self.tracker.record(rec_seqs_pad, tot_y_rec, constraints=constraints_rec)

    def run(
        self,
        *,
        trajectory_fn: Callable[[dict[str, Any], jax.Array], Any] | None,
        stop_fn: Callable[[dict[str, Any], jax.Array], bool] | None,
        max_wall_s: float | None,
    ) -> BOResult:
        B, L, cfg, n_steps = self.B, self.L, self.cfg, self.n_steps
        t_start, eval_time_s, bo_overhead_s = time.perf_counter(), 0.0, 0.0
        history_best: list[float] = []
        history_wall_s: list[float] = []
        trajectory: list[Any] = []
        n_steps_completed = total_evals = n_grad_steps_run = phase2_start = 0
        last_graph_step, final_tournament_done = -999, False
        last_best_y, prev_best_min, last_sigma_obs = float("inf"), float("inf"), 0.0
        with self._eval_ctx():
            final_evaluated = jax.nn.one_hot(jnp.asarray(self.cur_seqs_pad[:, :L], jnp.int32), 20, dtype=jnp.float32)

        for step in range(n_steps + 1):
            if self.in_soft_phase and self.soft_cont is not None:
                ex_np, disc_pad = self.soft_cont.build_batch(
                    step, template_pad=self.template_pad, has_seen_fn=self.tracker.has_seen, rng=self.rng
                )
                rec_seqs_pad, disc_slots, n_rec = disc_pad[None], slice(B - 1, B), 1
            else:
                ex_np = None
                rec_seqs_pad, disc_slots, n_rec = self.cur_seqs_pad, slice(0, B), B

            with self._eval_ctx():
                evaluated = (
                    jnp.asarray(ex_np, jnp.float32)
                    if ex_np is not None
                    else jax.nn.one_hot(jnp.asarray(self.cur_seqs_pad[:, :L], jnp.int32), 20, dtype=jnp.float32)
                )
                final_evaluated = evaluated
                eval_keys = (
                    self.cur_eval_keys
                    if self.eval_device is None
                    else jax.device_put(self.cur_eval_keys, self.eval_device)
                )
                te0 = time.perf_counter()
                if self.in_soft_phase:
                    pw = jnp.asarray(np.arange(B) < B - 1, jnp.float32)
                    batch: TelemetryBatch = self.evaluator(
                        evaluated, key=eval_keys, compute_grad=True, penalty_weights=pw, n_grad=B - 1
                    )
                else:
                    batch = self.evaluator(evaluated, key=eval_keys, compute_grad=False)
                eval_time_s += time.perf_counter() - te0
            total_evals += B

            tot_y = np.asarray(batch.total, dtype=np.float64)
            if tot_y.shape != (B,):
                raise ValueError(f"objective must return shape ({B},), got {tot_y.shape}")
            if not np.isfinite(tot_y).all():
                raise FloatingPointError(f"nonfinite loss at step {step}")
            constraints = self._constraints_of(batch)

            grad_b_full: np.ndarray | None = None
            if self.in_soft_phase and batch.grad is not None:
                grad_b_full = np.asarray(batch.grad, dtype=np.float32)
                if grad_b_full.shape != (B, L, 20):
                    raise ValueError(f"gradient must have shape ({B}, {L}, 20), got {grad_b_full.shape}")
                if not np.isfinite(grad_b_full).all():
                    raise FloatingPointError(f"nonfinite gradient at step {step}")
                n_grad_steps_run += 1

            if step == 0:
                self.loss_is_mean = _infer_loss_is_mean(batch, disc_slots, L)
                self.active_mode, self.n_objs, self.pareto_has_fold = _resolve_mode(self.pareto, batch)
                self.B_gen = max(self.B, self.n_objs + 1, 4)
                if self.active_mode != "scalar":
                    self._ensure_channel_buffers(self.n_objs)

            if self.T + n_rec > self.T_max:
                self._compact_history(n_rec)
            T_prev = self.T
            self._record_batch(batch, rec_seqs_pad, tot_y[disc_slots], disc_slots, constraints)
            T = self.T
            judged = self._judge()
            cur_min = float(np.min(self.y_tot_hist[:T][judged.feasible], initial=float("inf")))
            merit_min = float(np.min(judged.merit))
            y_scale_cur = max(float(compute_objective_scales(self.y_tot_hist[:T, None])[1][0]), 1e-12)
            cur_f = (
                (f := pareto_front_indices(self._merit_objs(judged)))[judged.feasible[f]]
                if self.active_mode == "pareto"
                else np.empty(0, dtype=np.int32)
            )
            improved = (np.isfinite(cur_min) and cur_min < prev_best_min - 1e-3 * y_scale_cur) or (
                self.active_mode == "pareto" and bool(np.any(cur_f >= T_prev))
            )
            if np.isfinite(cur_min):
                prev_best_min = min(prev_best_min, cur_min)
            if (
                not self.in_soft_phase
                and np.isfinite(cur_min)
                and self.last_ei is not None
                and self.last_ei <= _CONVERGE_EI
                and not improved
            ):
                self.low_ei_streak += 1
            else:
                self.low_ei_streak = 0
            history_best.append(cur_min)
            history_wall_s.append(time.perf_counter() - t_start)
            n_steps_completed = step

            wall_hit = max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s
            stop = False
            if stop_fn is not None or trajectory_fn is not None:
                metrics: dict[str, Any] = {
                    "step": step,
                    "best_loss": cur_min,
                    "mode": self.active_mode,
                    "phase": "soft" if self.in_soft_phase else "discrete",
                    "n_grad_steps": n_grad_steps_run,
                    "converged": self.low_ei_streak >= _CONVERGE_STREAK,
                    "aux": batch.aux,
                }
                if self.last_ei is not None:
                    metrics["expected_improvement"] = self.last_ei
                if constraints is not None:
                    metrics["constraint_values"] = constraints[0]
                    metrics["feasible"] = np.all(constraints[0] <= constraints[1], axis=1)
                    metrics["n_feasible"] = int(np.sum(judged.feasible))
                if self.active_mode == "pareto":
                    metrics["pareto_size"] = len(cur_f)
                    if self.n_objs == 2:
                        p_objs = self._pareto_objs()
                        lo_m, _, ref_m = compute_objective_scales(p_objs[:, :2])
                        metrics["pareto_hv"] = hypervolume_2d(
                            normalize_objectives(p_objs[cur_f, :2], lo_m, ref_m), np.ones(2)
                        )
                with self._eval_ctx():
                    metrics["loss"] = jnp.asarray(tot_y, jnp.float32)
                    stop = bool(stop_fn(metrics, evaluated)) if stop_fn is not None else False
                    if stop_fn is not None or wall_hit:
                        metrics["stopped_early"] = (stop or wall_hit) and step < n_steps
                    if trajectory_fn is not None:
                        trajectory.append(trajectory_fn(metrics, evaluated))
            if stop or wall_hit or step >= n_steps:
                break

            t_bo0 = time.perf_counter()
            if self.in_soft_phase and self.soft_cont is not None:
                pen_y = tot_y if batch.penalty is None else tot_y + batch.penalty
                keep = grad_b_full is not None and self.soft_cont.update(
                    step, pen_y[: self.soft_cont.K], grad_b_full[: self.soft_cont.K], y_disc=float(pen_y[B - 1])
                )
                if (not keep) or (step + 1 >= self.soft_steps):
                    self.in_soft_phase, phase2_start = False, step + 1
                    hb = self.soft_cont.build_handoff_batch(self.template_pad, self.tracker.has_seen, self.rng)
                    self.cur_seqs_pad = deduplicate_batch(hb, self.tracker, self.basis, self.free_mask_L, self.rng)
                    self._next_keys(True)
                else:
                    self._next_keys(False)
                bo_overhead_s += time.perf_counter() - t_bo0
                continue

            anchors = self._select_anchors(judged)
            if step == 0:
                allowed_idx = np.flatnonzero(self.basis.allowed_mask)
                pi_a = self.basis.pi0[allowed_idx].astype(np.float64)
                pi_a /= np.sum(pi_a)
                n_mut = max(2, int(0.20 * len(self.free_idx))) if len(self.free_idx) > 0 else 0
                next_seqs = mutate_seqs(anchors, B, self.free_idx, allowed_idx, pi_a, (n_mut, n_mut), self.rng)
                self.cur_seqs_pad = deduplicate_batch(next_seqs, self.tracker, self.basis, self.free_mask_L, self.rng)
                self._next_keys(False)
                bo_overhead_s += time.perf_counter() - t_bo0
                continue

            valid_np = np.zeros(self.T_max, dtype=bool)
            valid_np[:T] = True
            self.valid_mask_j = jnp.asarray(valid_np, jnp.bool_)
            self.seqs_pad_j = jnp.asarray(self.seqs_hist_pad, jnp.int32)
            self.crn_j = jnp.asarray(self.crn_mat_np, jnp.float32)
            self.d2_global_j, self.k1_global_j, self.d2_table_j = compute_d2_tables(
                self.seqs_pad_j, self.phi1_j, self.dist_aa_j, self.free_mask_j, self.valid_mask_j
            )
            fit_step = max(step - phase2_start, 0)
            closing = cfg.verify_final and step >= 3

            if closing and self.n_constraints and step == n_steps - 1:
                self._fit_constraints(fit_step)
                self.checked = self._pick_leader()
                self.cur_seqs_pad = np.repeat(self.checked[None], B, axis=0)
                self._next_keys(False)
                bo_overhead_s += time.perf_counter() - t_bo0
                continue

            use_c = self.contacts_hist is not None
            c_bar, gamma_c = (
                _compute_elite_contacts(self.contacts_hist, judged.merit, T, min_elites=B)
                if self.contacts_hist is not None
                else (None, 0.0)
            )
            if self.layout is None or (
                use_c
                and ((step - last_graph_step) >= _GRAPH_REBUILD_EVERY or merit_min < last_best_y - 0.08 * y_scale_cur)
            ):
                D_adj = 2 * _D_MAX
                self.layout = build_contact_graph_and_layout(
                    c_bar if use_c else None,
                    L=L,
                    L_pad=self.L_pad,
                    free_mask=self.free_mask_pad,
                    d_max=_D_MAX,
                    gamma_c_sq=gamma_c * gamma_c,
                    D_adj=D_adj,
                    C_max=D_adj + 1,
                )
                self.layout_j = (
                    jnp.asarray(self.layout.adj_idx, jnp.int32),
                    jnp.asarray(self.layout.adj_mask, jnp.bool_),
                    jnp.asarray(self.layout.color_sites, jnp.int32),
                    jnp.asarray(self.layout.color_mask, jnp.bool_),
                )
                last_graph_step, last_best_y = step, merit_min

            pareto_scales = (
                compute_objective_scales(self._pareto_objs())[1] if self.active_mode == "pareto" else np.ones(1)
            )
            pareto_raw_w = (
                sample_pareto_slot_weights(
                    self.B_gen, self.rng, scales=pareto_scales, step=step, has_fold=self.pareto_has_fold
                )
                if self.active_mode == "pareto"
                else None
            )
            surr = self._fit_surrogate(pareto_raw_w, fit_step)
            self._fit_constraints(fit_step)
            loss_scale = pareto_raw_w @ pareto_scales if pareto_raw_w is not None else np.full(self.B_gen, y_scale_cur)
            self._steer_to_feasible(
                surr,
                np.stack([anchors[s % len(anchors)] for s in range(self.B_gen)]),
                np.where(loss_scale > 0.0, loss_scale, 1.0),
                pareto_scales,
                bool(np.any(judged.feasible)),
            )
            last_sigma_obs = surr.sigma_obs_tot

            tourn_step = n_steps - (2 if self.n_constraints else 1)
            if closing and self._is_noisy(last_sigma_obs, y_scale_cur) and step == tourn_step:
                self.cur_seqs_pad = self.tracker.build_final_tournament(B, self.basis.dist_aa, self.free_mask_L)
                self.jax_key, k_fin = jax.random.split(self.jax_key)
                self.cur_eval_keys = jnp.broadcast_to(k_fin[None], (B, *k_fin.shape))
                self.cur_key_ids = np.full(B, self.next_key_id, dtype=np.int32)
                self.next_key_id += 1
                final_tournament_done = True
                bo_overhead_s += time.perf_counter() - t_bo0
                continue

            self.cur_seqs_pad = self._propose_batch(surr, judged)
            self._next_keys(True)
            bo_overhead_s += time.perf_counter() - t_bo0

        judged = self._judge()
        if self.checked is not None:
            best_tokens, best_loss = self.checked[:L].copy(), self.tracker.mean_loss(self.checked)
        elif final_tournament_done and not self.n_constraints:
            best_tokens, best_loss = self.tracker.select_final_winner(
                self.cur_seqs_pad, self.y_tot_hist[self.T - B : self.T], last_sigma_obs
            )
        else:
            best_loss, best_pad = self.tracker.best_raw()
            best_tokens = best_pad[:L].copy()

        pareto_front: tuple[ParetoPoint, ...] = ()
        if self.active_mode == "pareto" and self.T > 0:
            ff, ff_objs, ff_tots, ff_feas = self._front_aggregated(judged)
            order = np.argsort(np.mean(ff_objs[:, int(self.pareto_has_fold) : self.n_objs], axis=1))
            pareto_front = tuple(
                ParetoPoint(
                    tokens=self.seqs_hist_pad[int(i), :L].copy(),
                    objectives=tuple(float(v) for v in obj_row),
                    total=float(tot_val),
                    eval_idx=int(i),
                    feasible=bool(is_feas),
                    constraint_values=self.tracker.constraint_values(self.seqs_hist_pad[int(i)]),
                )
                for i, obj_row, tot_val, is_feas in zip(
                    ff[order], ff_objs[order], ff_tots[order], ff_feas[order], strict=True
                )
            )

        with self._eval_ctx():
            best_one_hot = jax.nn.one_hot(jnp.asarray(best_tokens, jnp.int32), 20, dtype=jnp.float32)

        return BOResult(
            best_one_hot=best_one_hot,
            best_tokens=best_tokens,
            best_sequence="".join(AMINO_ACIDS[int(i)] for i in best_tokens),
            best_loss=float(best_loss),
            final_batch=final_evaluated,
            history_best=tuple(history_best),
            history_wall_s=tuple(history_wall_s),
            eval_time_s=eval_time_s,
            bo_overhead_s=bo_overhead_s,
            n_steps_completed=n_steps_completed,
            n_evals=total_evals,
            mode=self.active_mode,
            trajectory=tuple(trajectory),
            pareto_front=pareto_front,
            feasible=self.tracker.violation(best_tokens) == 0.0,
            constraint_values=self.tracker.constraint_values(best_tokens),
            constraint_upper=self.tracker.constraint_upper(best_tokens),
            constraint_names=constraint_labels(self.evaluator, self.n_constraints),
        )


def stop_on_convergence(metrics: dict[str, Any], evaluated: Any) -> bool:
    """Pass to ``bayesian_optimize(..., stop_fn=stop_on_convergence)`` to stop once the GP predicts no further gain."""
    del evaluated
    return bool(metrics.get("converged", False))


def bayesian_optimize(
    loss: Any,
    x: jax.Array | np.ndarray | None = None,
    *,
    n_steps: int,
    key: jax.Array,
    length: int | None = None,
    batch_size: int = 4,
    fixed_mask: jax.Array | np.ndarray | None = None,
    letter_mask: jax.Array | np.ndarray | None = None,
    use_gradients: bool | None = None,
    pareto: bool = True,
    config: BOConfig | None = None,
    trajectory_fn: Callable[[dict[str, Any], jax.Array], Any] | None = None,
    stop_fn: Callable[[dict[str, Any], jax.Array], bool] | None = None,
    max_wall_s: float | None = None,
) -> BOResult:
    """Optimize a discrete protein sequence via Gaussian Bayesian optimization.

    Accepts any ``StructureDesignLoss``, ``Combination``, ``BatchLoss``, or callable
    ``(x[B, L, 20], *, key) -> (values[B], aux)`` / ``TelemetryBatch``. By default
    (``use_gradients=True``), runs entropy-targeted soft-to-hard simplex continuation in Phase 1
    before handing off to discrete Potts-Gibbs + constrained qLogNEHVI BO in Phase 2; pass
    ``use_gradients=False`` (or wrap non-differentiable terms in :class:`NoGrad`) for forward-only
    evaluation.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
        raise ValueError("n_steps must be a non-negative integer")
    if max_wall_s is not None and (isinstance(max_wall_s, bool) or not np.isfinite(max_wall_s) or max_wall_s <= 0):
        raise ValueError("max_wall_s must be positive and finite, or None")

    cfg = BOConfig() if config is None else config
    if use_gradients is not None:
        cfg = replace(cfg, use_gradients=bool(use_gradients))

    # When JAX's active device is an accelerator (GPU/TPU), keep BO's small GP/Woodbury/Gibbs
    # kernels on CPU to avoid ~40s of XLA GPU compilation. When JAX is already on CPU (including
    # cuda_rt/MLX stage backends under JAX_PLATFORMS=cpu), leave jax_default_device untouched.
    outer = jax.config.jax_default_device
    active_dev = jax.devices()[0] if outer is None else outer
    if active_dev.platform != "cpu":
        eval_device: jax.Device | None = active_dev
        cpu_device: jax.Device | None = jax.devices("cpu")[0]
        bo_ctx: AbstractContextManager[Any] = jax.default_device(cpu_device)
    else:
        eval_device = cpu_device = None
        bo_ctx = nullcontext()

    with bo_ctx:
        runner = _Runner(
            loss,
            x,
            n_steps=n_steps,
            key=key,
            length=length,
            batch_size=batch_size,
            fixed_mask=fixed_mask,
            letter_mask=letter_mask,
            cfg=cfg,
            pareto=pareto,
            eval_device=eval_device,
            cpu_device=cpu_device,
        )
        return runner.run(trajectory_fn=trajectory_fn, stop_fn=stop_fn, max_wall_s=max_wall_s)
