"""Gaussian Bayesian optimization for discrete protein sequence design.

Unified architecture under one entry point (:func:`bayesian_optimize`), with optional
self-calibrating gradient conditioning and adaptive Soft-to-Hard continuation (``use_gradients=True``):

  - ``"pareto"``: Scale-invariant M-objective Pareto BO over N-channel Woodbury-Schur GPs +
    Chromatic Primal-Dual Potts-Gibbs + DenseMPNN counterfactual GP (``M = 2`` binders or
    ``M = 1 + S`` multi-state cross-species / on+off-target ``Combination`` designs).
  - ``"structured"``: 1-channel structured monomer BO (special case of the same Woodbury-Schur engine).
  - ``"scalar"``: Universal zero-telemetry warped 1-body + Matérn-5/2 GP for black-box callables.

Every mode proposes in two stages. Thompson-sampled Potts-Gibbs chains and a global scout pool generate candidates;
:func:`~mufold.design.bo.acquisition.select_batch` then picks the batch by feasibility-weighted Monte Carlo
improvement under joint posterior draws. Constraints get a GP each, on their raw metric, and are never objectives.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from mufold.alphabet import AMINO_ACIDS
from mufold.design.optimizers import validate_sequence_inputs

from .acquisition import _TAU_CON, ConstraintPosterior, leader_evsi, select_batch
from .basis import (
    AABasis,
    apply_asinh_warp,
    asinh_warp,
    build_aa_basis,
    invert_asinh_warp,
    pad_length_bucket,
    sample_matern52_rff,
)
from .gibbs import GraphLayout, build_contact_graph_and_layout, collapse_weights_to_potts, solve_potts_batch
from .grad import (
    GradFieldResult,
    SoftSimplexContinuation,
    fit_and_sample_grad_field,
    preprocess_struct_grad,
    propose_grad_step0,
)
from .mpnn import FieldPosterior, fit_and_sample_mpnn_field
from .portfolio import (
    IncumbentTracker,
    ParetoPoint,
    Portfolio,
    build_scout_pool,
    compute_objective_scales,
    constrained_merit,
    constraint_scales,
    deduplicate_batch,
    hypervolume_2d,
    norm_chem_dist,
    normalize_objectives,
    pareto_front_indices,
    sample_pareto_slot_weights,
    seq_hash_pair,
    utopia_distance,
)
from .scalar_gp import (
    SCALAR_THETA_INIT,
    GramBlocks,
    ScalarGPPosterior,
    draw_scalar_gp,
    fit_and_sample_scalar_gp,
    matern52,
    scalar_gp_joint,
    unpack_scalar_theta,
)
from .telemetry import (
    _STRUCT_ADAPTERS,
    ObjectiveStructure,
    TelemetryBatch,
    adapt_objective,
    constraint_labels,
    infer_design_length,
    infer_objective_structure,
)
from .woodbury import (
    SFP_THETA_INIT,
    build_phi_base,
    channel_totals,
    compute_d2_tables,
    compute_g0_base,
    fit_sfp_lml_analytical,
    local_mean_proj,
    local_prior_proj,
    unpack_sfp_theta,
    woodbury_posterior_and_matheron,
)

__all__ = ["BOConfig", "BOResult", "bayesian_optimize"]

_N_INCUMBENTS = 48  # incumbents nearest the front, which improvement is measured against
_N_WAVES = 3  # Potts-Gibbs waves per step; each pairs the posterior draws with another basin
_MC_FEATURES = 256

# Internal surrogate & solver defaults (derived sizes like D_adj=2*_D_MAX, C_max=D_adj+1 are computed from these).
_D_MAX = 8
_R_EPISTASIS = 4
_ASINH_KAPPA = 1.5
_LML_STEPS = 12
_LML_INIT_STEPS = 20
_FIT_EVERY = 2
_GRAPH_REBUILD_EVERY = 4
_MAX_MISMATCH_MULT = 2.5
_HET_STRENGTH = 0.65
_N_RFF = 64
_N_RESTARTS = 4
_N_GIBBS_SWEEPS = 5
_N_MC_SAMPLES = 64
_N_SCOUTS = 512
_N_HV_PROBES = 512
_CONSTRAINT_STRENGTH = 2.0
_ENABLE_LAYER2_VERIFY = True
_USE_MPNN_FIELD = True


def _infer_loss_is_mean(batch: TelemetryBatch, disc_slots: slice, L: int) -> bool:
    """Infer whether per-residue losses are averaged (True) or summed (False) into channel/total losses."""
    if L <= 1:
        return True
    for tot_arr, pr_arr in (
        (batch.fold_total, batch.fold_per_residue),
        (batch.interface_total, batch.interface_per_residue),
        (batch.total, batch.per_residue),
    ):
        if tot_arr is None or pr_arr is None:
            continue
        t = np.asarray(tot_arr[disc_slots], dtype=np.float64)
        p = np.asarray(pr_arr[disc_slots], dtype=np.float64)
        err_mean = float(np.mean(np.abs(t - np.mean(p, axis=1))))
        err_sum = float(np.mean(np.abs(t - np.sum(p, axis=1))))
        mag = max(float(np.mean(np.abs(t))), float(np.mean(np.abs(np.sum(p, axis=1)))), 1e-12)
        if min(err_mean, err_sum) < 0.1 * mag and abs(err_sum - err_mean) > 1e-6 * mag:
            return err_mean <= err_sum
    return True


def _antithetic_normals(rng: np.random.Generator, shape: tuple[int, ...], *, dtype: Any = np.float64) -> np.ndarray:
    """Draw standard normals paired antithetically along axis 0 to reduce Monte Carlo variance."""
    n = shape[0]
    if n <= 1:
        return rng.standard_normal(shape).astype(dtype)
    half = n // 2
    z_half = rng.standard_normal((half, *shape[1:])).astype(dtype)
    parts = [z_half, -z_half]
    if n % 2:
        parts.append(rng.standard_normal((1, *shape[1:])).astype(dtype))
    return np.concatenate(parts, axis=0)


def _is_rounding(part: np.ndarray, whole: np.ndarray) -> bool:
    """Whether ``part`` of ``whole`` differs between designs (rows) by no more than float32 arithmetic or a trifle."""
    spread = float(np.subtract(*np.percentile(whole, [75, 25])))
    rounding = 4.0 * float(np.finfo(np.float32).eps) * max(float(np.max(np.abs(part))), float(np.max(np.abs(whole))))
    return float(np.max(np.ptp(part, axis=0))) <= max(1e-4 * spread, rounding)


@dataclass(frozen=True)
class BOConfig:
    """Configuration for Gaussian Bayesian sequence optimization."""

    pareto_select: Literal["total", "knee"] = "total"
    use_gradients: bool = False
    grad_every: int | None = None
    soft_max_frac: float = 0.45  # longest share of steps that the adaptive soft gradient phase may take
    verify_final: bool = True  # run noise-robust re-verification & final check/tournament
    T_max: int = 384

    def __post_init__(self) -> None:
        if self.pareto_select not in ("total", "knee"):
            raise ValueError("pareto_select must be 'total' or 'knee'")
        if not isinstance(self.use_gradients, bool):
            raise ValueError("use_gradients must be a boolean")
        if self.grad_every is not None and (
            not isinstance(self.grad_every, int) or isinstance(self.grad_every, bool) or self.grad_every < 1
        ):
            raise ValueError("grad_every must be a positive integer or None")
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
    """Result of Gaussian Bayesian sequence optimization.

    With constraints, the best design is the best feasible one, or the least violating one while none is feasible.
    ``best_loss`` then covers the objectives alone, and ``history_best`` is infinite until a design is feasible.
    ``constraint_values`` are raw metrics to compare with ``constraint_upper``, in the order of ``constraint_names``.
    A constrained run spends its last step on ``batch_size`` fresh evaluations of one design. That design is the result,
    and ``feasible`` says whether its mean evaluation met every bound. ``pareto_front`` points, and the result of a run
    that stops early or has ``verify_final`` off, may rest on a single evaluation.
    """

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


@dataclass
class _SurrogateState:
    thetas_ch: list[jax.Array] = field(default_factory=list)
    thetas_extra_ch: list[jax.Array] = field(default_factory=list)
    thetas_constraint: list[jax.Array] = field(default_factory=list)
    theta_scalar: jax.Array = field(default_factory=lambda: SCALAR_THETA_INIT)

    def ensure_channels(self, n_channels: int) -> None:
        while len(self.thetas_ch) < n_channels:
            self.thetas_ch.append(SFP_THETA_INIT)
        while len(self.thetas_extra_ch) < n_channels:
            self.thetas_extra_ch.append(SCALAR_THETA_INIT)


@dataclass
class _StepSurrogate:
    h_all: jax.Array
    j_adj_all: jax.Array
    alpha_g_all: jax.Array
    inv_ell2_all: jax.Array
    rff_w_all: jax.Array
    rff_b_all: jax.Array
    rff_c_all: jax.Array
    pred_tot_raw_tr: np.ndarray
    pred_std_raw_tr: np.ndarray
    sigma_obs_tot: float
    h_ch_mean: list[np.ndarray] = field(default_factory=list)
    # Draws [S, N] of each additive part at a query, with the objective it belongs to (None: shared by all of them).
    parts: list[tuple[int | None, Callable[[_Query], np.ndarray]]] = field(default_factory=list)
    # Constraint-only 1-body delta and count of trailing global constraint terms (for SCBO wave bracketing).
    h_con: jax.Array | None = None
    n_con_terms: int = 0


@dataclass(frozen=True)
class _Query:
    """Sequences to predict, with their features relative to the training history."""

    seqs_pad: np.ndarray  # int32[N, L_pad]
    U: np.ndarray  # [N, D] flattened free-site features
    gram: GramBlocks
    Phi: jax.Array | None  # [L_pad, N, p] star features, when a structured channel needs them


@dataclass(frozen=True)
class _Judgement:
    """Feasibility of the history rows, over every evaluation of each design."""

    feasible: np.ndarray  # bool[T]
    violation: np.ndarray  # float64[T], normalized
    merit: np.ndarray  # float64[T] the total, with infeasible designs behind every feasible one


def _compute_elite_contacts(
    contacts_hist: np.ndarray, y_tot_hist: np.ndarray, T: int, max_mismatch_mult: float, min_elites: int = 4
) -> tuple[np.ndarray, float, np.ndarray]:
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
    gamma_c = float(np.clip(1.0 - num / den, 0.0, 1.0))

    diffs = np.sum((contacts_hist[:T].astype(np.float64) - c_bar[None]) ** 2, axis=(1, 2))
    worse = (y_tot_hist[:T] > float(np.max(y_el))).astype(np.float64)
    mm = np.minimum(
        1.0 + 0.5 * (gamma_c**2) * worse * np.minimum(diffs / (float(np.median(diffs)) + 1e-4), 3.0), max_mismatch_mult
    )
    return c_bar.astype(np.float32), gamma_c, mm.astype(np.float32)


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
    pi_a /= max(pi_a.sum(), 1e-12)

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

    x_val, fm_j, _ = validate_sequence_inputs(
        x, fixed_mask=fixed_mask, letter_mask=letter_mask, require_shared_fixed_mask=True
    )
    x_np = np.asarray(x_val, dtype=np.float64)
    B, L, _ = x_np.shape
    if length is not None and length != L:
        raise ValueError(f"x has length {L}, which contradicts expected length {length}")

    fixed_L = np.asarray(fm_j[0], dtype=bool).copy() if fm_j is not None else np.zeros(L, dtype=bool)
    free_mask_L, forbidden = ~fixed_L, ~basis.allowed_mask
    seqs = np.zeros((B, L), dtype=np.int32)
    for b in range(B):
        for i in range(L):
            row = x_np[b, i]
            if fixed_L[i]:
                seqs[b, i] = int(np.argmax(row))
            else:
                av = np.where(forbidden, -np.inf, row)
                if float(np.max(av)) >= 0.999 and float(np.sum(np.maximum(row, 0.0))) <= 1.001:
                    seqs[b, i] = int(np.argmax(av))
                else:
                    p_sub = np.maximum(row[allowed_idx], 0.0)
                    p_sum = float(np.sum(p_sub))
                    use_pi = p_sum <= 1e-12 or float(np.max(p_sub) - np.min(p_sub)) < 1e-4
                    seqs[b, i] = int(rng.choice(allowed_idx, p=pi_a if use_pi else p_sub / p_sum))
    init_soft_x = x_np.copy() if (np.any(free_mask_L) and float(np.max(x_np[:, free_mask_L, :])) < 0.999) else None
    return seqs, free_mask_L, init_soft_x


def _pack_global_terms(
    components: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]],
    B: int,
    L_pad: int,
    T_max: int,
    F: int,
    min_terms: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    n_pad = max(min_terms, 1) - len(components)
    if n_pad > 0:
        z_a = jnp.zeros((B, T_max), jnp.float32)
        z_e = jnp.ones((), jnp.float32)
        z_w = jnp.zeros((B, L_pad, 20, F), jnp.float32)
        z_b = jnp.zeros((B, F), jnp.float32)
        z_c = jnp.zeros((B, F), jnp.float32)
        components = [*components, *((z_a, z_e, z_w, z_b, z_c) for _ in range(n_pad))]
    return (
        jnp.stack([c[0] for c in components], axis=1),
        jnp.stack([c[1] for c in components], axis=0),
        jnp.stack([c[2] for c in components], axis=1),
        jnp.stack([c[3] for c in components], axis=1),
        jnp.stack([c[4] for c in components], axis=1),
    )


def _resolve_static_mode(
    pareto: bool, struct: ObjectiveStructure
) -> tuple[Literal["pareto", "structured", "scalar"], int, bool]:
    """Resolve ``(active_mode, n_objs, pareto_has_fold)`` statically from declared loss channels."""
    if pareto and struct.n_channels >= 2:
        return "pareto", struct.n_channels, struct.has_fold
    if struct.has_per_residue:
        return "structured", 1, struct.has_fold
    return "scalar", 1, False


def _resolve_step0_mode(
    pareto: bool, batch: TelemetryBatch
) -> tuple[Literal["pareto", "structured", "scalar"], int, bool]:
    """Dynamic fallback mode resolution for custom ``TelemetryEvaluator`` callables."""
    has_struct = (
        batch.per_residue is not None or batch.fold_per_residue is not None or batch.interface_per_residue is not None
    )
    has_fold = (batch.fold_per_residue is not None and float(np.max(np.abs(batch.fold_per_residue))) >= 1e-12) or (
        batch.fold_total is not None and float(np.max(np.abs(batch.fold_total))) >= 1e-12
    )
    has_states = batch.state_interfaces is not None and batch.state_interfaces.shape[1] >= 2
    has_iface = (
        has_states
        or (batch.interface_per_residue is not None and float(np.max(np.abs(batch.interface_per_residue))) >= 1e-12)
        or (batch.interface_total is not None and float(np.max(np.abs(batch.interface_total))) >= 1e-12)
    )
    if pareto and has_fold and has_iface:
        n_obj = (1 + batch.state_interfaces.shape[1]) if (has_states and batch.state_interfaces is not None) else 2
        return "pareto", n_obj, True
    if pareto and has_states and batch.state_interfaces is not None:
        return "pareto", batch.state_interfaces.shape[1], False
    if has_struct:
        return "structured", 1, has_fold
    return "scalar", 1, False


class _Runner:
    """Stateful engine executing one ``bayesian_optimize`` run without parameter-threading bloat."""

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
    ) -> None:
        self.cfg, self.pareto, self.n_steps = cfg, pareto, n_steps
        self.evaluator = adapt_objective(loss, with_grad=cfg.use_gradients)
        self.static_struct = infer_objective_structure(self.evaluator)

        if letter_mask is not None:
            lm_arr = np.asarray(letter_mask)
            if lm_arr.dtype != np.bool_ or lm_arr.shape != (20,) or lm_arr.all():
                raise ValueError("letter_mask must be bool[20] leaving at least one allowed letter")

        # Snapshot internal solver sizing constants (allows clean monkeypatching in fast unit tests).
        self._d_max = _D_MAX
        self._D_adj = 2 * self._d_max
        self._C_max = self._D_adj + 1
        self._n_rff = _N_RFF
        self._n_restarts = _N_RESTARTS
        self._n_gibbs_sweeps = _N_GIBBS_SWEEPS
        self._n_mc_samples = _N_MC_SAMPLES
        self._n_scouts = _N_SCOUTS
        self._n_hv_probes = _N_HV_PROBES
        self._lml_steps = _LML_STEPS
        self._lml_init_steps = _LML_INIT_STEPS
        self._use_mpnn_field = _USE_MPNN_FIELD
        self._enable_layer2_verify = _ENABLE_LAYER2_VERIFY and cfg.verify_final

        self.basis = build_aa_basis(letter_mask=letter_mask, r_epistasis=_R_EPISTASIS)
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
        self.scale_factor = 1.0 / max(self.L, 1)

        # Resolve mode statically before step 0 whenever declared channels are available.
        if self.static_struct is not None:
            self.active_mode, self.n_objs, self.pareto_has_fold = _resolve_static_mode(pareto, self.static_struct)
        else:
            self.active_mode, self.n_objs, self.pareto_has_fold = "scalar", 1, True
        # Decouple generator Thompson/Pareto slot count from evaluation batch size so B=1..3 still get full diversity.
        self.B_gen = max(self.B, self.n_objs + 1, 4)

        self.free_mask_pad = np.zeros(self.L_pad, dtype=bool)
        self.free_mask_pad[: self.L] = self.free_mask_L
        site_mask_pad = np.zeros(self.L_pad, dtype=bool)
        site_mask_pad[: self.L] = True
        self.free_idx = np.flatnonzero(self.free_mask_pad)
        self.template_pad = np.zeros(self.L_pad, dtype=np.int32)
        self.template_pad[: self.L] = init_L[0]
        self.cur_seqs_pad = np.broadcast_to(self.template_pad[None], (self.B, self.L_pad)).copy()
        self.cur_seqs_pad[:, : self.L] = init_L

        # Static JAX tensors.
        self.phi1_j = jnp.asarray(self.basis.phi1, jnp.float32)
        self.phie_j = jnp.asarray(self.basis.phie, jnp.float32)
        self.dist_aa_j = jnp.asarray(self.basis.dist_aa, jnp.float32)
        self.free_mask_j = jnp.asarray(self.free_mask_pad, jnp.bool_)
        self.site_mask_j = jnp.asarray(site_mask_pad, jnp.bool_)
        self.allowed_mask_j = jnp.asarray(self.basis.allowed_mask, jnp.bool_)
        self.site_weights_j = self.free_mask_j.astype(jnp.float32)

        # History buffers (strictly capped at T_max via elite + recent compaction).
        n_buf_ch = max(self.n_objs, 2)
        self.T = 0
        self.seqs_hist_pad = np.zeros((self.T_max, self.L_pad), dtype=np.int32)
        self.y_tot_hist = np.zeros(self.T_max, dtype=np.float64)
        self.y_res_hist = np.zeros((self.T_max, self.L), dtype=np.float64)
        self.y_ch_hist = [np.zeros((self.T_max, self.L), dtype=np.float64) for _ in range(n_buf_ch)]
        self.y_if_res_hist = np.zeros((self.T_max, self.L), dtype=np.float64)
        self.contacts_hist = np.zeros((self.T_max, self.L, self.L), dtype=np.float32)
        self.plddt_hist = np.ones((self.T_max, self.L), dtype=np.float32)
        self.objs_hist = np.zeros((self.T_max, n_buf_ch), dtype=np.float64)
        self.mpnn_targets_hist: np.ndarray | None = None
        self.mpnn_logp_hist: np.ndarray | None = None
        self.mpnn_w_if = 0.0
        self.grads_hist: np.ndarray | None = None
        self.has_grad_mask = np.zeros(self.T_max, dtype=bool)
        self.key_ids_hist = np.zeros(self.T_max, dtype=np.int32)
        self.crn_mat_np = np.zeros((self.T_max, self.T_max), dtype=np.float32)
        self.constraint_raw_hist = np.zeros((self.T_max, 0), dtype=np.float64)
        self.constraint_upper_hist = np.zeros((self.T_max, 0), dtype=np.float64)

        # Surrogate, portfolio, and Phase-1 continuation state.
        self.state = _SurrogateState()
        self.state.ensure_channels(n_buf_ch)
        self.portfolio = Portfolio(
            L=self.L,
            L_pad=self.L_pad,
            free_mask=self.free_mask_L,
            dist_aa=self.basis.dist_aa,
            K_max=min(3, max(self.B, 2)),
        )
        self.tracker = IncumbentTracker(L=self.L, L_pad=self.L_pad)
        self.layout: GraphLayout | None = None
        self.layout_j: tuple[jax.Array, ...] = ()
        self.d2_table_j = jnp.zeros((self.L_pad, 20, self.T_max), jnp.float32)
        self.valid_mask_j = jnp.zeros((self.T_max,), jnp.bool_)

        self.ev_supports_penalty = isinstance(self.evaluator, _STRUCT_ADAPTERS)
        self.soft_steps = (
            min(max(round(cfg.soft_max_frac * n_steps), 0), 30, max(n_steps - 3, 0))
            if (cfg.use_gradients and self.B >= 2 and n_steps >= 6 and np.any(self.free_mask_L))
            else 0
        )
        self.soft_cont: SoftSimplexContinuation | None = (
            SoftSimplexContinuation(
                init_L,
                init_soft_x,
                self.free_mask_L,
                self.basis,
                n_soft_slots=self.B - 1,
                n_soft_steps=self.soft_steps,
                rng=self.rng,
            )
            if self.soft_steps > 0
            else None
        )
        self.in_soft_phase = self.soft_cont is not None
        self.constraint_gps: list[ScalarGPPosterior] = []
        self.checked: np.ndarray | None = None  # the constrained winner, once the last step has gone to checking it
        self.next_key_id = self.B
        self.cur_key_ids = np.arange(self.B, dtype=np.int32)
        self.jax_key, k0 = jax.random.split(self.jax_key)
        self.cur_eval_keys = jax.random.split(k0, self.B)

    @property
    def n_constraints(self) -> int:
        return self.constraint_raw_hist.shape[1]

    def _constraints_of(self, batch: TelemetryBatch) -> tuple[np.ndarray, np.ndarray] | None:
        """Validated ``(raw[B, K], upper[B, K])`` of an evaluated batch."""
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

    def _objective_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo, _, ref = compute_objective_scales(self.objs_hist[: self.T, : self.n_objs])
        return lo, ref

    def _merit_objs(self, judged: _Judgement) -> np.ndarray:
        return constrained_merit(self.objs_hist[: self.T, : self.n_objs], judged.violation)

    def _sync_pareto(self, judged: _Judgement, step: int) -> list[tuple[int, int]]:
        """Refresh the frontier and its basins; returns sequence hashes of the current front."""
        merits = self._merit_objs(judged)
        bounds = self._objective_bounds() if self.n_constraints else None
        bridge_idx: int | None = None
        if self.n_constraints and np.any(judged.feasible) and np.any(~judged.feasible) and self.portfolio.K_max >= 3:
            lo, ref = bounds if bounds is not None else self._objective_bounds()
            rep_rows, rep_objs, _, rep_feas, rep_viol = self._aggregated_history(judged)
            if np.any(rep_feas) and np.any(~rep_feas):
                norm = normalize_objectives(rep_objs, lo, ref)
                scores = np.max(norm, axis=1) + 0.05 * np.mean(norm, axis=1)
                best_f = float(np.min(scores[rep_feas]))
                inf = np.flatnonzero(~rep_feas)
                better_inf = inf[scores[inf] < best_f - 0.05]
                if len(better_inf):
                    # Prefer a strong infeasible basin with moderate violation over an extreme violator.
                    bridge_local = int(better_inf[int(np.argmin(scores[better_inf] + 0.25 * rep_viol[better_inf]))])
                    bridge_idx = int(rep_rows[bridge_local])
        front, _, _ = self.portfolio.sync_pareto_from_history(
            self.seqs_hist_pad[: self.T],
            merits,
            step,
            bounds=bounds,
            bridge_idx=bridge_idx,
        )
        return [seq_hash_pair(self.seqs_hist_pad[int(i)], self.L) for i in front]

    def _aggregated_history(
        self, judged: _Judgement
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Group history rows by unique sequence: ``(rep_rows, mean_objs, mean_totals, feasible, violation)``."""
        by_hash: dict[tuple[int, int], list[int]] = {}
        for t in range(self.T):
            by_hash.setdefault(seq_hash_pair(self.seqs_hist_pad[t], self.L), []).append(t)
        rep_rows = np.array([idxs[0] for idxs in by_hash.values()], dtype=np.int32)
        mean_objs = np.array(
            [np.mean(self.objs_hist[idxs, : self.n_objs], axis=0) for idxs in by_hash.values()], dtype=np.float64
        )
        mean_totals = np.array([float(np.mean(self.y_tot_hist[idxs])) for idxs in by_hash.values()], dtype=np.float64)
        feas = judged.feasible[rep_rows]
        viol = judged.violation[rep_rows]
        return rep_rows, mean_objs, mean_totals, feas, viol

    def _front_aggregated(self, judged: _Judgement) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Non-dominated unique designs: ``(rep_rows, mean_objs, mean_totals, feasible)``."""
        rep_rows, mean_objs, mean_totals, feas, viol = self._aggregated_history(judged)
        if not np.any(feas):
            pick = pareto_front_indices(np.column_stack([mean_objs, viol]))
        else:
            ok = np.flatnonzero(feas)
            pick = ok[pareto_front_indices(mean_objs[ok])]
        return rep_rows[pick], mean_objs[pick], mean_totals[pick], feas[pick]

    def _knee_pos(self, mean_objs: np.ndarray) -> int:
        return int(np.argmin(utopia_distance(mean_objs, *self._objective_bounds())))

    def _is_noisy(self, sigma_obs: float, y_scale: float, *, thresh: float = 0.05) -> tuple[bool, bool]:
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
        return obj_noisy, con_noisy

    def _posterior_feasibility(self, seqs_pad: np.ndarray) -> np.ndarray:
        """Posterior probability ``P(all latent constraints <= upper | D)`` for each row of ``seqs_pad``."""
        cp = self._constraint_posterior(seqs_pad)
        if cp is None:
            return np.ones(len(seqs_pad), dtype=np.float64)
        return np.exp(cp.log_met(include_noise=False).sum(axis=0))

    def _pick_leader(self, judged: _Judgement, *, prefer_repeated: bool = True) -> np.ndarray:
        if self.cfg.pareto_select == "knee" and self.active_mode == "pareto" and np.any(judged.feasible):
            rows, objs, _, _ = self._front_aggregated(judged)
            if self.constraint_gps and len(rows) > 1:
                p_feas = self._posterior_feasibility(self.seqs_hist_pad[rows])
                for thresh in (0.70, 0.50):
                    ok = np.flatnonzero(p_feas >= thresh)
                    if len(ok):
                        return self.seqs_hist_pad[int(rows[ok[self._knee_pos(objs[ok])]])].copy()
                return self.seqs_hist_pad[int(rows[int(np.argmax(p_feas))])].copy()
            return self.seqs_hist_pad[int(rows[self._knee_pos(objs)])].copy()
        if self.constraint_gps and self.tracker.by_hash:
            # Chance-constrained leader selection: use the calibrated GP posterior P(latent constraints <= upper | D)
            # to avoid the winner's curse of picking lucky 1-draw boundary flukes, while reducing to exact raw
            # feasibility when observation noise is zero.
            feas_infos = sorted(
                (v for v in self.tracker.by_hash.values() if self.tracker._violation(v) == 0.0),
                key=self.tracker._score,
            )[:32]
            if feas_infos:
                seqs = np.stack([v["seq"] for v in feas_infos], axis=0)
                p_feas = self._posterior_feasibility(seqs)
                for thresh in (0.70, 0.50):
                    ok = np.flatnonzero(p_feas >= thresh)
                    if len(ok):
                        return feas_infos[int(ok[0])]["seq"].copy()
                return feas_infos[int(np.argmax(p_feas))]["seq"].copy()
            infeas_infos = sorted(self.tracker.by_hash.values(), key=self.tracker._raw_rank)[:32]
            seqs = np.stack([v["seq"] for v in infeas_infos], axis=0)
            p_feas = self._posterior_feasibility(seqs)
            if float(np.max(p_feas)) > 1e-6:
                return infeas_infos[int(np.argmax(p_feas))]["seq"].copy()
            return infeas_infos[0]["seq"].copy()
        return self.tracker.leader(prefer_repeated=prefer_repeated)

    def _leader_voi(
        self,
        surr: _StepSurrogate,
        targets: np.ndarray,
        lo: np.ndarray,
        ref: np.ndarray,
        active: np.ndarray,
    ) -> tuple[float, np.ndarray | None]:
        """Compute 1-step EVSI of re-evaluating the current leader ``x*`` in the same ``[0, 1]^M`` units as qLogNEI."""
        feas = sorted(
            ((h, v) for h, v in self.tracker.by_hash.items() if self.tracker._violation(v) == 0.0),
            key=lambda kv: self.tracker._score(kv[1]),
        )[:16]
        if len(feas) < 2:
            return 0.0, None
        m_act = max(len(active), 1)
        denom = np.maximum(ref - lo, 1e-300)
        tot_lo, _, tot_ref = compute_objective_scales(self.y_tot_hist[: self.T, None])
        tot_denom = max(float(tot_ref[0] - tot_lo[0]), 1e-12)

        def _utility(info: dict[str, Any]) -> float:
            if self.active_mode == "pareto" and self.cfg.pareto_select == "knee":
                idxs = [i for i in info["indices"] if i < len(targets)]
                if idxs:
                    z = (np.mean(targets[idxs], axis=0) - lo) / denom
                    return float(np.prod(np.maximum(1.0 - z[active], 0.0)))
            z_tot = (self.tracker._score(info) - float(tot_lo[0])) / tot_denom
            return float(max(1.0 - z_tot, 0.0) ** m_act)

        seqs = np.stack([v["seq"] for _, v in feas], axis=0)
        utils = np.array([_utility(v) for _, v in feas], dtype=np.float64)
        cp = self._constraint_posterior(seqs) if self.constraint_gps else None
        p_feas = np.exp(cp.log_met(include_noise=False).sum(axis=0)) if cp is not None else np.ones(len(feas))

        # Compare the utility leader against the highest expected-feasible-utility alternative.
        top_i = int(np.argmax(utils))
        top_info = feas[top_i][1]
        u_star = float(utils[top_i])
        alt_mask = np.arange(len(feas)) != top_i
        u_alt = float(np.max(p_feas[alt_mask] * utils[alt_mask]))
        alt_scores = [self.tracker._score(feas[i][1]) for i in range(len(feas)) if i != top_i]

        con_kw: dict[str, Any] = {}
        if cp is not None:
            con_kw = {
                "con_mean": cp.mean[:, top_i],
                "con_var": np.diagonal(cp.cov, axis1=1, axis2=2)[:, top_i],
                "con_noise_var": cp.noise_var,
                "con_upper": cp.upper,
            }

        idxs = [i for i in top_info["indices"] if i < len(surr.pred_std_raw_tr)]
        sig_top = float(np.mean(surr.pred_std_raw_tr[idxs])) if idxs else 0.0
        obj_gap = (min(alt_scores) - self.tracker._score(top_info)) / tot_denom
        z_star = (self.tracker._score(top_info) - float(tot_lo[0])) / tot_denom
        jac = float(m_act * (max(1.0 - z_star, 0.1) ** (m_act - 1)))
        evsi = leader_evsi(
            u_star,
            u_alt,
            **con_kw,
            obj_gap=obj_gap,
            obj_post_var=(sig_top / tot_denom) ** 2,
            obj_noise_var=(surr.sigma_obs_tot / tot_denom) ** 2,
            obj_scale_jac=jac,
        )
        return evsi, top_info["seq"].copy()

    def _compact_history(self, n_rec: int) -> None:
        """Keep top elites (plus Pareto frontier) and most recent rows within the ``T_max`` cap."""
        keep_cap = max(self.T_max - n_rec, 1)
        if keep_cap >= self.T:
            return
        judged = self._judge()
        keep_set: set[int] = {int(np.argmin(judged.merit))}
        if self.active_mode == "pareto":
            front = pareto_front_indices(self._merit_objs(judged))
            for idx in front[: max(keep_cap // 2, 1)]:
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

        def _shrink(arr: np.ndarray, fill: float = 0.0) -> None:
            arr[:K] = arr[keep]
            arr[K:] = fill

        _shrink(self.seqs_hist_pad, 0)
        _shrink(self.y_tot_hist, 0.0)
        _shrink(self.y_res_hist, 0.0)
        for yc in self.y_ch_hist:
            _shrink(yc, 0.0)
        _shrink(self.y_if_res_hist, 0.0)
        _shrink(self.contacts_hist, 0.0)
        _shrink(self.plddt_hist, 1.0)
        _shrink(self.objs_hist, 0.0)
        _shrink(self.constraint_raw_hist, 0.0)
        _shrink(self.constraint_upper_hist, 0.0)
        if self.mpnn_targets_hist is not None:
            _shrink(self.mpnn_targets_hist, 0.0)
        if self.mpnn_logp_hist is not None:
            _shrink(self.mpnn_logp_hist, 0.0)
        if self.grads_hist is not None:
            _shrink(self.grads_hist, 0.0)
        _shrink(self.has_grad_mask, False)
        _shrink(self.key_ids_hist, 0)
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

    def _run_potts(
        self,
        surr: _StepSurrogate,
        slot_idx: jax.Array,
        anchors: jax.Array,
        rhos: jax.Array,
        *,
        all_restarts: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        n_req = int(slot_idx.shape[0])
        if n_req < self.B_gen:
            pad = self.B_gen - n_req
            slot_idx = jnp.concatenate([slot_idx, jnp.repeat(slot_idx[:1], pad, axis=0)], axis=0)
            anchors = jnp.concatenate([anchors, jnp.repeat(anchors[:1], pad, axis=0)], axis=0)
            rhos = jnp.concatenate([rhos, jnp.repeat(rhos[:1], pad, axis=0)], axis=0)
        self.jax_key, k_g = jax.random.split(self.jax_key)
        out_s, out_e = solve_potts_batch(
            anchors,
            surr.h_all[slot_idx],
            surr.j_adj_all[slot_idx],
            self.d2_table_j,
            surr.alpha_g_all[slot_idx],
            surr.inv_ell2_all,
            surr.rff_w_all[slot_idx],
            surr.rff_b_all[slot_idx],
            surr.rff_c_all[slot_idx],
            *self.layout_j,
            self.dist_aa_j,
            self.site_weights_j,
            self.free_mask_j,
            self.allowed_mask_j,
            self.valid_mask_j,
            rhos,
            k_g,
            n_restarts=self._n_restarts,
            n_sweeps=self._n_gibbs_sweeps,
            all_restarts=all_restarts,
        )
        return out_s[:n_req], out_e[:n_req]

    def _sample_channel(
        self,
        theta: jax.Array,
        Phi_base_j: jax.Array,
        G0_unit_j: jax.Array,
        R_c_np: np.ndarray,
        d2_global_j: jax.Array,
        d2_global_np: np.ndarray,
        crn_j: jax.Array,
        mm_j: jax.Array,
        mm_valid: np.ndarray,
        U_tr_f: np.ndarray,
        nb_j: jax.Array,
        nbw_j: jax.Array,
        energy_scale: float,
        site_het_j: jax.Array | None,
        het_pad: np.ndarray | None,
        site_mask_j: jax.Array | None = None,
        n_active_sites: int | None = None,
    ) -> dict[str, Any]:
        assert self.layout is not None
        r1, re, d_max = self.basis.r1, self.basis.re, self._d_max
        B_gen = self.B_gen
        sm_j = self.site_mask_j if site_mask_j is None else site_mask_j
        n_act = self.L if n_active_sites is None else max(int(n_active_sites), 1)
        p_dim, B_m, L_free = r1 + d_max * re + d_max * re * re, max(B_gen - 1, 1), max(len(self.free_idx), 1)
        s1, s_ctx, s2, s_g, ell_g, s_loc, s_gind, s_gkey = (float(v) for v in unpack_sfp_theta(theta))
        cs_j = jnp.concatenate(
            [
                jnp.full((r1,), s1, jnp.float32),
                jnp.full((d_max * re,), s_ctx, jnp.float32),
                jnp.full((d_max * re * re,), s2, jnp.float32),
            ]
        )

        # The generator's draws come first, each with its own random features; the scorer's share one richer set
        # and are paired antithetically for lower Monte Carlo variance.
        n_mc = self._n_mc_samples
        w_gen = self.rng.standard_normal((B_m, self.L_pad, p_dim), dtype=np.float32)
        w_mc = _antithetic_normals(self.rng, (n_mc, self.L_pad, p_dim), dtype=np.float32)
        w_prior_np = np.concatenate([w_gen, w_mc], axis=0)
        w_prior_np[:, ~self.free_mask_pad, :] = 0.0
        w_prior_j = jnp.asarray(w_prior_np)
        y_loc_np = np.asarray(local_prior_proj(Phi_base_j, w_prior_j, cs_j), dtype=np.float32)[:, : self.L, : self.T]

        Y0 = np.zeros((B_m + n_mc, self.L_pad, self.T_max), dtype=np.float32)
        rff_W = np.zeros((B_gen, self.L_pad, 20, self._n_rff), dtype=np.float32)
        rff_b = np.zeros((B_gen, self._n_rff), dtype=np.float32)
        rff_c = np.zeros((B_gen, self._n_rff), dtype=np.float32)
        crn_sub = self.crn_mat_np[: self.T, : self.T].astype(np.float64)
        L_Rg = np.linalg.cholesky((s_gind**2) * np.eye(self.T) + (s_gkey**2) * crn_sub + 1e-8 * np.eye(self.T))
        het_sqrt = np.ones((self.L, 1), dtype=np.float32) if het_pad is None else np.sqrt(het_pad[: self.L])[:, None]

        n_free = len(self.free_idx)
        for m in range(B_m):
            if self._n_rff > 0 and n_free * r1 > 0:
                W_rff, b_rff = sample_matern52_rff(self.rng, n_free * r1, self._n_rff, ell_g * np.sqrt(n_free))
                W_full = np.zeros((self.L_pad, r1, self._n_rff), dtype=np.float32)
                W_full[self.free_idx] = W_rff.reshape(n_free, r1, self._n_rff)
                c_rff = (s_g * np.sqrt(2.0 / self._n_rff) * self.rng.standard_normal(self._n_rff)).astype(np.float32)
                phase = np.einsum("tlr,lrf->tf", U_tr_f, W_full[self.free_idx]) + b_rff[None, :]
                g0_tr = (np.cos(phase) @ c_rff).astype(np.float32)
                if m + 1 < B_gen:
                    rff_W[m + 1] = np.einsum("ar,lrf->laf", self.basis.phi1, W_full)
                    rff_b[m + 1], rff_c[m + 1] = b_rff, c_rff * float(n_act * energy_scale)
            else:
                g0_tr = np.zeros(self.T, dtype=np.float32)
            eps_loc = (
                self.rng.standard_normal((self.L, self.T)) * (s_loc * het_sqrt * np.sqrt(mm_valid)[None])
            ).astype(np.float32)
            eps_g = (L_Rg @ self.rng.standard_normal(self.T)).astype(np.float32)
            Y0[m, : self.L, : self.T] = y_loc_np[m] + g0_tr[None] + eps_loc + eps_g[None]

        mc_W, mc_b = sample_matern52_rff(self.rng, max(L_free * r1, 1), _MC_FEATURES, ell_g * np.sqrt(L_free))
        mc_coef = s_g * np.sqrt(2.0 / _MC_FEATURES) * _antithetic_normals(self.rng, (n_mc, _MC_FEATURES)).T

        def prior_global(U: np.ndarray) -> np.ndarray:
            return (np.cos(U @ mc_W + mc_b) @ mc_coef).T if U.shape[1] else np.zeros((n_mc, len(U)))

        mc_eps = _antithetic_normals(self.rng, (n_mc, self.L, self.T), dtype=np.float32)
        mc_eps *= (s_loc * het_sqrt * np.sqrt(mm_valid)[None]).astype(np.float32)
        mc_shared = prior_global(U_tr_f.reshape(self.T, -1)) + _antithetic_normals(self.rng, (n_mc, self.T)) @ L_Rg.T
        Y0[B_m:, : self.L, : self.T] = y_loc_np[B_m:] + mc_shared[:, None] + mc_eps

        R_rhs = np.zeros_like(Y0)
        R_rhs[:, : self.L, : self.T] = R_c_np[None, : self.L, : self.T] - Y0[:, : self.L, : self.T]
        w_mean, ag_mean, w_samp, ag_samp = woodbury_posterior_and_matheron(
            theta,
            Phi_base_j,
            G0_unit_j,
            jnp.asarray(R_c_np, jnp.float32),
            d2_global_j,
            crn_j,
            mm_j,
            self.valid_mask_j,
            sm_j,
            jnp.asarray(R_rhs),
            w_prior_j,
            r1=r1,
            d_max=d_max,
            re=re,
            site_het=site_het_j,
        )
        mc_w, mc_ag = w_samp[B_m:], np.asarray(ag_samp[B_m:], dtype=np.float64)[:, : self.T]

        def draw_totals(q: _Query, mu_site: np.ndarray, q50: float, scale: float) -> np.ndarray:
            """Pathwise draws ``[S, N]`` of the channel's sum over sites."""
            assert q.Phi is not None
            shared = mc_ag @ matern52(q.gram.d2_qt / ell_g**2).T + prior_global(q.U)
            site_mean = np.zeros(self.L_pad, dtype=np.float32)
            site_mean[: self.L] = mu_site
            totals = channel_totals(
                q.Phi,
                mc_w,
                cs_j,
                jnp.asarray(shared, jnp.float32),
                jnp.asarray(site_mean),
                sm_j,
                jnp.asarray(q50, jnp.float32),
                jnp.asarray(scale, jnp.float32),
                jnp.asarray(_ASINH_KAPPA, jnp.float32),
            )
            return np.asarray(totals, dtype=np.float64)

        w_all = jnp.concatenate([w_mean[None], w_samp[: max(B_gen - 1, 0)]], axis=0) if B_gen > 1 else w_mean[None]
        ag_cat = (
            jnp.concatenate([ag_mean[None], ag_samp[: max(B_gen - 1, 0)]], axis=0) if B_gen > 1 else ag_mean[None]
        )
        H_j, J_j = collapse_weights_to_potts(
            w_all,
            cs_j,
            self.phi1_j,
            self.phie_j,
            nb_j,
            nbw_j,
            jnp.asarray(self.layout.dir_to_adj_fwd, jnp.int32),
            jnp.asarray(self.layout.dir_to_adj_rev, jnp.int32),
            sm_j,
            jnp.asarray(energy_scale, jnp.float32),
            r1=r1,
            d_max=d_max,
            re=re,
            D_adj=self._D_adj,
        )
        K_tt = matern52(d2_global_np / max(ell_g, 1e-4) ** 2)
        return {
            "H": H_j,
            "J": J_j,
            "ag_all": ag_cat * float(n_act * energy_scale),
            "rff_W": rff_W,
            "rff_b": rff_b,
            "rff_c": rff_c,
            "mu_loc_tr": np.asarray(local_mean_proj(Phi_base_j, w_mean, cs_j), dtype=np.float64)[: self.L, : self.T],
            "mu_g_tr": (K_tt @ np.asarray(ag_mean, dtype=np.float32)[: self.T]).astype(np.float64),
            "K_tt": K_tt,
            "ell_g": ell_g,
            "s_loc": s_loc,
            "s_gind": s_gind,
            "s_gkey": s_gkey,
            "draw_totals": draw_totals,
        }

    def _fit_scalar(
        self,
        theta_init: jax.Array,
        y_raw: np.ndarray,
        seqs_pad_j: jax.Array,
        d2_global_j: jax.Array,
        crn_j: jax.Array,
        lml_steps: int,
        *,
        multi_start: bool = False,
    ) -> ScalarGPPosterior:
        return fit_and_sample_scalar_gp(
            theta_init=theta_init,
            seqs_pad=seqs_pad_j,
            y_raw_valid=y_raw,
            T=self.T,
            L_pad=self.L_pad,
            basis=self.basis,
            d2_global=d2_global_j,
            crn_mat=crn_j,
            free_mask=self.free_mask_j,
            valid_mask=self.valid_mask_j,
            B=self.B_gen,
            n_rff=self._n_rff,
            rng=self.rng,
            asinh_kappa=_ASINH_KAPPA,
            lml_steps=lml_steps,
            multi_start=multi_start,
        )

    def _fit_surrogate(
        self,
        seqs_pad_j: jax.Array,
        d2_global_j: jax.Array,
        d2_global_np: np.ndarray,
        crn_j: jax.Array,
        mm_valid: np.ndarray,
        y_tot_fit: np.ndarray,
        y_ch_fit: list[np.ndarray],
        y_if_valid: np.ndarray | None,
        slot_ch_w: np.ndarray | None,
        merit: np.ndarray,
        step: int,
        objs_fit: np.ndarray | None = None,
    ) -> _StepSurrogate:
        T, L, B_gen = self.T, self.L, self.B_gen
        if self.active_mode == "scalar":
            lml_s = self._lml_init_steps if step <= 2 else self._lml_steps
            gp = self._fit_scalar(
                self.state.theta_scalar,
                y_tot_fit,
                seqs_pad_j,
                d2_global_j,
                crn_j,
                lml_s,
                multi_start=(step <= 4 or step % 4 == 0),
            )
            self.state.theta_scalar = gp.theta
            gp_g = _pack_global_terms(
                [(gp.alpha_mat_slots, gp.inv_ell2, gp.rff_w_aa_slots, gp.rff_b_slots, gp.rff_coef_slots)],
                B_gen,
                self.L_pad,
                self.T_max,
                self._n_rff,
            )
            return _StepSurrogate(
                gp.H_slots,
                jnp.zeros((B_gen, self.L_pad, self._D_adj, 20, 20), jnp.float32),
                *gp_g,
                gp.pred_mean_train_raw,
                gp.pred_std_train_raw,
                gp.obs_noise_raw,
                parts=[(None, self._scalar_part(gp))],
            )

        assert self.layout is not None
        n_ch = len(y_ch_fit)
        self.state.ensure_channels(n_ch)
        mm_full = np.ones(self.T_max, dtype=np.float32)
        mm_full[:T] = mm_valid
        mm_j = jnp.asarray(mm_full, jnp.float32)

        site_het_j, het_pad = None, None
        if _HET_STRENGTH > 0.0:
            n_el = min(T, max(self.B, int(np.ceil(0.15 * T))))
            el = np.argsort(merit)[:n_el]
            plddt_el = np.mean(self.plddt_hist[el], axis=0)
            if float(np.max(plddt_el)) > 1.5:
                plddt_el = plddt_el / 100.0
            flex = 1.0 - np.clip(plddt_el, 0.0, 1.0)
            het_pad = np.ones(self.L_pad, dtype=np.float32)
            het_pad[:L] = np.clip(np.exp(_HET_STRENGTH * (flex - np.mean(flex))), 0.5, 2.5).astype(np.float32)
            site_het_j = jnp.asarray(het_pad, jnp.float32)

        nb_j, nbw_j = jnp.asarray(self.layout.neighbors, jnp.int32), jnp.asarray(self.layout.nb_weights, jnp.float32)
        Phi_base_j = build_phi_base(
            seqs_pad_j, self.phi1_j, self.phie_j, nb_j, nbw_j, self.free_mask_j, self.valid_mask_j
        )
        G0_unit_j = compute_g0_base(
            Phi_base_j, mm_j, self.valid_mask_j, self.site_mask_j, None if site_het_j is None else (1.0 / site_het_j)
        )

        agg = np.mean if self.loss_is_mean else np.sum

        U_tr_f = self.basis.phi1[self.seqs_hist_pad[:T]][:, self.free_idx, :]
        h_all = jnp.zeros((B_gen, self.L_pad, 20), jnp.float32)
        j_all = jnp.zeros((B_gen, self.L_pad, self._D_adj, 20, 20), jnp.float32)
        pred_tot, pred_var = np.zeros(T, np.float64), np.zeros(T, np.float64)
        sig_sq = 0.0
        h_ch_mean = [np.zeros((self.L_pad, 20), np.float32) for _ in range(n_ch)]
        g_parts: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]] = []
        parts: list[tuple[int | None, Callable[[_Query], np.ndarray]]] = []
        per_site = 1.0 / L if self.loss_is_mean else 1.0

        objs_cur = y_tot_fit[:, None]
        if self.active_mode == "pareto":
            objs_cur = self.objs_hist[:T, :n_ch] if objs_fit is None else objs_fit[:, :n_ch]
        for c, yc in enumerate(y_ch_fit):
            if _is_rounding(yc, objs_cur[:, c]):
                pred_tot += float(np.mean(agg(yc, axis=1)))
                continue
            w_b = jnp.ones((B_gen,), jnp.float32) if slot_ch_w is None else jnp.asarray(slot_ch_w[:, c], jnp.float32)
            # Remove static per-site baselines before asinh_warp so site-to-site offsets cannot crush within-site
            # variation, and restrict Sylvester LML/Woodbury to sites that actually vary across sequences.
            mu_site_raw = np.mean(yc, axis=0)
            yc_centered = yc - mu_site_raw[None, :]
            site_std_c = np.std(yc_centered, axis=0)
            var_sites = site_std_c > 1e-12 * max(float(np.max(site_std_c)), 1e-30)
            if not np.any(var_sites):
                var_sites = np.ones(L, dtype=bool)
            _, q50_c, scale_c = asinh_warp(yc_centered[:, var_sites].reshape(-1), kappa=_ASINH_KAPPA)
            yc_w = np.where(
                var_sites[None, :], apply_asinh_warp(yc_centered, q50_c, scale_c, _ASINH_KAPPA), 0.0
            )
            mu_site = np.mean(yc_w, axis=0)
            R_c = np.zeros((self.L_pad, self.T_max), dtype=np.float32)
            R_c[:L, :T] = (yc_w - mu_site[None]).T.astype(np.float32)
            n_var = int(np.sum(var_sites))
            if n_var == L:
                sm_c_j, g0_c_j = self.site_mask_j, G0_unit_j
            else:
                sm_c = np.zeros(self.L_pad, dtype=bool)
                sm_c[:L] = var_sites
                sm_c_j = jnp.asarray(sm_c, jnp.bool_)
                g0_c_j = compute_g0_base(
                    Phi_base_j, mm_j, self.valid_mask_j, sm_c_j, None if site_het_j is None else (1.0 / site_het_j)
                )

            if step <= 2 or step % _FIT_EVERY == 0:
                st = self.state
                st.thetas_ch[c], _ = fit_sfp_lml_analytical(
                    st.thetas_ch[c],
                    Phi_base_j,
                    g0_c_j,
                    jnp.asarray(R_c),
                    d2_global_j,
                    crn_j,
                    mm_j,
                    self.valid_mask_j,
                    sm_c_j,
                    r1=self.basis.r1,
                    d_max=self._d_max,
                    re=self.basis.re,
                    n_steps=self._lml_init_steps if step <= 2 else self._lml_steps,
                    site_het=site_het_j,
                    multi_start=(step <= 4 or step % 4 == 0),
                    n_free=len(self.free_idx),
                )

            ch = self._sample_channel(
                self.state.thetas_ch[c],
                Phi_base_j,
                g0_c_j,
                R_c,
                d2_global_j,
                d2_global_np,
                crn_j,
                mm_j,
                mm_valid,
                U_tr_f,
                nb_j,
                nbw_j,
                float(self.scale_factor * scale_c),
                site_het_j,
                het_pad,
                site_mask_j=sm_c_j,
                n_active_sites=n_var,
            )
            channel_draws = functools.partial(ch["draw_totals"], mu_site=mu_site, q50=q50_c, scale=scale_c)
            mu_raw_sum = float(np.sum(mu_site_raw))
            parts.append((c, lambda q, draw=channel_draws, base=mu_raw_sum: per_site * (draw(q) + base)))
            h_ch_mean[c] = np.asarray(ch["H"][0], dtype=np.float32)
            h_all = h_all + ch["H"] * w_b[:, None, None]
            j_all = j_all + ch["J"] * w_b[:, None, None, None, None]
            rff_cw = (
                ch["rff_c"] if slot_ch_w is None else ch["rff_c"] * np.asarray(slot_ch_w[:, c], np.float32)[:, None]
            )
            g_parts.append(
                (
                    ch["ag_all"] * w_b[:, None],
                    jnp.asarray(1.0 / (ch["ell_g"] ** 2), jnp.float32),
                    jnp.asarray(ch["rff_W"]),
                    jnp.asarray(ch["rff_b"]),
                    jnp.asarray(rff_cw),
                )
            )

            mu_w = mu_site[:, None] + ch["mu_loc_tr"] + ch["mu_g_tr"][None]
            raw_pred = mu_site_raw[:, None] + np.where(
                var_sites[:, None], invert_asinh_warp(mu_w, q50_c, scale_c, _ASINH_KAPPA), 0.0
            )
            pred_tot += agg(raw_pred, axis=0)
            frac_var = float(n_var) / max(L, 1)
            sig_c = (
                scale_c
                * float(
                    np.sqrt(
                        (frac_var**2) * (ch["s_gind"] ** 2 + ch["s_gkey"] ** 2)
                        + (ch["s_loc"] ** 2) * frac_var / max(L, 1)
                    )
                )
                * (1.0 if self.loss_is_mean else L)
            )
            sig_sq += sig_c * sig_c
            pred_var += (sig_c**2) / np.maximum(np.sum(ch["K_tt"], axis=1), 1.0)

        def _accum_scalar(ex: ScalarGPPosterior, w_b: jax.Array | None = None) -> None:
            nonlocal h_all, pred_tot, pred_var, sig_sq
            if w_b is None:
                h_all = h_all + ex.H_slots
                g_parts.append((ex.alpha_mat_slots, ex.inv_ell2, ex.rff_w_aa_slots, ex.rff_b_slots, ex.rff_coef_slots))
            else:
                h_all = h_all + ex.H_slots * w_b[:, None, None]
                g_parts.append(
                    (
                        ex.alpha_mat_slots * w_b[:, None],
                        ex.inv_ell2,
                        ex.rff_w_aa_slots,
                        ex.rff_b_slots,
                        ex.rff_coef_slots * w_b[:, None],
                    )
                )
            pred_tot += ex.pred_mean_train_raw
            pred_var += ex.pred_std_train_raw**2
            sig_sq += ex.obs_noise_raw**2

        lml_extra = self._lml_steps if (step <= 2 or step % _FIT_EVERY == 0) else 0
        if self.active_mode == "pareto":
            for c in range(n_ch):
                dec_c = agg(y_ch_fit[c], axis=1) + (
                    np.mean(y_if_valid, axis=1) if (c == 0 and self.pareto_has_fold and y_if_valid is not None) else 0.0
                )
                extra_c = objs_cur[:, c] - dec_c
                if _is_rounding(extra_c, objs_cur[:, c]):
                    pred_tot += float(np.mean(extra_c))
                    continue
                ex_c = self._fit_scalar(
                    self.state.thetas_extra_ch[c],
                    extra_c,
                    seqs_pad_j,
                    d2_global_j,
                    crn_j,
                    lml_extra,
                    multi_start=(step <= 4 or step % 4 == 0),
                )
                self.state.thetas_extra_ch[c] = ex_c.theta
                h_ch_mean[c] = h_ch_mean[c] + np.asarray(ex_c.H_slots[0], dtype=np.float32)
                w_b = None if slot_ch_w is None else jnp.asarray(slot_ch_w[:, c], jnp.float32)
                parts.append((c, self._scalar_part(ex_c)))
                _accum_scalar(ex_c, w_b)
            extra = y_tot_fit - np.sum(objs_cur, axis=1)
            if y_if_valid is not None and not self.pareto_has_fold:
                extra = extra - np.mean(y_if_valid, axis=1)
        else:
            decomp = sum((agg(yc, axis=1) for yc in y_ch_fit), np.zeros(T, np.float64))
            if y_if_valid is not None:
                decomp = decomp + np.mean(y_if_valid, axis=1)
            extra = y_tot_fit - decomp

        if _is_rounding(extra, y_tot_fit):
            pred_tot += float(np.mean(extra))
        else:
            ex = self._fit_scalar(
                self.state.theta_scalar,
                extra,
                seqs_pad_j,
                d2_global_j,
                crn_j,
                lml_extra,
                multi_start=(step <= 4 or step % 4 == 0),
            )
            self.state.theta_scalar = ex.theta
            parts.append((None, self._scalar_part(ex)))
            _accum_scalar(ex)

        pred_std = np.sqrt(np.maximum(pred_var, 1e-18))
        sig_tot = float(np.sqrt(max(sig_sq, 1e-18)))
        # Keep the number of global terms static per mode so solve_potts_batch never recompiles when _is_rounding
        # skips or enables a channel/residual term across steps.
        g_cap = 2 * n_ch + 1 if self.active_mode == "pareto" else 2
        g_p = _pack_global_terms(g_parts, B_gen, self.L_pad, self.T_max, self._n_rff, min_terms=g_cap)
        return _StepSurrogate(h_all, j_all, *g_p, pred_tot, pred_std, sig_tot, h_ch_mean, parts)

    def _scalar_part(self, gp: ScalarGPPosterior) -> Callable[[_Query], np.ndarray]:
        crn = self.crn_mat_np[: self.T, : self.T].astype(np.float64)
        return lambda q: draw_scalar_gp(gp, q.gram, crn, self._n_mc_samples, self.rng)

    def _site_features(self, seqs_pad: np.ndarray) -> np.ndarray:
        return self.basis.phi1[seqs_pad][:, self.free_idx].reshape(len(seqs_pad), -1)

    def _gram(self, U: np.ndarray) -> GramBlocks:
        return GramBlocks.build(self._site_features(self.seqs_hist_pad[: self.T]), U, len(self.free_idx))

    def _query(self, seqs_pad: np.ndarray) -> _Query:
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
        U = self._site_features(seqs_pad)
        return _Query(seqs_pad, U, self._gram(U), Phi)

    def _fit_constraints(self, seqs_pad_j: jax.Array, d2_global_j: jax.Array, crn_j: jax.Array, step: int) -> None:
        """Fit an independent GP to each constraint's raw margin ``raw - upper``."""
        state = self.state
        while len(state.thetas_constraint) < self.n_constraints:
            state.thetas_constraint.append(SCALAR_THETA_INIT)
        lml_steps = self._lml_init_steps if step <= 2 else self._lml_steps
        margins = self.constraint_raw_hist[: self.T] - self.constraint_upper_hist[: self.T]
        self.constraint_gps = [
            self._fit_scalar(
                state.thetas_constraint[k],
                margins[:, k],
                seqs_pad_j,
                d2_global_j,
                crn_j,
                lml_steps,
                multi_start=(step <= 4 or step % 4 == 0),
            )
            for k in range(self.n_constraints)
        ]
        state.thetas_constraint = [gp.theta for gp in self.constraint_gps]

    def _constraint_posterior(self, seqs_pad: np.ndarray) -> ConstraintPosterior | None:
        if not self.constraint_gps:
            return None
        gram = self._gram(self._site_features(seqs_pad))
        crn = self.crn_mat_np[: self.T, : self.T].astype(np.float64)
        N = len(seqs_pad)
        means, covs, noise, upper, taus = [], [], [], [], []
        for gp in self.constraint_gps:
            if np.ptp(gp.y_warp) == 0.0:
                # Constant margin so far: emit exact zero-variance constant so prior noise and 1/1e-12 warp
                # scaling cannot corrupt SCBO violation qLogNEI or feasible-first ranking.
                means.append(np.zeros(N, dtype=np.float64))
                covs.append(np.zeros((N, N), dtype=np.float64))
                noise.append(0.0)
                upper.append(1.0 if gp.q50 <= 0.0 else -1.0)
                taus.append(_TAU_CON)
            else:
                m, c = scalar_gp_joint(gp, gram, crn)
                means.append(m)
                covs.append(c)
                noise.append(sum(float(v) ** 2 for v in unpack_scalar_theta(gp.theta)[4:]))
                # The warp is monotone, so the bound moves with the metric; scale tau_con by the local warp slope at 0
                # so smoothing width stays constant in raw-scale units even when 0 sits in the asinh tail.
                z_up = float(apply_asinh_warp(0.0, gp.q50, gp.scale, gp.kappa))
                upper.append(z_up)
                slope = 1.0 if z_up <= 0.0 else 1.0 / float(np.cosh(min(z_up / gp.kappa, 5.5)))
                taus.append(_TAU_CON * slope)
        return ConstraintPosterior(
            np.stack(means),
            np.stack(covs),
            np.array(noise),
            np.array(upper, dtype=np.float64),
            np.array(taus, dtype=np.float64),
        )

    def _steer_to_feasible(
        self,
        surr: _StepSurrogate,
        slot_anchors: np.ndarray,
        loss_scale: np.ndarray,  # [B] spread of each slot's scalarized loss
        channel_scales: np.ndarray,  # [M] spread of each objective
        any_feasible: bool,
    ) -> None:
        """Pull each slot's Potts field down its constraint draws, with a gentle boundary floor on active bounds."""
        if not self.constraint_gps:
            return
        posterior = self._constraint_posterior(slot_anchors)
        assert posterior is not None
        violated = -np.expm1(posterior.log_met(include_noise=False))
        inv_sqrt_k = 1.0 / np.sqrt(len(self.constraint_gps))
        h_con = jnp.zeros_like(surr.h_all)
        for k, gp in enumerate(self.constraint_gps):
            # Keep every constraint in the static global-terms tensor so G never changes shape (avoiding XLA
            # recompiles), zeroing out the pull while a metric has never varied across designs.
            active = np.ptp(gp.y_warp) > 0.0
            v_k = violated[k]
            if (
                active
                and self.T > 0
                and k < self.n_constraints
                and bool(np.any(self.constraint_raw_hist[: self.T, k] > self.constraint_upper_hist[: self.T, k]))
            ):
                v_k = np.maximum(v_k, 0.05)
            pull = (_CONSTRAINT_STRENGTH * inv_sqrt_k * v_k) if active else np.zeros(self.B_gen, dtype=np.float64)
            if not any_feasible:
                pull = pull * np.where(np.arange(self.B_gen) % 2 == 0, 2.0, 1.0)
            w = jnp.asarray(pull * loss_scale / gp.scale, jnp.float32)
            dh = gp.H_slots * w[:, None, None]
            h_con = h_con + dh
            surr.h_all = surr.h_all + dh
            surr.alpha_g_all = jnp.concatenate([surr.alpha_g_all, (gp.alpha_mat_slots * w[:, None])[:, None]], axis=1)
            surr.inv_ell2_all = jnp.concatenate([surr.inv_ell2_all, gp.inv_ell2[None]])
            surr.rff_w_all = jnp.concatenate([surr.rff_w_all, gp.rff_w_aa_slots[:, None]], axis=1)
            surr.rff_b_all = jnp.concatenate([surr.rff_b_all, gp.rff_b_slots[:, None]], axis=1)
            surr.rff_c_all = jnp.concatenate([surr.rff_c_all, (gp.rff_coef_slots * w[:, None])[:, None]], axis=1)
            mean_pull = np.asarray(gp.H_slots[0], dtype=np.float64) * (pull[0] / gp.scale)
            surr.h_ch_mean = [h + scale * mean_pull for h, scale in zip(surr.h_ch_mean, channel_scales, strict=False)]
        surr.h_con = h_con
        surr.n_con_terms = len(self.constraint_gps)

    def _wave_surrogate(self, surr: _StepSurrogate, con_mult: float) -> _StepSurrogate:
        """Return a view of ``surr`` with constraint Potts terms scaled by ``con_mult`` (same static shapes)."""
        if con_mult == 1.0 or surr.h_con is None or surr.n_con_terms <= 0:
            return surr
        k = surr.n_con_terms
        s = jnp.asarray(con_mult, jnp.float32)
        h_scaled = surr.h_all + (s - jnp.asarray(1.0, jnp.float32)) * surr.h_con
        alpha_scaled = jnp.concatenate([surr.alpha_g_all[:, :-k], surr.alpha_g_all[:, -k:] * s], axis=1)
        rff_c_scaled = jnp.concatenate([surr.rff_c_all[:, :-k], surr.rff_c_all[:, -k:] * s], axis=1)
        return replace(surr, h_all=h_scaled, alpha_g_all=alpha_scaled, rff_c_all=rff_c_scaled)

    def _generate_candidates(self, surr: _StepSurrogate) -> tuple[np.ndarray, np.ndarray]:
        """Every Potts-Gibbs chain from every basin across SCBO constraint-pull waves, then the scouts."""
        B_gen, basins = self.B_gen, self.portfolio.basins
        reach = np.array([1.0, *np.geomspace(0.5, 1.4, B_gen - 1)]) if B_gen >= 3 else np.array([1.0, 1.4][:B_gen])
        wave_mults = (1.0, 0.35, 2.0)
        pools, origins = [], []
        for wave in range(_N_WAVES):
            of_slot = (np.arange(B_gen) + wave) % len(basins)
            rhos = np.clip(
                [basins[b].rho * r for b, r in zip(of_slot, reach, strict=True)],
                self.portfolio.rho_min,
                self.portfolio.rho_max,
            )
            wave_surr = self._wave_surrogate(surr, wave_mults[wave % len(wave_mults)])
            chains, _ = self._run_potts(
                wave_surr,
                jnp.arange(B_gen, dtype=jnp.int32),
                jnp.asarray(np.stack([basins[b].anchor for b in of_slot]), jnp.int32),
                jnp.asarray(rhos, jnp.float32),
                all_restarts=True,
            )
            pools.append(np.asarray(chains, dtype=np.int32).reshape(-1, self.L_pad))
            origins.append(np.repeat(of_slot, self._n_restarts))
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
            n_pool=self._n_scouts,
            has_fold=self.pareto_has_fold,
        )
        return np.concatenate([*pools, scouts]), np.concatenate([*origins, np.full(len(scouts), -1)])

    def _incumbents(self, judged: _Judgement, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unique feasible designs nearest the front: ``(rep_rows, mean_targets)``."""
        by_hash: dict[tuple[int, int], list[int]] = {}
        for t in np.flatnonzero(judged.feasible):
            by_hash.setdefault(seq_hash_pair(self.seqs_hist_pad[t], self.L), []).append(int(t))
        rows = np.array([idxs[0] for idxs in by_hash.values()], dtype=np.int64)
        mean_targets = np.array([np.mean(targets[idxs], axis=0) for idxs in by_hash.values()], dtype=np.float64)
        lo, scale, _ = compute_objective_scales(targets)
        z = (mean_targets - lo) / np.where(scale > 0.0, scale, np.inf)
        front = z[pareto_front_indices(z)] if z.shape[1] >= 2 else z[[int(np.argmin(z[:, 0]))]]
        behind = np.min(np.max(z[:, None] - front[None], axis=-1), axis=1)
        order = np.argsort(behind, kind="stable")[:_N_INCUMBENTS]
        return rows[order], mean_targets[order]

    def _score_pool(
        self,
        surr: _StepSurrogate,
        pool: np.ndarray,
        eligible: np.ndarray,
        judged: _Judgement,
        n_select: int,
        scouts: np.ndarray | None = None,
        *,
        pick_scores_out: list[float] | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """Pick ``n_select`` of ``pool`` by qLogNEI / qLogNEHVI with joint correlated constraints."""
        pareto = self.active_mode == "pareto"
        targets = self.objs_hist[: self.T, : self.n_objs] if pareto else self.y_tot_hist[: self.T, None]
        if pareto:
            # Loss outside every channel moves all objectives alike.
            shared = self.y_tot_hist[: self.T] - targets.sum(axis=1)
            if not _is_rounding(shared, self.y_tot_hist[: self.T]):
                targets = targets + shared[:, None]
        lo, scale, ref = compute_objective_scales(targets)
        active = np.flatnonzero(scale > 1e-10 * max(float(np.max(scale)), 1e-300))
        if not np.any(judged.feasible) or (len(active) == 0 and self.constraint_gps):
            max_scouts = max(1, n_select // 3) if (scouts is not None and n_select >= 2) else None
            if not np.any(judged.feasible) and self.constraint_gps:
                # SCBO violation qLogNEI over the least-violating unique designs and the candidate pool.
                by_h: dict[tuple[int, int], int] = {}
                for t in np.argsort(judged.violation, kind="stable"):
                    by_h.setdefault(seq_hash_pair(self.seqs_hist_pad[int(t)], self.L), int(t))
                    if len(by_h) >= 8:
                        break
                inc_rows = np.fromiter(by_h.values(), dtype=np.int64)
                constraints = self._constraint_posterior(np.concatenate([self.seqs_hist_pad[inc_rows], pool]))
                return select_batch(
                    None,
                    None,
                    constraints,
                    eligible=eligible,
                    n_select=n_select,
                    rng=self.rng,
                    capped=scouts,
                    max_capped=max_scouts,
                    n_inc=len(inc_rows),
                    n_draws=self._n_mc_samples,
                )
            constraints = self._constraint_posterior(pool)
            return select_batch(
                None,
                None,
                constraints,
                eligible=eligible,
                n_select=n_select,
                rng=self.rng,
                capped=scouts,
                max_capped=max_scouts,
            )

        rows, inc_targets = self._incumbents(judged, targets)
        n_inc = len(rows)
        # Pad the incumbent block to fixed length _N_INCUMBENTS so JITted query kernels keep a static shape,
        # then slice back to the unique incumbents before centering or computing hypervolume.
        pad_rows = np.resize(rows, _N_INCUMBENTS)
        query = self._query(np.concatenate([self.seqs_hist_pad[pad_rows], pool]))
        draws = np.zeros((self._n_mc_samples, targets.shape[1], len(query.seqs_pad)))
        for c, draw in surr.parts:
            part = draw(query)
            draws[:, slice(None) if c is None else [c]] += part[:, None]
        if len(active) == 0:
            active = np.arange(1)
        inc_draws = draws[:, :, :n_inc]
        pool_draws = draws[:, :, _N_INCUMBENTS:]
        # Parts are centred independently. Only gaps between designs matter, except to the reference point.
        shift = (inc_targets.mean(axis=0) - inc_draws.mean(axis=(0, 2)))[None, :, None]
        inc_draws = inc_draws + shift
        pool_draws = pool_draws + shift
        # The box holds every incumbent, dominated ones too: a wide one leaves credit for widening the front. Fitting
        # it to the front alone found worse fronts on synthetic landscapes, even with an outlier among the incumbents.
        ref = np.maximum(ref, inc_targets.max(axis=0) + 0.1 * scale)
        denom = np.maximum(ref - lo, 1e-300)[:, None]
        inc_norm = np.moveaxis(((inc_draws - lo[:, None]) / denom)[:, active], 1, 2)
        pool_norm = np.moveaxis(((pool_draws - lo[:, None]) / denom)[:, active], 1, 2)
        # Joint constraint posterior over [unique incumbents, pool] so noisy incumbents and candidates share draws.
        constraints = (
            self._constraint_posterior(np.concatenate([self.seqs_hist_pad[rows], pool]))
            if self.constraint_gps
            else None
        )
        max_scouts = (
            max(1, n_select // 3) if (constraints is not None and scouts is not None and n_select >= 2) else None
        )
        picks, scores = select_batch(
            pool_norm,
            inc_norm,
            constraints,
            eligible=eligible,
            n_select=n_select,
            rng=self.rng,
            n_probes=self._n_hv_probes,
            capped=scouts,
            max_capped=max_scouts,
            pick_scores_out=pick_scores_out,
        )
        self._last_voi_ctx = (targets, lo, ref, active)
        return picks, scores

    def _propose_batch(self, surr: _StepSurrogate, judged: _Judgement, step: int) -> tuple[np.ndarray, list[int]]:
        """The next batch ``(sequences, basin of each or -1)``: unseen qLogNEI/HVI picks, swapping slot B-1 for VoI."""
        B = self.B
        pool, origin = self._generate_candidates(surr)
        hashes = [seq_hash_pair(seq, self.L) for seq in pool]
        first_seen: dict[tuple[int, int], int] = {}
        for i, h in enumerate(hashes):
            first_seen.setdefault(h, i)
        eligible = np.array([first_seen[h] == i and h not in self.tracker.by_hash for i, h in enumerate(hashes)])

        next_seqs = np.stack([self.portfolio.basins[s % len(self.portfolio.basins)].anchor for s in range(B)])
        slot_basins = [s % len(self.portfolio.basins) for s in range(B)]
        verify_slot = -1
        if self.tracker.pending_verify_seq is not None and B >= 2:
            verify_slot = 2 if (self.active_mode == "pareto" and B >= 3) else 1
            next_seqs[verify_slot], slot_basins[verify_slot] = self.tracker.pending_verify_seq, 0
        open_slots = [s for s in range(B) if s != verify_slot]

        self._last_voi_ctx: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        pick_scores: list[float] = []
        if np.any(eligible):
            scouts = origin < 0
            picks, scores = self._score_pool(
                surr, pool, eligible, judged, len(open_slots), scouts=scouts, pick_scores_out=pick_scores
            )
            for s, j in zip(open_slots, picks, strict=False):
                next_seqs[s], slot_basins[s] = pool[j], int(origin[j])
            if self.active_mode != "pareto":
                self.portfolio.maybe_restart_secondary(pool[scouts], -scores[scouts], step)

        # First-principles VoI: replace the weakest marginal unseen slot with a leader re-evaluation iff the 1-step
        # Expected Value of Sample Information strictly exceeds that slot's marginal expected improvement.
        if (
            verify_slot < 0
            and not self.in_soft_phase
            and self._enable_layer2_verify
            and step >= 2
            and step < self.n_steps - 1
            and B >= 2
            and len(pick_scores) == len(open_slots)
            and self._last_voi_ctx is not None
        ):
            evsi, cand_seq = self._leader_voi(surr, *self._last_voi_ctx)
            ei_last = float(np.exp(pick_scores[-1]))
            if cand_seq is not None and evsi > ei_last:
                verify_slot = open_slots[-1]
                next_seqs[verify_slot], slot_basins[verify_slot] = cand_seq, 0

        # Slots the pool could not fill keep an anchor, which deduplication mutates.
        batch = deduplicate_batch(
            next_seqs,
            self.tracker,
            self.basis,
            self.free_mask_L,
            self.rng,
            allow_duplicate_slots={verify_slot} if verify_slot >= 0 else None,
        )
        return batch, slot_basins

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
        n_steps_completed = total_evals = n_grad_steps_run = fwd_stall = phase2_start = 0
        last_grad_step, last_graph_step = -1, -999
        last_grad_anchor: np.ndarray | None = None
        last_grad_beta: float | None = None
        last_grad_r_loo: float | None = None
        prev_front_hashes: list[tuple[int, int]] = []
        last_slot_basins, has_prev_step, final_tournament_done, adaptive_next_grad = [0] * B, False, False, True
        last_best_y, prev_disc_min, last_sigma_obs, y_scale_cur = float("inf"), float("inf"), 0.0, 1.0
        final_evaluated = jax.nn.one_hot(jnp.asarray(self.cur_seqs_pad[:, :L], jnp.int32), 20, dtype=jnp.float32)

        for step in range(n_steps + 1):
            # 1) Build & evaluate batch.
            if self.in_soft_phase and self.soft_cont is not None:
                ex_np, disc_pad = self.soft_cont.build_batch(
                    step, template_pad=self.template_pad, has_seen_fn=self.tracker.has_seen, rng=self.rng
                )
                evaluated, rec_seqs_pad, disc_slots, n_rec = (
                    jnp.asarray(ex_np, jnp.float32),
                    disc_pad[None],
                    slice(B - 1, B),
                    1,
                )
                do_grad_step = True
            else:
                evaluated = jax.nn.one_hot(jnp.asarray(self.cur_seqs_pad[:, :L], jnp.int32), 20, dtype=jnp.float32)
                rec_seqs_pad, disc_slots, n_rec = self.cur_seqs_pad, slice(0, B), B
                if (
                    not cfg.use_gradients
                    or final_tournament_done
                    or step >= n_steps
                    or (cfg.verify_final and self.n_constraints and step >= n_steps - 1 and step >= 3)
                ):
                    do_grad_step = False
                elif cfg.grad_every is not None:
                    do_grad_step = (
                        step == 0
                        or step == phase2_start
                        or (phase2_start == 0 and step == 1)
                        or ((step - phase2_start) % cfg.grad_every) == 0
                    )
                else:
                    do_grad_step = (
                        step == 0 or step == phase2_start or (phase2_start == 0 and step == 1) or adaptive_next_grad
                    )

            final_evaluated = evaluated
            te0 = time.perf_counter()
            ev_any: Any = self.evaluator
            if self.in_soft_phase and self.ev_supports_penalty:
                # Soft slots descend the penalized loss; the discrete slot's gradient conditions the objective's GP.
                on_soft = jnp.asarray(np.arange(B) < B - 1, jnp.float32)
                batch: TelemetryBatch = ev_any(
                    evaluated, key=self.cur_eval_keys, compute_grad=True, penalty_weights=on_soft
                )
            else:
                batch = ev_any(evaluated, key=self.cur_eval_keys, compute_grad=do_grad_step)
            eval_time_s += time.perf_counter() - te0
            total_evals += B

            tot_y = np.asarray(batch.total, dtype=np.float64)
            if tot_y.shape != (B,):
                raise ValueError(f"objective must return shape ({B},), got {tot_y.shape}")
            if not np.isfinite(tot_y).all():
                raise FloatingPointError(f"nonfinite loss at step {step}")
            constraints = self._constraints_of(batch)

            if step == 0:
                self.loss_is_mean = _infer_loss_is_mean(batch, disc_slots, L)
                self.scale_factor = (1.0 / max(L, 1)) if self.loss_is_mean else 1.0
                if self.static_struct is None:
                    self.active_mode, self.n_objs, self.pareto_has_fold = _resolve_step0_mode(self.pareto, batch)
                    self.B_gen = max(self.B, self.n_objs + 1, 4)
                    if self.active_mode == "pareto" and self.n_objs > self.objs_hist.shape[1]:
                        self.objs_hist = np.zeros((self.T_max, self.n_objs), dtype=np.float64)
                        self.y_ch_hist = [np.zeros((self.T_max, L), dtype=np.float64) for _ in range(self.n_objs)]
                        self.state.ensure_channels(self.n_objs)

            if self.T + n_rec > self.T_max:
                self._compact_history(n_rec)

            # 2) Record strictly discrete telemetry, CRN graph, and incumbent history.
            T = self.T
            tot_y_rec = tot_y[disc_slots]
            self.seqs_hist_pad[T : T + n_rec], self.y_tot_hist[T : T + n_rec] = rec_seqs_pad, tot_y_rec
            constraints_rec = None if constraints is None else (constraints[0][disc_slots], constraints[1][disc_slots])
            if constraints_rec is not None:
                self.constraint_raw_hist[T : T + n_rec], self.constraint_upper_hist[T : T + n_rec] = constraints_rec
            has_mpnn = (batch.mpnn_target is not None) and (batch.mpnn_weight > 0.0)
            use_mpnn = has_mpnn and self._use_mpnn_field
            y_if_obs, mpnn_t_rec = None, None
            if has_mpnn and batch.mpnn_target is not None:
                self.mpnn_w_if = float(batch.mpnn_weight)
                mpnn_t_rec = batch.mpnn_target[disc_slots]
                y_if_obs = (-self.mpnn_w_if) * mpnn_t_rec[
                    np.arange(n_rec)[:, None], np.arange(L)[None], rec_seqs_pad[:, :L]
                ]
                if use_mpnn:
                    if self.mpnn_targets_hist is None:
                        self.mpnn_targets_hist = np.zeros((self.T_max, L, 20), dtype=np.float32)
                    self.mpnn_targets_hist[T : T + n_rec] = mpnn_t_rec
                    if batch.mpnn_log_probs is not None:
                        if self.mpnn_logp_hist is None:
                            self.mpnn_logp_hist = np.zeros((self.T_max, L, 20), dtype=np.float32)
                        self.mpnn_logp_hist[T : T + n_rec] = batch.mpnn_log_probs[disc_slots]
                    self.y_if_res_hist[T : T + n_rec] = y_if_obs.astype(np.float64)
            y_if_b = y_if_obs if use_mpnn else None

            if batch.per_residue is not None:
                pr = batch.per_residue[disc_slots]
                self.y_res_hist[T : T + n_rec] = pr - y_if_b if y_if_b is not None else pr
            fold_off = 1 if self.pareto_has_fold else 0
            if self.pareto_has_fold and batch.fold_per_residue is not None:
                fpr = batch.fold_per_residue[disc_slots]
                self.y_ch_hist[0][T : T + n_rec] = fpr - y_if_b if y_if_b is not None else fpr
                self.objs_hist[T : T + n_rec, 0] = (
                    batch.fold_total[disc_slots] + (np.mean(y_if_obs, axis=1) if y_if_obs is not None else 0.0)
                    if batch.fold_total is not None
                    else (np.mean(fpr, axis=1) if self.loss_is_mean else np.sum(fpr, axis=1))
                )
            elif self.pareto_has_fold and batch.fold_total is not None:
                self.objs_hist[T : T + n_rec, 0] = batch.fold_total[disc_slots] + (
                    np.mean(y_if_obs, axis=1) if y_if_obs is not None else 0.0
                )
            if self.active_mode == "pareto" and batch.state_interfaces is not None:
                st_if = batch.state_interfaces[disc_slots]
                st_pr = (
                    None if batch.state_interface_per_residue is None else batch.state_interface_per_residue[disc_slots]
                )
                for s_k in range(min(st_if.shape[1], self.n_objs - fold_off)):
                    self.objs_hist[T : T + n_rec, fold_off + s_k] = st_if[:, s_k]
                    if st_pr is not None:
                        self.y_ch_hist[fold_off + s_k][T : T + n_rec] = st_pr[:, s_k]
            elif batch.interface_per_residue is not None or batch.interface_total is not None:
                if batch.interface_per_residue is not None:
                    ipr = batch.interface_per_residue[disc_slots]
                    self.y_ch_hist[fold_off][T : T + n_rec] = ipr
                else:
                    ipr = None
                if batch.interface_total is not None:
                    self.objs_hist[T : T + n_rec, fold_off] = batch.interface_total[disc_slots]
                elif ipr is not None:
                    self.objs_hist[T : T + n_rec, fold_off] = (
                        np.mean(ipr, axis=1) if self.loss_is_mean else np.sum(ipr, axis=1)
                    )
            if batch.contacts is not None:
                self.contacts_hist[T : T + n_rec] = batch.contacts[disc_slots]
            if batch.plddt is not None:
                self.plddt_hist[T : T + n_rec] = batch.plddt[disc_slots]

            grad_b_full: np.ndarray | None = None
            if do_grad_step and batch.grad is not None:
                grad_b_full = np.asarray(batch.grad, dtype=np.float32)
                if grad_b_full.shape != (B, L, 20):
                    raise ValueError(f"gradient must have shape ({B}, {L}, 20), got {grad_b_full.shape}")
                if not np.isfinite(grad_b_full).all():
                    raise FloatingPointError(f"nonfinite gradient at step {step}")
                if self.grads_hist is None:
                    self.grads_hist = np.zeros((self.T_max, L, 20), dtype=np.float32)
                self.grads_hist[T : T + n_rec] = preprocess_struct_grad(
                    grad_b_full[disc_slots],
                    self.basis,
                    self.free_mask_L,
                    mpnn_target=mpnn_t_rec if use_mpnn else None,
                    mpnn_weight=self.mpnn_w_if if use_mpnn else 0.0,
                )
                self.has_grad_mask[T : T + n_rec] = True
                last_grad_step, n_grad_steps_run = step, n_grad_steps_run + 1
                if not self.in_soft_phase:
                    fwd_stall = 0

            self.key_ids_hist[T : T + n_rec] = self.cur_key_ids[disc_slots]
            T_next = T + n_rec
            for i_new in range(T, T_next):
                m_row = (self.key_ids_hist[:T_next] == self.key_ids_hist[i_new]).astype(np.float32)
                self.crn_mat_np[i_new, :T_next] = self.crn_mat_np[:T_next, i_new] = m_row

            self.T = T_next
            iqr_y = (
                float(np.subtract(*np.percentile(self.y_tot_hist[:T_next], [75, 25])))
                if T_next >= 4
                else (float(np.ptp(self.y_tot_hist[:T_next])) if T_next >= 2 else 0.0)
            )
            y_scale_cur = max(
                iqr_y,
                float(np.std(self.y_tot_hist[:T_next])) if T_next >= 2 else float(np.std(tot_y)),
                0.25 * (float(np.ptp(self.y_tot_hist[:T_next])) if T_next >= 2 else 0.0),
                1e-12,
            )
            self.tracker.record(
                rec_seqs_pad,
                tot_y_rec,
                start_idx=T,
                sigma_obs=last_sigma_obs,
                iqr_y=max(iqr_y, y_scale_cur),
                enable_layer2=False,
                constraints=constraints_rec,
            )
            T = T_next
            judged = self._judge()
            cur_min = float(np.min(self.y_tot_hist[:T][judged.feasible], initial=float("inf")))
            merit_min = float(np.min(judged.merit))
            if last_grad_step == step and not self.in_soft_phase:
                last_grad_anchor = rec_seqs_pad[int(np.argmin(judged.merit[-n_rec:]))].copy()
            if not self.in_soft_phase and not do_grad_step:
                fwd_stall = 0 if merit_min < prev_disc_min - 0.01 * y_scale_cur else fwd_stall + 1
            prev_disc_min = min(prev_disc_min, merit_min)
            history_best.append(cur_min)
            history_wall_s.append(time.perf_counter() - t_start)
            n_steps_completed = step

            # 3) Callbacks & stopping.
            metrics: dict[str, Any] = {
                "step": step,
                "loss": jnp.asarray(tot_y, jnp.float32),
                "best_loss": cur_min,
                "mode": self.active_mode,
                "phase": "soft" if self.in_soft_phase else "discrete",
                "n_grad_steps": n_grad_steps_run,
                "aux": batch.aux,
            }
            if constraints is not None:
                metrics["constraint_values"] = constraints[0]
                metrics["feasible"] = np.all(constraints[0] <= constraints[1], axis=1)
                metrics["n_feasible"] = int(np.sum(judged.feasible))
            if self.in_soft_phase and self.soft_cont is not None:
                metrics["soft_conc"] = float(np.max(self.soft_cont.track_concentrations()))
                if np.isfinite(self.soft_cont.rounding_gap):
                    metrics["soft_rounding_gap"] = float(self.soft_cont.rounding_gap)
            if last_grad_beta is not None:
                metrics["grad_beta"], metrics["grad_r_loo"] = last_grad_beta, last_grad_r_loo
            if self.active_mode == "pareto":
                cur_f = pareto_front_indices(self._merit_objs(judged))
                cur_f = cur_f[judged.feasible[cur_f]]
                metrics["pareto_size"] = len(cur_f)
                if self.n_objs == 2:
                    lo_m, _, ref_m = compute_objective_scales(self.objs_hist[:T, :2])
                    metrics["pareto_hv"] = hypervolume_2d(
                        normalize_objectives(self.objs_hist[cur_f, :2], lo_m, ref_m), np.ones(2)
                    )

            stop = bool(stop_fn(metrics, evaluated)) if stop_fn is not None else False
            wall_hit = max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s
            if stop_fn is not None or wall_hit:
                metrics["stopped_early"] = (stop or wall_hit) and step < n_steps
            if trajectory_fn is not None:
                trajectory.append(trajectory_fn(metrics, evaluated))
            if stop or wall_hit or step >= n_steps:
                break

            t_bo0 = time.perf_counter()

            # 4a) Phase 1 (Soft-to-Hard simplex continuation).
            if self.in_soft_phase and self.soft_cont is not None:
                pen_y = tot_y if batch.penalty is None else tot_y + batch.penalty
                keep = grad_b_full is not None and self.soft_cont.update(
                    step, pen_y[: self.soft_cont.K], grad_b_full[: self.soft_cont.K], y_disc=float(pen_y[B - 1])
                )
                if (not keep) or (step + 1 >= self.soft_steps):
                    self.in_soft_phase, phase2_start, adaptive_next_grad = False, step + 1, True
                    hb = self.soft_cont.build_handoff_batch(self.template_pad, self.tracker.has_seen, self.rng)
                    self.cur_seqs_pad = deduplicate_batch(hb, self.tracker, self.basis, self.free_mask_L, self.rng)
                    self._next_keys(True)
                else:
                    self._next_keys(False)
                bo_overhead_s += time.perf_counter() - t_bo0
                continue

            # 4b) Step 0 warmup OR Phase-2 seeding OR TuRBO basin updates.
            if step == 0:
                if self.active_mode == "pareto":
                    prev_front_hashes = self._sync_pareto(judged, step)
                else:
                    self.portfolio.seed_from_initial(self.seqs_hist_pad[:T], judged.merit)
                next_seqs: np.ndarray | None = None
                if cfg.use_gradients and self.grads_hist is not None and T > 0:
                    next_seqs = propose_grad_step0(
                        grads_step0=self.grads_hist[:T],
                        seqs_step0=self.seqs_hist_pad[:T],
                        ys_step0=judged.merit,
                        basis=self.basis,
                        free_mask_L=self.free_mask_L,
                        B=B,
                        rng=self.rng,
                    )
                if next_seqs is None:
                    allowed_idx = np.flatnonzero(self.basis.allowed_mask)
                    pi_a = self.basis.pi0[allowed_idx].astype(np.float64)
                    pi_a /= max(pi_a.sum(), 1e-12)
                    next_seqs = np.zeros((B, self.L_pad), dtype=np.int32)
                    n_mut = max(2, int(0.20 * len(self.free_idx))) if len(self.free_idx) > 0 else 0
                    for b in range(B):
                        anc = self.portfolio.basins[b % len(self.portfolio.basins)].anchor.copy()
                        if n_mut > 0:
                            ms = self.rng.choice(self.free_idx, size=min(n_mut, len(self.free_idx)), replace=False)
                            anc[ms] = self.rng.choice(allowed_idx, size=len(ms), p=pi_a)
                        next_seqs[b] = anc
                self.cur_seqs_pad = deduplicate_batch(next_seqs, self.tracker, self.basis, self.free_mask_L, self.rng)
                self._next_keys(False)
                bo_overhead_s += time.perf_counter() - t_bo0
                continue

            if step == phase2_start and phase2_start > 0:
                if self.active_mode == "pareto":
                    prev_front_hashes = self._sync_pareto(judged, step)
                else:
                    self.portfolio.seed_from_initial(self.seqs_hist_pad[:T], judged.merit)

            pareto_lo, pareto_scales, pareto_ref = (
                compute_objective_scales(self.objs_hist[:T, : self.n_objs])
                if self.active_mode == "pareto"
                else (np.zeros(1), np.ones(1), np.ones(1))
            )
            merit_by_h: dict[tuple[int, int], np.ndarray] = {}
            if self.n_constraints or self.active_mode == "pareto":
                merits = self._merit_objs(judged) if self.active_mode == "pareto" else judged.merit[:, None]
                by_h: dict[tuple[int, int], list[int]] = {}
                for t in range(T):
                    by_h.setdefault(seq_hash_pair(self.seqs_hist_pad[t], L), []).append(t)
                merit_by_h = {h: np.mean(merits[idxs], axis=0) for h, idxs in by_h.items()}
                if self.n_constraints:
                    self.portfolio.restate(lambda anchor, rows=merit_by_h: rows.get(seq_hash_pair(anchor, L)))
            if self.active_mode == "pareto":
                prev_rows = [merit_by_h[h] for h in prev_front_hashes if h in merit_by_h]
                prev_f = (
                    np.stack(prev_rows, axis=0) if prev_rows else np.empty((0, self.n_objs), dtype=np.float64)
                )
                if has_prev_step:
                    for bi in sorted(set(last_slot_basins)):
                        if 0 <= bi < len(self.portfolio.basins):
                            si = [i for i, b_i in enumerate(last_slot_basins) if b_i == bi]
                            self.portfolio.update_basin(
                                bi,
                                slot_seqs_pad=self.cur_seqs_pad[si],
                                y_obs=judged.merit[T - B :][si],
                                sigma_obs=last_sigma_obs,
                                step=step,
                                objs_obs=self._merit_objs(judged)[T - B :][si],
                                lo=pareto_lo,
                                ref=pareto_ref,
                                prev_front_objs=prev_f,
                            )
                prev_front_hashes = self._sync_pareto(judged, step)
            elif has_prev_step:
                for bi in sorted(set(last_slot_basins)):
                    if 0 <= bi < len(self.portfolio.basins):
                        si = [i for i, b_i in enumerate(last_slot_basins) if b_i == bi]
                        self.portfolio.update_basin(
                            bi,
                            slot_seqs_pad=self.cur_seqs_pad[si],
                            y_obs=judged.merit[T - B :][si],
                            sigma_obs=last_sigma_obs,
                            step=step,
                            y_scale=y_scale_cur,
                        )
                for s_idx, bi in enumerate(last_slot_basins):
                    if bi == -1:
                        merit = float(judged.merit[T - B + s_idx])
                        self.portfolio.try_admit_basin(self.cur_seqs_pad[s_idx], merit, step)

            # Final constrained verification needs only fresh constraint GPs + leader — skip Woodbury/contacts/grad.
            closing = cfg.verify_final and step >= 3
            if closing and self.n_constraints and step == n_steps - 1:
                valid_np = np.zeros(self.T_max, dtype=bool)
                valid_np[:T] = True
                self.valid_mask_j = jnp.asarray(valid_np, jnp.bool_)
                seqs_pad_j = jnp.asarray(self.seqs_hist_pad, jnp.int32)
                crn_j = jnp.asarray(self.crn_mat_np, jnp.float32)
                d2_global_j, self.d2_table_j = compute_d2_tables(
                    seqs_pad_j, self.phi1_j, self.dist_aa_j, self.free_mask_j, self.valid_mask_j
                )
                self._fit_constraints(seqs_pad_j, d2_global_j, crn_j, max(step - phase2_start, 0))
                obj_n_end, con_n_end = self._is_noisy(last_sigma_obs, y_scale_cur, thresh=0.05)
                self.checked = self._pick_leader(judged, prefer_repeated=(obj_n_end or con_n_end))
                self.cur_seqs_pad, has_prev_step = np.repeat(self.checked[None], B, axis=0), False
                self._next_keys(False)
                bo_overhead_s += time.perf_counter() - t_bo0
                continue

            # 5) Refresh contact graph & distance tables.
            valid_np = np.zeros(self.T_max, dtype=bool)
            valid_np[:T] = True
            self.valid_mask_j = jnp.asarray(valid_np, jnp.bool_)
            seqs_pad_j = jnp.asarray(self.seqs_hist_pad, jnp.int32)
            crn_j = jnp.asarray(self.crn_mat_np, jnp.float32)
            d2_global_j, self.d2_table_j = compute_d2_tables(
                seqs_pad_j, self.phi1_j, self.dist_aa_j, self.free_mask_j, self.valid_mask_j
            )
            d2_global_np = np.asarray(d2_global_j, dtype=np.float32)[:T, :T]

            use_c = (self.active_mode != "scalar") and (batch.contacts is not None)
            c_bar, gamma_c, mm_valid = (
                _compute_elite_contacts(self.contacts_hist, judged.merit, T, _MAX_MISMATCH_MULT, min_elites=B)
                if use_c
                else (None, 0.0, np.ones(T, dtype=np.float32))
            )
            if self.layout is None or (
                use_c
                and (
                    (step - last_graph_step) >= _GRAPH_REBUILD_EVERY or merit_min < last_best_y - 0.08 * y_scale_cur
                )
            ):
                self.layout = build_contact_graph_and_layout(
                    c_bar if use_c else None,
                    L=L,
                    L_pad=self.L_pad,
                    free_mask=self.free_mask_pad,
                    d_max=self._d_max,
                    gamma_c_sq=gamma_c * gamma_c,
                    D_adj=self._D_adj,
                    C_max=self._C_max,
                )
                self.layout_j = (
                    jnp.asarray(self.layout.adj_idx, jnp.int32),
                    jnp.asarray(self.layout.adj_mask, jnp.bool_),
                    jnp.asarray(self.layout.color_sites, jnp.int32),
                    jnp.asarray(self.layout.color_mask, jnp.bool_),
                )
                last_graph_step, last_best_y = step, merit_min

            # 6) Fit gradient GP, Woodbury/scalar surrogate, and DenseMPNN.
            has_mpnn_ch = (self.mpnn_targets_hist is not None) and self._use_mpnn_field and (self.mpnn_w_if > 0.0)
            basin_ancs = (
                [b.anchor for b in self.portfolio.basins]
                if self.portfolio.basins
                else [self.seqs_hist_pad[int(np.argmin(judged.merit))]]
            )
            slot_bmap = [s % len(basin_ancs) for s in range(self.B_gen)]
            pareto_raw_w, pareto_norm_w = (
                sample_pareto_slot_weights(
                    self.B_gen, self.rng, scales=pareto_scales, step=step, has_fold=self.pareto_has_fold
                )
                if self.active_mode == "pareto"
                else (None, None)
            )

            grad_res: GradFieldResult | None = None
            y_tot_fit, y_res_fit = self.y_tot_hist[:T], self.y_res_hist[:T]
            y_ch_fit = [yc[:T] for yc in self.y_ch_hist[: self.n_objs]]
            objs_fit: np.ndarray | None = (
                self.objs_hist[:T, : self.n_objs].copy() if self.active_mode == "pareto" else None
            )
            grad_prior_tot, grad_prior_var = np.zeros(T, np.float64), np.zeros(T, np.float64)
            use_uk, grad_reliable = False, False
            prior_parts: list[tuple[int | None, FieldPosterior | None]] = []
            grad_idx = np.flatnonzero(self.has_grad_mask[:T])
            seqs_eval_L = self.seqs_hist_pad[:T, :L]
            n_free = max(len(self.free_idx), 1)
            if cfg.use_gradients and self.grads_hist is not None and len(grad_idx) >= 2:
                y_st = (
                    self.y_tot_hist[:T] - np.mean(self.y_if_res_hist[:T], axis=1)
                    if has_mpnn_ch
                    else self.y_tot_hist[:T]
                )
                grad_res = fit_and_sample_grad_field(
                    seqs_hist=self.seqs_hist_pad[grad_idx, :L],
                    grads_hist=self.grads_hist[grad_idx],
                    y_struct_hist=y_st[grad_idx],
                    basin_anchors=basin_ancs,
                    slot_to_basin=slot_bmap,
                    basis=self.basis,
                    free_mask_L=self.free_mask_L,
                    L_pad=self.L_pad,
                    loss_is_mean=self.loss_is_mean,
                    rng=self.rng,
                    ell_cal=min(0.60, float(np.sqrt(30.0 / n_free))),
                    ell_loc=min(0.35, float(np.sqrt(12.0 / n_free))),
                    eval_seqs=seqs_eval_L,
                    uk_mode=(self.active_mode != "pareto"),
                )
                last_grad_beta, last_grad_r_loo = grad_res.betas[0], grad_res.r_loos[0]
                grad_reliable = max(grad_res.betas) > 0.15 and max(grad_res.r_loos) > 0.05
                use_uk = (grad_res.primary_fit.beta > 1e-6) and (self.active_mode != "pareto")
                if use_uk:
                    prior_parts.append((None, grad_res.posterior))
                    grad_prior_tot = grad_res.prior_tot_train
                    grad_prior_var = grad_res.pred_std_train**2
                    y_tot_fit = self.y_tot_hist[:T] - grad_prior_tot
                    y_res_fit = self.y_res_hist[:T] - grad_res.prior_per_res_train

            fit_step = max(step - phase2_start, 0)
            surr = self._fit_surrogate(
                seqs_pad_j,
                d2_global_j,
                d2_global_np,
                crn_j,
                mm_valid,
                y_tot_fit,
                [y_res_fit] if self.active_mode == "structured" else y_ch_fit,
                self.y_if_res_hist[:T] if has_mpnn_ch else None,
                pareto_raw_w if self.active_mode == "pareto" else None,
                judged.merit,
                fit_step,
                objs_fit=objs_fit,
            )

            if grad_res is not None and any(b > 1e-6 for b in grad_res.betas):
                if self.active_mode == "pareto" and pareto_norm_w is not None and pareto_raw_w is not None:
                    # Rescale total-loss gradient field into geometric-mean Pareto slot units for scale invariance.
                    s_tot = max(float(compute_objective_scales(self.y_tot_hist[:T, None])[1][0]), 1e-12)
                    act_s = pareto_scales[pareto_scales > 1e-10 * max(float(np.max(pareto_scales)), 1e-300)]
                    geo = float(np.exp(np.mean(np.log(act_s)))) if len(act_s) else s_tot
                    g_unit = geo / s_tot
                    if self.pareto_has_fold:
                        m_act = max(len(act_s), 1)
                        gw = np.array(
                            [
                                0.0
                                if float(pareto_norm_w[b, 0]) < 0.5 / m_act
                                else min(float(m_act) * float(pareto_norm_w[b, 0]), 1.0)
                                for b in range(self.B_gen)
                            ],
                            np.float32,
                        )
                        surr.h_all = surr.h_all + jnp.asarray(grad_res.H_grad_slots) * (gw * g_unit)[:, None, None]
                    else:
                        surr.h_all = surr.h_all + jnp.asarray(grad_res.H_grad_slots) * np.float32(g_unit)
                else:
                    surr.h_all = surr.h_all + jnp.asarray(grad_res.H_grad_slots)
            if use_uk:
                surr.pred_tot_raw_tr = surr.pred_tot_raw_tr + grad_prior_tot
                surr.pred_std_raw_tr = np.sqrt(surr.pred_std_raw_tr**2 + grad_prior_var)

            if has_mpnn_ch and self.active_mode != "scalar" and self.mpnn_targets_hist is not None:
                if self.active_mode == "pareto" and pareto_norm_w is not None and self.pareto_has_fold:
                    m_act = max(int(np.sum(pareto_scales > 1e-10 * max(float(np.max(pareto_scales)), 1e-300))), 1)
                    sgains = [max(0.25, min(float(m_act) * float(pareto_norm_w[b, 0]), 1.0)) for b in range(self.B_gen)]
                else:
                    sgains = [1.0] * self.B_gen
                # The recovery is part of the first objective, so its field takes that objective's units in the slots.
                units = float(pareto_raw_w[0, 0]) if pareto_raw_w is not None and self.pareto_has_fold else 1.0
                mpnn_r = fit_and_sample_mpnn_field(
                    seqs_hist=self.seqs_hist_pad[:T, :L],
                    mpnn_targets_hist=self.mpnn_targets_hist[:T],
                    mpnn_logp_hist=None if self.mpnn_logp_hist is None else self.mpnn_logp_hist[:T],
                    y_tot_hist=judged.merit,
                    basin_anchors=basin_ancs,
                    slot_to_basin=slot_bmap,
                    w_if=self.mpnn_w_if,
                    basis=self.basis,
                    free_mask_L=self.free_mask_L,
                    L_pad=self.L_pad,
                    rng=self.rng,
                    ell_b=min(0.60, float(np.sqrt(30.0 / n_free))),
                    slot_gains=sgains,
                )
                in_fold = self.active_mode == "pareto" and self.pareto_has_fold
                prior_parts.append((0 if in_fold else None, mpnn_r.posterior))
                surr.h_all = surr.h_all + jnp.asarray(mpnn_r.H_if_slots * units, jnp.float32)
                surr.pred_tot_raw_tr += mpnn_r.pred_mean_train
                surr.pred_std_raw_tr = np.sqrt(surr.pred_std_raw_tr**2 + mpnn_r.pred_std_train**2)
                surr.sigma_obs_tot = float(np.sqrt(surr.sigma_obs_tot**2 + mpnn_r.obs_noise_tot**2))

            for c, posterior in prior_parts:
                if posterior is not None:
                    draw = functools.partial(posterior.draw, n_draws=self._n_mc_samples, rng=self.rng)
                    surr.parts.append((c, lambda q, draw=draw: draw(q.seqs_pad[:, :L])))
            self._fit_constraints(seqs_pad_j, d2_global_j, crn_j, fit_step)
            loss_scale = (
                pareto_raw_w @ pareto_scales
                if pareto_raw_w is not None
                else np.full(self.B_gen, compute_objective_scales(self.y_tot_hist[:T, None])[1][0])
            )
            self._steer_to_feasible(
                surr,
                np.stack([basin_ancs[b] for b in slot_bmap]),
                np.where(loss_scale > 0.0, loss_scale, 1.0),
                pareto_scales,
                bool(np.any(judged.feasible)),
            )

            last_sigma_obs = surr.sigma_obs_tot
            ranked_ucb = self.tracker.rank_ucb_inc(
                surr.pred_tot_raw_tr, surr.pred_std_raw_tr, last_sigma_obs, active_seqs_pad=self.seqs_hist_pad[:T]
            )
            if self.active_mode != "pareto" and ranked_ucb:
                top_seq, top_y = ranked_ucb[0][4], ranked_ucb[0][1]
                if self.n_constraints:
                    h_top = seq_hash_pair(top_seq, L)
                    matches = [t for t in range(T) if seq_hash_pair(self.seqs_hist_pad[t], L) == h_top]
                    if matches:
                        top_y = float(np.mean(judged.merit[matches]))
                self.portfolio.sync_primary_anchor(top_seq, top_y, step)

            # 7) Layer-3 CRN tournament OR VoI verification + global scout + Potts-Gibbs proposal.
            obj_n_l3, con_n_l3 = self._is_noisy(last_sigma_obs, y_scale_cur, thresh=0.05)
            noise_l3 = obj_n_l3 or con_n_l3
            if closing and noise_l3 and step == n_steps - (2 if self.n_constraints else 1):
                pol_anc = (
                    self.portfolio.basins[0].anchor
                    if (self.active_mode == "pareto" and self.portfolio.basins)
                    else self.tracker.best_raw()[2]
                )
                pol_s, pol_e = self._run_potts(
                    surr,
                    jnp.asarray([0], jnp.int32),
                    jnp.asarray(pol_anc[None], jnp.int32),
                    jnp.asarray([self.portfolio.rho_min], jnp.float32),
                    all_restarts=True,
                )
                pol_best = np.asarray(pol_s[0, int(jnp.argmin(pol_e[0]))], jnp.int32)
                self.cur_seqs_pad = self.tracker.build_final_tournament(
                    B, ranked_ucb, self.basis.dist_aa, self.free_mask_L, polish_cand=pol_best
                )
                if self.active_mode == "pareto" and cfg.pareto_select == "knee" and self.portfolio.basins and B >= 2:
                    seen_fin = {tuple(row[:L].tolist()) for row in self.cur_seqs_pad}
                    rpos = B - 1
                    for pc in [b.anchor for b in self.portfolio.basins[:2]]:
                        if tuple(pc[:L].tolist()) not in seen_fin and rpos >= 1:
                            seen_fin.discard(tuple(self.cur_seqs_pad[rpos, :L].tolist()))
                            self.cur_seqs_pad[rpos] = pc.copy()
                            seen_fin.add(tuple(pc[:L].tolist()))
                            rpos -= 1
                self.jax_key, k_fin = jax.random.split(self.jax_key)
                self.cur_eval_keys = jnp.broadcast_to(k_fin[None], (B, *k_fin.shape))
                self.cur_key_ids = np.full(B, self.next_key_id, dtype=np.int32)
                self.next_key_id += 1
                final_tournament_done, has_prev_step = True, False
                bo_overhead_s += time.perf_counter() - t_bo0
                continue

            next_seqs, slot_basins = self._propose_batch(surr, judged, step)
            next_s = step + 1
            if not cfg.use_gradients or next_s >= n_steps or cfg.grad_every is not None:
                adaptive_next_grad = False
            else:
                since = next_s - last_grad_step
                cur_b = ranked_ucb[0][4] if (ranked_ucb and noise_l3) else self.tracker.best_raw()[2]
                d_mov = (
                    norm_chem_dist(cur_b, last_grad_anchor, self.basis.dist_aa, self.free_mask_L)
                    if last_grad_anchor is not None
                    else 1.0
                )
                adaptive_next_grad = (
                    since >= 2 and (d_mov >= 0.10 or fwd_stall >= 3 or since >= min(6, max(3, n_steps // 12)))
                    if grad_reliable
                    else (since >= min(12, max(6, n_steps // 4)) and next_s < n_steps - 2)
                )

            self._next_keys(True)
            last_slot_basins, has_prev_step, self.cur_seqs_pad = slot_basins, True, next_seqs
            bo_overhead_s += time.perf_counter() - t_bo0

        self._judge()  # measures violations over the whole history
        if self.checked is not None:
            best_tokens, best_loss = self.checked[:L].copy(), self.tracker.mean_loss(self.checked)
        elif final_tournament_done and not self.n_constraints:
            best_tokens, best_loss = self.tracker.select_final_winner(
                self.cur_seqs_pad, self.y_tot_hist[self.T - B : self.T], last_sigma_obs
            )
        else:
            best_loss, _, best_pad = self.tracker.best_raw()
            best_tokens = best_pad[:L].copy()

        pareto_front: tuple[ParetoPoint, ...] = ()
        if self.active_mode == "pareto" and self.T > 0:
            judged = self._judge()
            ff, ff_objs, ff_tots, ff_feas = self._front_aggregated(judged)
            order = np.argsort(
                ff_objs[:, 1]
                if (self.n_objs == 2 and self.pareto_has_fold)
                else np.mean(ff_objs[:, (1 if self.pareto_has_fold else 0) : self.n_objs], axis=1)
            )
            ff, ff_objs, ff_tots, ff_feas = ff[order], ff_objs[order], ff_tots[order], ff_feas[order]
            pareto_front = tuple(
                ParetoPoint(
                    tokens=self.seqs_hist_pad[int(i), :L].copy(),
                    objectives=tuple(float(v) for v in obj_row),
                    total=float(tot_val),
                    eval_idx=int(i),
                    feasible=bool(is_feas),
                    constraint_values=self.tracker.constraint_values(self.seqs_hist_pad[int(i)]),
                )
                for i, obj_row, tot_val, is_feas in zip(ff, ff_objs, ff_tots, ff_feas, strict=True)
            )
            if cfg.pareto_select == "knee" and np.any(judged.feasible) and self.checked is None:
                kpos = self._knee_pos(ff_objs)
                best_tokens, best_loss = self.seqs_hist_pad[int(ff[kpos]), :L].copy(), float(ff_tots[kpos])

        return BOResult(
            best_one_hot=jax.nn.one_hot(jnp.asarray(best_tokens, jnp.int32), 20, dtype=jnp.float32),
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
    config: BOConfig | None = None,
    pareto: bool = True,
    use_gradients: bool | None = None,
    trajectory_fn: Callable[[dict[str, Any], jax.Array], Any] | None = None,
    stop_fn: Callable[[dict[str, Any], jax.Array], bool] | None = None,
    max_wall_s: float | None = None,
) -> BOResult:
    """Optimize discrete protein sequences with Gaussian Bayesian optimization.

    Automatically dispatches from the objective's declared channel structure:

    - Multi-channel structure losses (binders, cross-species, on/off-target ``Combination``) run
      scale-invariant $M$-objective Pareto BO when ``pareto=True`` (or 1-channel structured BO
      when ``pareto=False``).
    - Single-channel structure losses (monomers or interface-only objectives) run 1-channel
      structured Woodbury-Schur BO.
    - Plain ``BatchLoss`` objectives and black-box callables run the warped scalar GP.

    ``Constraint(term, upper=...)`` terms, ``OffTargetIPTM`` and ``TargetTemplateRMSD`` with a positive tolerance are
    constraints: each gets its own Gaussian process on the raw metric and no objective axis. Its weight must be positive
    and only scales the penalty of the soft gradient phase. A subclass that overrides only their ``__call__`` stays an
    objective.

    Parameters
    ----------
    loss:
        A :class:`~mufold.design.StructureDesignLoss`, ``Combination`` of losses, ``BatchLoss``,
        :class:`~mufold.design.bo.TelemetryEvaluator`, or callable ``(x[B, L, 20], *, key) -> (values[B], aux)``.
    x:
        Optional initial batch ``[B, L, 20]`` (one-hot or soft simplex probabilities). Required when
        ``fixed_mask`` marks any fixed positions; otherwise sampled from the UniRef50 background.
    n_steps:
        Number of optimization iterations after step 0 (evaluates ``(n_steps + 1) * B`` sequences).
    key:
        JAX PRNG key seeding both surrogate sampling and objective evaluation.
    length:
        Design sequence length ``L``. Inferred automatically from ``x`` or a ``StructureDesignLoss``.
    batch_size:
        Number of parallel designs per step when ``x`` is ``None`` (default ``4``).
    fixed_mask:
        Optional boolean ``[L]`` or ``[B, L]`` mask marking fixed scaffold positions (shared across
        the batch). Fixed positions retain their initial one-hot identities even if ``letter_mask``
        forbids that residue at designed positions (e.g. conserved VHH framework cysteines).
    letter_mask:
        Optional boolean ``[20]`` mask forbidding amino acids (in ``AMINO_ACIDS`` order) at free positions.
    config:
        Optional :class:`BOConfig` controlling Pareto selection, gradient usage, soft-phase budget, final
        verification, and history window size.
    pareto:
        When ``True`` (default), optimize multi-channel objectives as an $M$-objective Pareto frontier.
        Set ``False`` to optimize the scalarized weighted sum as a single objective.
    use_gradients:
        Convenience override for ``config.use_gradients``. ``False`` (default) runs purely
        derivative-free BO; ``True`` enables self-calibrating Hermite gradient conditioning and
        adaptive Soft-to-Hard continuation on differentiable models, in every mode.
    trajectory_fn:
        Optional callback ``(metrics_dict, evaluated_x) -> Any`` recorded after each step.
    stop_fn:
        Optional early-stopping predicate ``(metrics_dict, evaluated_x) -> bool``.
    max_wall_s:
        Optional wall-clock budget in seconds; stops cleanly after the step that reaches it.

    Returns
    -------
    BOResult
        Contains ``best_one_hot``, ``best_tokens``, ``best_sequence``, ``best_loss``,
        ``final_batch``, ``history_best``, ``pareto_front`` (non-empty in Pareto mode), ``feasible``,
        ``constraint_values``, and timing.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
        raise ValueError("n_steps must be a nonnegative integer")
    if not isinstance(pareto, bool):
        raise ValueError("pareto must be a boolean")
    if max_wall_s is not None and (not np.isfinite(max_wall_s) or max_wall_s <= 0.0):
        raise ValueError("max_wall_s must be positive and finite, or None")

    cfg = config or BOConfig()
    if use_gradients is not None:
        cfg = replace(cfg, use_gradients=use_gradients)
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
    )
    return runner.run(trajectory_fn=trajectory_fn, stop_fn=stop_fn, max_wall_s=max_wall_s)
