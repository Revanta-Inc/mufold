import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.design.optimizers import COMPILER_OPTIONS
from mufold.design.outputs import OutputCapabilities, OutputRequirements
from mufold.design.structure import (
    OutputCombination,
    OutputConstraint,
    OutputLoss,
    StructureOutput,
    _PairRestraint,
    check_distogram_cutoffs,
)
from mufold.distributions import DistanceDistribution
from mufold.nn.recycling import RecyclingState
from mufold.prediction import StructurePrediction
from mufold.progress import check_aborted

_BETA1 = 0.8
_BETA2 = 0.99
_MAX_PAIR_STEP_MULT = 5.0
EMBED_COMPILER_OPTIONS = {**COMPILER_OPTIONS, "xla_gpu_autotune_level": 0}

PairScope = Literal["all", "interchain", "local"]
ConfidenceTrunk = Literal["unsteered", "steered"]
OffsetParams = jax.Array | tuple[jax.Array, jax.Array]


@dataclass(frozen=True)
class SteeringConfig:
    """Each round adds a scaled offset to the anchor pair state. Look-ahead passes evaluate that change before the trunk
    resumes.
    """

    steps: int = 30
    lr: float = 0.08
    tolerance: float | None = None
    release: int = 1
    lookahead: int | tuple[int, ...] = 2
    rounds: int = 2
    pass1_weight: float = 0.25
    jsd_weight: float = 0.3
    reg_weight: float = 0.05
    max_pair_norm: float | None = 3.0
    lr_floor: float = 0.1
    jsd_entropy_weighting: bool = True
    jsd_interchain_weight: float = 0.25
    rank: int | None = None
    pair_scope: PairScope = "all"
    confidence_trunk: ConfidenceTrunk = "unsteered"
    # Optional objective readouts on unforced passes of the same carry. Sampling still uses release.
    probe_releases: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.probe_releases, tuple) or any(type(n) is not int or n < 1 for n in self.probe_releases):
            raise ValueError("probe_releases must be a tuple of positive integer depths")
        for name, minimum in (("steps", 0), ("release", 1), ("rounds", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if isinstance(self.lookahead, tuple):
            if len(self.lookahead) != self.rounds or any(type(n) is not int or n < 1 for n in self.lookahead):
                raise ValueError("lookahead must be a tuple of length rounds with integer entries >= 1")
        elif isinstance(self.lookahead, bool) or not isinstance(self.lookahead, int) or self.lookahead < 1:
            raise ValueError("lookahead must be an integer >= 1 or a tuple of length rounds")
        if self.rank is not None and (isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1):
            raise ValueError("rank must be a positive integer or None")
        if self.pair_scope not in ("all", "interchain", "local"):
            raise ValueError("pair_scope must be 'all', 'interchain', or 'local'")
        if self.confidence_trunk not in ("unsteered", "steered"):
            raise ValueError("confidence_trunk must be 'unsteered' or 'steered'")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        for name in ("lr_floor", "jsd_interchain_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if not isinstance(self.jsd_entropy_weighting, bool):
            raise ValueError("jsd_entropy_weighting must be boolean")
        if self.tolerance is not None and not math.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite or None")
        if not math.isfinite(self.pass1_weight) or not (0.0 <= self.pass1_weight <= 1.0):
            raise ValueError("pass1_weight must be finite and in [0, 1]")
        for name in ("jsd_weight", "reg_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.max_pair_norm is not None and (not math.isfinite(self.max_pair_norm) or self.max_pair_norm <= 0):
            raise ValueError("max_pair_norm must be finite and positive, or None")

    def lookahead_for(self, n_rounds: int) -> tuple[int, ...]:
        if isinstance(self.lookahead, int):
            return (self.lookahead,) * n_rounds
        return self.lookahead[:n_rounds]

    @property
    def extra_passes(self) -> int:
        """Maximum depth added after the initial anchor, for depth-matched unsteered controls."""
        if self.steps == 0:
            return 0
        n_rounds = min(self.rounds, self.steps)
        return n_rounds - 1 + self.lookahead_for(n_rounds)[-1] + self.release


DEFAULT_STEERING_CONFIG = SteeringConfig()


class TrunkState(eqx.Module):
    output: Any
    carry: RecyclingState
    distribution: DistanceDistribution

    def sampling_output_like(self, native: Any) -> Any:
        return jax.tree.map(lambda released, original: released.astype(original.dtype), self.output, native)


class SteeringAdapter(Protocol):
    def advance(self, carry: RecyclingState, *, key: jax.Array) -> TrunkState: ...


@dataclass(frozen=True)
class SteeringReport:
    loss_before: float
    loss_at_zero_offset: float
    loss_before_release: float
    loss_after_release: float
    loss_curve: np.ndarray
    steps: int
    offset_rms: float
    scale: float
    seconds_per_step: float | None
    metrics_before: dict[str, Any]
    metrics_before_release: dict[str, Any]
    metrics_after_release: dict[str, Any]
    sampled_pair_distances: np.ndarray | None = None
    sampled_pair_satisfied: np.ndarray | None = None
    sampled_pair_violation: np.ndarray | None = None
    max_pair_offset_rms: float = 0.0
    distogram_jsd: float = 0.0
    release_metrics: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def probabilities_before(self) -> np.ndarray | None:
        return self.metrics_before.get("pair_probability")

    @property
    def probabilities_before_release(self) -> np.ndarray | None:
        return self.metrics_before_release.get("pair_probability")

    @property
    def probabilities_after(self) -> np.ndarray | None:
        return self.metrics_after_release.get("pair_probability")

    @property
    def effective_cutoff(self) -> float | None:
        value = self.metrics_after_release.get("effective_cutoff")
        return None if value is None else float(value)

    @property
    def effective_range(self) -> np.ndarray | None:
        return self.metrics_after_release.get("effective_range")

    @property
    def contact_probability(self) -> np.ndarray | None:
        return self.metrics_after_release.get("contact_probability")


def sampled_report(prediction: StructurePrediction, report: SteeringReport) -> SteeringReport:
    """Measure direct pair restraints on native distogram atoms in sampling order."""
    metrics = report.metrics_after_release
    if "pairs" not in metrics or ("contact" not in metrics and "requested_range" not in metrics):
        return report
    pairs = np.asarray(metrics["pairs"])
    distribution = prediction.distogram_distribution
    if distribution is None:
        raise ValueError("sampled contact checks require the prediction's native token mask")
    # Samples omit padding rows; objective indices refer to the prepared axis.
    token_mask = (
        prediction.job.token_mask
        if prediction.job is not None and hasattr(prediction.job, "token_mask")
        else distribution.token_mask
    )
    compact = np.cumsum(np.asarray(token_mask, bool)) - 1
    sample_pairs = compact[pairs]
    indices = prediction.job.distogram_atom if prediction.job is not None else None
    distances = []
    for sample in prediction.samples():
        if indices is not None:
            representatives = np.where(indices[:, None] >= 0, sample.atoms.coord[indices], np.nan)
        else:
            # Without native metadata a single-atom token still has an unambiguous representative.
            representatives = np.full((sample.n_token, 3), np.nan, dtype=np.float32)
            for row in np.unique(sample_pairs):
                atoms = sample.atoms[sample.atom_token == row]
                if sample.token_mol_type[row] == "protein":
                    atoms = atoms[(atoms.atom_name == "CB") | ((atoms.res_name == "GLY") & (atoms.atom_name == "CA"))]
                if len(atoms) == 1:
                    representatives[row] = atoms.coord[0]
        distances.append(
            np.linalg.norm(representatives[sample_pairs[:, 0]] - representatives[sample_pairs[:, 1]], axis=-1)
        )
    distances = np.asarray(distances)
    if "requested_range" in metrics:
        lower, upper = np.asarray(metrics["requested_range"]).T
        satisfied = (lower <= distances) & (distances <= upper)
        violation = np.where(
            np.isfinite(distances),
            np.maximum(lower - distances, 0.0) + np.maximum(distances - upper, 0.0),
            np.inf,
        )
    else:
        cutoff = float(metrics["effective_cutoff"])
        contact = np.asarray(metrics["contact"], bool)[None]
        contacts = distances <= cutoff
        satisfied = np.isfinite(distances) & (contacts == contact)
        violation = np.where(
            np.isfinite(distances),
            np.where(contact, np.maximum(distances - cutoff, 0.0), np.maximum(cutoff - distances, 0.0)),
            np.inf,
        )
    return replace(
        report,
        sampled_pair_distances=distances,
        sampled_pair_satisfied=satisfied,
        sampled_pair_violation=violation,
    )


def pair_diagnostics(report: SteeringReport) -> dict[str, np.ndarray]:
    """Per-pair steering diagnostics to flag unsatisfied or conflicting restraints."""
    out: dict[str, np.ndarray] = {}
    if report.probabilities_before is not None:
        out["probability_before"] = np.asarray(report.probabilities_before, dtype=np.float32)
    if report.probabilities_after is not None:
        out["probability_after"] = np.asarray(report.probabilities_after, dtype=np.float32)
    if "pair_loss" in report.metrics_after_release:
        out["pair_loss"] = np.asarray(report.metrics_after_release["pair_loss"], dtype=np.float32)
    if report.sampled_pair_satisfied is not None:
        out["sample_satisfaction_rate"] = np.asarray(report.sampled_pair_satisfied, dtype=np.float32).mean(axis=0)
    if report.sampled_pair_violation is not None:
        out["mean_violation"] = np.asarray(report.sampled_pair_violation, dtype=np.float32).mean(axis=0)
    return out


def restraint_ranking(
    prediction: StructurePrediction,
    report: SteeringReport,
    *,
    violation_weight: float = 1.0,
) -> np.ndarray:
    """Rank samples by restraint satisfaction/violation combined with model confidence."""
    if not math.isfinite(violation_weight) or violation_weight < 0:
        raise ValueError("violation_weight must be finite and >= 0")
    samples = prediction.samples()
    n = len(samples)
    conf = np.array(
        [0.0 if s.ranking_score is None or not math.isfinite(s.ranking_score) else s.ranking_score for s in samples],
        dtype=np.float64,
    )
    if report.sampled_pair_violation is None or report.sampled_pair_satisfied is None:
        return np.argsort(-conf, kind="stable")
    sat_rate = np.asarray(report.sampled_pair_satisfied, dtype=np.float64).mean(axis=-1)
    mean_viol = np.asarray(report.sampled_pair_violation, dtype=np.float64).mean(axis=-1)
    score = conf - violation_weight * mean_viol
    # Primary key: higher satisfaction rate, secondary: higher confidence-minus-violation score.
    order = sorted(range(n), key=lambda i: (-sat_rate[i], -score[i], i))
    return np.asarray(order, dtype=np.int64)


def _validate_objective(objective: OutputLoss, distribution: DistanceDistribution) -> None:
    OutputCapabilities(OutputRequirements(distogram=True)).validate(objective.requirements)
    if objective.requires_sequence:
        raise ValueError("steering requires an objective independent of sequence")
    check_distogram_cutoffs(
        objective.distogram_cutoffs,
        distribution.boundaries,
        label="model's last finite bin boundary",
    )


def bypass_report(objective: OutputLoss, distribution: DistanceDistribution) -> SteeringReport:
    """Describe a zero-step prediction without running another trunk pass."""
    distribution = hpf_jax.to_jax(distribution)
    _validate_objective(objective, distribution)
    rows = jnp.asarray(np.flatnonzero(distribution.token_mask))
    loss, metrics = objective(jnp.zeros((rows.size, 20)), _output(distribution, rows), key=jax.random.key(0))
    value, metrics = float(loss), jax.device_get(metrics)
    return SteeringReport(value, value, value, value, np.empty(0), 0, 0.0, 0.0, None, metrics, metrics, metrics)


def _output(distribution: DistanceDistribution, rows: jax.Array) -> StructureOutput:
    logits = jnp.asarray(distribution.logits, jnp.float32)
    n = logits.shape[0]
    return StructureOutput(
        distogram_logits=logits,
        distogram_bins=None if distribution.bins is None else jnp.asarray(distribution.bins),
        distogram_boundaries=None if distribution.boundaries is None else jnp.asarray(distribution.boundaries),
        full_sequence=jnp.zeros((n, 20)),
        residue_idx=jnp.asarray(distribution.token_index),
        asym_id=jnp.zeros(n, jnp.int32) if distribution.asym_id is None else jnp.asarray(distribution.asym_id),
        token_mask=jnp.asarray(distribution.token_mask),
        binder_rows=rows,
        target_rows=rows,
        shared_contact_rows=distribution.asym_id is not None,
    )


def _evaluate(objective: OutputLoss, state: TrunkState, rows: jax.Array, key: jax.Array) -> tuple:
    return objective(jnp.zeros((rows.size, 20)), _output(state.distribution, rows), key=key)


@hpf_jax.filter_jit
def _jsd_weights(distribution: DistanceDistribution, entropy_weighting: bool, interchain_weight: float) -> jax.Array:
    """Normalized preservation weights from the unsteered anchor."""
    weights = jnp.asarray(distribution.pair_mask, jnp.float32)
    if entropy_weighting:
        p = jnp.asarray(distribution.probabilities, jnp.float32)
        # KL(p || uniform) / log(K) equals 1 - H(p) / log(K), and is zero for a uniform pair.
        k = p.shape[-1]
        certainty = jnp.sum(p * jnp.log(jnp.maximum(p * k, 1e-30)), axis=-1) / math.log(k) if k > 1 else 0.0
        weights = jnp.where(distribution.pair_mask, jnp.clip(certainty, 0.0, 1.0), 0.0)
    if distribution.asym_id is not None and interchain_weight != 1.0:
        chain = jnp.asarray(distribution.asym_id)
        weights *= jnp.where(chain[:, None] == chain[None, :], 1.0, interchain_weight)
    total = weights.sum()
    return weights / jnp.where(total > 0, total, 1.0)


@hpf_jax.filter_jit
def _jsd_distogram(ref_probs: jax.Array, logits: jax.Array | np.ndarray, weights: jax.Array) -> jax.Array:
    """Weighted mean Jensen-Shannon divergence for normalized pair weights."""
    valid = weights[..., None] > 0
    p = jnp.where(valid, ref_probs, 0.0)
    log_q = jax.nn.log_softmax(jnp.where(valid, jnp.asarray(logits, jnp.float32), 0.0), axis=-1)
    q = jnp.exp(log_q)
    log_m = jnp.log(jnp.maximum(0.5 * (p + q), 1e-30))
    kl_pm = jnp.sum(p * (jnp.log(jnp.maximum(p, 1e-30)) - log_m), axis=-1)
    kl_qm = jnp.sum(q * (jnp.where(q > 0, log_q, 0.0) - log_m), axis=-1)
    jsd = jnp.maximum(0.5 * (kl_pm + kl_qm), 0.0)
    return (jsd * weights).sum()


def _advance_body(adapter: SteeringAdapter, carry: RecyclingState, key: jax.Array) -> TrunkState:
    # Probe and release with the same differentiable kernels as the gradient.
    with hpf_jax.allow_fp8(False):
        return adapter.advance(carry, key=key)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _advance(adapter: SteeringAdapter, carry: RecyclingState, key: jax.Array) -> TrunkState:
    return _advance_body(adapter, carry, key)


def _restraint_tokens(objective: OutputLoss) -> np.ndarray:
    if isinstance(objective, _PairRestraint):
        return np.unique(np.asarray(objective.pairs, dtype=np.int64))
    if isinstance(objective, OutputConstraint):
        return _restraint_tokens(objective.term)
    if isinstance(objective, OutputCombination):
        parts = [p for t in objective.terms if (p := _restraint_tokens(t)).size]
        return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
    return np.empty(0, dtype=np.int64)


def _scoped_pair_mask(distribution: DistanceDistribution, objective: OutputLoss, scope: PairScope) -> jax.Array:
    mask = np.asarray(distribution.token_mask, bool)
    valid = mask[:, None] & mask[None, :]
    if scope == "all":
        return jnp.asarray(valid)[..., None]
    if scope == "interchain":
        if distribution.asym_id is None:
            raise ValueError("pair_scope='interchain' requires chain IDs (asym_id)")
        chain = np.asarray(distribution.asym_id)
        scoped = valid & (chain[:, None] != chain[None, :])
        if not scoped.any():
            raise ValueError("pair_scope='interchain' requires at least two chains")
        return jnp.asarray(scoped)[..., None]
    tokens = _restraint_tokens(objective)
    if tokens.size == 0:
        raise ValueError("pair_scope='local' requires an objective with explicit pair restraints")
    if (tokens < 0).any() or (tokens >= mask.size).any() or not mask[tokens].all():
        raise ValueError("pair_scope='local' restraint token index is out of range")
    active = np.zeros(mask.size, dtype=bool)
    active[tokens] = True
    return jnp.asarray(valid & (active[:, None] | active[None, :]))[..., None]


def _materialize_offset(params: OffsetParams, pair_mask: jax.Array) -> jax.Array:
    if isinstance(params, tuple):
        u, v = params
        delta = jnp.einsum("irc,jrc->ijc", u, v) / math.sqrt(u.shape[1])
    else:
        delta = params
    return jnp.where(pair_mask, delta, 0.0)


def _init_params(z0: jax.Array, token_mask: jax.Array, rank: int | None, key: jax.Array) -> OffsetParams:
    if rank is None:
        return jnp.zeros_like(z0)
    n, c = z0.shape[0], z0.shape[-1]
    u = jnp.zeros((n, rank, c), dtype=jnp.float32)
    v = jnp.where(token_mask[:, None, None], jax.random.normal(key, (n, rank, c), dtype=jnp.float32), 0.0)
    return (u, v)


def _step_leaf(
    param: jax.Array,
    grad: jax.Array,
    m: jax.Array,
    v: jax.Array,
    mask: jax.Array,
    step_num: jax.Array,
    lr_t: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    g = jnp.where(mask, grad, 0.0)
    elem_count = jnp.maximum(mask.sum(dtype=jnp.float32) * (param.size // mask.size), 1.0)
    g_rms2 = jnp.square(g).sum() / elem_count
    m_new = _BETA1 * m + (1.0 - _BETA1) * g
    v_new = _BETA2 * v + (1.0 - _BETA2) * g_rms2
    m_hat = m_new / (1.0 - _BETA1**step_num)
    v_hat = v_new / (1.0 - _BETA2**step_num)
    step_vec = lr_t * m_hat / jnp.maximum(jnp.sqrt(v_hat), 1e-12)
    s_rms = jnp.sqrt(jnp.mean(jnp.square(step_vec), axis=-1, keepdims=True) + 1e-12)
    step_vec = step_vec * jnp.minimum(1.0, (_MAX_PAIR_STEP_MULT * lr_t) / s_rms)
    return jnp.where(mask, param - step_vec, 0.0), m_new, v_new


@hpf_jax.filter_jit
def _opt_step(
    params: OffsetParams,
    grad: OffsetParams,
    m_buf: OffsetParams,
    v_buf: OffsetParams,
    param_mask: jax.Array,
    pair_mask: jax.Array,
    step_num: jax.Array,
    lr_t: jax.Array,
    max_pair_norm: float | None,
) -> tuple[OffsetParams, OffsetParams, OffsetParams]:
    leaves, treedef = jax.tree.flatten(params)
    stepped = [
        _step_leaf(p, g, m, v, param_mask, step_num, lr_t)
        for p, g, m, v in zip(
            leaves, jax.tree.leaves(grad), jax.tree.leaves(m_buf), jax.tree.leaves(v_buf), strict=True
        )
    ]
    new_p = [s[0] for s in stepped]
    if max_pair_norm is not None:
        if len(new_p) == 2:
            delta = _materialize_offset((new_p[0], new_p[1]), pair_mask)
            max_p = jnp.sqrt(jnp.max(jnp.mean(jnp.square(delta), axis=-1)) + 1e-12)
            new_p[0] = new_p[0] * jnp.minimum(1.0, max_pair_norm / max_p)
        else:
            p_rms = jnp.sqrt(jnp.mean(jnp.square(new_p[0]), axis=-1, keepdims=True) + 1e-12)
            new_p[0] = new_p[0] * jnp.minimum(1.0, max_pair_norm / p_rms)
    return (
        treedef.unflatten(new_p),
        treedef.unflatten([s[1] for s in stepped]),
        treedef.unflatten([s[2] for s in stepped]),
    )


class _RoundEvaluation(NamedTuple):
    first: TrunkState
    last: TrunkState
    total: jax.Array
    task: jax.Array
    satisfied: jax.Array


class _RoundLoss(eqx.Module):
    objective: OutputLoss
    rows: jax.Array
    pair_mask: jax.Array
    scale: jax.Array
    elem_count: jax.Array
    reference: tuple[jax.Array, jax.Array] | None  # reference probabilities and normalized weights
    pass1_weight: float = eqx.field(static=True)
    jsd_weight: float = eqx.field(static=True)
    reg_weight: float = eqx.field(static=True)

    def task(self, state: TrunkState, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        loss, metrics = _evaluate(self.objective, state, self.rows, key)
        satisfied = self.objective.margin_satisfied(metrics)
        return loss, jnp.array(False) if satisfied is None else satisfied

    def __call__(
        self,
        adapter: SteeringAdapter,
        anchor: RecyclingState,
        offset: OffsetParams,
        keys: tuple[jax.Array, ...],
        *,
        advance: Callable[[SteeringAdapter, RecyclingState, jax.Array], TrunkState] = _advance_body,
    ) -> _RoundEvaluation:
        masked = _materialize_offset(offset, self.pair_mask)
        step = eqx.filter_checkpoint(advance) if len(keys) > 1 and hpf_jax.is_differentiating() else advance
        first = step(adapter, RecyclingState(anchor.s, anchor.z + self.scale * masked), keys[0])
        task_loss, satisfied = self.task(first, keys[0])
        last = first
        for key in keys[1:-1]:
            last = step(adapter, last.carry, key)
        if len(keys) > 1:
            last = advance(adapter, last.carry, keys[-1])
            last_loss, last_satisfied = self.task(last, keys[-1])
            task_loss = self.pass1_weight * task_loss + (1 - self.pass1_weight) * last_loss
            satisfied = satisfied & last_satisfied
        total = task_loss
        if self.reference is not None:
            p, weights = self.reference
            total = total + self.jsd_weight * _jsd_distogram(p, last.distribution.logits, weights)
        if self.reg_weight > 0:
            total = total + self.reg_weight * (0.5 * jnp.square(masked).sum() / self.elem_count)
        return _RoundEvaluation(first, last, total, task_loss, satisfied)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _gradient(
    loss: _RoundLoss,
    adapter: SteeringAdapter,
    anchor: RecyclingState,
    offset: OffsetParams,
    keys: tuple[jax.Array, ...],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, OffsetParams]:
    def loss_fn(delta: OffsetParams) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        result = loss(adapter, anchor, delta, keys)
        return result.total, (result.task, result.satisfied)

    (total, (task, satisfied)), grad = jax.value_and_grad(loss_fn, has_aux=True)(offset)
    g_norm = jnp.sqrt(sum((jnp.square(g).sum() for g in jax.tree.leaves(grad)), jnp.float32(0.0)))
    return total, task, satisfied, g_norm, grad


def steer(
    adapter: SteeringAdapter,
    initial: TrunkState,
    objective: OutputLoss,
    *,
    key: jax.Array,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[TrunkState, SteeringReport]:
    initial = hpf_jax.to_jax(initial)
    _validate_objective(objective, initial.distribution)
    mask = np.asarray(initial.distribution.token_mask, bool)
    if not mask.any():
        raise ValueError("steering needs at least one real token")
    token_mask = jnp.asarray(mask)
    rows = jnp.asarray(np.flatnonzero(mask))
    valid_pair_mask = jnp.asarray(mask[:, None] & mask[None, :])[..., None]
    opt_pair_mask = _scoped_pair_mask(initial.distribution, objective, config.pair_scope)
    anchor0 = jax.tree.map(jax.lax.stop_gradient, initial.carry)
    z0 = anchor0.z.astype(jnp.float32)
    valid_pair_count = valid_pair_mask.sum(dtype=jnp.float32)
    valid_elem_count = valid_pair_count * z0.shape[-1]
    opt_elem_count = opt_pair_mask.sum(dtype=jnp.float32) * z0.shape[-1]
    mean = jnp.where(valid_pair_mask, z0, 0).sum() / valid_elem_count
    scale = jnp.sqrt(jnp.where(valid_pair_mask, (z0 - mean) ** 2, 0).sum() / valid_elem_count)
    # A constant/zero carry has no empirical scale; use unit scale in that case.
    scale = jnp.where(scale > 0, scale, 1.0)

    def evaluate(state: TrunkState) -> tuple[jax.Array, dict]:
        return _evaluate(objective, state, rows, key)

    before, metrics_before = evaluate(initial)
    before = float(before)
    if not math.isfinite(before):
        raise ValueError("initial steering loss is not finite")
    curve: list[float] = []
    timings: list[float] = []
    updates = 0
    probe_key = jax.random.fold_in(key, 0)
    off_rms_sq: list[float] = []
    max_pair_rms = 0.0
    distogram_jsd = 0.0

    release_metrics = {}
    if config.steps:
        with hpf_jax.allow_fp8(False):
            n_rounds = min(config.rounds, config.steps)
            base_steps, rem = divmod(config.steps, n_rounds)
            round_steps = [base_steps + (1 if r < rem else 0) for r in range(n_rounds)]
            lookaheads = config.lookahead_for(n_rounds)

            # Keep one unsteered carry indexed by depth so curriculum lookaheads stay depth-matched.
            depth = max(r + la for r, la in enumerate(lookaheads))
            probe_keys = tuple(jax.random.fold_in(probe_key, d) for d in range(depth)) if depth > 1 else (probe_key,)
            zero_states: list[TrunkState] = [initial]

            def zero_at(target_depth: int) -> TrunkState:
                while len(zero_states) <= target_depth:
                    check_aborted()
                    zero_states.append(_advance(adapter, zero_states[-1].carry, probe_keys[len(zero_states) - 1]))
                return zero_states[target_depth]

            weights = (
                _jsd_weights(initial.distribution, config.jsd_entropy_weighting, config.jsd_interchain_weight)
                if config.jsd_weight > 0
                else None
            )
            cur_anchor = anchor0
            probed = initial
            zero_state = initial
            stopped_early = False
            deterministic = bool(getattr(adapter, "deterministic", False))
            param_mask = opt_pair_mask if config.rank is None else token_mask[:, None, None]

            for rnd, (n_steps, la) in enumerate(zip(round_steps, lookaheads, strict=True)):
                fixed_keys = probe_keys[rnd : rnd + la]
                zero_state = zero_at(rnd + la)
                reference = None if weights is None else (jnp.asarray(zero_state.distribution.probabilities), weights)
                loss = _RoundLoss(
                    objective,
                    rows,
                    opt_pair_mask,
                    scale,
                    opt_elem_count,
                    reference,
                    config.pass1_weight,
                    config.jsd_weight,
                    config.reg_weight,
                )
                r_key = key if n_rounds == 1 else jax.random.fold_in(key, 1000 + rnd)

                offset = _init_params(z0, token_mask, config.rank, jax.random.fold_in(r_key, 0))
                m_buf = jax.tree.map(jnp.zeros_like, offset)
                v_buf = jax.tree.map(lambda _: jnp.zeros((), dtype=jnp.float32), offset)
                best_offset = offset
                best_total = float("inf")
                best_is_last = True
                fixed_eval = None
                round_updates = 0

                for step in range(n_steps):
                    check_aborted()
                    began = time.perf_counter()
                    step_key = jax.random.fold_in(r_key, step + 1)
                    step_keys = tuple(jax.random.fold_in(step_key, i) for i in range(la)) if la > 1 else (step_key,)
                    total, task_loss, satisfied, g_norm, grad = _gradient(loss, adapter, cur_anchor, offset, step_keys)
                    total_h, task_h, sat_h, norm_h = jax.device_get((total, task_loss, satisfied, g_norm))
                    timings.append(time.perf_counter() - began)
                    total_f, task_f, norm = float(total_h), float(task_h), float(norm_h)
                    if not math.isfinite(total_f) or not math.isfinite(task_f) or not math.isfinite(norm):
                        raise FloatingPointError("nonfinite steering loss or gradient")
                    curve.append(task_f)
                    if total_f < best_total:
                        best_total = total_f
                        best_offset = offset
                        best_is_last = True

                    at_tolerance = config.tolerance is not None and task_f <= config.tolerance
                    reached_margin = bool(sat_h)
                    if reached_margin or at_tolerance:
                        if deterministic:
                            stopped_early = at_tolerance
                            best_is_last = True
                            break
                        probe = loss(adapter, cur_anchor, offset, fixed_keys, advance=_advance)
                        stopped_early = (
                            at_tolerance and config.tolerance is not None and float(probe.task) <= config.tolerance
                        )
                        if stopped_early or (reached_margin and bool(probe.satisfied)):
                            fixed_eval = probe
                            best_is_last = True
                            break
                        del probe
                    if norm == 0.0:
                        if reached_margin:  # The optimization draw cleared the margin but the fixed probe missed.
                            continue
                        break

                    round_updates += 1
                    cosine = 0.5 * (1.0 + math.cos(math.pi * step / n_steps))
                    lr_t = config.lr * (config.lr_floor + (1 - config.lr_floor) * cosine)
                    offset, m_buf, v_buf = _opt_step(
                        offset,
                        grad,
                        m_buf,
                        v_buf,
                        param_mask,
                        opt_pair_mask,
                        jnp.asarray(round_updates, jnp.float32),
                        jnp.asarray(lr_t, jnp.float32),
                        config.max_pair_norm,
                    )
                    best_is_last = False

                if fixed_eval is None:
                    check_aborted()
                    fixed_eval = loss(adapter, cur_anchor, offset, fixed_keys, advance=_advance)
                chosen_off = offset
                if not best_is_last and (not deterministic or best_total < float(fixed_eval.total)):
                    check_aborted()
                    candidate = loss(adapter, cur_anchor, best_offset, fixed_keys, advance=_advance)
                    if float(candidate.total) < float(fixed_eval.total):
                        fixed_eval = candidate
                        chosen_off = best_offset
                    del candidate

                chosen_delta = _materialize_offset(chosen_off, opt_pair_mask)
                off_rms_sq.append(float(jnp.square(chosen_delta).sum() / valid_elem_count))
                max_pair_rms = max(max_pair_rms, float(jnp.sqrt(jnp.max(jnp.mean(jnp.square(chosen_delta), axis=-1)))))
                probed = fixed_eval.last
                cur_anchor = jax.tree.map(jax.lax.stop_gradient, fixed_eval.first.carry)
                del fixed_eval
                updates += round_updates
                if stopped_early:
                    break

            loss_at_zero = float(evaluate(zero_state)[0])
            pre_release, metrics_pre = evaluate(probed)
            probe_state = released = probed
            for step in range(max((config.release, *config.probe_releases))):
                check_aborted()
                release_key = jax.random.fold_in(probe_key, max(200, depth) + step)
                probe_state = _advance(adapter, probe_state.carry, release_key)
                if step < config.release:
                    zero_state = _advance(adapter, zero_state.carry, release_key)
                    released = probe_state
                if step + 1 in config.probe_releases:
                    release_metrics[step + 1] = jax.device_get(evaluate(probe_state)[1])
            after, metrics_after = evaluate(released)
            distogram_jsd = float(
                _jsd_distogram(
                    jnp.asarray(zero_state.distribution.probabilities),
                    released.distribution.logits,
                    valid_pair_mask[..., 0] / valid_pair_count,
                )
            )
    else:
        loss_at_zero = before
        released = initial
        pre_release, after = before, before
        metrics_pre = metrics_after = metrics_before
    if not math.isfinite(float(pre_release)) or not math.isfinite(float(after)):
        raise FloatingPointError("nonfinite released steering loss")
    report = SteeringReport(
        loss_before=before,
        loss_at_zero_offset=loss_at_zero,
        loss_before_release=float(pre_release),
        loss_after_release=float(after),
        loss_curve=np.asarray(curve),
        steps=updates,
        offset_rms=float(math.sqrt(sum(off_rms_sq) / len(off_rms_sq))) if off_rms_sq else 0.0,
        scale=float(scale),
        seconds_per_step=float(np.median(timings[1:])) if len(timings) > 1 else None,
        metrics_before=jax.device_get(metrics_before),
        metrics_before_release=jax.device_get(metrics_pre),
        metrics_after_release=jax.device_get(metrics_after),
        max_pair_offset_rms=max_pair_rms,
        distogram_jsd=distogram_jsd,
        release_metrics=release_metrics,
    )
    return released, report
