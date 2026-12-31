"""Single-pass telemetry extraction for ``StructureDesignLoss``, ``PooledDistogramLoss``, and ``BatchLoss``."""

from __future__ import annotations

import contextvars
import copy
import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.design._structure_core import (
    OutputCombination,
    OutputConstraint,
    OutputLoss,
    StructureOutput,
    _NestedOutputLoss,
    defines,
    leaf_terms,
)
from mufold.design._structure_distogram import PairContacts, PairDistanceRange, _PairRestraint
from mufold.design.constraint import (
    BatchConstraint,
    contains_no_grad,
    promote_guardrails,
    scores_terms,
    unwrap_modifiers,
)
from mufold.design.evaluation import StructureDesignLoss, matmul_precision_scope
from mufold.design.losses import BatchLoss, Combination, NoGrad, StraightThrough
from mufold.design.optimizers import COMPILER_OPTIONS, batch_value_and_grad
from mufold.design.outputs import OutputRequirements
from mufold.design.pooling import PooledDistogramLoss, _MemberLoss, _RoutedLoss
from mufold.soft import rounded

__all__ = [
    "StructureTelemetryAdapter",
    "TelemetryBatch",
    "adapt_objective",
]

_ADDITIVE_TELEM_KEYS = (
    "objective",
    "fold_per_residue",
    "interface_per_residue",
    "fold_total",
    "interface_total",
    "penalty",
)
_CONSTRAINT_KEYS = ("constraint_values", "constraint_upper")
_DYN_TELEM_KEYS = ("dyn_fold", "dyn_iface")
_ACTIVE_SINK: contextvars.ContextVar[_TelemetrySink | None] = contextvars.ContextVar("_bo_telemetry_sink", default=None)


@dataclass(frozen=True)
class TelemetryBatch:
    """Structured telemetry returned for one evaluated batch ``[B, L, 20]``.

    A design is feasible where ``constraint_values <= constraint_upper`` for all ``K`` constraints. Report the raw
    metric there, not its hinge, and leave constraints out of ``total``, the per-channel totals and ``grad``.
    Multi-state evaluators may pass ``interface_total`` as ``[B, S]`` and ``interface_per_residue`` as ``[B, S, L]``.
    """

    total: np.ndarray  # float64[B]
    per_residue: np.ndarray | None = None  # float64[B, L]
    contacts: np.ndarray | None = None  # float32[B, L, L]
    fold_per_residue: np.ndarray | None = None  # float64[B, L]
    interface_per_residue: np.ndarray | None = None  # float64[B, L] or [B, S, L]
    fold_total: np.ndarray | None = None  # float64[B]
    interface_total: np.ndarray | None = None  # float64[B] or [B, S]
    grad: np.ndarray | None = None  # float32[B, L, 20] optional d(total)/dx at one-hot x
    aux: Any = None
    constraint_values: np.ndarray | None = None  # float64[B, K] raw metrics, worst case over samples and pool members
    constraint_upper: np.ndarray | None = None  # float64[K] or [B, K]
    penalty: np.ndarray | None = None  # float64[B] weighted constraint hinges, for the soft gradient phase only


def _uses_per_residue_score(term: OutputLoss) -> bool:
    return defines(term, "per_residue_score", "__call__")


def _is_pair_restraint(term: OutputLoss) -> bool:
    """True for ``PairContacts`` / ``PairDistanceRange`` whose ``__call__`` is not overridden by a subclass."""
    return isinstance(term, _PairRestraint) and type(term).__call__ in (
        PairContacts.__call__,
        PairDistanceRange.__call__,
    )


def _split_pair_telemetry(
    term: _PairRestraint, output: StructureOutput, pair_loss: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Split per-pair restraint losses into ``(fold_pr, iface_pr, fold_val, iface_val, has_fold, has_iface)``."""
    binder = output.binder_rows
    L, P = binder.size, max(int(term.pairs.shape[0]), 1)
    dtype = pair_loss.dtype
    m0, m1 = term.pairs[:, 0, None] == binder[None, :], term.pairs[:, 1, None] == binder[None, :]
    in0, in1 = m0.any(-1), m1.any(-1)
    idx0, idx1 = m0.argmax(-1), m1.argmax(-1)
    is_intra, is_cross = in0 & in1, in0 ^ in1
    w_pair = pair_loss / P
    fold_val = jnp.where(is_cross, 0.0, w_pair).sum()
    iface_val = jnp.where(is_cross, w_pair, 0.0).sum()
    scale = jnp.asarray(L / P, dtype=dtype)
    intra_half = jnp.where(is_intra, 0.5 * scale * pair_loss, 0.0)
    fold_pr = jnp.zeros((L,), dtype=dtype).at[idx0].add(intra_half).at[idx1].add(intra_half)
    cross_idx = jnp.where(in0, idx0, idx1)
    iface_pr = jnp.zeros((L,), dtype=dtype).at[cross_idx].add(jnp.where(is_cross, scale * pair_loss, 0.0))
    return fold_pr, iface_pr, fold_val, iface_val, (~is_cross).any(), is_cross.any()


def _extract_contacts(output: StructureOutput) -> jax.Array:
    """Extract binder-binder ``[L, L]`` contact probabilities."""
    rows = output.binder_rows
    L = rows.size
    if output.distogram_logits is not None and output.distogram_bins is not None:
        probs = jax.nn.softmax(output.distogram_logits[rows[:, None], rows[None, :]], axis=-1)
        c_bb = jnp.where(output.distogram_bins < 10.0, probs, 0.0).sum(-1)
        return jnp.where(jnp.eye(L, dtype=bool), 0.0, 0.5 * (c_bb + c_bb.T)).astype(jnp.float32)
    if output.backbone_coordinates is not None:
        ca_b = output.backbone_coordinates[:, 1][rows]
        d_bb = jnp.sqrt(jnp.maximum(jnp.sum((ca_b[:, None] - ca_b[None, :]) ** 2, axis=-1), 1e-12))
        return jnp.where(jnp.eye(L, dtype=bool), 0.0, jax.nn.sigmoid((10.0 - d_bb) / 1.5)).astype(jnp.float32)
    return jnp.zeros((L, L), dtype=jnp.float32)


def _worst_case(values: Any, upper: Any, axis: int, xp: Any) -> tuple[Any, Any]:
    """The ``(value, upper)`` pair with the least slack along ``axis``."""
    worst = xp.argmax(values - upper, axis=axis, keepdims=True)
    return tuple(xp.take_along_axis(v, worst, axis=axis).squeeze(axis) for v in (values, upper))


def _is_sampled_raw(raw: Any) -> bool:
    return isinstance(raw, dict) and "samples" in raw and "telemetry" not in raw


def _telemetry_of(raw: Any) -> dict[str, jax.Array]:
    return raw["samples"]["telemetry"] if _is_sampled_raw(raw) else raw["telemetry"]


def _split_samples_telemetry(raw: Any, axis: int, xp: Any) -> tuple[Any, dict[str, Any]]:
    """Reduce diffusion samples along ``axis``: constraints to their worst case, everything else to its mean."""
    if not _is_sampled_raw(raw):
        return raw["aux"], raw["telemetry"]
    sampled = raw["samples"]["telemetry"]
    telem = {k: xp.mean(v, axis=axis) for k, v in sampled.items() if k not in _CONSTRAINT_KEYS}
    if "constraint_values" in sampled:
        telem.update(zip(_CONSTRAINT_KEYS, _worst_case(*(sampled[k] for k in _CONSTRAINT_KEYS), axis, xp), strict=True))
    return {"samples": raw["samples"]["aux"]}, telem


class _TelemetrySink:
    """Mutable per-call accumulator bound via ``_ACTIVE_SINK`` during one traced loss evaluation."""

    def __init__(self, L: int) -> None:
        z_l, z_s = jnp.zeros((L,), dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32)
        self.acc: dict[str, jax.Array] = {
            "objective": z_s,
            "fold_per_residue": z_l,
            "interface_per_residue": z_l,
            "fold_total": z_s,
            "interface_total": z_s,
            "penalty": z_s,
        }
        self.constraints: list[tuple[jax.Array, jax.Array | float]] = []
        self.dyn_fold: jax.Array = jnp.asarray(False)
        self.dyn_iface: jax.Array = jnp.asarray(False)

    def finalize(self, output: StructureOutput) -> dict[str, jax.Array]:
        telem = {k: v if k == "objective" else v.astype(jnp.float32) for k, v in self.acc.items()}
        telem["contacts"] = _extract_contacts(output)
        telem["dyn_fold"] = self.dyn_fold.astype(jnp.float32)
        telem["dyn_iface"] = self.dyn_iface.astype(jnp.float32)
        if self.constraints:
            cols = zip(*self.constraints, strict=True)
            telem |= {
                k: jnp.stack([jnp.asarray(v, jnp.float32) for v in col])
                for k, col in zip(_CONSTRAINT_KEYS, cols, strict=True)
            }
        return telem


class _TelemetryLeaf(_NestedOutputLoss):
    """Wraps a leaf ``OutputLoss`` to push its channel/constraint telemetry into the active sink."""

    term: OutputLoss
    weight: jax.Array

    @property
    def _child_terms(self) -> tuple[OutputLoss, ...]:
        return (self.term,)

    def __call__(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any]]:
        sink = _ACTIVE_SINK.get()
        assert sink is not None
        term, w = self.term, self.weight
        if isinstance(term, OutputConstraint):
            raw, upper, metrics = term.constraint_spec(sequence, output, key=key)
            hinge = jax.nn.relu(raw - upper)
            sink.acc["penalty"] = sink.acc["penalty"] + w * hinge
            sink.constraints.append((raw, upper))
            return hinge, metrics
        if _is_pair_restraint(term):
            val, metrics = term(sequence, output, key=key)
            f_pr, i_pr, f_v, i_v, has_f, has_i = _split_pair_telemetry(
                cast(_PairRestraint, term), output, metrics["pair_loss"]
            )
            nz = w != 0
            sink.dyn_fold = sink.dyn_fold | (nz & has_f)
            sink.dyn_iface = sink.dyn_iface | (nz & has_i)
            sink.acc["objective"] = sink.acc["objective"] + w * val
            sink.acc["fold_per_residue"] = sink.acc["fold_per_residue"] + w * f_pr
            sink.acc["interface_per_residue"] = sink.acc["interface_per_residue"] + w * i_pr
            sink.acc["fold_total"] = sink.acc["fold_total"] + w * f_v
            sink.acc["interface_total"] = sink.acc["interface_total"] + w * i_v
            return val, metrics
        if _uses_per_residue_score(term):
            val, metrics, per_res = term.per_residue_score(sequence, output, key=key)
        else:
            val, metrics = term(sequence, output, key=key)
            per_res = None
        sink.acc["objective"] = sink.acc["objective"] + w * val
        if term.channel in ("fold", "interface"):
            sink.acc[f"{term.channel}_total"] = sink.acc[f"{term.channel}_total"] + w * val
            if per_res is not None:
                sink.acc[f"{term.channel}_per_residue"] = sink.acc[f"{term.channel}_per_residue"] + w * per_res
        return val, metrics


def _wrap_leaves(term: OutputLoss, weight: jax.Array) -> OutputLoss:
    if isinstance(term, OutputCombination):
        children = tuple(_wrap_leaves(c, weight * w) for c, w in zip(term.terms, term.weights, strict=True))
        return OutputCombination(children, term.weights)
    if isinstance(term, _RoutedLoss):
        children = tuple(_wrap_leaves(c, weight * w) for c, w in zip(term.terms, term.weights, strict=True))
        return _RoutedLoss(children, term.weights, term.paths)
    if isinstance(term, _MemberLoss):
        return _MemberLoss(_wrap_leaves(term.routed, weight), _wrap_leaves(term.explicit, weight))
    return _TelemetryLeaf(term, weight)


class _TelemetryOutputLoss(OutputLoss):
    """Wraps an ``OutputLoss`` tree to return exact loss + ``aux`` alongside per-residue telemetry."""

    wrapped: OutputLoss
    extra_requirements: OutputRequirements = eqx.field(static=True)

    @classmethod
    def from_base(cls, base: OutputLoss, extra_requirements: OutputRequirements | None = None) -> _TelemetryOutputLoss:
        extra = OutputRequirements() if extra_requirements is None else extra_requirements
        return cls(_wrap_leaves(base, jnp.asarray(1.0, dtype=jnp.float32)), extra)

    @property
    def requirements(self) -> OutputRequirements:
        return self.wrapped.requirements | self.extra_requirements

    def __call__(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any]]:
        sink = _TelemetrySink(output.binder_rows.size)
        token = _ACTIVE_SINK.set(sink)
        try:
            val, aux = self.wrapped(sequence, output, key=key)
        finally:
            _ACTIVE_SINK.reset(token)
        return val, {"aux": aux, "telemetry": sink.finalize(output)}


class _PoolTelemetryCollector:
    """Accumulates telemetry across ``PooledDistogramLoss`` routing groups."""

    def __init__(self) -> None:
        self.acc: dict[str, jax.Array] = {}
        self._con: dict[str, tuple[jax.Array, jax.Array]] = {}

    def init(self, pooled: StructureOutput) -> None:
        self.acc = _TelemetrySink(pooled.binder_rows.size).finalize(pooled)

    def _consume(self, raw: Any, weight: float, group: str) -> Any:
        aux, part = _split_samples_telemetry(raw, 0, jnp)
        if "constraint_values" in part:
            new = (part["constraint_values"], part["constraint_upper"])
            if group in self._con:
                new = _worst_case(*(jnp.stack(pair) for pair in zip(self._con[group], new, strict=True)), 0, jnp)
            self._con[group] = new
        for k in _ADDITIVE_TELEM_KEYS:
            if k in part:
                self.acc[k] = self.acc[k] + weight * part[k]
        for k in _DYN_TELEM_KEYS:
            if k in part:
                self.acc[k] = jnp.maximum(self.acc[k], part[k])
        return aux

    def score(
        self,
        term: OutputLoss,
        sequence: jax.Array,
        output: StructureOutput,
        key: jax.Array,
        weight: float,
        group: str = "pooled",
    ) -> tuple[jax.Array, Any]:
        val, raw = _TelemetryOutputLoss.from_base(term)(sequence, output, key=key)
        return val, self._consume(raw, weight, group)

    def wrap(self, terms: OutputLoss) -> _TelemetryOutputLoss:
        return _TelemetryOutputLoss.from_base(terms)

    def consume_member(self, raw: Any, weight: float) -> Any:
        return self._consume(raw, weight, "member")

    def finish(self) -> dict[str, jax.Array]:
        if self._con:
            groups = [self._con[g] for g in ("pooled", "sequence", "member") if g in self._con]
            for k, cols in zip(_CONSTRAINT_KEYS, zip(*groups, strict=True), strict=True):
                self.acc[k] = jnp.concatenate(cols, axis=0)
        return self.acc


def _eval_one(
    loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss | None, sequence: jax.Array, k: jax.Array
) -> tuple[jax.Array, Any]:
    """The design's objective, without the constraint hinges in its loss, and its raw telemetry."""
    with matmul_precision_scope(loss.evaluation):
        if isinstance(loss, PooledDistogramLoss):
            _, raw = loss._evaluate_pool(sequence, k, telemetry=_PoolTelemetryCollector())
        else:
            assert wrapped is not None
            feature_key, sample_key, loss_key = loss.evaluation.keys(k)
            with jax.named_scope("design_trunk"):
                state = loss.trunk(sequence, key=feature_key)
            _, raw = loss._score(sequence, state, wrapped.requirements, sample_key, loss_key, None, terms=wrapped)
    return jnp.mean(_telemetry_of(raw)["objective"]), raw


def _validate_for_eval(loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss | None, *, require_grad: bool) -> None:
    if isinstance(loss, PooledDistogramLoss):
        loss.validate_requirements()
    else:
        assert wrapped is not None
        if require_grad:
            loss.validate_requirements(wrapped.requirements)
        else:
            loss.capabilities.validate(wrapped.requirements)


_FILTER_JIT_KW: dict[str, Any] = (
    {"compiler_options": COMPILER_OPTIONS, "materialize_jax": False}
    if "materialize_jax" in inspect.signature(hpf_jax.filter_jit).parameters
    else {"compiler_options": COMPILER_OPTIONS}
)


@hpf_jax.filter_jit(**_FILTER_JIT_KW)
def _eval_with_telemetry(
    loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss | None, x: jax.Array, keys: jax.Array
) -> tuple[jax.Array, Any]:
    _validate_for_eval(loss, wrapped, require_grad=False)
    return loss._map_designs(lambda inp: _eval_one(loss, wrapped, *inp), x, keys)


@hpf_jax.filter_jit(**_FILTER_JIT_KW)
def _eval_weighted_value_and_grad_with_telemetry(
    loss: StructureDesignLoss,
    wrapped: _TelemetryOutputLoss | None,
    x: jax.Array,
    keys: jax.Array,
    penalty_weights: jax.Array,
    n_grad: int | None = None,
) -> tuple[tuple[jax.Array, Any], jax.Array]:
    """Differentiate the first ``n_grad`` (default all) slots plus weighted hinges; run the rest forward-only."""
    _validate_for_eval(loss, wrapped, require_grad=True)
    B = x.shape[0]
    k_grad = B if n_grad is None else min(max(int(n_grad), 0), B)

    def eval_weighted(sequence: jax.Array, k: jax.Array, pw: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
        total, raw = _eval_one(loss, wrapped, sequence, k)
        return total + pw * jnp.mean(_telemetry_of(raw)["penalty"]), (total, raw)

    def _map(fn: Callable[..., Any], xs: tuple[jax.Array, ...]) -> Any:
        return jax.vmap(fn)(xs) if loss.batch_size is None else jax.lax.map(fn, xs, batch_size=loss.batch_size)

    def _grad_part(xg: jax.Array, kg: jax.Array, pwg: jax.Array) -> tuple[tuple[jax.Array, Any], jax.Array]:
        if loss.evaluation.gradient_batching == "joint":

            def objective(p: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
                weighted, (values, raw) = _map(lambda inp: eval_weighted(*inp), (p, kg, pwg))
                return weighted.sum(), (values, raw)

            (_, (values, raw)), grad = jax.value_and_grad(objective, has_aux=True)(xg)
            return (values, raw), grad

        def single(inp: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[tuple[jax.Array, Any], jax.Array]:
            seq, k, pw = inp
            (_, (total, raw)), grad = jax.value_and_grad(lambda p: eval_weighted(p, k, pw), has_aux=True)(seq)
            return (total, raw), grad

        return _map(single, (xg, kg, pwg))

    if k_grad == B:
        return _grad_part(x, keys, penalty_weights)
    if k_grad == 0:
        return loss._map_designs(lambda inp: _eval_one(loss, wrapped, *inp), x, keys), jnp.zeros_like(x)
    (val_g, raw_g), grad_g = _grad_part(x[:k_grad], keys[:k_grad], penalty_weights[:k_grad])
    val_f, raw_f = loss._map_designs(lambda inp: _eval_one(loss, wrapped, *inp), x[k_grad:], keys[k_grad:])
    values = jnp.concatenate([val_g, val_f], axis=0)
    raw = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), raw_g, raw_f)
    grad = jnp.concatenate([grad_g, jnp.zeros_like(x[k_grad:])], axis=0)
    return (values, raw), grad


@hpf_jax.filter_jit(**_FILTER_JIT_KW)
def _eval_batch_loss(loss: BatchLoss, x: jax.Array, keys: jax.Array) -> tuple[jax.Array, Any]:
    return loss(x, key=keys)


def _constraint_name(term: OutputLoss) -> str:
    return getattr(term, "label", None) or "+".join(type(leaf).__name__ for leaf in leaf_terms(term))


class StructureTelemetryAdapter:
    """Single-forward-pass telemetry extractor wrapping any :class:`StructureDesignLoss` or ``PooledDistogramLoss``."""

    def __init__(
        self,
        loss: StructureDesignLoss,
        *,
        with_grad: bool = False,
        terms: OutputLoss | None = None,
        weight: float = 1.0,
    ) -> None:
        self.with_grad = with_grad
        if isinstance(loss, PooledDistogramLoss) and terms is None:
            loss = copy.copy(loss)
            object.__setattr__(loss, "output_loss", promote_guardrails(loss.output_loss, weight))
            if loss.member_loss is not None:
                object.__setattr__(loss, "member_loss", promote_guardrails(loss.member_loss, weight))
            self.loss = loss
            self.wrapped_terms: _TelemetryOutputLoss | None = None
            leaves = [
                leaf
                for group in (loss.pooled_loss, loss.sequence_loss, loss.member_terms)
                if group is not None
                for leaf in leaf_terms(group)
            ]
        else:
            self.loss = loss
            promoted = promote_guardrails(loss.terms if terms is None else terms, weight)
            base_req, cap = promoted.requirements, loss.capabilities.outputs
            distogram_cheap = cap.distogram and (
                base_req.structure or not loss._needs_coordinates(OutputRequirements(distogram=True))
            )
            self.wrapped_terms = _TelemetryOutputLoss.from_base(promoted, OutputRequirements(distogram=distogram_cheap))
            leaves = leaf_terms(promoted)

        self.constraint_names = tuple(_constraint_name(t.term) for t in leaves if isinstance(t, OutputConstraint))
        obj_leaves = [t for t in leaves if not isinstance(t, OutputConstraint)]
        self.constraint_only = not obj_leaves
        self._has_dynamic = any(_is_pair_restraint(t) for t in obj_leaves)
        self._has_fold = any(t.channel == "fold" for t in obj_leaves)
        self._has_iface = any(t.channel == "interface" for t in obj_leaves)
        self._has_fold_pr = any(_uses_per_residue_score(t) and t.channel == "fold" for t in obj_leaves)
        self._has_iface_pr = any(_uses_per_residue_score(t) and t.channel == "interface" for t in obj_leaves)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array,
        compute_grad: bool | None = None,
        penalty_weights: jax.Array | None = None,
        n_grad: int | None = None,
    ) -> TelemetryBatch:
        want_grad = self.with_grad if compute_grad is None else bool(compute_grad)
        want_grad = want_grad and not (self.constraint_only and penalty_weights is None)
        if want_grad:
            pw = (
                jnp.zeros(x.shape[0], dtype=jnp.float32)
                if penalty_weights is None
                else jnp.asarray(penalty_weights, dtype=jnp.float32)
            )
            (values, raw), grad = _eval_weighted_value_and_grad_with_telemetry(
                self.loss, self.wrapped_terms, x, key, pw, n_grad=n_grad
            )
            grad_np: np.ndarray | None = np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32)
        else:
            values, raw = _eval_with_telemetry(self.loss, self.wrapped_terms, x, key)
            grad_np = None

        aux, telem = _split_samples_telemetry(jax.tree.map(np.asarray, hpf_jax.to_numpy(raw)), 1, np)
        f_tot_raw, i_tot_raw = telem["fold_total"].astype(np.float64), telem["interface_total"].astype(np.float64)
        f_pr_raw, i_pr_raw = (
            telem["fold_per_residue"].astype(np.float64),
            telem["interface_per_residue"].astype(np.float64),
        )
        dyn_f = self._has_dynamic and bool(np.any(telem["dyn_fold"] > 0.0))
        dyn_i = self._has_dynamic and bool(np.any(telem["dyn_iface"] > 0.0))
        f_tot = f_tot_raw if (self._has_fold or dyn_f) else None
        i_tot = i_tot_raw if (self._has_iface or dyn_i) else None
        f_pr = f_pr_raw if (self._has_fold_pr or dyn_f) else None
        i_pr = i_pr_raw if (self._has_iface_pr or dyn_i) else None
        per_res = (
            None
            if (f_pr is None and i_pr is None)
            else (f_pr if i_pr is None else (i_pr if f_pr is None else f_pr + i_pr))
        )
        return TelemetryBatch(
            total=np.asarray(hpf_jax.to_numpy(values), dtype=np.float64),
            per_residue=per_res,
            contacts=telem["contacts"].astype(np.float32),
            fold_per_residue=f_pr,
            interface_per_residue=i_pr,
            fold_total=f_tot,
            interface_total=i_tot,
            grad=grad_np,
            aux=aux,
            constraint_values=telem["constraint_values"].astype(np.float64) if self.constraint_names else None,
            constraint_upper=telem["constraint_upper"].astype(np.float64) if self.constraint_names else None,
            penalty=telem["penalty"].astype(np.float64) if self.constraint_names else None,
        )


class ScalarLossAdapter:
    """Adapter wrapping a plain ``BatchLoss`` or callable ``(x[B, L, 20], *, key) -> (values[B], aux)``."""

    def __init__(self, loss: Callable[..., Any], *, with_grad: bool = False, jit_forward: bool = True) -> None:
        self.loss = loss
        self.with_grad = with_grad
        self._jit_forward = jit_forward
        self._returns_telemetry: bool | None = False if isinstance(loss, BatchLoss) else None
        try:
            params = inspect.signature(loss).parameters
            self._supports_compute_grad = ("compute_grad" in params) or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            self._supports_compute_grad = False

    def _call_direct(self, x: jax.Array, *, key: jax.Array, want_grad: bool) -> Any:
        return self.loss(x, key=key, compute_grad=want_grad) if self._supports_compute_grad else self.loss(x, key=key)

    def _grad_batch(self, x: jax.Array, key: jax.Array) -> TelemetryBatch:
        (values, aux), grad = batch_value_and_grad(self.loss, x, key)
        return TelemetryBatch(
            total=np.asarray(hpf_jax.to_numpy(values), dtype=np.float64),
            grad=np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32),
            aux=hpf_jax.to_numpy(aux),
        )

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array,
        compute_grad: bool | None = None,
        penalty_weights: jax.Array | None = None,
        n_grad: int | None = None,
    ) -> TelemetryBatch:
        del penalty_weights, n_grad
        want_grad = self.with_grad if compute_grad is None else bool(compute_grad)
        if want_grad and self._returns_telemetry is False:
            return self._grad_batch(x, key)
        if want_grad and self._returns_telemetry is None and not self._supports_compute_grad:
            try:
                batch = self._grad_batch(x, key)
                self._returns_telemetry = False
                return batch
            except (TypeError, ValueError):
                pass
        out = (
            _eval_batch_loss(self.loss, x, key)
            if (not want_grad and self._jit_forward and isinstance(self.loss, BatchLoss))
            else self._call_direct(x, key=key, want_grad=want_grad)
        )
        if isinstance(out, TelemetryBatch):
            self._returns_telemetry = True
            return out
        self._returns_telemetry = False
        if want_grad:
            return self._grad_batch(x, key)
        values, aux = out
        return TelemetryBatch(total=np.asarray(hpf_jax.to_numpy(values), dtype=np.float64), aux=hpf_jax.to_numpy(aux))


class _BatchConstraintAdapter(ScalarLossAdapter):
    """Reports a ``Constraint`` around a standalone ``BatchLoss`` as its raw value and bound."""

    constraint_only = True

    def __init__(
        self,
        term: BatchLoss,
        bound: Any,
        *,
        lower: bool = False,
        with_grad: bool = False,
        jit_forward: bool = True,
    ) -> None:
        super().__init__(term, with_grad=with_grad, jit_forward=jit_forward)
        self._sign = -1.0 if lower else 1.0
        self.upper = np.full((1,), self._sign * float(jnp.asarray(bound)), dtype=np.float64)
        self.constraint_names = (type(term).__name__,)

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array,
        compute_grad: bool | None = None,
        penalty_weights: jax.Array | None = None,
        n_grad: int | None = None,
    ) -> TelemetryBatch:
        del n_grad
        want_grad = self.with_grad if compute_grad is None else bool(compute_grad)
        batch = super().__call__(x, key=key, compute_grad=want_grad and penalty_weights is not None)
        raw = self._sign * batch.total
        grad, over = batch.grad, raw - self.upper
        if grad is not None:
            scale = (self._sign * np.asarray(penalty_weights) * (over > 0.0))[:, None, None].astype(np.float32)
            grad = np.where(scale != 0.0, grad, 0.0) * scale
        return TelemetryBatch(
            total=np.zeros_like(batch.total),
            grad=grad,
            aux=batch.aux,
            constraint_values=raw[:, None],
            constraint_upper=self.upper,
            penalty=np.maximum(over, 0.0),
        )


_ADDITIVE_BATCH_FIELDS = ("per_residue", "fold_per_residue", "fold_total", "grad")


class _CombinedTelemetryAdapter:
    """Evaluates a ``Combination`` of ``BatchLoss`` terms, preserving telemetry and multi-state interfaces."""

    def __init__(
        self, combo: Combination, *, with_grad: bool = False, weight: float = 1.0, _jit_forward: bool = True
    ) -> None:
        self.loss = combo
        self.weights = [float(w) for w in combo.weights]
        self.adapters = [
            adapt_objective(term, with_grad=with_grad, weight=weight * w, _jit_forward=_jit_forward)
            for term, w in zip(combo.terms, self.weights, strict=True)
        ]
        self.with_grad = bool(with_grad) and any(a.with_grad for a in self.adapters)
        self.constraint_only = all(getattr(a, "constraint_only", False) for a in self.adapters)
        self.constraint_names: tuple[str, ...] = sum((getattr(a, "constraint_names", ()) for a in self.adapters), ())

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array,
        compute_grad: bool | None = None,
        penalty_weights: jax.Array | None = None,
        n_grad: int | None = None,
    ) -> TelemetryBatch:
        want_grad = self.with_grad if compute_grad is None else bool(compute_grad)
        B, L = int(x.shape[0]), int(x.shape[1])
        total = np.zeros((B,), dtype=np.float64)
        acc: dict[str, np.ndarray | None] = dict.fromkeys(_ADDITIVE_BATCH_FIELDS)
        contacts: np.ndarray | None = None
        aux, if_tots, if_prs, has_if_pr = {}, [], [], False
        con_values, con_upper, penalty, contacts_borrowed = [], [], np.zeros((B,), dtype=np.float64), False

        for i, (adapter, w) in enumerate(zip(self.adapters, self.weights, strict=True)):
            sub_keys = jax.vmap(lambda k, idx=i: jax.random.fold_in(k, idx))(key)
            batch = adapter(x, key=sub_keys, compute_grad=want_grad, penalty_weights=penalty_weights, n_grad=n_grad)
            total = total + w * batch.total
            aux[str(i)] = batch.aux
            for field_name in _ADDITIVE_BATCH_FIELDS:
                val: np.ndarray | None = getattr(batch, field_name)
                if val is not None:
                    scaled = np.asarray(w * val, dtype=np.float32 if field_name == "grad" else val.dtype)
                    cur = acc[field_name]
                    acc[field_name] = scaled if cur is None else cur + scaled
            if batch.interface_total is not None or batch.interface_per_residue is not None:
                it = (
                    np.asarray(w * batch.interface_total, dtype=np.float64)
                    if batch.interface_total is not None
                    else np.asarray(w * batch.interface_per_residue, dtype=np.float64).mean(-1)
                )
                it2 = it[:, None] if it.ndim == 1 else it
                n_s = it2.shape[1]
                if_tots.append(it2)
                if batch.interface_per_residue is not None:
                    has_if_pr = True
                    ip = np.asarray(w * batch.interface_per_residue, dtype=np.float64)
                    if_prs.append(ip[:, None, :] if ip.ndim == 2 else ip)
                else:
                    if_prs.append(np.zeros((B, n_s, L), dtype=np.float64))
            if batch.constraint_values is not None and batch.constraint_upper is not None:
                con_values.append(batch.constraint_values)
                con_upper.append(np.broadcast_to(batch.constraint_upper, batch.constraint_values.shape))
                penalty = penalty + (w * batch.penalty if batch.penalty is not None else 0.0)
            if batch.contacts is not None and (contacts is None or contacts_borrowed):
                contacts = batch.contacts
                contacts_borrowed = getattr(adapter, "constraint_only", False)

        iface_tot = (
            None
            if not if_tots
            else (
                np.concatenate(if_tots, axis=1)[:, 0]
                if sum(a.shape[1] for a in if_tots) == 1
                else np.concatenate(if_tots, axis=1)
            )
        )
        iface_pr = (
            None
            if not has_if_pr
            else (
                np.concatenate(if_prs, axis=1)[:, 0]
                if sum(a.shape[1] for a in if_prs) == 1
                else np.concatenate(if_prs, axis=1)
            )
        )
        return TelemetryBatch(
            total=total,
            contacts=contacts,
            interface_total=iface_tot,
            interface_per_residue=iface_pr,
            aux=aux,
            constraint_values=np.concatenate(con_values, axis=1) if con_values else None,
            constraint_upper=np.concatenate(con_upper, axis=1) if con_upper else None,
            penalty=penalty if con_values else None,
            **acc,
        )


class _WrappedAdapter:
    """Shared metadata forwarding for adapter modifiers."""

    def __init__(self, inner: Any, *, with_grad: bool | None = None) -> None:
        self.inner = inner
        self.loss = getattr(inner, "loss", inner)
        self.with_grad: bool = bool(getattr(inner, "with_grad", False)) if with_grad is None else with_grad
        self.constraint_only: bool = bool(getattr(inner, "constraint_only", False))
        self.constraint_names: tuple[str, ...] = getattr(inner, "constraint_names", ())


class _NoGradAdapter(_WrappedAdapter):
    """Forces an adapted loss to evaluate forward-only (``grad=None``), even during gradient-guided phases."""

    def __init__(self, inner: Any) -> None:
        super().__init__(inner, with_grad=False)

    def __call__(self, x: jax.Array, *, key: jax.Array, **_: Any) -> TelemetryBatch:
        return self.inner(x, key=key, compute_grad=False)


class _StraightThroughAdapter(_WrappedAdapter):
    """Evaluates an adapted loss on ``rounded(x)``, handing its gradient back to soft ``x`` unchanged."""

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array,
        compute_grad: bool | None = None,
        penalty_weights: jax.Array | None = None,
        n_grad: int | None = None,
    ) -> TelemetryBatch:
        want_grad = self.with_grad if compute_grad is None else bool(compute_grad)
        return self.inner(rounded(x), key=key, compute_grad=want_grad, penalty_weights=penalty_weights, n_grad=n_grad)


_STRUCT_ADAPTERS = (StructureTelemetryAdapter, _BatchConstraintAdapter, _CombinedTelemetryAdapter, _WrappedAdapter)


def constraint_labels(adapter: Any, n_constraints: int) -> tuple[str, ...]:
    """Distinct names for the adapter's constraints, in the order of ``TelemetryBatch.constraint_values``."""
    names: Sequence[str] = getattr(adapter, "constraint_names", ()) or ["constraint"] * n_constraints
    return tuple(name if names.count(name) == 1 else f"{name}[{names[:i].count(name)}]" for i, name in enumerate(names))


def _supports_structure_telemetry(loss: Any) -> bool:
    if isinstance(loss, StraightThrough):
        return _supports_structure_telemetry(loss.loss)
    if isinstance(loss, (BatchConstraint, NoGrad)):
        return True
    if isinstance(loss, Combination):
        return any(_supports_structure_telemetry(t) for t in loss.terms)
    return isinstance(loss, PooledDistogramLoss) or scores_terms(loss)


def adapt_objective(loss: Any, *, with_grad: bool = False, weight: float = 1.0, _jit_forward: bool = True) -> Any:
    """Adapt a ``StructureDesignLoss``, ``PooledDistogramLoss``, ``BatchLoss``, or callable for BO."""
    if isinstance(loss, _NoGradAdapter):
        return loss
    if isinstance(loss, _StraightThroughAdapter):
        inner = adapt_objective(loss.inner, with_grad=with_grad)
        return loss if inner is loss.inner else _StraightThroughAdapter(inner)
    if isinstance(loss, _CombinedTelemetryAdapter):
        updated = copy.copy(loss)
        updated.adapters = [adapt_objective(a, with_grad=with_grad) for a in loss.adapters]
        updated.with_grad = bool(with_grad) and any(a.with_grad for a in updated.adapters)
        return updated
    if isinstance(loss, (*_STRUCT_ADAPTERS, ScalarLossAdapter)):
        if loss.with_grad != with_grad:
            loss = copy.copy(loss)
            loss.with_grad = with_grad
        return loss
    if isinstance(loss, NoGrad):
        return _NoGradAdapter(adapt_objective(loss.loss, with_grad=False, weight=weight, _jit_forward=False))
    if isinstance(loss, StraightThrough):
        return _StraightThroughAdapter(
            adapt_objective(loss.loss, with_grad=with_grad, weight=weight, _jit_forward=_jit_forward)
        )
    if isinstance(loss, BatchConstraint):
        if not weight > 0:
            raise ValueError("bayesian_optimize needs a positive weight on every Constraint")
        term, no_grad, straight_through = unwrap_modifiers(loss.term)
        inner_grad = False if no_grad else with_grad
        if scores_terms(term):
            con_terms = (-term.terms) if loss.lower else term.terms
            con_upper = (-float(loss.upper)) if loss.lower else loss.upper
            adapter: Any = StructureTelemetryAdapter(
                term, with_grad=inner_grad, terms=OutputConstraint(con_terms, con_upper)
            )
        else:
            adapter = _BatchConstraintAdapter(
                term,
                loss.upper,
                lower=loss.lower,
                with_grad=inner_grad,
                jit_forward=_jit_forward and not contains_no_grad(loss.term),
            )
        if straight_through:
            adapter = _StraightThroughAdapter(adapter)
        return _NoGradAdapter(adapter) if no_grad else adapter
    if isinstance(loss, PooledDistogramLoss) or scores_terms(loss):
        return StructureTelemetryAdapter(loss, with_grad=with_grad, weight=weight)
    if isinstance(loss, Combination) and _supports_structure_telemetry(loss):
        return _CombinedTelemetryAdapter(loss, with_grad=with_grad, weight=weight, _jit_forward=_jit_forward)
    if callable(loss):
        return ScalarLossAdapter(loss, with_grad=with_grad, jit_forward=_jit_forward)
    raise TypeError(f"unsupported objective type {type(loss).__name__!r}")


def infer_design_length(loss: Any) -> int | None:
    """Infer ``design_length`` from a ``StructureDesignLoss`` (or combination containing one), else ``None``."""
    if isinstance(loss, StructureDesignLoss):
        return loss.design_length
    if isinstance(loss, Combination):
        return next((length for term in loss.terms if (length := infer_design_length(term)) is not None), None)
    inner = getattr(loss, "loss", None) if isinstance(loss, (*_STRUCT_ADAPTERS, StraightThrough, NoGrad)) else None
    if inner is None and isinstance(loss, BatchConstraint):
        inner = loss.term
    return infer_design_length(inner) if inner is not None else None
