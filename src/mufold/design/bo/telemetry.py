"""Single-pass telemetry extraction for ``StructureDesignLoss``, ``PooledDistogramLoss``, and ``BatchLoss``."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, cast, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.design._structure_core import (
    OutputCombination,
    OutputLoss,
    StructureOutput,
    _CompositeOutputLoss,
    with_loss,
)
from mufold.design._structure_distogram import PairContacts, PairDistanceRange, _PairRestraint
from mufold.design.evaluation import StructureDesignLoss, matmul_precision_scope
from mufold.design.losses import BatchLoss, Combination, StraightThrough
from mufold.design.optimizers import COMPILER_OPTIONS, batch_value_and_grad
from mufold.design.outputs import OutputRequirements
from mufold.design.pooling import PooledDistogramLoss, _MemberLoss, _RoutedLoss

__all__ = [
    "ObjectiveStructure",
    "PooledTelemetryAdapter",
    "ScalarLossAdapter",
    "StructureTelemetryAdapter",
    "TelemetryBatch",
    "TelemetryEvaluator",
    "adapt_objective",
    "infer_objective_structure",
]

_ADDITIVE_TELEM_KEYS = (
    "per_residue",
    "fold_per_residue",
    "interface_per_residue",
    "fold_total",
    "interface_total",
    "scalar_total",
)


@dataclass(frozen=True)
class ObjectiveStructure:
    """Statically declared channel structure of a structure/pooled loss or ``Combination``."""

    has_per_residue: bool
    has_fold: bool
    n_interface_states: int  # 0 for monomer, 1 for single binder, S >= 2 for multi-state / off-target

    @property
    def n_channels(self) -> int:
        return (1 if self.has_fold else 0) + self.n_interface_states


@dataclass(frozen=True)
class TelemetryBatch:
    """Structured telemetry returned for one evaluated batch ``[B, L, 20]``."""

    total: np.ndarray  # float64[B]
    per_residue: np.ndarray | None = None  # float64[B, L]
    contacts: np.ndarray | None = None  # float32[B, L, L]
    fold_per_residue: np.ndarray | None = None  # float64[B, L]
    interface_per_residue: np.ndarray | None = None  # float64[B, L]
    fold_total: np.ndarray | None = None  # float64[B]
    interface_total: np.ndarray | None = None  # float64[B]
    state_interfaces: np.ndarray | None = None  # float64[B, S] per-state interface totals when S >= 2
    state_interface_per_residue: np.ndarray | None = None  # float64[B, S, L]
    plddt: np.ndarray | None = None  # float32[B, L]
    mpnn_target: np.ndarray | None = None  # float32[B, L, 20]
    mpnn_log_probs: np.ndarray | None = None  # float32[B, L, 20]
    mpnn_weight: float = 0.0
    grad: np.ndarray | None = None  # float32[B, L, 20] optional d(total)/dx at one-hot x
    aux: Any = None


@runtime_checkable
class TelemetryEvaluator(Protocol):
    """Protocol for evaluators returning :class:`TelemetryBatch` from one-hot sequences ``[B, L, 20]``."""

    def __call__(self, x: jax.Array, *, key: jax.Array) -> TelemetryBatch: ...


def _is_mpnn_recovery(term: OutputLoss) -> bool:
    if not callable(getattr(term, "recovery_target_and_log_probs", None)):
        return False
    mro = type(term).__mro__
    rec_cls = next((c for c in mro if "recovery_target_and_log_probs" in c.__dict__), None)
    call_cls = next((c for c in mro if "__call__" in c.__dict__), OutputLoss)
    return rec_cls is not None and mro.index(rec_cls) <= mro.index(call_cls)


def _uses_per_residue_score(term: OutputLoss) -> bool:
    """True when ``per_residue_score`` is defined at least as specifically as ``__call__``."""
    mro = type(term).__mro__
    pr_cls = next((c for c in mro if "per_residue_score" in c.__dict__), OutputLoss)
    if pr_cls is OutputLoss:
        return False
    call_cls = next((c for c in mro if "__call__" in c.__dict__), OutputLoss)
    return mro.index(pr_cls) <= mro.index(call_cls)


def _is_pair_restraint(term: OutputLoss) -> bool:
    """True for ``PairContacts`` / ``PairDistanceRange`` whose ``__call__`` is not overridden by a subclass."""
    if not isinstance(term, _PairRestraint):
        return False
    call_cls = next((c for c in type(term).__mro__ if "__call__" in c.__dict__), OutputLoss)
    return call_cls in (PairContacts, PairDistanceRange)


def _leaf_terms(term: OutputLoss) -> list[OutputLoss]:
    if isinstance(term, _CompositeOutputLoss):
        return [leaf for child in term._child_terms for leaf in _leaf_terms(child)]
    return [term]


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


def _split_samples_telemetry(raw: Any, mean_fn: Callable[[Any], Any]) -> tuple[Any, dict[str, Any]]:
    if isinstance(raw, dict) and "samples" in raw and "telemetry" not in raw:
        return {"samples": raw["samples"]["aux"]}, {k: mean_fn(v) for k, v in raw["samples"]["telemetry"].items()}
    return raw["aux"], raw["telemetry"]


class _TreeResult(NamedTuple):
    val: jax.Array
    aux: dict[str, Any]
    fold_pr: jax.Array
    iface_pr: jax.Array
    mpnn_pr: jax.Array
    fold_val: jax.Array
    iface_val: jax.Array
    scalar_val: jax.Array
    mpnn_t: jax.Array | None
    mpnn_lp: jax.Array | None
    mpnn_w: jax.Array


class _TelemetryOutputLoss(OutputLoss):
    """Wraps an ``OutputLoss`` tree to return exact loss + ``aux`` alongside per-residue telemetry."""

    base: OutputLoss
    extra_requirements: OutputRequirements = eqx.field(static=True)

    @property
    def requirements(self) -> OutputRequirements:
        return self.base.requirements | self.extra_requirements

    def _eval_tree(
        self,
        term: OutputLoss,
        sequence: jax.Array,
        output: StructureOutput,
        key: jax.Array,
        weight: jax.Array,
    ) -> _TreeResult:
        L = output.binder_rows.size
        zeros_L = jnp.zeros((L,), dtype=jnp.float32)
        zero_s = jnp.asarray(0.0, dtype=jnp.float32)

        if isinstance(term, (OutputCombination, _RoutedLoss, _MemberLoss)):
            total, aux = zero_s, {}
            fold_pr, iface_pr, mpnn_pr = zeros_L, zeros_L, zeros_L
            fold_val, iface_val, scalar_val = zero_s, zero_s, zero_s
            mpnn_t_sum: jax.Array | None = None
            mpnn_lp_sum: jax.Array | None = None
            mpnn_w_sum = zero_s

            children: list[
                tuple[OutputLoss, jax.Array | float, jax.Array, Callable[[jax.Array, dict[str, Any]], None]]
            ] = []
            if isinstance(term, OutputCombination):
                cur_key = key
                for i, (child, child_w) in enumerate(zip(term.terms, term.weights, strict=True)):

                    def _rec_comb(v: jax.Array, a: dict[str, Any], idx: int = i, ch: OutputLoss = child) -> None:
                        aux[str(idx)] = a if isinstance(ch, OutputCombination) else with_loss(a, v)

                    children.append((child, child_w, cur_key, _rec_comb))
                    cur_key = jax.random.fold_in(cur_key, 1)
            elif isinstance(term, _RoutedLoss):
                for child, child_w, path in zip(term.terms, term.weights, term.paths, strict=True):
                    term_key = key
                    for _ in range(sum(path)):
                        term_key = jax.random.fold_in(term_key, 1)

                    def _rec_routed(v: jax.Array, a: dict[str, Any], p: tuple[int, ...] = path) -> None:
                        parent = aux
                        for index in p[:-1]:
                            parent = parent.setdefault(str(index), {})
                        parent[str(p[-1])] = with_loss(a, v)

                    children.append((child, child_w, term_key, _rec_routed))
            else:
                for child, stream in zip((term.routed, term.explicit), jax.random.split(key), strict=True):

                    def _rec_member(v: jax.Array, a: dict[str, Any], ch: OutputLoss = child) -> None:
                        parts = (
                            list(a.values())
                            if isinstance(ch, OutputCombination)
                            else [a if isinstance(ch, _CompositeOutputLoss) else with_loss(a, v)]
                        )
                        aux.update((str(idx), m) for idx, m in enumerate(parts, start=len(aux)))

                    children.append((child, 1.0, stream, _rec_member))

            for child, child_w, child_key, record_aux in children:
                r = self._eval_tree(child, sequence, output, child_key, weight * child_w)
                total = total + child_w * r.val
                record_aux(r.val, r.aux)
                fold_pr, iface_pr, mpnn_pr = fold_pr + r.fold_pr, iface_pr + r.iface_pr, mpnn_pr + r.mpnn_pr
                fold_val, iface_val, scalar_val = (
                    fold_val + r.fold_val,
                    iface_val + r.iface_val,
                    scalar_val + r.scalar_val,
                )
                if r.mpnn_t is not None and r.mpnn_lp is not None:
                    mpnn_t_sum = r.mpnn_w * r.mpnn_t if mpnn_t_sum is None else mpnn_t_sum + r.mpnn_w * r.mpnn_t
                    mpnn_lp_sum = r.mpnn_w * r.mpnn_lp if mpnn_lp_sum is None else mpnn_lp_sum + r.mpnn_w * r.mpnn_lp
                    mpnn_w_sum = mpnn_w_sum + r.mpnn_w

            if mpnn_t_sum is not None and mpnn_lp_sum is not None:
                pos_w = mpnn_w_sum > 0.0
                safe_w = jnp.where(pos_w, mpnn_w_sum, 1.0)
                mpnn_t_sum = jnp.where(pos_w, mpnn_t_sum / safe_w, 0.0)
                mpnn_lp_sum = jnp.where(pos_w, mpnn_lp_sum / safe_w, 0.0)
                mpnn_w_sum = jnp.where(pos_w, mpnn_w_sum, 0.0)
            return _TreeResult(
                total,
                aux,
                fold_pr,
                iface_pr,
                mpnn_pr,
                fold_val,
                iface_val,
                scalar_val,
                mpnn_t_sum,
                mpnn_lp_sum,
                mpnn_w_sum,
            )

        if _is_pair_restraint(term):
            val, metrics = term(sequence, output, key=key)
            f_pr, i_pr, f_v, i_v = cast(_PairRestraint, term).split_pair_telemetry(output, metrics["pair_loss"])
            return _TreeResult(
                val,
                metrics,
                (weight * f_pr).astype(jnp.float32),
                (weight * i_pr).astype(jnp.float32),
                zeros_L,
                (weight * f_v).astype(jnp.float32),
                (weight * i_v).astype(jnp.float32),
                zero_s,
                None,
                None,
                zero_s,
            )

        mpnn_t: jax.Array | None = None
        mpnn_lp: jax.Array | None = None
        mpnn_w = zero_s
        if _is_mpnn_recovery(term):
            target, log_probs = cast(Any, term).recovery_target_and_log_probs(output, key=key)
            per_res_rec = (target * sequence).sum(-1)
            rec = per_res_rec.mean()
            val, metrics, per_res, channel = -rec, {"sequence_recovery": rec}, -per_res_rec, "mpnn"
            mpnn_t, mpnn_lp = target.astype(jnp.float32), log_probs.astype(jnp.float32)
            mpnn_w = jnp.asarray(weight, dtype=jnp.float32)
        else:
            if _uses_per_residue_score(term):
                val, metrics, per_res = term.per_residue_score(sequence, output, key=key)
            else:
                val, metrics = term(sequence, output, key=key)
                per_res = None
            channel = term.channel

        w_val = (weight * val).astype(jnp.float32)
        w_pr = zeros_L if per_res is None else (weight * per_res).astype(jnp.float32)
        return _TreeResult(
            val,
            metrics,
            w_pr if channel == "fold" else zeros_L,
            w_pr if channel == "interface" else zeros_L,
            w_pr if channel == "mpnn" else zeros_L,
            w_val if channel == "fold" else zero_s,
            w_val if channel == "interface" else zero_s,
            w_val if channel not in ("fold", "interface", "mpnn") else zero_s,
            mpnn_t,
            mpnn_lp,
            mpnn_w,
        )

    def __call__(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any]]:
        r = self._eval_tree(self.base, sequence, output, key, jnp.asarray(1.0, dtype=jnp.float32))
        L = output.binder_rows.size
        plddt = (
            output.plddt_token[output.binder_rows].astype(jnp.float32)
            if output.plddt_token is not None
            else jnp.ones((L,), dtype=jnp.float32)
        )
        telem: dict[str, Any] = {
            "per_residue": (r.fold_pr + r.iface_pr + r.mpnn_pr).astype(jnp.float32),
            "fold_per_residue": (r.fold_pr + r.mpnn_pr).astype(jnp.float32),
            "interface_per_residue": r.iface_pr.astype(jnp.float32),
            "fold_total": r.fold_val.astype(jnp.float32),
            "interface_total": r.iface_val.astype(jnp.float32),
            "scalar_total": r.scalar_val.astype(jnp.float32),
            "contacts": _extract_contacts(output),
            "plddt": plddt,
        }
        if r.mpnn_t is not None and r.mpnn_lp is not None:
            telem["mpnn_target"] = r.mpnn_t
            telem["mpnn_log_probs"] = r.mpnn_lp
            telem["mpnn_weight"] = r.mpnn_w
        return r.val, {"aux": r.aux, "telemetry": telem}


class _PoolTelemetryCollector:
    """Accumulates telemetry across ``PooledDistogramLoss`` routing groups without leaking BO keys into ``pooling``."""

    def __init__(self) -> None:
        self.acc: dict[str, jax.Array] = {}
        self.plddt_w_sum: float = 0.0

    def init(self, sequence: jax.Array, pooled: StructureOutput, key: jax.Array) -> None:
        empty = self.wrap(OutputCombination((), ()), OutputRequirements())
        self.acc = dict(empty(sequence, pooled, key=key)[1]["telemetry"])

    def wrap(self, term: OutputLoss, extra: OutputRequirements) -> _TelemetryOutputLoss:
        return _TelemetryOutputLoss(base=term, extra_requirements=extra)

    def add(self, part: dict[str, jax.Array], weight: float = 1.0, *, take_plddt: bool = False) -> None:
        for k in _ADDITIVE_TELEM_KEYS:
            if k in part:
                self.acc[k] = self.acc[k] + weight * part[k]
        if take_plddt and "plddt" in part:
            self.acc["plddt"] = (
                weight * part["plddt"] if self.plddt_w_sum == 0.0 else self.acc["plddt"] + weight * part["plddt"]
            )
            self.plddt_w_sum += weight
        if "mpnn_target" in part and "mpnn_log_probs" in part and "mpnn_weight" in part:
            eff_w = weight * part["mpnn_weight"]
            if "mpnn_target" not in self.acc:
                self.acc["mpnn_target"] = part["mpnn_target"]
                self.acc["mpnn_log_probs"] = part["mpnn_log_probs"]
                self.acc["mpnn_weight"] = eff_w
            else:
                old_w = self.acc["mpnn_weight"]
                new_w = old_w + eff_w
                safe_w = jnp.where(new_w > 0.0, new_w, 1.0)
                self.acc["mpnn_target"] = jnp.where(
                    new_w > 0.0, (old_w * self.acc["mpnn_target"] + eff_w * part["mpnn_target"]) / safe_w, 0.0
                )
                self.acc["mpnn_log_probs"] = jnp.where(
                    new_w > 0.0, (old_w * self.acc["mpnn_log_probs"] + eff_w * part["mpnn_log_probs"]) / safe_w, 0.0
                )
                self.acc["mpnn_weight"] = new_w

    def consume(self, raw: Any, weight: float = 1.0, *, take_plddt: bool = False) -> Any:
        aux, telem = _split_samples_telemetry(raw, lambda a: jnp.mean(a, axis=0))
        self.add(telem, weight, take_plddt=take_plddt)
        return aux

    def finish(self) -> dict[str, jax.Array]:
        if self.plddt_w_sum > 0.0:
            self.acc["plddt"] = self.acc["plddt"] / self.plddt_w_sum
        return self.acc


def _eval_one(
    loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss | None, sequence: jax.Array, k: jax.Array
) -> tuple[jax.Array, Any]:
    with matmul_precision_scope(loss.evaluation):
        if isinstance(loss, PooledDistogramLoss):
            return loss._evaluate_pool(sequence, k, telemetry=_PoolTelemetryCollector())
        assert wrapped is not None
        feature_key, sample_key, loss_key = loss.evaluation.keys(k)
        with jax.named_scope("design_trunk"):
            state = loss.trunk(sequence, key=feature_key)
        return loss._score(sequence, state, wrapped.requirements, sample_key, loss_key, None, terms=wrapped)


def _validate_for_eval(loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss | None, *, require_grad: bool) -> None:
    if isinstance(loss, PooledDistogramLoss):
        loss.validate_requirements()
    else:
        assert wrapped is not None
        if require_grad:
            loss.validate_requirements(wrapped.requirements)
        else:
            loss.capabilities.validate(wrapped.requirements)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_with_telemetry(
    loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss | None, x: jax.Array, keys: jax.Array
) -> tuple[jax.Array, Any]:
    _validate_for_eval(loss, wrapped, require_grad=False)
    return loss._map_designs(lambda inp: _eval_one(loss, wrapped, *inp), x, keys)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_value_and_grad_with_telemetry(
    loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss | None, x: jax.Array, keys: jax.Array
) -> tuple[tuple[jax.Array, Any], jax.Array]:
    _validate_for_eval(loss, wrapped, require_grad=True)
    if loss.evaluation.gradient_batching == "joint":

        def objective(p: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
            values, aux = loss._map_designs(lambda inp: _eval_one(loss, wrapped, *inp), p, keys)
            return values.sum(), (values, aux)

        (_, (values, aux)), grad = jax.value_and_grad(objective, has_aux=True)(x)
        return (values, aux), grad

    return loss._map_designs(
        lambda inp: jax.value_and_grad(lambda p: _eval_one(loss, wrapped, p, inp[1]), has_aux=True)(inp[0]),
        x,
        keys,
    )


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_channel_value_and_grad_with_telemetry(
    loss: StructureDesignLoss,
    wrapped: _TelemetryOutputLoss | None,
    x: jax.Array,
    keys: jax.Array,
    channel_weights: jax.Array,  # float32[B, 2]
) -> tuple[tuple[jax.Array, Any], jax.Array]:
    """Differentiate per-slot ``w_fold * (fold + scalar) + w_iface * interface`` in one backward pass."""
    _validate_for_eval(loss, wrapped, require_grad=True)

    def eval_weighted(sequence: jax.Array, k: jax.Array, w_ch: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
        total, raw = _eval_one(loss, wrapped, sequence, k)
        telem = raw["samples"]["telemetry"] if ("samples" in raw and "telemetry" not in raw) else raw["telemetry"]
        weighted = w_ch[0] * jnp.mean(telem["fold_total"] + telem["scalar_total"]) + w_ch[1] * jnp.mean(
            telem["interface_total"]
        )
        return weighted, (total, raw)

    def _map(fn: Callable[..., Any], xs: tuple[jax.Array, ...]) -> Any:
        return jax.vmap(fn)(xs) if loss.batch_size is None else jax.lax.map(fn, xs, batch_size=loss.batch_size)

    if loss.evaluation.gradient_batching == "joint":

        def objective(p: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
            weighted, (values, raw) = _map(lambda inp: eval_weighted(*inp), (p, keys, channel_weights))
            return weighted.sum(), (values, raw)

        (_, (values, raw)), grad = jax.value_and_grad(objective, has_aux=True)(x)
        return (values, raw), grad

    def single(inp: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[tuple[jax.Array, Any], jax.Array]:
        seq, k, w_ch = inp
        (_, (total, raw)), grad = jax.value_and_grad(lambda p: eval_weighted(p, k, w_ch), has_aux=True)(seq)
        return (total, raw), grad

    return _map(single, (x, keys, channel_weights))


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_batch_loss(loss: BatchLoss, x: jax.Array, keys: jax.Array) -> tuple[jax.Array, Any]:
    return loss(x, key=keys)


def _structure_from_leaves(leaves: list[OutputLoss]) -> tuple[bool, ObjectiveStructure | None]:
    has_per_res = any(_uses_per_residue_score(t) or _is_mpnn_recovery(t) or _is_pair_restraint(t) for t in leaves)
    if any(t.channel == "dynamic" and _is_pair_restraint(t) for t in leaves):
        return has_per_res, None
    has_fold = any(t.channel == "fold" or _is_mpnn_recovery(t) for t in leaves)
    has_iface = any(t.channel == "interface" for t in leaves)
    return has_per_res, ObjectiveStructure(
        has_per_residue=has_per_res,
        has_fold=has_fold,
        n_interface_states=1 if has_iface else 0,
    )


class _BaseStructureTelemetryAdapter:
    """Shared single-pass evaluator for :class:`StructureTelemetryAdapter` and :class:`PooledTelemetryAdapter`."""

    loss: StructureDesignLoss
    with_grad: bool
    wrapped_terms: _TelemetryOutputLoss | None
    has_per_residue: bool
    structure: ObjectiveStructure | None

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array,
        channel_weights: jax.Array | None = None,
        compute_grad: bool | None = None,
    ) -> TelemetryBatch:
        want_grad = self.with_grad if compute_grad is None else bool(compute_grad)
        if want_grad and channel_weights is not None:
            (values, raw), grad = _eval_channel_value_and_grad_with_telemetry(
                self.loss, self.wrapped_terms, x, key, jnp.asarray(channel_weights, dtype=jnp.float32)
            )
            grad_np: np.ndarray | None = np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32)
        elif want_grad:
            (values, raw), grad = _eval_value_and_grad_with_telemetry(self.loss, self.wrapped_terms, x, key)
            grad_np = np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32)
        else:
            values, raw = _eval_with_telemetry(self.loss, self.wrapped_terms, x, key)
            grad_np = None

        aux, telem = _split_samples_telemetry(hpf_jax.to_numpy(raw), lambda v: np.mean(np.asarray(v), axis=1))
        telem = {k: np.asarray(v) for k, v in telem.items()}
        return TelemetryBatch(
            total=np.asarray(hpf_jax.to_numpy(values), dtype=np.float64),
            per_residue=telem["per_residue"].astype(np.float64) if self.has_per_residue else None,
            contacts=telem["contacts"].astype(np.float32),
            fold_per_residue=telem["fold_per_residue"].astype(np.float64) if self.has_per_residue else None,
            interface_per_residue=telem["interface_per_residue"].astype(np.float64) if self.has_per_residue else None,
            fold_total=telem["fold_total"].astype(np.float64) if "fold_total" in telem else None,
            interface_total=telem["interface_total"].astype(np.float64) if "interface_total" in telem else None,
            plddt=telem["plddt"].astype(np.float32),
            mpnn_target=telem["mpnn_target"].astype(np.float32) if "mpnn_target" in telem else None,
            mpnn_log_probs=telem["mpnn_log_probs"].astype(np.float32) if "mpnn_log_probs" in telem else None,
            mpnn_weight=float(np.mean(telem["mpnn_weight"])) if "mpnn_weight" in telem else 0.0,
            grad=grad_np,
            aux=aux,
        )


class StructureTelemetryAdapter(_BaseStructureTelemetryAdapter):
    """Single-forward-pass telemetry extractor wrapping any :class:`StructureDesignLoss`."""

    def __init__(self, loss: StructureDesignLoss, *, with_grad: bool = False) -> None:
        self.loss = loss
        self.with_grad = with_grad
        base_req = loss.terms.requirements
        cap = loss.capabilities.outputs
        distogram_cheap = cap.distogram and (
            base_req.structure or not loss._needs_coordinates(OutputRequirements(distogram=True))
        )
        extra = OutputRequirements(distogram=distogram_cheap, plddt_token=base_req.structure and cap.plddt_token)
        self.wrapped_terms = _TelemetryOutputLoss(base=loss.terms, extra_requirements=extra)
        self.has_per_residue, self.structure = _structure_from_leaves(_leaf_terms(loss.terms))


class PooledTelemetryAdapter(_BaseStructureTelemetryAdapter):
    """Single-pass telemetry extractor wrapping :class:`PooledDistogramLoss`."""

    def __init__(self, loss: PooledDistogramLoss, *, with_grad: bool = False) -> None:
        self.loss = loss
        self.with_grad = with_grad
        self.wrapped_terms = None
        leaves = [
            leaf
            for group in (loss.pooled_loss, loss.sequence_loss, loss.member_terms)
            if group is not None
            for leaf in _leaf_terms(group)
        ]
        self.has_per_residue, self.structure = _structure_from_leaves(leaves)


class ScalarLossAdapter:
    """Adapter wrapping a plain ``BatchLoss`` or callable ``(x[B, L, 20], *, key) -> (values[B], aux)``."""

    def __init__(self, loss: Callable[..., Any], *, with_grad: bool = False) -> None:
        self.loss = loss
        self.with_grad = with_grad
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

    def __call__(self, x: jax.Array, *, key: jax.Array, compute_grad: bool | None = None) -> TelemetryBatch:
        want_grad = self.with_grad if compute_grad is None else bool(compute_grad)
        if want_grad:
            if self._returns_telemetry is True:
                return self._call_direct(x, key=key, want_grad=True)
            if self._returns_telemetry is None:
                out = self._call_direct(x, key=key, want_grad=True)
                if isinstance(out, TelemetryBatch):
                    self._returns_telemetry = True
                    return out
                self._returns_telemetry = False
            (values, aux), grad = batch_value_and_grad(self.loss, x, key)
            return TelemetryBatch(
                total=np.asarray(hpf_jax.to_numpy(values), dtype=np.float64),
                grad=np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32),
                aux=hpf_jax.to_numpy(aux),
            )
        if isinstance(self.loss, BatchLoss):
            values, aux = _eval_batch_loss(self.loss, x, key)
        else:
            out = self._call_direct(x, key=key, want_grad=False)
            if isinstance(out, TelemetryBatch):
                self._returns_telemetry = True
                return out
            self._returns_telemetry = False
            values, aux = out
        return TelemetryBatch(total=np.asarray(hpf_jax.to_numpy(values), dtype=np.float64), aux=hpf_jax.to_numpy(aux))


class _CombinedTelemetryAdapter:
    """Evaluates a ``Combination`` of ``BatchLoss`` terms, preserving telemetry and multi-state interfaces."""

    def __init__(self, combo: Combination, *, with_grad: bool = False) -> None:
        self.combo = combo
        self.with_grad = with_grad
        self.weights = [float(w) for w in combo.weights]
        self.adapters = [adapt_objective(term, with_grad=with_grad) for term in combo.terms]
        struct_adapters = [a for a in self.adapters if isinstance(a, _STRUCT_ADAPTERS)]
        if any(a.structure is None for a in struct_adapters):
            self.structure: ObjectiveStructure | None = None
        else:
            sub_structs = [a.structure for a in struct_adapters if a.structure is not None]
            self.structure = ObjectiveStructure(
                has_per_residue=any(s.has_per_residue for s in sub_structs),
                has_fold=any(s.has_fold for s in sub_structs),
                n_interface_states=sum(s.n_interface_states for s in sub_structs),
            )

    def __call__(
        self,
        x: jax.Array,
        *,
        key: jax.Array,
        channel_weights: jax.Array | None = None,
        compute_grad: bool | None = None,
    ) -> TelemetryBatch:
        want_grad = self.with_grad if compute_grad is None else bool(compute_grad)
        B, L = int(x.shape[0]), int(x.shape[1])
        total = np.zeros((B,), dtype=np.float64)
        per_res = fold_pr = iface_pr = fold_tot = iface_tot = contacts = plddt = mpnn_t = mpnn_lp = grad_acc = None
        mpnn_w, aux, state_tots, state_prs, state_pos = 0.0, {}, [], [], 0
        self_has_fold = True if self.structure is None else self.structure.has_fold
        fold_offset = 1 if self_has_fold else 0

        def _acc(cur: np.ndarray | None, val: np.ndarray | None, w: float) -> np.ndarray | None:
            if val is None:
                return cur
            return w * val if cur is None else cur + w * val

        for i, (adapter, w) in enumerate(zip(self.adapters, self.weights, strict=True)):
            sub_keys = jax.vmap(lambda k, idx=i: jax.random.fold_in(k, idx))(key)
            is_struct = isinstance(adapter, _STRUCT_ADAPTERS)
            sub_struct: ObjectiveStructure | None = adapter.structure if is_struct else None
            if isinstance(adapter, _STRUCT_ADAPTERS):
                n_sub_if = sub_struct.n_interface_states if sub_struct is not None else 1
                cw = channel_weights
                if cw is not None:
                    w_fold = cw[:, 0] if self_has_fold else jnp.zeros((B,), dtype=jnp.float32)
                    if n_sub_if == 0:
                        cw_sub = jnp.stack([w_fold, jnp.zeros((B,), dtype=jnp.float32)], axis=1)
                    elif isinstance(adapter, _BaseStructureTelemetryAdapter):
                        idx_if = min(fold_offset + state_pos, cw.shape[-1] - 1)
                        cw_sub = jnp.stack([w_fold, cw[:, idx_if]], axis=1)
                    else:
                        end_if = min(fold_offset + state_pos + n_sub_if, cw.shape[-1])
                        cols = [w_fold] if (sub_struct is None or sub_struct.has_fold) else []
                        cols.extend(cw[:, c] for c in range(fold_offset + state_pos, end_if))
                        cw_sub = jnp.stack(cols, axis=1) if cols else cw
                else:
                    cw_sub = None
                batch = adapter(x, key=sub_keys, channel_weights=cw_sub, compute_grad=want_grad)
            elif isinstance(adapter, ScalarLossAdapter):
                batch = adapter(x, key=sub_keys, compute_grad=want_grad)
            else:
                batch = adapter(x, key=sub_keys)

            total = total + w * batch.total
            aux[str(i)] = batch.aux
            per_res = _acc(per_res, batch.per_residue, w)
            fold_pr = _acc(fold_pr, batch.fold_per_residue, w)
            iface_pr = _acc(iface_pr, batch.interface_per_residue, w)
            fold_tot = _acc(fold_tot, batch.fold_total, w)
            iface_tot = _acc(iface_tot, batch.interface_total, w)
            has_sub_if = (
                (sub_struct.n_interface_states > 0)
                if sub_struct is not None
                else (
                    is_struct
                    and (
                        batch.state_interfaces is not None
                        or (batch.interface_total is not None and float(np.max(np.abs(batch.interface_total))) >= 1e-12)
                        or (
                            batch.interface_per_residue is not None
                            and float(np.max(np.abs(batch.interface_per_residue))) >= 1e-12
                        )
                    )
                )
            )
            if is_struct:
                state_pos += sub_struct.n_interface_states if sub_struct is not None else (1 if has_sub_if else 0)
            if has_sub_if:
                if batch.state_interfaces is not None:
                    for s_k in range(batch.state_interfaces.shape[1]):
                        state_tots.append(w * batch.state_interfaces[:, s_k])
                        state_prs.append(
                            w * batch.state_interface_per_residue[:, s_k]
                            if batch.state_interface_per_residue is not None
                            else np.zeros((B, L), dtype=np.float64)
                        )
                else:
                    s_pr = (
                        w * batch.interface_per_residue
                        if batch.interface_per_residue is not None
                        else np.zeros((B, L), dtype=np.float64)
                    )
                    state_tots.append(w * batch.interface_total if batch.interface_total is not None else s_pr.mean(1))
                    state_prs.append(s_pr)
            if contacts is None and batch.contacts is not None:
                contacts = batch.contacts
            if plddt is None and batch.plddt is not None:
                plddt = batch.plddt
            if batch.mpnn_target is not None and w * batch.mpnn_weight > 0.0:
                eff_w = w * batch.mpnn_weight
                if mpnn_t is None:
                    mpnn_t, mpnn_lp, mpnn_w = batch.mpnn_target, batch.mpnn_log_probs, eff_w
                else:
                    new_w = mpnn_w + eff_w
                    mpnn_t = (mpnn_w * mpnn_t + eff_w * batch.mpnn_target) / max(new_w, 1e-8)
                    if mpnn_lp is not None and batch.mpnn_log_probs is not None:
                        mpnn_lp = (mpnn_w * mpnn_lp + eff_w * batch.mpnn_log_probs) / max(new_w, 1e-8)
                    mpnn_w = new_w
            if batch.grad is not None and (channel_weights is None or is_struct):
                wg = (w * batch.grad).astype(np.float32)
                grad_acc = wg if grad_acc is None else grad_acc + wg

        return TelemetryBatch(
            total=total,
            per_residue=per_res,
            contacts=contacts,
            fold_per_residue=fold_pr,
            interface_per_residue=iface_pr,
            fold_total=fold_tot,
            interface_total=iface_tot,
            state_interfaces=np.stack(state_tots, axis=1) if len(state_tots) >= 2 else None,
            state_interface_per_residue=np.stack(state_prs, axis=1) if len(state_prs) >= 2 else None,
            plddt=plddt,
            mpnn_target=mpnn_t,
            mpnn_log_probs=mpnn_lp,
            mpnn_weight=mpnn_w,
            grad=grad_acc,
            aux=aux,
        )


_STRUCT_ADAPTERS = (_BaseStructureTelemetryAdapter, _CombinedTelemetryAdapter)


def _supports_structure_telemetry(loss: Any) -> bool:
    if isinstance(loss, StraightThrough):
        return _supports_structure_telemetry(loss.loss)
    if isinstance(loss, Combination):
        return any(_supports_structure_telemetry(t) for t in loss.terms)
    return isinstance(loss, PooledDistogramLoss) or (
        isinstance(loss, StructureDesignLoss) and (type(loss).evaluate_one is StructureDesignLoss.evaluate_one)
    )


def adapt_objective(loss: Any, *, with_grad: bool = False) -> TelemetryEvaluator:
    """Adapt a ``StructureDesignLoss``, ``PooledDistogramLoss``, ``BatchLoss``, ``TelemetryEvaluator``, or callable."""
    if isinstance(loss, StructureTelemetryAdapter):
        return loss if loss.with_grad == with_grad else StructureTelemetryAdapter(loss.loss, with_grad=with_grad)
    if isinstance(loss, PooledTelemetryAdapter):
        return loss if loss.with_grad == with_grad else PooledTelemetryAdapter(loss.loss, with_grad=with_grad)
    if isinstance(loss, ScalarLossAdapter):
        return loss if loss.with_grad == with_grad else ScalarLossAdapter(loss.loss, with_grad=with_grad)
    if isinstance(loss, _CombinedTelemetryAdapter):
        return loss if loss.with_grad == with_grad else _CombinedTelemetryAdapter(loss.combo, with_grad=with_grad)
    if isinstance(loss, StraightThrough):
        # Unwrap StraightThrough so discrete BO evaluates one-hot directly and soft continuation isn't rounded.
        return adapt_objective(loss.loss, with_grad=with_grad)
    if isinstance(loss, PooledDistogramLoss):
        return PooledTelemetryAdapter(loss, with_grad=with_grad)
    if isinstance(loss, StructureDesignLoss) and type(loss).evaluate_one is StructureDesignLoss.evaluate_one:
        return StructureTelemetryAdapter(loss, with_grad=with_grad)
    if isinstance(loss, Combination):
        return (
            _CombinedTelemetryAdapter(loss, with_grad=with_grad)
            if _supports_structure_telemetry(loss)
            else ScalarLossAdapter(loss, with_grad=with_grad)
        )
    if callable(loss):
        return ScalarLossAdapter(loss, with_grad=with_grad)
    raise TypeError(f"unsupported objective type {type(loss).__name__!r}")


def infer_objective_structure(adapter: Any) -> ObjectiveStructure | None:
    """Return statically declared channel structure for structure/pooled adapters and combinations, else ``None``."""
    return adapter.structure if isinstance(adapter, _STRUCT_ADAPTERS) else None


def infer_design_length(loss: Any) -> int | None:
    """Infer ``design_length`` from a ``StructureDesignLoss`` (or combination containing one), else ``None``."""
    if isinstance(loss, _BaseStructureTelemetryAdapter):
        return loss.loss.design_length
    if isinstance(loss, _CombinedTelemetryAdapter):
        return infer_design_length(loss.combo)
    if isinstance(loss, StraightThrough):
        return infer_design_length(loss.loss)
    if isinstance(loss, StructureDesignLoss):
        return loss.design_length
    if isinstance(loss, Combination):
        for term in loss.terms:
            if (length := infer_design_length(term)) is not None:
                return length
    return None
