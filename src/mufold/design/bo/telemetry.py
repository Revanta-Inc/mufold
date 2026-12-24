"""Single-pass telemetry extraction for ``StructureDesignLoss`` and black-box ``BatchLoss`` objectives."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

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


@dataclass(frozen=True)
class ObjectiveStructure:
    """Statically declared channel structure of a ``StructureDesignLoss`` or ``Combination``."""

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
    mro = type(term).__mro__
    call_cls = next((c for c in mro if "__call__" in c.__dict__), OutputLoss)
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
    ) -> tuple[
        jax.Array,
        dict[str, Any],
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | None,
        jax.Array | None,
        jax.Array,
    ]:
        L = output.binder_rows.size
        zeros_L = jnp.zeros((L,), dtype=jnp.float32)
        zero_s = jnp.asarray(0.0, dtype=jnp.float32)

        def _combine_mpnn(
            t_sum: jax.Array | None,
            lp_sum: jax.Array | None,
            w_sum: jax.Array,
            c_mt: jax.Array | None,
            c_mlp: jax.Array | None,
            c_mw: jax.Array,
        ) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
            if c_mt is None or c_mlp is None:
                return t_sum, lp_sum, w_sum
            return (
                c_mw * c_mt if t_sum is None else t_sum + c_mw * c_mt,
                c_mw * c_mlp if lp_sum is None else lp_sum + c_mw * c_mlp,
                w_sum + c_mw,
            )

        def _finalize_mpnn(
            t_sum: jax.Array | None, lp_sum: jax.Array | None, w_sum: jax.Array
        ) -> tuple[jax.Array | None, jax.Array | None, jax.Array]:
            if t_sum is None or lp_sum is None:
                return t_sum, lp_sum, w_sum
            pos_w = w_sum > 0.0
            safe_w = jnp.where(pos_w, w_sum, 1.0)
            return (
                jnp.where(pos_w, t_sum / safe_w, 0.0),
                jnp.where(pos_w, lp_sum / safe_w, 0.0),
                jnp.where(pos_w, w_sum, 0.0),
            )

        if isinstance(term, OutputCombination):
            total, aux = zero_s, {}
            fold_acc, iface_acc, mpnn_acc = zeros_L, zeros_L, zeros_L
            fold_val, iface_val, scalar_val = zero_s, zero_s, zero_s
            mpnn_t_sum: jax.Array | None = None
            mpnn_lp_sum: jax.Array | None = None
            mpnn_w_sum = zero_s
            cur_key = key
            for i, (child, child_w) in enumerate(zip(term.terms, term.weights, strict=True)):
                c_val, c_aux, c_fold, c_iface, c_mpnn, c_fv, c_iv, c_sv, c_mt, c_mlp, c_mw = self._eval_tree(
                    child, sequence, output, cur_key, weight * child_w
                )
                total = total + child_w * c_val
                aux[str(i)] = c_aux if isinstance(child, OutputCombination) else with_loss(c_aux, c_val)
                fold_acc, iface_acc, mpnn_acc = fold_acc + c_fold, iface_acc + c_iface, mpnn_acc + c_mpnn
                fold_val, iface_val, scalar_val = fold_val + c_fv, iface_val + c_iv, scalar_val + c_sv
                mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum = _combine_mpnn(
                    mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum, c_mt, c_mlp, c_mw
                )
                cur_key = jax.random.fold_in(cur_key, 1)
            mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum = _finalize_mpnn(mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum)
            return (
                total,
                aux,
                fold_acc,
                iface_acc,
                mpnn_acc,
                fold_val,
                iface_val,
                scalar_val,
                mpnn_t_sum,
                mpnn_lp_sum,
                mpnn_w_sum,
            )

        if isinstance(term, _RoutedLoss):
            total, aux = zero_s, {}
            fold_acc, iface_acc, mpnn_acc = zeros_L, zeros_L, zeros_L
            fold_val, iface_val, scalar_val = zero_s, zero_s, zero_s
            mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum = None, None, zero_s
            for child, child_w, path in zip(term.terms, term.weights, term.paths, strict=True):
                term_key = key
                for _ in range(sum(path)):
                    term_key = jax.random.fold_in(term_key, 1)
                c_val, c_aux, c_fold, c_iface, c_mpnn, c_fv, c_iv, c_sv, c_mt, c_mlp, c_mw = self._eval_tree(
                    child, sequence, output, term_key, weight * child_w
                )
                total = total + child_w * c_val
                parent = aux
                for index in path[:-1]:
                    parent = parent.setdefault(str(index), {})
                parent[str(path[-1])] = with_loss(c_aux, c_val)
                fold_acc, iface_acc, mpnn_acc = fold_acc + c_fold, iface_acc + c_iface, mpnn_acc + c_mpnn
                fold_val, iface_val, scalar_val = fold_val + c_fv, iface_val + c_iv, scalar_val + c_sv
                mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum = _combine_mpnn(
                    mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum, c_mt, c_mlp, c_mw
                )
            mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum = _finalize_mpnn(mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum)
            return (
                total,
                aux,
                fold_acc,
                iface_acc,
                mpnn_acc,
                fold_val,
                iface_val,
                scalar_val,
                mpnn_t_sum,
                mpnn_lp_sum,
                mpnn_w_sum,
            )

        if isinstance(term, _MemberLoss):
            total, aux = zero_s, {}
            fold_acc, iface_acc, mpnn_acc = zeros_L, zeros_L, zeros_L
            fold_val, iface_val, scalar_val = zero_s, zero_s, zero_s
            mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum = None, None, zero_s
            for child, stream in zip((term.routed, term.explicit), jax.random.split(key), strict=True):
                c_val, c_aux, c_fold, c_iface, c_mpnn, c_fv, c_iv, c_sv, c_mt, c_mlp, c_mw = self._eval_tree(
                    child, sequence, output, stream, weight
                )
                total = total + c_val
                parts = (
                    list(c_aux.values())
                    if isinstance(child, OutputCombination)
                    else [c_aux if isinstance(child, _CompositeOutputLoss) else with_loss(c_aux, c_val)]
                )
                aux.update((str(index), metric) for index, metric in enumerate(parts, start=len(aux)))
                fold_acc, iface_acc, mpnn_acc = fold_acc + c_fold, iface_acc + c_iface, mpnn_acc + c_mpnn
                fold_val, iface_val, scalar_val = fold_val + c_fv, iface_val + c_iv, scalar_val + c_sv
                mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum = _combine_mpnn(
                    mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum, c_mt, c_mlp, c_mw
                )
            mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum = _finalize_mpnn(mpnn_t_sum, mpnn_lp_sum, mpnn_w_sum)
            return (
                total,
                aux,
                fold_acc,
                iface_acc,
                mpnn_acc,
                fold_val,
                iface_val,
                scalar_val,
                mpnn_t_sum,
                mpnn_lp_sum,
                mpnn_w_sum,
            )

        mpnn_t: jax.Array | None = None
        mpnn_lp: jax.Array | None = None
        mpnn_w = zero_s
        if _is_pair_restraint(term):
            val, metrics = term(sequence, output, key=key)
            f_pr, i_pr, f_v, i_v = cast(_PairRestraint, term).split_pair_telemetry(output, metrics["pair_loss"])
            return (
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
        return (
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
        total, aux, fold_pr, iface_pr, mpnn_pr, fold_val, iface_val, scalar_val, mpnn_t, mpnn_lp, mpnn_w = (
            self._eval_tree(self.base, sequence, output, key, jnp.asarray(1.0, dtype=jnp.float32))
        )
        L = output.binder_rows.size
        plddt = (
            output.plddt_token[output.binder_rows].astype(jnp.float32)
            if output.plddt_token is not None
            else jnp.ones((L,), dtype=jnp.float32)
        )
        telem: dict[str, Any] = {
            "per_residue": (fold_pr + iface_pr + mpnn_pr).astype(jnp.float32),
            "fold_per_residue": (fold_pr + mpnn_pr).astype(jnp.float32),
            "interface_per_residue": iface_pr.astype(jnp.float32),
            "fold_total": fold_val.astype(jnp.float32),
            "interface_total": iface_val.astype(jnp.float32),
            "scalar_total": scalar_val.astype(jnp.float32),
            "contacts": _extract_contacts(output),
            "plddt": plddt,
        }
        if mpnn_t is not None and mpnn_lp is not None:
            telem["mpnn_target"] = mpnn_t
            telem["mpnn_log_probs"] = mpnn_lp
            telem["mpnn_weight"] = mpnn_w
        return total, {"aux": aux, "telemetry": telem}


def _eval_one_structure(
    loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss, sequence: jax.Array, k: jax.Array
) -> tuple[jax.Array, Any]:
    required = wrapped.requirements
    with matmul_precision_scope(loss.evaluation):
        feature_key, sample_key, loss_key = loss.evaluation.keys(k)
        with jax.named_scope("design_trunk"):
            state = loss.trunk(sequence, key=feature_key)
        return loss._score(sequence, state, required, sample_key, loss_key, None, terms=wrapped)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_structure_with_telemetry(
    loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss, x: jax.Array, keys: jax.Array
) -> tuple[jax.Array, Any]:
    loss.capabilities.validate(wrapped.requirements)
    return loss._map_designs(lambda inp: _eval_one_structure(loss, wrapped, *inp), x, keys)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_structure_value_and_grad_with_telemetry(
    loss: StructureDesignLoss, wrapped: _TelemetryOutputLoss, x: jax.Array, keys: jax.Array
) -> tuple[tuple[jax.Array, Any], jax.Array]:
    loss.capabilities.validate(wrapped.requirements)
    if loss.evaluation.gradient_batching == "joint":

        def objective(p: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
            values, aux = loss._map_designs(lambda inp: _eval_one_structure(loss, wrapped, *inp), p, keys)
            return values.sum(), (values, aux)

        (_, (values, aux)), grad = jax.value_and_grad(objective, has_aux=True)(x)
        return (values, aux), grad

    return loss._map_designs(
        lambda inp: jax.value_and_grad(lambda p: _eval_one_structure(loss, wrapped, p, inp[1]), has_aux=True)(inp[0]),
        x,
        keys,
    )


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_structure_channel_value_and_grad_with_telemetry(
    loss: StructureDesignLoss,
    wrapped: _TelemetryOutputLoss,
    x: jax.Array,
    keys: jax.Array,
    channel_weights: jax.Array,  # float32[B, 2]
) -> tuple[tuple[jax.Array, Any], jax.Array]:
    """Differentiate per-slot ``w_fold * fold_total + w_iface * interface_total`` in one backward pass."""
    loss.capabilities.validate(wrapped.requirements)

    def eval_weighted(sequence: jax.Array, k: jax.Array, w_ch: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
        total, raw = _eval_one_structure(loss, wrapped, sequence, k)
        telem = raw["samples"]["telemetry"] if ("samples" in raw and "telemetry" not in raw) else raw["telemetry"]
        w_sc = jnp.where(w_ch[0] > 0.0, w_ch[0], jnp.max(w_ch))
        weighted = (
            w_ch[0] * jnp.mean(telem["fold_total"])
            + w_ch[1] * jnp.mean(telem["interface_total"])
            + w_sc * jnp.mean(telem["scalar_total"])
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


def _eval_one_pooled(loss: PooledDistogramLoss, sequence: jax.Array, k: jax.Array) -> tuple[jax.Array, Any]:
    loss.validate_requirements()
    with matmul_precision_scope(loss.evaluation):
        return loss._evaluate_pool(
            sequence,
            k,
            telemetry_wrap=lambda term, extra: _TelemetryOutputLoss(base=term, extra_requirements=extra),
        )


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_pooled_with_telemetry(loss: PooledDistogramLoss, x: jax.Array, keys: jax.Array) -> tuple[jax.Array, Any]:
    return loss._map_designs(lambda inp: _eval_one_pooled(loss, *inp), x, keys)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_pooled_value_and_grad_with_telemetry(
    loss: PooledDistogramLoss, x: jax.Array, keys: jax.Array
) -> tuple[tuple[jax.Array, Any], jax.Array]:
    if loss.evaluation.gradient_batching == "joint":

        def objective(p: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
            values, aux = loss._map_designs(lambda inp: _eval_one_pooled(loss, *inp), p, keys)
            return values.sum(), (values, aux)

        (_, (values, aux)), grad = jax.value_and_grad(objective, has_aux=True)(x)
        return (values, aux), grad

    return loss._map_designs(
        lambda inp: jax.value_and_grad(lambda p: _eval_one_pooled(loss, p, inp[1]), has_aux=True)(inp[0]),
        x,
        keys,
    )


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def _eval_pooled_channel_value_and_grad_with_telemetry(
    loss: PooledDistogramLoss,
    x: jax.Array,
    keys: jax.Array,
    channel_weights: jax.Array,  # float32[B, 2]
) -> tuple[tuple[jax.Array, Any], jax.Array]:
    def eval_weighted(sequence: jax.Array, k: jax.Array, w_ch: jax.Array) -> tuple[jax.Array, tuple[jax.Array, Any]]:
        total, raw = _eval_one_pooled(loss, sequence, k)
        telem = raw["telemetry"]
        w_sc = jnp.where(w_ch[0] > 0.0, w_ch[0], jnp.max(w_ch))
        weighted = (
            w_ch[0] * jnp.mean(telem["fold_total"])
            + w_ch[1] * jnp.mean(telem["interface_total"])
            + w_sc * jnp.mean(telem["scalar_total"])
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


def _unpack_structure_telemetry(
    values_np: np.ndarray, raw_np: Any, grad_np: np.ndarray | None, *, has_per_residue: bool
) -> TelemetryBatch:
    if isinstance(raw_np, dict) and "samples" in raw_np and "telemetry" not in raw_np:
        aux = {"samples": raw_np["samples"]["aux"]}
        telem = {k: np.mean(np.asarray(v), axis=1) for k, v in raw_np["samples"]["telemetry"].items()}
    else:
        aux = raw_np["aux"]
        telem = {k: np.asarray(v) for k, v in raw_np["telemetry"].items()}
    return TelemetryBatch(
        total=values_np,
        per_residue=telem["per_residue"].astype(np.float64) if has_per_residue else None,
        contacts=telem["contacts"].astype(np.float32),
        fold_per_residue=telem["fold_per_residue"].astype(np.float64) if has_per_residue else None,
        interface_per_residue=telem["interface_per_residue"].astype(np.float64) if has_per_residue else None,
        fold_total=telem["fold_total"].astype(np.float64) if "fold_total" in telem else None,
        interface_total=telem["interface_total"].astype(np.float64) if "interface_total" in telem else None,
        plddt=telem["plddt"].astype(np.float32),
        mpnn_target=telem["mpnn_target"].astype(np.float32) if "mpnn_target" in telem else None,
        mpnn_log_probs=telem["mpnn_log_probs"].astype(np.float32) if "mpnn_log_probs" in telem else None,
        mpnn_weight=float(np.mean(telem["mpnn_weight"])) if "mpnn_weight" in telem else 0.0,
        grad=grad_np,
        aux=aux,
    )


class StructureTelemetryAdapter:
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
            (values, raw), grad = _eval_structure_channel_value_and_grad_with_telemetry(
                self.loss, self.wrapped_terms, x, key, jnp.asarray(channel_weights, dtype=jnp.float32)
            )
            grad_np: np.ndarray | None = np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32)
        elif want_grad:
            (values, raw), grad = _eval_structure_value_and_grad_with_telemetry(self.loss, self.wrapped_terms, x, key)
            grad_np = np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32)
        else:
            values, raw = _eval_structure_with_telemetry(self.loss, self.wrapped_terms, x, key)
            grad_np = None
        return _unpack_structure_telemetry(
            np.asarray(hpf_jax.to_numpy(values), dtype=np.float64),
            hpf_jax.to_numpy(raw),
            grad_np,
            has_per_residue=self.has_per_residue,
        )


class PooledTelemetryAdapter:
    """Single-pass telemetry extractor wrapping :class:`PooledDistogramLoss`."""

    def __init__(self, loss: PooledDistogramLoss, *, with_grad: bool = False) -> None:
        self.loss = loss
        self.with_grad = with_grad
        leaves: list[OutputLoss] = []
        for group in (loss.pooled_loss, loss.sequence_loss, loss.member_terms):
            if group is not None:
                leaves.extend(_leaf_terms(group))
        self.has_per_residue, self.structure = _structure_from_leaves(leaves)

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
            (values, raw), grad = _eval_pooled_channel_value_and_grad_with_telemetry(
                self.loss, x, key, jnp.asarray(channel_weights, dtype=jnp.float32)
            )
            grad_np: np.ndarray | None = np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32)
        elif want_grad:
            (values, raw), grad = _eval_pooled_value_and_grad_with_telemetry(self.loss, x, key)
            grad_np = np.asarray(hpf_jax.to_numpy(grad), dtype=np.float32)
        else:
            values, raw = _eval_pooled_with_telemetry(self.loss, x, key)
            grad_np = None
        return _unpack_structure_telemetry(
            np.asarray(hpf_jax.to_numpy(values), dtype=np.float64),
            hpf_jax.to_numpy(raw),
            grad_np,
            has_per_residue=self.has_per_residue,
        )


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
        struct_adapters = [
            a
            for a in self.adapters
            if isinstance(a, (StructureTelemetryAdapter, PooledTelemetryAdapter, _CombinedTelemetryAdapter))
        ]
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
            is_struct = isinstance(
                adapter, (StructureTelemetryAdapter, PooledTelemetryAdapter, _CombinedTelemetryAdapter)
            )
            sub_struct: ObjectiveStructure | None = adapter.structure if is_struct else None
            if isinstance(adapter, (StructureTelemetryAdapter, PooledTelemetryAdapter, _CombinedTelemetryAdapter)):
                n_sub_if = sub_struct.n_interface_states if sub_struct is not None else 1
                cw = channel_weights
                if cw is not None:
                    w_fold = cw[:, 0] if self_has_fold else jnp.zeros((B,), dtype=jnp.float32)
                    if n_sub_if == 0:
                        cw_sub = jnp.stack([w_fold, jnp.zeros((B,), dtype=jnp.float32)], axis=1)
                    elif isinstance(adapter, (StructureTelemetryAdapter, PooledTelemetryAdapter)):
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
                state_pos += n_sub_if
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


def _supports_structure_telemetry(loss: Any) -> bool:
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
        return adapt_objective(loss.loss, with_grad=with_grad)
    if isinstance(loss, PooledDistogramLoss):
        return PooledTelemetryAdapter(loss, with_grad=with_grad)
    if _supports_structure_telemetry(loss):
        return StructureTelemetryAdapter(loss, with_grad=with_grad)
    if isinstance(loss, Combination):
        if any(_supports_structure_telemetry(t.loss if isinstance(t, StraightThrough) else t) for t in loss.terms):
            return _CombinedTelemetryAdapter(loss, with_grad=with_grad)
        return ScalarLossAdapter(loss, with_grad=with_grad)
    if callable(loss):
        return ScalarLossAdapter(loss, with_grad=with_grad)
    raise TypeError(f"unsupported objective type {type(loss).__name__!r}")


def infer_objective_structure(adapter: Any) -> ObjectiveStructure | None:
    """Return statically declared channel structure for structure/pooled adapters and combinations, else ``None``."""
    if isinstance(adapter, (StructureTelemetryAdapter, PooledTelemetryAdapter, _CombinedTelemetryAdapter)):
        return adapter.structure
    return None


def infer_design_length(loss: Any) -> int | None:
    """Infer ``design_length`` from a ``StructureDesignLoss`` (or combination containing one), else ``None``."""
    if isinstance(loss, (StructureTelemetryAdapter, PooledTelemetryAdapter)):
        return loss.loss.design_length
    if isinstance(loss, StraightThrough):
        return infer_design_length(loss.loss)
    if isinstance(loss, StructureDesignLoss):
        return loss.design_length
    if isinstance(loss, Combination):
        for term in loss.terms:
            if (length := infer_design_length(term)) is not None:
                return length
    return None
