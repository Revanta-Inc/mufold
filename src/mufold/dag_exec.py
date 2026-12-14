"""Task-agnostic DAG, ``grad``, ``loop``, ``map``, and active-path ``2F + 1B`` VJP execution engine."""

import math
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.ir.decode import CompiledFunction, FunctionCache
from mufold.ir.schema import (
    CallFnOp,
    CallStageOp,
    DagBody,
    DagIR,
    DagOp,
    FunctionIR,
    GradOp,
    LoopOp,
    MapOp,
)
from mufold.nn.stages import to_host_numpy, to_jax_arrays
from mufold.progress import check_aborted
from mufold.stages import ModelStages, OpaqueHandle, StageExecutorCache, StageSpec, StageVjpHandle

__all__ = ["DagResult", "LoopEvent", "MissingFunctionsError", "execute_dag"]

_FLOAT_DTYPES = {"f16": jnp.dtype(jnp.float16), "bf16": jnp.dtype(jnp.bfloat16), "f32": jnp.dtype(jnp.float32)}

type _OpKey = tuple[int, int]


class MissingFunctionsError(KeyError):
    """Raised when one or more referenced session ``FnId``s are absent from ``FunctionCache``."""

    def __init__(self, missing_functions: Sequence[str]) -> None:
        self.missing_functions: tuple[str, ...] = tuple(missing_functions)
        super().__init__(*self.missing_functions)

    def __str__(self) -> str:
        return f"missing cached functions: {', '.join(self.missing_functions)}"


@dataclass(frozen=True, slots=True)
class LoopEvent:
    """Progress event emitted after each ``LoopOp`` iteration."""

    op_index: int
    iteration: int
    max_iters: int
    stopped: bool
    best_score: float | None = None


@dataclass(frozen=True, slots=True)
class DagResult:
    """Outputs, host-fetched arrays, gradients, cached function IDs, and released handles from ``execute_dag``."""

    outputs: dict[str, Any]
    fetched: dict[str, Any]
    grads: dict[str, Any]
    cached_functions: tuple[str, ...]
    released: tuple[str, ...]


class _ResolvedFn(NamedTuple):
    compiled: CompiledFunction
    consts: dict[str, jax.Array]


class _ResolvedStage(NamedTuple):
    stages: ModelStages
    spec: StageSpec
    params: dict[str, Any]


class _ExecCtx(NamedTuple):
    fns: dict[_OpKey, _ResolvedFn]
    stages: dict[_OpKey, _ResolvedStage]
    cached_fns: tuple[str, ...]
    stage_cache: StageExecutorCache
    on_event: Callable[[LoopEvent], None] | None
    saved_vjp_budget: list[int] | None


class _AdPlan(NamedTuple):
    active: frozenset[int]
    remat: frozenset[int]
    wrt_ports: dict[int, tuple[str, ...]]
    subs: dict[int, "_AdPlan"]
    bwd_reach: frozenset[str]


class _StageTape(NamedTuple):
    op: CallStageOp
    rstage: _ResolvedStage
    handle: StageVjpHandle | None = None
    remat_args: dict[str, Any] | None = None
    remat_params: dict[str, Any] | None = None
    wrt_ports: tuple[str, ...] = ()


class _LoopTape(NamedTuple):
    op: LoopOp
    iters: list[tuple[list[Any], set[str]]]
    carry_iter: int


class _MapTape(NamedTuple):
    op: MapOp
    chunks: list[tuple[list[Any], set[str]]]
    ranges: list[tuple[int, int]]
    axes: dict[str, int]
    templates: dict[str, list[Any]]


def _resolve_dag(
    dag: DagIR,
    bindings: Mapping[str, ModelStages],
    fn_cache: FunctionCache,
    stage_cache: StageExecutorCache,
    on_event: Callable[[LoopEvent], None] | None,
    max_saved_vjp_stages: int | None,
) -> _ExecCtx:
    session_fns: dict[str, CompiledFunction] = {}
    missing: list[str] = []

    def scan_ids(body: DagBody) -> None:
        for op in body.ops:
            if isinstance(op, CallFnOp) and isinstance(op.fn, str) and ":" in op.fn and op.fn not in session_fns:
                if (compiled := fn_cache.get(op.fn)) is not None:
                    session_fns[op.fn] = compiled
                elif op.fn not in missing:
                    missing.append(op.fn)
            elif isinstance(op, (LoopOp, MapOp, GradOp)):
                scan_ids(op.body)

    scan_ids(dag)
    if missing:
        raise MissingFunctionsError(missing)

    fns: dict[_OpKey, _ResolvedFn] = {}
    stages_map: dict[_OpKey, _ResolvedStage] = {}
    cached: list[str] = []
    cached_seen: set[str] = set()
    specs_by_binding: dict[str, dict[str, StageSpec]] = {}

    def register(fn_ir: FunctionIR) -> CompiledFunction:
        fid, compiled = fn_cache.register(fn_ir)
        if fid not in cached_seen:
            cached_seen.add(fid)
            cached.append(fid)
        return compiled

    def walk(body: DagBody, inherited: Mapping[str, tuple[CompiledFunction, dict[str, Any]]]) -> None:
        local = dict(inherited)
        if body.functions:
            for name, fn_ir in body.functions.items():
                local[name] = (register(fn_ir), dict(fn_ir.const_values))

        body_id = id(body)
        for idx, op in enumerate(body.ops):
            key = (body_id, idx)
            if isinstance(op, CallFnOp):
                if isinstance(op.fn, FunctionIR):
                    compiled, raw_c = register(op.fn), {**op.fn.const_values, **(op.const_values or {})}
                elif ":" in op.fn:
                    compiled, raw_c = session_fns[op.fn], dict(op.const_values or {})
                    if len(op.args) != len(compiled.skeleton.inputs) or len(op.out) != len(compiled.skeleton.outputs):
                        raise ValueError(f"call_fn {op.fn!r} arity mismatch")
                else:
                    compiled, base_c = local[op.fn]
                    raw_c = {**base_c, **(op.const_values or {})}
                fns[key] = _ResolvedFn(compiled, compiled.materialize_consts(raw_c))
            elif isinstance(op, CallStageOp):
                if op.binding is None:
                    if len(bindings) != 1:
                        raise ValueError(f"call_stage omits 'binding', requiring a single binding ({sorted(bindings)})")
                    bname, st = next(iter(bindings.items()))
                elif op.binding in bindings:
                    bname, st = op.binding, bindings[op.binding]
                else:
                    raise ValueError(f"unknown binding {op.binding!r}; available: {sorted(bindings)}")
                specs = specs_by_binding.setdefault(bname, st.stages())
                if op.stage not in specs:
                    raise KeyError(f"binding {bname!r} ({st.model_id!r}) has no stage {op.stage!r}")
                spec = specs[op.stage]
                if unknown := sorted(set(op.args) - set(spec.arg_map)):
                    raise ValueError(f"stage {op.stage!r} unknown input ports: {unknown}")
                if req := [p.name for p in spec.args if not p.optional and p.name not in op.args]:
                    raise ValueError(f"stage {op.stage!r} missing required input ports: {req}")
                if bad_out := sorted(set(op.out) - set(spec.out_map)):
                    raise ValueError(f"stage {op.stage!r} unknown output ports: {bad_out}")
                stages_map[key] = _ResolvedStage(st, spec, op.params.document())
            elif isinstance(op, (LoopOp, MapOp, GradOp)):
                walk(op.body, local)

    walk(dag, {})
    budget = [max_saved_vjp_stages] if max_saved_vjp_stages is not None else None
    return _ExecCtx(fns, stages_map, tuple(cached), stage_cache, on_event, budget)


def _op_defined(op: DagOp) -> set[str]:
    if isinstance(op, (CallStageOp, LoopOp)):
        return set(op.out.values())
    if isinstance(op, GradOp):
        return set(op.out) | set(op.grad_out.values())
    return set(op.out)


def _free_vars(body: DagBody, bound: set[str], extra: set[str] | None = None) -> set[str]:
    defined, free = set(bound), set()
    for op in body.ops:
        free.update(_op_reads(op) - defined)
        defined.update(_op_defined(op))
    free.update((set(body.outputs) | (extra or set())) - defined)
    return free


def _op_reads(op: DagOp) -> set[str]:
    if isinstance(op, CallFnOp):
        return set(op.args)
    if isinstance(op, CallStageOp):
        return set(op.args.values())
    if isinstance(op, LoopOp):
        extra = set(op.carry_next.values()) | set(op.history)
        if op.stop_if is not None:
            extra.add(op.stop_if)
        if op.track_best is not None:
            extra.add(op.track_best.var)
        return set(op.carry.values()) | _free_vars(op.body, set(op.carry), extra)
    if isinstance(op, GradOp):
        extra = set(op.grad_out.keys())
        if op.grad_of is not None:
            extra.add(op.grad_of)
        elif op.cotangents is not None:
            extra.update(op.cotangents.keys(), op.cotangents.values())
        return _free_vars(op.body, set(), extra)
    return set(op.xs.values()) | _free_vars(op.body, set(op.xs))


def _fwd_reach(body: DagBody, ctx: _ExecCtx, seed: set[str]) -> tuple[set[str], dict[int, set[str]]]:
    fwd, sub_fwd, body_id = set(seed), {}, id(body)
    for idx, op in enumerate(body.ops):
        key = (body_id, idx)
        if isinstance(op, CallFnOp):
            comp = ctx.fns[key].compiled
            if any(a in fwd for a, fl in zip(op.args, comp.in_is_float, strict=True) if fl):
                fwd.update(o for o, fl in zip(op.out, comp.out_is_float, strict=True) if fl)
        elif isinstance(op, CallStageOp):
            spec = ctx.stages[key].spec
            if spec.supports_vjp and any(v in fwd for p, v in op.args.items() if spec.arg_map[p].differentiable):
                fwd.update(v for p, v in op.out.items() if spec.out_map[p].differentiable)
        elif isinstance(op, LoopOp):
            body_fwd = {ck for ck, iv in op.carry.items() if iv in fwd} | (_free_vars(op.body, set(op.carry)) & fwd)
            while True:
                out_fwd, _ = _fwd_reach(op.body, ctx, body_fwd)
                nxt_carry = {ck for ck, nxt in op.carry_next.items() if nxt in out_fwd}
                if nxt_carry <= body_fwd:
                    break
                body_fwd |= nxt_carry
            sub_fwd[idx] = body_fwd
            fwd.update(
                o
                for p, o in op.out.items()
                if (p in op.carry and op.carry_next[p] in out_fwd) or (p in op.history and p in out_fwd)
            )
        elif isinstance(op, MapOp):
            map_seed = {k for k, ov in op.xs.items() if ov in fwd} | (_free_vars(op.body, set(op.xs)) & fwd)
            out_fwd, _ = _fwd_reach(op.body, ctx, map_seed)
            sub_fwd[idx] = map_seed
            fwd.update(o for b, o in zip(op.body.outputs, op.out, strict=True) if b in out_fwd)
        elif isinstance(op, GradOp) and (_op_reads(op) & fwd):
            fwd.update(_op_defined(op))
    return fwd, sub_fwd


def _analyze_ad(body: DagBody, ctx: _ExecCtx, wrt: set[str], targets: set[str], max_saved: int | None) -> _AdPlan:
    fwd, sub_fwd = _fwd_reach(body, ctx, wrt)
    bwd, body_id = targets & fwd, id(body)
    active: set[int] = set()
    wrt_ports: dict[int, tuple[str, ...]] = {}
    subs: dict[int, _AdPlan] = {}

    for idx in range(len(body.ops) - 1, -1, -1):
        op, key = body.ops[idx], (body_id, idx)
        if isinstance(op, CallFnOp):
            comp = ctx.fns[key].compiled
            ins = {a for a, fl in zip(op.args, comp.in_is_float, strict=True) if fl} & fwd
            if ins and ({o for o, fl in zip(op.out, comp.out_is_float, strict=True) if fl} & bwd):
                active.add(idx)
                bwd.update(ins)
        elif isinstance(op, CallStageOp):
            spec = ctx.stages[key].spec
            if not spec.supports_vjp:
                continue
            ports = tuple(
                p.name for p in spec.args if p.name in op.args and p.differentiable and op.args[p.name] in fwd
            )
            if ports and ({v for p, v in op.out.items() if spec.out_map[p].differentiable} & bwd):
                active.add(idx)
                wrt_ports[idx] = ports
                bwd.update(op.args[p] for p in ports)
        elif isinstance(op, LoopOp):
            b_targets = {op.carry_next[p] if p in op.carry else p for p, o in op.out.items() if o in bwd}
            if not b_targets:
                continue
            while True:
                sub = _analyze_ad(op.body, ctx, sub_fwd[idx], b_targets, max_saved)
                extra = {op.carry_next[ck] for ck in op.carry if ck in sub.bwd_reach}
                if extra <= b_targets:
                    break
                b_targets |= extra
            if sub.bwd_reach:
                active.add(idx)
                subs[idx] = sub
                bwd.update(iv for ck, iv in op.carry.items() if ck in sub.bwd_reach and iv in fwd)
                bwd.update(_free_vars(op.body, set(op.carry)) & sub.bwd_reach & fwd)
        elif isinstance(op, MapOp):
            b_targets = {b for b, o in zip(op.body.outputs, op.out, strict=True) if o in bwd}
            if not b_targets:
                continue
            sub = _analyze_ad(op.body, ctx, sub_fwd[idx], b_targets, max_saved)
            if sub.bwd_reach:
                active.add(idx)
                subs[idx] = sub
                bwd.update(ov for k, ov in op.xs.items() if k in sub.bwd_reach and ov in fwd)
                bwd.update(_free_vars(op.body, set(op.xs)) & sub.bwd_reach & fwd)
        elif isinstance(op, GradOp) and (_op_reads(op) & fwd) and (_op_defined(op) & bwd):
            raise ValueError("second-order differentiation through GradOp is not supported")

    stages_idx = [i for i in sorted(active) if isinstance(body.ops[i], CallStageOp)]
    remat = (
        frozenset(stages_idx[: len(stages_idx) - max_saved])
        if max_saved is not None and len(stages_idx) > max_saved
        else frozenset()
    )
    return _AdPlan(frozenset(active), remat, wrt_ports, subs, frozenset(bwd))


def _has_opaque(val: Any) -> bool:
    return any(isinstance(x, OpaqueHandle) for x in jax.tree.leaves(val, is_leaf=lambda v: isinstance(v, OpaqueHandle)))


def _add_ct(a: Any, b: Any) -> Any:
    if a is None or b is None:
        return b if a is None else a
    if isinstance(a, jax.Array) and isinstance(b, jax.Array):
        return jnp.add(a, b)
    return jax.tree.map(
        lambda x, y: y if x is None else (x if y is None else jnp.add(x, y)), a, b, is_leaf=lambda v: v is None
    )


def _zero_template(val: Any) -> Any:
    if isinstance(val, (jax.Array, np.ndarray)):
        return jax.ShapeDtypeStruct(val.shape, val.dtype) if eqx.is_inexact_array(val) else None
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype) if eqx.is_inexact_array(x) else None, val)


def _wrt_zero_template(var: str, val: Any) -> Any:
    if isinstance(val, OpaqueHandle):
        return _zero_template(val)
    if isinstance(val, (jax.Array, np.ndarray)) and eqx.is_inexact_array(val):
        return jax.ShapeDtypeStruct(val.shape, val.dtype)
    raise ValueError(
        f"grad_wrt variable {var!r} must be a floating-point array or OpaqueHandle, "
        f"got {getattr(val, 'dtype', type(val).__name__)}"
    )


def _zeros_from(tmpl: Any) -> Any:
    return jax.tree.map(
        lambda s: None if s is None else jnp.zeros(s.shape, dtype=s.dtype), tmpl, is_leaf=lambda v: v is None
    )


def _slice_axis(tree: Any, axis: int, key: int | slice) -> Any:
    return jax.tree.map(lambda a: a[(slice(None),) * axis + (key,)], tree)


def _combine_trees(items: Sequence[Any], *, stack: bool, axis: int = 0) -> Any:
    fn = jnp.stack if stack else jnp.concatenate
    return jax.tree.map(lambda *xs: fn(xs, axis=axis), *items)


def _is_better(score: float, best: float | None, mode: str) -> bool:
    if best is None or math.isnan(best):
        return best is None or not math.isnan(score)
    return False if math.isnan(score) else (score < best if mode == "min" else score > best)


def _exec_loop(
    op: LoopOp, op_index: int, outer_env: Mapping[str, Any], ctx: _ExecCtx, ad_plan: _AdPlan | None
) -> tuple[dict[str, Any], _LoopTape | None]:
    carry = {ck: outer_env[iv] for ck, iv in op.carry.items()}
    closure = {v: outer_env[v] for v in _free_vars(op.body, set(op.carry))}
    keep = set(op.carry_next.values()) | set(op.history)
    if op.stop_if is not None:
        keep.add(op.stop_if)
    if op.track_best is not None:
        keep.add(op.track_best.var)

    history: dict[str, list[Any]] = {hv: [] for hv in op.history}
    best_score: float | None = None
    best_carry: dict[str, Any] | None = None
    best_iter = 0
    iter_tapes: list[tuple[list[Any], set[str]]] = []

    for iteration in range(op.max_iters):
        check_aborted()
        body_env, step_tape = _exec_body(
            op.body, {**closure, **carry}, owned=set(carry), keep=keep, ctx=ctx, ad_plan=ad_plan
        )
        if step_tape is not None:
            iter_tapes.append(step_tape)
        next_carry = {ck: body_env[nxt] for ck, nxt in op.carry_next.items()}
        for hv in op.history:
            history[hv].append(body_env[hv])
        if op.track_best is not None:
            arr = np.asarray(to_host_numpy(body_env[op.track_best.var]))
            if arr.ndim != 0 or not np.issubdtype(arr.dtype, np.number):
                raise ValueError(f"track_best {op.track_best.var!r} must be a 0-D numeric tensor")
            score = float(arr.item())
            if _is_better(score, best_score, op.track_best.mode):
                best_score, best_carry, best_iter = score, dict(next_carry), iteration
        stopped = False
        if op.stop_if is not None:
            s_arr = np.asarray(to_host_numpy(body_env[op.stop_if]))
            if s_arr.ndim != 0 or s_arr.dtype != np.bool_:
                raise ValueError(f"stop_if {op.stop_if!r} must be a 0-D bool tensor")
            stopped = bool(s_arr.item())
        carry = next_carry
        if ctx.on_event is not None:
            ctx.on_event(LoopEvent(op_index, iteration, op.max_iters, stopped, best_score))
        if stopped:
            break

    final_carry = best_carry if (op.track_best is not None and best_carry is not None) else carry
    outs = {o: final_carry[p] if p in op.carry else _combine_trees(history[p], stack=True) for p, o in op.out.items()}
    carry_iter = best_iter if op.track_best is not None else len(iter_tapes) - 1
    return outs, (_LoopTape(op, iter_tapes, carry_iter) if ad_plan is not None else None)


def _exec_map(
    op: MapOp, outer_env: Mapping[str, Any], ctx: _ExecCtx, ad_plan: _AdPlan | None
) -> tuple[dict[str, Any], _MapTape | None]:
    axes: dict[str, int] = {}
    batch_size: int | None = None
    mapped: dict[str, Any] = {}
    for elem, outer in op.xs.items():
        val = outer_env[outer]
        if _has_opaque(val):
            raise ValueError(f"map input {outer!r} cannot be or contain an OpaqueHandle")
        raw_ax = 0 if op.axes is None else op.axes.get(elem, 0)
        leaves = jax.tree.leaves(val)
        if not leaves or any(not isinstance(getattr(leaf, "ndim", None), int) for leaf in leaves):
            raise ValueError(f"map input {outer!r} leaves must be arrays with uniform rank")
        ndims = {int(leaf.ndim) for leaf in leaves}
        if len(ndims) != 1:
            raise ValueError(f"map input {outer!r} leaves must have uniform rank")
        ndim = next(iter(ndims))
        ax = raw_ax + ndim if raw_ax < 0 else raw_ax
        if ax < 0 or ax >= ndim:
            raise ValueError(f"map axis {raw_ax} out of bounds for {outer!r} (ndim={ndim})")
        sizes = {int(leaf.shape[ax]) for leaf in leaves}
        if len(sizes) != 1:
            raise ValueError(f"map input {outer!r} leaves disagree along axis {ax}")
        n = next(iter(sizes))
        if batch_size is None:
            batch_size = n
        elif n != batch_size:
            raise ValueError(f"map batch size mismatch on {outer!r}: got {n}, expected {batch_size}")
        axes[elem], mapped[elem] = ax, val

    if batch_size is None or batch_size < 1:
        raise ValueError("map batch size must be >= 1")
    mb = op.microbatch_size
    ranges = (
        [(i, i + 1) for i in range(batch_size)]
        if mb == 1
        else [(s, min(s + mb, batch_size)) for s in range(0, batch_size, mb)]
    )
    closure = {v: outer_env[v] for v in _free_vars(op.body, set(op.xs))}
    keep = set(op.body.outputs)
    per_out: list[list[Any]] = [[] for _ in op.body.outputs]
    chunk_tapes: list[tuple[list[Any], set[str]]] = []
    templates: dict[str, list[Any]] = {k: [] for k in op.xs}

    for start, stop in ranges:
        check_aborted()
        key: int | slice = start if mb == 1 else slice(start, stop)
        chunk_xs = {k: _slice_axis(mapped[k], axes[k], key) for k in op.xs}
        if ad_plan is not None:
            for k, v in chunk_xs.items():
                templates[k].append(_zero_template(v))
        body_env, ctape = _exec_body(
            op.body, {**closure, **chunk_xs}, owned=set(chunk_xs), keep=keep, ctx=ctx, ad_plan=ad_plan
        )
        if ctape is not None:
            chunk_tapes.append(ctape)
        chunk_len = stop - start
        for i, b_out in enumerate(op.body.outputs):
            out_val = body_env[b_out]
            if mb > 1:
                out_leaves = jax.tree.leaves(out_val)
                if not out_leaves or any(
                    not isinstance(getattr(leaf, "ndim", None), int)
                    or int(leaf.ndim) < 1
                    or int(leaf.shape[0]) != chunk_len
                    for leaf in out_leaves
                ):
                    raise ValueError(
                        f"map microbatch output {b_out!r} leaves must have ndim >= 1 and shape[0] == {chunk_len}"
                    )
            per_out[i].append(out_val)

    outs = {o: _combine_trees(chunks, stack=(mb == 1)) for o, chunks in zip(op.out, per_out, strict=True)}
    return outs, (_MapTape(op, chunk_tapes, ranges, axes, templates) if ad_plan is not None else None)


def _exec_body(
    body: DagBody,
    env: dict[str, Any],
    *,
    owned: set[str],
    keep: set[str],
    ctx: _ExecCtx,
    ad_plan: _AdPlan | None,
    wrt_tmpls: dict[str, Any] | None = None,
    wrt_vars: set[str] | None = None,
) -> tuple[dict[str, Any], tuple[list[Any], set[str]] | None]:
    op_reads = [_op_reads(op) for op in body.ops]
    last_use = {v: i for i, reads in enumerate(op_reads) for v in reads}
    for v in keep:
        last_use[v] = len(body.ops)
    tape: list[Any] = []
    defined: set[str] = set()
    evictable = set(owned)
    body_id = id(body)

    if wrt_tmpls is not None and wrt_vars:
        for w in wrt_vars:
            if w in env and w not in wrt_tmpls:
                wrt_tmpls[w] = _wrt_zero_template(w, env[w])

    for idx, op in enumerate(body.ops):
        check_aborted()
        active = ad_plan is not None and idx in ad_plan.active
        key = (body_id, idx)
        new_vals: dict[str, Any] = {}

        if isinstance(op, CallFnOp):
            rfn = ctx.fns[key]
            args = [env[a] for a in op.args]
            for a, val in zip(op.args, args, strict=True):
                if _has_opaque(val):
                    raise ValueError(f"call_fn argument {a!r} cannot be or contain an OpaqueHandle")
            if active:
                outs, vjp_tree = rfn.compiled.fwd_with_vjp(rfn.consts, *args)
                tape.append((op, rfn, vjp_tree))
            else:
                outs = rfn.compiled.fwd(rfn.consts, *args)
            new_vals = dict(zip(op.out, outs, strict=True))

        elif isinstance(op, CallStageOp):
            rstage = ctx.stages[key]
            s_args = {p: env[v] for p, v in op.args.items()}
            used = tuple(
                p
                for p, v in op.out.items()
                if v in last_use
                or (ad_plan is not None and v in ad_plan.bwd_reach)
                or (wrt_vars is not None and v in wrt_vars)
            )
            out_ports = used or tuple(op.out)
            if active:
                assert ad_plan is not None
                wrt = ad_plan.wrt_ports[idx]
                use_remat = idx in ad_plan.remat or (ctx.saved_vjp_budget is not None and ctx.saved_vjp_budget[0] <= 0)
                if use_remat:
                    r_params = {**rstage.params, "fast_inference": False}
                    s_outs = ctx.stage_cache.run_fwd_fast(
                        rstage.stages, op.stage, s_args, params=r_params, out_ports=out_ports
                    )
                    tape.append(_StageTape(op, rstage, remat_args=s_args, remat_params=r_params, wrt_ports=wrt))
                else:
                    if ctx.saved_vjp_budget is not None:
                        ctx.saved_vjp_budget[0] -= 1
                    s_outs, handle = ctx.stage_cache.run_fwd_with_res(
                        rstage.stages, op.stage, s_args, params=rstage.params or None, wrt=wrt, out_ports=out_ports
                    )
                    tape.append(_StageTape(op, rstage, handle=handle))
            else:
                s_outs = ctx.stage_cache.run_fwd_fast(
                    rstage.stages, op.stage, s_args, params=rstage.params or None, out_ports=out_ports
                )
            for port in out_ports:
                if port not in s_outs:
                    raise KeyError(f"stage {op.stage!r} did not produce bound output port {port!r}")
                new_vals[op.out[port]] = s_outs[port]

        elif isinstance(op, LoopOp):
            sub_ad = ad_plan.subs[idx] if (active and ad_plan is not None) else None
            new_vals, ltape = _exec_loop(op, idx, env, ctx, sub_ad)
            if ltape is not None:
                tape.append(ltape)

        elif isinstance(op, MapOp):
            sub_ad = ad_plan.subs[idx] if (active and ad_plan is not None) else None
            new_vals, mtape = _exec_map(op, env, ctx, sub_ad)
            if mtape is not None:
                tape.append(mtape)

        elif isinstance(op, GradOp):
            kept, grads = _run_ad_block(
                op.body,
                {v: env[v] for v in _op_reads(op)},
                owned=set(),
                keep_out=set(op.body.outputs),
                grad_of=op.grad_of,
                cotangents=op.cotangents,
                grad_wrt=tuple(op.grad_out.keys()),
                ctx=ctx,
            )
            new_vals = {o: kept[b] for b, o in zip(op.body.outputs, op.out, strict=True)}
            for wrt_var, out_var in op.grad_out.items():
                new_vals[out_var] = grads[wrt_var]

        env.update(new_vals)
        defined.update(new_vals)
        evictable.update(new_vals)
        if wrt_tmpls is not None and wrt_vars:
            for v, val in new_vals.items():
                if v in wrt_vars and v not in wrt_tmpls:
                    wrt_tmpls[v] = _wrt_zero_template(v, val)

        for v in op_reads[idx] | _op_defined(op):
            if v in evictable and last_use.get(v, -1) <= idx:
                env.pop(v, None)
                evictable.discard(v)

    return env, ((tape, defined) if ad_plan is not None else None)


def _run_backward(
    tape: tuple[list[Any], set[str]],
    seeds: Mapping[str, Any],
    stage_cache: StageExecutorCache,
    *,
    capture: set[str] | None = None,
    captured: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entries, defined_vars = tape
    cts: dict[str, Any] = dict(seeds)

    def pop_out(var: str) -> Any:
        ct = cts.pop(var, None)
        if ct is not None and capture and captured is not None and var in capture:
            captured[var] = ct
        return ct

    def accum(var: str, ct: Any) -> None:
        if ct is not None:
            cts[var] = _add_ct(cts.get(var), ct)

    while entries:
        check_aborted()
        entry = entries.pop()

        if isinstance(entry, _StageTape):
            spec = entry.rstage.spec
            out_cts = {
                p: ct
                for p, v in entry.op.out.items()
                if (ct := pop_out(v)) is not None and spec.out_map[p].differentiable
            }
            if out_cts:
                if entry.handle is not None:
                    in_cts = stage_cache.run_bwd_from_res(entry.handle, out_cts)
                else:
                    assert entry.remat_args is not None
                    in_cts = stage_cache.run_remat_vjp(
                        entry.rstage.stages,
                        entry.op.stage,
                        entry.remat_args,
                        out_cts,
                        params=entry.remat_params,
                        wrt=entry.wrt_ports,
                    )
                for port, in_ct in in_cts.items():
                    accum(entry.op.args[port], in_ct)

        elif isinstance(entry, _LoopTape):
            op = entry.op
            final_c = {p: ct for p, o in op.out.items() if p in op.carry and (ct := pop_out(o)) is not None}
            hist_c = {p: ct for p, o in op.out.items() if p not in op.carry and (ct := pop_out(o)) is not None}
            carry_cts: dict[str, Any] = {}
            for t in range(len(entry.iters) - 1, -1, -1):
                itape = entry.iters.pop()
                step_seeds: dict[str, Any] = {}
                for ck, nxt in op.carry_next.items():
                    if ck in carry_cts:
                        step_seeds[nxt] = _add_ct(step_seeds.get(nxt), carry_cts[ck])
                    if t == entry.carry_iter and ck in final_c:
                        step_seeds[nxt] = _add_ct(step_seeds.get(nxt), final_c[ck])
                for hv, hct in hist_c.items():
                    step_seeds[hv] = _add_ct(step_seeds.get(hv), _slice_axis(hct, 0, t))
                if step_seeds:
                    in_cts = _run_backward(itape, step_seeds, stage_cache)
                    carry_cts = {ck: in_cts[ck] for ck in op.carry if ck in in_cts}
                    for var, vct in in_cts.items():
                        if var not in op.carry:
                            accum(var, vct)
                else:
                    carry_cts = {}
            for ck, ct in carry_cts.items():
                accum(op.carry[ck], ct)

        elif isinstance(entry, _MapTape):
            op = entry.op
            outer_cts = {o: ct for o in op.out if (ct := pop_out(o)) is not None}
            mb, n_chunks = op.microbatch_size, len(entry.ranges)
            x_chunks: dict[str, list[Any]] = {k: [None] * n_chunks for k in op.xs}
            for ci in range(n_chunks - 1, -1, -1):
                ctape = entry.chunks.pop()
                start, stop = entry.ranges[ci]
                key: int | slice = start if mb == 1 else slice(start, stop)
                b_seeds: dict[str, Any] = {}
                for b_out, o_out in zip(op.body.outputs, op.out, strict=True):
                    if o_out in outer_cts:
                        b_seeds[b_out] = _add_ct(b_seeds.get(b_out), _slice_axis(outer_cts[o_out], 0, key))
                if b_seeds:
                    in_cts = _run_backward(ctape, b_seeds, stage_cache)
                    for k in op.xs:
                        if k in in_cts:
                            x_chunks[k][ci] = in_cts[k]
                    for var, vct in in_cts.items():
                        if var not in op.xs:
                            accum(var, vct)
            for elem, outer in op.xs.items():
                chunks = x_chunks[elem]
                if any(c is not None for c in chunks):
                    filled = [_zeros_from(entry.templates[elem][i]) if c is None else c for i, c in enumerate(chunks)]
                    accum(outer, _combine_trees(filled, stack=(mb == 1), axis=entry.axes[elem]))

        else:
            op, rfn, vjp_tree = entry
            comp = rfn.compiled
            out_cts = [pop_out(v) for v in op.out]
            if any(ct is not None and fl for ct, fl in zip(out_cts, comp.out_is_float, strict=True)):
                aligned: list[Any] = []
                for ct, fl, dt in zip(out_cts, comp.out_is_float, comp.out_dtypes, strict=True):
                    if not fl or ct is None:
                        aligned.append(None)
                    else:
                        target_dt = _FLOAT_DTYPES[dt]
                        arr = ct if isinstance(ct, jax.Array) else jnp.asarray(ct, dtype=target_dt)
                        aligned.append(
                            arr.astype(target_dt)
                            if (arr.dtype != target_dt and jnp.issubdtype(arr.dtype, jnp.floating))
                            else arr
                        )
                for arg_var, in_ct in zip(op.args, comp.bwd(vjp_tree, *aligned), strict=True):
                    accum(arg_var, in_ct)

    for var in defined_vars:
        pop_out(var)
    return cts


def _validate_seed_cotangent(target: str, t_val: Any, s_val: Any) -> Any:
    if isinstance(t_val, OpaqueHandle) or isinstance(s_val, OpaqueHandle):
        if not (isinstance(t_val, OpaqueHandle) and isinstance(s_val, OpaqueHandle)):
            raise ValueError(f"cotangent for {target!r} mismatches OpaqueHandle vs tensor")
        if (t_val.kind, t_val.binding) != (s_val.kind, s_val.binding):
            raise ValueError(
                f"cotangent for {target!r} OpaqueHandle mismatch: "
                f"expected ({t_val.kind!r}, {t_val.binding!r}), got ({s_val.kind!r}, {s_val.binding!r})"
            )
        t_leaves, t_def = jax.tree.flatten(eqx.partition(t_val, eqx.is_inexact_array)[0])
        s_leaves, s_def = jax.tree.flatten(eqx.partition(s_val, eqx.is_inexact_array)[0])
        if t_def != s_def or not t_leaves:
            raise ValueError(f"cotangent for {target!r} does not match target differentiable OpaqueHandle structure")
        conv: list[jax.Array] = []
        for tl, sl in zip(t_leaves, s_leaves, strict=True):
            if tuple(int(d) for d in sl.shape) != tuple(int(d) for d in tl.shape):
                raise ValueError(f"cotangent shape mismatch for {target!r}: got {sl.shape}, expected {tl.shape}")
            conv.append(sl if isinstance(sl, jax.Array) else jnp.asarray(sl))
        return jax.tree.unflatten(s_def, conv)

    if _has_opaque(t_val) or _has_opaque(s_val):
        raise ValueError(f"cotangent for {target!r} cannot mix nested OpaqueHandle and tensor values")
    t_leaves, t_def = jax.tree.flatten(t_val)
    s_leaves, s_def = jax.tree.flatten(s_val)
    if t_def != s_def or not t_leaves:
        raise ValueError(f"cotangent for {target!r} does not match target structure")
    conv = []
    for tl, sl in zip(t_leaves, s_leaves, strict=True):
        ta = tl if isinstance(tl, jax.Array) else jnp.asarray(tl)
        sa = sl if isinstance(sl, jax.Array) else jnp.asarray(sl)
        if not eqx.is_inexact_array(ta) or not eqx.is_inexact_array(sa):
            raise ValueError(
                f"cotangent for {target!r} requires floating-point tensors, got target={ta.dtype}, seed={sa.dtype}"
            )
        if tuple(int(d) for d in sa.shape) != tuple(int(d) for d in ta.shape):
            raise ValueError(f"cotangent shape mismatch for {target!r}: got {sa.shape}, expected {ta.shape}")
        conv.append(sa)
    return jax.tree.unflatten(s_def, conv)


def _seed_cotangents(
    grad_of: str | None, cotangents: Mapping[str, str] | None, env: Mapping[str, Any]
) -> dict[str, Any]:
    if grad_of is not None:
        val = env[grad_of]
        if _has_opaque(val):
            raise ValueError(f"grad_of {grad_of!r} cannot be or contain an OpaqueHandle")
        arr = val if isinstance(val, jax.Array) else jnp.asarray(val)
        if arr.ndim != 0 or not eqx.is_inexact_array(arr):
            raise ValueError(f"grad_of {grad_of!r} must be a 0-D floating tensor, got {arr.dtype}{list(arr.shape)}")
        return {grad_of: jnp.ones_like(arr)}
    assert cotangents is not None
    return {
        target: _validate_seed_cotangent(target, env[target], env[seed_var]) for target, seed_var in cotangents.items()
    }


def _run_ad_block(
    body: DagBody,
    env: dict[str, Any],
    *,
    owned: set[str],
    keep_out: set[str],
    grad_of: str | None,
    cotangents: Mapping[str, str] | None,
    grad_wrt: Sequence[str],
    ctx: _ExecCtx,
) -> tuple[dict[str, Any], dict[str, Any]]:
    wrt_set = set(grad_wrt)
    keep = set(keep_out)
    if grad_of is not None:
        targets = {grad_of}
        keep.add(grad_of)
    else:
        assert cotangents is not None
        targets = set(cotangents)
        keep.update(cotangents.keys(), cotangents.values())

    budget_before = ctx.saved_vjp_budget[0] if ctx.saved_vjp_budget is not None else None
    ad_plan = _analyze_ad(body, ctx, wrt_set, targets, budget_before)
    wrt_tmpls: dict[str, Any] = {}
    try:
        body_env, tape = _exec_body(
            body,
            env,
            owned=owned,
            keep=keep,
            ctx=ctx,
            ad_plan=ad_plan,
            wrt_tmpls=wrt_tmpls,
            wrt_vars=wrt_set,
        )
        assert tape is not None
        kept = {v: body_env[v] for v in keep_out}
        seeds = _seed_cotangents(grad_of, cotangents, body_env)
        body_env.clear()
        captured: dict[str, Any] = {}
        rem = _run_backward(tape, seeds, ctx.stage_cache, capture=wrt_set, captured=captured)
        grads = {
            w: captured[w] if w in captured else (rem[w] if w in rem else _zeros_from(wrt_tmpls[w])) for w in grad_wrt
        }
        return kept, grads
    finally:
        if ctx.saved_vjp_budget is not None and budget_before is not None:
            ctx.saved_vjp_budget[0] = budget_before


def execute_dag(
    dag: DagIR | bytes | str | Mapping[str, Any],
    *,
    inputs: Mapping[str, Any],
    bindings: Mapping[str, ModelStages],
    fn_cache: FunctionCache,
    stage_cache: StageExecutorCache,
    max_saved_vjp_stages: int | None = None,
    on_event: Callable[[LoopEvent], None] | None = None,
    on_release: Callable[[Sequence[str]], Any] | None = None,
) -> DagResult:
    """Execute a ``DagIR`` with active-path ``2F + 1B`` AD, ``grad``, ``loop``, and microbatched ``map``."""
    if isinstance(dag, DagIR):
        parsed = dag
    elif isinstance(dag, (bytes, bytearray, str)):
        parsed = DagIR.model_validate_json(dag)
    elif isinstance(dag, Mapping):
        parsed = DagIR.model_validate(dag)
    else:
        raise TypeError(f"dag must be a DagIR, JSON bytes/str, or Mapping; got {type(dag).__name__}")

    if max_saved_vjp_stages is not None and max_saved_vjp_stages < 0:
        raise ValueError(f"max_saved_vjp_stages must be >= 0, got {max_saved_vjp_stages}")
    if missing_h := list(dict.fromkeys(hid for hid in parsed.inputs.values() if hid not in inputs)):
        raise KeyError(f"missing input handles: {', '.join(missing_h)}")

    ctx = _resolve_dag(parsed, bindings, fn_cache, stage_cache, on_event, max_saved_vjp_stages)
    env: dict[str, Any] = {var: to_jax_arrays(inputs[hid]) for var, hid in parsed.inputs.items()}
    keep_out = set(parsed.outputs) | set(parsed.fetch)

    referenced = set(parsed.inputs.values())
    pre_release = tuple(hid for hid in parsed.release if hid not in referenced)
    post_release = tuple(hid for hid in parsed.release if hid in referenced)

    def _do_release(ids: tuple[str, ...]) -> None:
        if not ids:
            return
        if on_release is not None:
            on_release(ids)
        elif isinstance(inputs, MutableMapping):
            for hid in ids:
                inputs.pop(hid, None)

    _do_release(pre_release)

    if parsed.grad_wrt:
        kept, grads = _run_ad_block(
            parsed,
            env,
            owned=set(env),
            keep_out=keep_out,
            grad_of=parsed.grad_of,
            cotangents=parsed.cotangents,
            grad_wrt=parsed.grad_wrt,
            ctx=ctx,
        )
    else:
        body_env, _ = _exec_body(parsed, env, owned=set(env), keep=keep_out, ctx=ctx, ad_plan=None)
        kept = {v: body_env[v] for v in keep_out}
        body_env.clear()
        grads = {}

    outputs = {v: kept[v] for v in parsed.outputs}
    fetched: dict[str, Any] = {}
    for v in parsed.fetch:
        if _has_opaque(kept[v]):
            raise ValueError(f"cannot host-fetch OpaqueHandle variable {v!r}")
        fetched[v] = to_host_numpy(kept[v])

    _do_release(post_release)
    return DagResult(outputs, fetched, grads, ctx.cached_fns, tuple(parsed.release))
