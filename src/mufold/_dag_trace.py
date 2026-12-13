"""Jaxpr-to-``DagIR`` partitioner with DCE, contiguous pure-JAX grouping, and skeleton dedup."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import count
from typing import Any, Literal, NamedTuple

import jax
from jax._src import core as jax_core

from mufold._dag_prims import (
    _DAG_PRIMITIVES,
    Handle,
    TracedDag,
    _bind_closed_handles,
    _capture_handles,
    _check_handle_session,
    _handle_to_spec,
    _is_opaque_token,
    _leaf_to_aval,
    _opaque_info,
    grad_op_p,
    handle_ref_p,
    loop_op_p,
    map_op_p,
    stage_call_p,
)
from mufold.ir._encode_ops import _aval_to_shape_dtype
from mufold.ir.encode import (
    _check_and_normalize_input_leaf,
    _EncodeContext,
    _is_tensor_leaf,
    _require_supported_jax,
    encode_const_array,
)
from mufold.ir.schema import (
    CallFnOp,
    CallStageOp,
    ConstValue,
    DagBody,
    DagIR,
    DagOp,
    FunctionIR,
    FunctionSkeleton,
    GradOp,
    LoopOp,
    MapOp,
    TensorSpec,
    TrackBest,
    sanitize_fn_name,
)


class _SegmentJaxpr(NamedTuple):
    constvars: tuple[Any, ...]
    invars: tuple[Any, ...]
    outvars: tuple[Any, ...]
    eqns: tuple[Any, ...]


class _ClosedSegment(NamedTuple):
    jaxpr: _SegmentJaxpr
    consts: tuple[Any, ...]


@dataclass(slots=True)
class _Scope:
    var_map: dict[Any, str] = field(default_factory=dict)
    opaque: dict[Any, tuple[str, str]] = field(default_factory=dict)
    dyn_len: set[Any] = field(default_factory=set)
    static_consts: dict[Any, Any] = field(default_factory=dict)
    ops: list[DagOp] = field(default_factory=list)
    local_vars: set[str] = field(default_factory=set)
    const_cache: dict[Any, str] = field(default_factory=dict)


def _contains_dag_prim(jaxpr_like: Any) -> bool:
    inner = getattr(jaxpr_like, "jaxpr", jaxpr_like)
    return any(
        eqn.primitive in _DAG_PRIMITIVES
        or (eqn.primitive.name in ("jit", "pjit") and _contains_dag_prim(eqn.params["jaxpr"]))
        for eqn in inner.eqns
    )


def _flatten_dag_jits(
    eqns: Sequence[Any],
    outvars: Sequence[Any],
    static_consts: dict[Any, Any],
    subst: dict[Any, Any] | None = None,
) -> tuple[list[Any], tuple[Any, ...]]:
    """Inline ``jit``/``pjit`` wrappers containing DAG primitives and remap ``outvars`` accordingly."""
    env = {} if subst is None else dict(subst)

    def remap(atom: Any) -> Any:
        return atom if isinstance(atom, jax_core.Literal) else env.get(atom, atom)

    out: list[Any] = []
    for eqn in eqns:
        if eqn.primitive.name in ("jit", "pjit") and _contains_dag_prim(eqn.params["jaxpr"]):
            sub = eqn.params["jaxpr"]
            sub_inner = getattr(sub, "jaxpr", sub)
            sub_env = dict(env)
            for cv, cval in zip(sub_inner.constvars, getattr(sub, "consts", ()), strict=True):
                static_consts[cv] = cval
            for iv, caller in zip(sub_inner.invars, eqn.invars, strict=True):
                sub_env[iv] = remap(caller)
            sub_eqns, sub_outs = _flatten_dag_jits(sub_inner.eqns, sub_inner.outvars, static_consts, sub_env)
            out.extend(sub_eqns)
            for ov, sub_ov in zip(eqn.outvars, sub_outs, strict=True):
                env[ov] = sub_ov
            continue
        if env:
            new_invars = [remap(a) for a in eqn.invars]
            if any(a is not b for a, b in zip(new_invars, eqn.invars, strict=True)):
                eqn = eqn.replace(invars=new_invars)
        out.append(eqn)
    return out, tuple(remap(ov) for ov in outvars)


def _copy_tags(src_atom: Any, dst_var: Any, src: _Scope, dst: _Scope) -> None:
    if isinstance(src_atom, jax_core.Literal):
        return
    if src_atom in src.opaque:
        dst.opaque[dst_var] = src.opaque[src_atom]
    if src_atom in src.dyn_len:
        dst.dyn_len.add(dst_var)


def _collect_handle_ref_ids(eqns: Sequence[Any], out: list[str]) -> None:
    for eqn in eqns:
        if eqn.primitive is handle_ref_p:
            out.append(eqn.params["handle_id"])
        elif eqn.primitive in (grad_op_p, loop_op_p, map_op_p):
            _collect_handle_ref_ids(eqn.params["sub_jaxpr"].eqns, out)
        elif eqn.primitive.name in ("jit", "pjit"):
            sub = eqn.params["jaxpr"]
            _collect_handle_ref_ids(getattr(sub, "jaxpr", sub).eqns, out)


def _body_has_call_fn(body: DagBody) -> bool:
    return any(
        isinstance(op, CallFnOp) or (isinstance(op, (LoopOp, MapOp, GradOp)) and _body_has_call_fn(op.body))
        for op in body.ops
    )


class _DagBuilder:
    """Partitions a traced ``ClosedJaxpr`` into a validated ``DagIR`` with DCE and skeleton dedup."""

    def __init__(self, *, fn_prefix: str, known_fn_ids: Mapping[str, str]) -> None:
        self._fn_prefix = sanitize_fn_name(fn_prefix)[:20]
        self._known_fn_ids = dict(known_fn_ids)
        self._var_counter = count(0)
        self._fn_counter = count(0)
        self.top_inputs: dict[str, str] = {}
        self._handle_to_var: dict[str, str] = {}
        self.top_functions: dict[str, FunctionIR] = {}
        self._digest_to_local: dict[str, tuple[str, FunctionIR]] = {}
        self._lazy_inputs: dict[Any, str] = {}

    def fresh_var(self) -> str:
        return f"v{next(self._var_counter)}"

    def bind_handle_input(self, handle_id: str) -> str:
        if (vid := self._handle_to_var.get(handle_id)) is not None:
            return vid
        vid = self.fresh_var()
        self.top_inputs[vid] = handle_id
        self._handle_to_var[handle_id] = vid
        return vid

    def emit_call_fn(
        self,
        skeleton: FunctionSkeleton,
        const_values: Mapping[str, ConstValue],
        args: Sequence[str],
        out: Sequence[str],
    ) -> CallFnOp:
        digest, c_dict = skeleton.digest(), dict(const_values)
        if digest in self._known_fn_ids:
            return CallFnOp(
                fn=self._known_fn_ids[digest], const_values=c_dict or None, args=tuple(args), out=tuple(out)
            )
        if digest in self._digest_to_local:
            local_name, base_ir = self._digest_to_local[digest]
            override = None if c_dict == base_ir.const_values else c_dict
            return CallFnOp(fn=local_name, const_values=override, args=tuple(args), out=tuple(out))
        local_name = sanitize_fn_name(f"{self._fn_prefix}_{next(self._fn_counter)}")
        fn_ir = FunctionIR(name=local_name, skeleton=skeleton, const_values=c_dict)
        self.top_functions[local_name] = fn_ir
        self._digest_to_local[digest] = (local_name, fn_ir)
        return CallFnOp(fn=local_name, args=tuple(args), out=tuple(out))

    def emit_const_op(self, val: Any, dtype: Any, ops: list[DagOp]) -> str:
        shape, dt, cval = encode_const_array(val, dtype=dtype)
        skel = FunctionSkeleton(
            inputs=(), consts=(TensorSpec(name="c0", shape=shape, dtype=dt),), ops=(), outputs=("c0",)
        )
        vid = self.fresh_var()
        ops.append(self.emit_call_fn(skel, {"c0": cval}, (), (vid,)))
        return vid

    def emit_identity_op(self, src_var: str, aval: Any, ops: list[DagOp]) -> str:
        shape, dt = _aval_to_shape_dtype(aval)
        skel = FunctionSkeleton(
            inputs=(TensorSpec(name="v0", shape=shape, dtype=dt),), consts=(), ops=(), outputs=("v0",)
        )
        vid = self.fresh_var()
        ops.append(self.emit_call_fn(skel, {}, (src_var,), (vid,)))
        return vid

    def resolve(self, atom: Any, scope: _Scope, *, require_local: bool = False) -> str:
        """Resolve any jaxpr atom (literal, bound var, lazy input, or static const) to an SSA ``VarId``."""
        if isinstance(atom, jax_core.Literal):
            vid = self.emit_const_op(atom.val, getattr(atom.aval, "dtype", None), scope.ops)
            scope.local_vars.add(vid)
            return vid
        if atom in scope.var_map:
            vid = scope.var_map[atom]
        elif atom in self._lazy_inputs:
            vid = self.bind_handle_input(self._lazy_inputs[atom])
            scope.var_map[atom] = vid
        elif atom in scope.static_consts:
            if atom not in scope.const_cache:
                vid = self.emit_const_op(scope.static_consts[atom], None, scope.ops)
                scope.const_cache[atom] = vid
                scope.local_vars.add(vid)
            vid = scope.const_cache[atom]
        else:
            raise ValueError(f"unbound jaxpr variable {atom!r}")

        if require_local and vid not in scope.local_vars:
            if atom in scope.opaque:
                raise ValueError("opaque handle in loop carry_next must be produced inside loop body")
            vid = self.emit_identity_op(vid, atom.aval, scope.ops)
            scope.local_vars.add(vid)
        return vid

    def _compute_live(self, eqns: Sequence[Any], root_vars: set[Any]) -> tuple[list[bool], list[set[Any]]]:
        live = set(root_vars)
        keep_flags = [False] * len(eqns)
        live_after: list[set[Any]] = [set() for _ in range(len(eqns))]
        for idx in range(len(eqns) - 1, -1, -1):
            eqn = eqns[idx]
            live_after[idx] = set(live)
            if any(ov in live for ov in eqn.outvars):
                keep_flags[idx] = True
                live.update(a for a in eqn.invars if not isinstance(a, jax_core.Literal))
        return keep_flags, live_after

    def build_block(self, eqns: Sequence[Any], scope: _Scope, root_vars: set[Any]) -> None:
        keep_flags, live_after = self._compute_live(eqns, root_vars)
        pending_lax: list[Any] = []

        def flush_lax(needed_after: set[Any]) -> None:
            if not pending_lax:
                return
            seg_eqns = tuple(pending_lax)
            pending_lax.clear()
            seg_produced = {ov for e in seg_eqns for ov in e.outvars}
            seg_outvars = list(dict.fromkeys(ov for e in seg_eqns for ov in e.outvars if ov in needed_after))
            if not seg_outvars:
                return

            seg_invars, seg_constvars, seg_constvals = [], [], []
            seen_in, seen_c = set(), set()
            for e in seg_eqns:
                for atom in e.invars:
                    if isinstance(atom, jax_core.Literal) or atom in seg_produced:
                        continue
                    if atom in scope.opaque:
                        b, k = scope.opaque[atom]
                        raise ValueError(
                            f"opaque handle (kind={k!r}, binding={b!r}) cannot be used in JAX operations / CallFnOp"
                        )
                    if atom in scope.dyn_len:
                        raise ValueError(
                            "history variable from an early-stopping loop has dynamic runtime length and "
                            "cannot be passed to static-shape JAX operations (CallFnOp)"
                        )
                    if atom in scope.static_consts and atom not in scope.var_map:
                        if atom not in seen_c:
                            seen_c.add(atom)
                            seg_constvars.append(atom)
                            seg_constvals.append(scope.static_consts[atom])
                    elif atom not in seen_in:
                        seen_in.add(atom)
                        seg_invars.append(atom)

            enc_ctx = _EncodeContext()
            skel = enc_ctx.encode_jaxpr(
                _ClosedSegment(
                    _SegmentJaxpr(tuple(seg_constvars), tuple(seg_invars), tuple(seg_outvars), seg_eqns),
                    tuple(seg_constvals),
                )
            )
            arg_ids = [self.resolve(iv, scope) for iv in seg_invars]
            out_ids = [self.fresh_var() for _ in seg_outvars]
            scope.ops.append(self.emit_call_fn(skel, enc_ctx.const_values, arg_ids, out_ids))
            for ov, vid in zip(seg_outvars, out_ids, strict=True):
                scope.var_map[ov] = vid
                scope.local_vars.add(vid)

        for idx, eqn in enumerate(eqns):
            if not keep_flags[idx]:
                continue
            prim = eqn.primitive
            if prim not in _DAG_PRIMITIVES:
                pending_lax.append(eqn)
                continue
            if prim is handle_ref_p:
                ov = eqn.outvars[0]
                scope.var_map[ov] = self.bind_handle_input(eqn.params["handle_id"])
                if (op_info := eqn.params["opaque_info"]) is not None:
                    scope.opaque[ov] = op_info
                continue

            flush_lax(set(live_after[idx]) | {a for a in eqn.invars if not isinstance(a, jax_core.Literal)})
            if prim is stage_call_p:
                self._lower_stage(eqn, live_after[idx], scope)
            elif prim is grad_op_p:
                self._lower_grad(eqn, live_after[idx], scope)
            elif prim is loop_op_p:
                self._lower_loop(eqn, live_after[idx], scope)
            elif prim is map_op_p:
                self._lower_map(eqn, live_after[idx], scope)

        flush_lax(root_vars)

    def _lower_stage(self, eqn: Any, outer_live: set[Any], scope: _Scope) -> None:
        for p, a in zip(eqn.params["in_ports"], eqn.invars, strict=True):
            if not isinstance(a, jax_core.Literal) and a in scope.dyn_len:
                raise ValueError(f"stage {eqn.params['stage']!r} port {p!r} cannot consume dynamic-length loop history")
        stage_args = {p: self.resolve(a, scope) for p, a in zip(eqn.params["in_ports"], eqn.invars, strict=True)}
        stage_out: dict[str, str] = {}
        for pname, ov, op_info in zip(eqn.params["out_ports"], eqn.outvars, eqn.params["out_opaque"], strict=True):
            if ov in outer_live:
                vid = self.fresh_var()
                stage_out[pname] = vid
                scope.var_map[ov] = vid
                scope.local_vars.add(vid)
                if op_info is not None:
                    scope.opaque[ov] = op_info
        if stage_out:
            scope.ops.append(
                CallStageOp(
                    binding=eqn.params["binding"],
                    stage=eqn.params["stage"],
                    args=stage_args,
                    params=eqn.params["stage_params"],
                    out=stage_out,
                )
            )

    def _init_sub_scope(self, eqn: Any, outer: _Scope) -> tuple[_Scope, int]:
        sub_jaxpr = eqn.params["sub_jaxpr"]
        dyn_idx: tuple[int, ...] = eqn.params["dyn_const_indices"]
        sub = _Scope(
            static_consts={
                sub_jaxpr.constvars[ci]: cval
                for ci, cval in zip(eqn.params["static_const_indices"], eqn.params["static_consts"].value, strict=True)
            }
        )
        for k, ci in enumerate(dyn_idx):
            cvar, outer_atom = sub_jaxpr.constvars[ci], eqn.invars[k]
            sub.var_map[cvar] = self.resolve(outer_atom, outer)
            _copy_tags(outer_atom, cvar, outer, sub)
        return sub, len(dyn_idx)

    def _lower_grad(self, eqn: Any, outer_live: set[Any], outer: _Scope) -> None:
        sub_jaxpr = eqn.params["sub_jaxpr"]
        wrt_indices: tuple[int, ...] = eqn.params["wrt_invar_indices"]
        all_keep: tuple[int, ...] = eqn.params["keep_out_indices"]
        live_keep = [(pos, oi) for pos, oi in enumerate(all_keep) if eqn.outvars[pos] in outer_live]

        sub, n_dyn = self._init_sub_scope(eqn, outer)
        arg_atoms = eqn.invars[n_dyn:]
        arg_vids = [self.resolve(a, outer) for a in arg_atoms]

        flat_eqns, flat_outs = _flatten_dag_jits(sub_jaxpr.eqns, sub_jaxpr.outvars, sub.static_consts)
        loss_atom = flat_outs[eqn.params["loss_out_index"]]
        roots = {a for a in (loss_atom, *(flat_outs[oi] for _, oi in live_keep)) if not isinstance(a, jax_core.Literal)}
        keep_flags, _ = self._compute_live(flat_eqns, roots)
        live_eqns = [e for e, keep in zip(flat_eqns, keep_flags, strict=True) if keep]
        live_atoms = set(roots)
        for e in live_eqns:
            live_atoms.update(a for a in e.invars if not isinstance(a, jax_core.Literal))

        ref_hids: list[str] = []
        _collect_handle_ref_ids(live_eqns, ref_hids)
        vid_counts: dict[str, int] = {}
        for cvar, v in sub.var_map.items():
            if cvar in live_atoms:
                vid_counts[v] = vid_counts.get(v, 0) + 1
        for ivar, v in zip(sub_jaxpr.invars, arg_vids, strict=True):
            if ivar in live_atoms:
                vid_counts[v] = vid_counts.get(v, 0) + 1
        for hid in ref_hids:
            if (existing := self._handle_to_var.get(hid)) is not None:
                vid_counts[existing] = vid_counts.get(existing, 0) + 1

        wrt_set = set(wrt_indices)
        wrt_dag_vars: list[str] = []
        for i, (ivar, outer_atom, outer_vid) in enumerate(zip(sub_jaxpr.invars, arg_atoms, arg_vids, strict=True)):
            is_op = not isinstance(outer_atom, jax_core.Literal) and outer_atom in outer.opaque
            if i in wrt_set:
                if vid_counts.get(outer_vid, 0) > 1:
                    if is_op:
                        raise ValueError("cannot differentiate with respect to an aliased OpaqueToken")
                    outer_vid = self.emit_identity_op(outer_vid, ivar.aval, sub.ops)
                    sub.local_vars.add(outer_vid)
                wrt_dag_vars.append(outer_vid)
            sub.var_map[ivar] = outer_vid
            _copy_tags(outer_atom, ivar, outer, sub)

        self.build_block(flat_eqns, sub, roots)

        grad_of_var = self.resolve(loss_atom, sub)
        body_outputs = tuple(self.resolve(flat_outs[oi], sub) for _, oi in live_keep)
        out_vars = tuple(self.fresh_var() for _ in live_keep)
        grad_out_vars = tuple(self.fresh_var() for _ in wrt_dag_vars)
        outer.ops.append(
            GradOp(
                body=DagBody(ops=tuple(sub.ops), outputs=body_outputs),
                grad_of=grad_of_var,
                grad_out=dict(zip(wrt_dag_vars, grad_out_vars, strict=True)),
                out=out_vars,
            )
        )
        for (pos, oi), vid in zip(live_keep, out_vars, strict=True):
            ov = eqn.outvars[pos]
            outer.var_map[ov] = vid
            outer.local_vars.add(vid)
            _copy_tags(flat_outs[oi], ov, sub, outer)
        for ov, vid, wi in zip(eqn.outvars[len(all_keep) :], grad_out_vars, wrt_indices, strict=True):
            outer.var_map[ov] = vid
            outer.local_vars.add(vid)
            if not isinstance(arg_atoms[wi], jax_core.Literal) and arg_atoms[wi] in outer.opaque:
                outer.opaque[ov] = outer.opaque[arg_atoms[wi]]

    def _lower_loop(self, eqn: Any, outer_live: set[Any], outer: _Scope) -> None:
        sub_jaxpr = eqn.params["sub_jaxpr"]
        n_carry: int = eqn.params["num_carry"]
        stop_idx: int | None = eqn.params["stop_out_index"]
        tb_idx: int | None = eqn.params["track_best_out_index"]
        tb_mode: Literal["min", "max"] | None = eqn.params["track_best_mode"]
        hist_indices: tuple[int, ...] = eqn.params["history_out_indices"]

        sub, n_dyn = self._init_sub_scope(eqn, outer)
        flat_eqns, flat_outs = _flatten_dag_jits(sub_jaxpr.eqns, sub_jaxpr.outvars, sub.static_consts)
        init_atoms = eqn.invars[n_dyn:]

        carry_map: dict[str, str] = {}
        carry_keys: list[str | None] = []
        for i in range(n_carry):
            ivar, nxt_atom, outer_atom = sub_jaxpr.invars[i], flat_outs[i], init_atoms[i]
            outer_vid = self.resolve(outer_atom, outer)
            is_op = not isinstance(outer_atom, jax_core.Literal) and outer_atom in outer.opaque
            if is_op and nxt_atom is ivar:
                sub.var_map[ivar] = outer_vid
                _copy_tags(outer_atom, ivar, outer, sub)
                carry_keys.append(None)
                continue
            ck = self.fresh_var()
            carry_map[ck] = outer_vid
            sub.var_map[ivar] = ck
            _copy_tags(outer_atom, ivar, outer, sub)
            carry_keys.append(ck)

        if not carry_map:
            raise ValueError("loop carry must have at least one non-invariant tensor leaf")

        live_hist_pos = [hi for hi in range(len(hist_indices)) if eqn.outvars[n_carry + hi] in outer_live]
        root_atoms = [
            *(flat_outs[i] for i in range(n_carry)),
            *(flat_outs[hist_indices[hi]] for hi in live_hist_pos),
            *((flat_outs[stop_idx],) if stop_idx is not None else ()),
            *((flat_outs[tb_idx],) if tb_idx is not None else ()),
        ]
        self.build_block(flat_eqns, sub, {a for a in root_atoms if not isinstance(a, jax_core.Literal)})

        carry_next = {
            ck: self.resolve(flat_outs[i], sub, require_local=True) for i, ck in enumerate(carry_keys) if ck is not None
        }
        stop_var = None if stop_idx is None else self.resolve(flat_outs[stop_idx], sub, require_local=True)
        track_best_obj = (
            None
            if (tb_idx is None or tb_mode is None)
            else TrackBest(var=self.resolve(flat_outs[tb_idx], sub, require_local=True), mode=tb_mode)
        )

        hist_vars: list[str] = []
        hist_pos_to_var: dict[int, str] = {}
        for hi in live_hist_pos:
            hv = self.resolve(flat_outs[hist_indices[hi]], sub, require_local=True)
            hist_pos_to_var[hi] = hv
            if hv not in hist_vars:
                hist_vars.append(hv)

        loop_out: dict[str, str] = {}
        for i, ck in enumerate(carry_keys):
            ov = eqn.outvars[i]
            if ck is None:
                outer.var_map[ov] = self.resolve(init_atoms[i], outer)
                _copy_tags(init_atoms[i], ov, outer, outer)
            elif ov in outer_live:
                vid = self.fresh_var()
                loop_out[ck] = vid
                outer.var_map[ov] = vid
                outer.local_vars.add(vid)
                _copy_tags(flat_outs[i], ov, sub, outer)

        hist_outer: dict[str, str] = {}
        for hi in live_hist_pos:
            hv = hist_pos_to_var[hi]
            if hv not in hist_outer:
                vid = self.fresh_var()
                hist_outer[hv] = vid
                loop_out[hv] = vid
                outer.local_vars.add(vid)
            ov = eqn.outvars[n_carry + hi]
            outer.var_map[ov] = hist_outer[hv]
            if stop_idx is not None:
                outer.dyn_len.add(ov)

        if not loop_out:
            vid = self.fresh_var()
            loop_out[next(iter(carry_map))] = vid
            outer.local_vars.add(vid)

        outer.ops.append(
            LoopOp(
                max_iters=eqn.params["max_iters"],
                carry=carry_map,
                carry_next=carry_next,
                body=DagBody(ops=tuple(sub.ops)),
                stop_if=stop_var,
                track_best=track_best_obj,
                history=tuple(hist_vars),
                out=loop_out,
            )
        )

    def _lower_map(self, eqn: Any, outer_live: set[Any], outer: _Scope) -> None:
        sub_jaxpr = eqn.params["sub_jaxpr"]
        mb_size: int = eqn.params["microbatch_size"]
        batch_size: int = eqn.params["batch_size"]
        sub, n_dyn = self._init_sub_scope(eqn, outer)
        flat_eqns, flat_outs = _flatten_dag_jits(sub_jaxpr.eqns, sub_jaxpr.outvars, sub.static_consts)

        xs_map: dict[str, str] = {}
        axes_map: dict[str, int] = {}
        for ivar, outer_atom, ax in zip(sub_jaxpr.invars, eqn.invars[n_dyn:], eqn.params["mapped_axes"], strict=True):
            if not isinstance(outer_atom, jax_core.Literal) and outer_atom in outer.dyn_len:
                raise ValueError("map cannot slice a dynamic-length history variable from an early-stopping loop")
            elem_var = self.fresh_var()
            xs_map[elem_var] = self.resolve(outer_atom, outer)
            axes_map[elem_var] = ax
            sub.var_map[ivar] = elem_var

        live_out_pos = [i for i, ov in enumerate(eqn.outvars) if ov in outer_live]
        self.build_block(
            flat_eqns, sub, {flat_outs[i] for i in live_out_pos if not isinstance(flat_outs[i], jax_core.Literal)}
        )
        map_body = DagBody(ops=tuple(sub.ops), outputs=tuple(self.resolve(flat_outs[i], sub) for i in live_out_pos))
        if mb_size > 1 and batch_size > mb_size and batch_size % mb_size != 0 and _body_has_call_fn(map_body):
            raise ValueError(
                f"map microbatch_size={mb_size} does not evenly divide batch size {batch_size} "
                "for a body containing static-shape JAX ops (CallFnOp)"
            )

        outer_out_vars: list[str] = []
        for i in live_out_pos:
            o_vid = self.fresh_var()
            outer_out_vars.append(o_vid)
            outer.var_map[eqn.outvars[i]] = o_vid
            outer.local_vars.add(o_vid)

        outer.ops.append(
            MapOp(
                xs=xs_map,
                axes=axes_map if any(ax != 0 for ax in axes_map.values()) else None,
                microbatch_size=mb_size,
                body=map_body,
                out=tuple(outer_out_vars),
            )
        )


def trace_dag(
    fn: Any,
    args: Sequence[Any],
    *,
    fetch: bool = False,
    release: Sequence[str] = (),
    known_fn_ids: Mapping[str, str] = {},
) -> TracedDag:
    """Trace an ordinary JAX function calling stage proxies/combinators into a validated ``DagIR``."""
    _require_supported_jax()
    in_handle_ids: list[str] = []
    in_opaque: list[tuple[str, str] | None] = []

    def prep_input(leaf: Any) -> Any:
        if isinstance(leaf, Handle):
            _check_handle_session(leaf)
            in_handle_ids.append(leaf.id)
            in_opaque.append(
                (leaf.binding, leaf.opaque_kind) if leaf.binding is not None and leaf.opaque_kind is not None else None
            )
            return _handle_to_spec(leaf)
        if _is_tensor_leaf(leaf):
            av = _leaf_to_aval(_check_and_normalize_input_leaf(leaf))
            in_handle_ids.append(f"arg_{len(in_handle_ids)}")
            in_opaque.append(None)
            return jax.ShapeDtypeStruct(av.shape, av.dtype)
        return leaf

    abstract_args = tuple(
        jax.tree.map(prep_input, a, is_leaf=lambda x: isinstance(x, Handle) or _is_tensor_leaf(x)) for a in args
    )

    def _traced_entry(*traced_args: Any) -> Any:
        return _capture_handles(_bind_closed_handles(fn)(*traced_args))

    closed, out_shape_tree = jax.make_jaxpr(_traced_entry, return_shape=True)(*abstract_args)
    out_leaves, out_treedef = jax.tree.flatten(out_shape_tree, is_leaf=_is_opaque_token)
    if fetch and any(_opaque_info(x) is not None for x in out_leaves):
        raise ValueError("cannot host-fetch a DAG output that contains an opaque handle")

    builder = _DagBuilder(fn_prefix=getattr(fn, "__name__", "fn"), known_fn_ids=known_fn_ids)
    scope = _Scope(static_consts=dict(zip(closed.jaxpr.constvars, closed.consts, strict=True)))
    for ivar, hid, op_info in zip(closed.jaxpr.invars, in_handle_ids, in_opaque, strict=True):
        builder._lazy_inputs[ivar] = hid
        if op_info is not None:
            scope.opaque[ivar] = op_info

    flat_eqns, flat_outs = _flatten_dag_jits(closed.jaxpr.eqns, closed.jaxpr.outvars, scope.static_consts)
    builder.build_block(flat_eqns, scope, {ov for ov in flat_outs if not isinstance(ov, jax_core.Literal)})
    out_vars = tuple(builder.resolve(ov, scope) for ov in flat_outs)
    unique_outs = tuple(dict.fromkeys(out_vars))
    dag_ir = DagIR(
        inputs=builder.top_inputs,
        functions=builder.top_functions or None,
        ops=tuple(scope.ops),
        outputs=() if fetch else unique_outs,
        fetch=unique_outs if fetch else (),
        release=tuple(dict.fromkeys(release)),
    )
    return TracedDag(dag_ir=dag_ir, out_treedef=out_treedef, out_vars=out_vars, fetch=fetch)
