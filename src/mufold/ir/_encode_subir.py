"""Structured sub-IR translators (``scan``, ``cond``, ``remat``, ``custom_jvp``, ``custom_vjp``, ``error_if``)."""

from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import ad_util
from jax._src import core as jax_core
from jax._src import dtypes as jax_dtypes
from jax._src.interpreters import partial_eval as jax_pe

from ._encode_ops import (
    _FORBIDDEN_PRIMITIVES,
    _REDUCE_MONOID_MAP,
    _aval_to_shape_dtype,
    _ir_to_np_dtype,
    _translate_flat_eqn,
)
from .schema import (
    FLOAT_DTYPES,
    MAX_SUB_IR_DEPTH,
    BinaryOp,
    BroadcastInDimOp,
    BroadcastInDimParams,
    CondOp,
    CondParams,
    ConstValue,
    CustomJvpOp,
    CustomJvpParams,
    CustomVjpOp,
    CustomVjpParams,
    ErrorIfOp,
    ErrorIfParams,
    FunctionSkeleton,
    ReduceOp,
    ReduceOpName,
    ReduceParams,
    RematOp,
    RematParams,
    ScanOp,
    ScanParams,
    TensorOp,
    TensorSpec,
)


class _SubIREncodeContext(Protocol):
    const_values: dict[str, ConstValue]

    def next_var_id(self) -> str: ...

    def register_const(self, val: Any, local_consts: list[TensorSpec], *, dtype: Any = None) -> str: ...

    def encode_jaxpr(
        self,
        jaxpr_like: Any,
        *,
        leading_consts: Sequence[Any] = (),
        depth: int = 0,
        active_jvps: frozenset[str] = frozenset(),
        known_const_atoms: frozenset[Any] = frozenset(),
    ) -> FunctionSkeleton: ...


def _extract_equinox_raises_msg(cond_eqn: jax_core.JaxprEqn) -> str | None:
    """If ``cond_eqn`` is Equinox's ``_error`` 2-branch cond, return its error message string."""
    branches = cond_eqn.params.get("branches")
    if not isinstance(branches, (tuple, list)) or len(branches) != 2:
        return None
    b_false, b_true = branches[0].jaxpr, branches[1].jaxpr
    if len(b_false.eqns) != 0 or list(b_false.invars) != list(b_false.outvars):
        return None
    if not b_true.eqns:
        return None

    for be in b_true.eqns:
        if be.primitive.name != "pure_callback":
            return None
        cb = be.params.get("callback")
        cb_fn = getattr(cb, "callback_func", cb)
        if getattr(cb_fn, "__module__", None) != "equinox._errors":
            return None

    first_cb = b_true.eqns[0].params.get("callback")
    raises_fn = getattr(first_cb, "callback_func", first_cb)
    msgs: Sequence[str] | None = None
    if getattr(raises_fn, "__closure__", None):
        for name, cell in zip(raises_fn.__code__.co_freevars, raises_fn.__closure__, strict=True):
            if name == "msgs":
                msgs = cell.cell_contents
                break
    if not msgs:
        return None

    index_val = 0
    if b_true.eqns[0].invars:
        idx_atom = b_true.eqns[0].invars[0]
        if isinstance(idx_atom, jax_core.Literal):
            index_val = int(np.asarray(idx_atom.val).item())
    if not (0 <= index_val < len(msgs)):
        index_val = 0
    return str(msgs[index_val])


def _match_equinox_error_if_custom_jvp(
    eqn: jax_core.JaxprEqn,
) -> tuple[list[Any], Any, str] | None:
    """Match Equinox's ``_error`` ``custom_jvp_call`` into ``(x_atoms, pred_atom, msg)``."""
    call_jaxpr = eqn.params.get("call_jaxpr")
    if call_jaxpr is None or len(call_jaxpr.eqns) not in (1, 2):
        return None
    cond_eqn = call_jaxpr.eqns[-1]
    if cond_eqn.primitive.name != "cond":
        return None
    msg = _extract_equinox_raises_msg(cond_eqn)
    if msg is None:
        return None

    invar_to_outer = dict(zip(call_jaxpr.invars, eqn.invars, strict=True))
    pred_atom_inner = cond_eqn.invars[0]
    if len(call_jaxpr.eqns) == 2:
        conv_eqn = call_jaxpr.eqns[0]
        if conv_eqn.primitive.name != "convert_element_type" or conv_eqn.outvars[0] is not pred_atom_inner:
            return None
        pred_atom_inner = conv_eqn.invars[0]
    if pred_atom_inner not in invar_to_outer:
        return None

    x_outer: list[Any] = []
    for op_atom in cond_eqn.invars[1:]:
        if op_atom not in invar_to_outer:
            return None
        x_outer.append(invar_to_outer[op_atom])
    if list(cond_eqn.outvars) != list(call_jaxpr.outvars) or not x_outer:
        return None
    return x_outer, invar_to_outer[pred_atom_inner], msg


def _coerce_scalar_bool_pred(
    ctx: _SubIREncodeContext,
    pred_atom: Any,
    *,
    resolve_atom: Callable[[Any], str],
    local_consts: list[TensorSpec],
    ops: list[TensorOp],
) -> str:
    pred_id = resolve_atom(pred_atom)
    pred_shape, pred_dt = _aval_to_shape_dtype(pred_atom.aval)
    if pred_dt != "bool":
        zero_id = ctx.register_const(np.zeros((), dtype=_ir_to_np_dtype(pred_dt)), local_consts)
        bool_id = ctx.next_var_id()
        ops.append(BinaryOp(op="ne", args=(pred_id, zero_id), out=(bool_id,)))
        pred_id = bool_id
    if len(pred_shape) > 0:
        red_id = ctx.next_var_id()
        ops.append(
            ReduceOp(
                op="reduce_or",
                args=(pred_id,),
                params=ReduceParams(axes=tuple(range(len(pred_shape)))),
                out=(red_id,),
            )
        )
        pred_id = red_id
    return pred_id


def _select_platform_index(platforms: Sequence[Any]) -> int:
    for idx, plat in enumerate(platforms):
        if plat is None:
            return idx
    for idx, plat in enumerate(platforms):
        if plat is not None and ("cuda" in plat or "gpu" in plat or "cpu" in plat):
            return idx
    raise ValueError(f"unsupported platform_index platforms {platforms!r}")


def _encode_body_with_prebound_vars(
    ctx: _SubIREncodeContext,
    jaxpr: jax_core.Jaxpr,
    *,
    inputs: list[TensorSpec],
    local_consts: list[TensorSpec],
    var_map: dict[Any, str],
    depth: int,
    active_jvps: frozenset[str],
) -> FunctionSkeleton:
    """Encode ``jaxpr.eqns`` and ``jaxpr.outvars`` given pre-populated ``inputs`` and ``var_map``."""
    for cvar, cval in zip(jaxpr.constvars, getattr(jaxpr, "consts", ()), strict=True):
        var_map[cvar] = ctx.register_const(cval, local_consts)

    ops: list[TensorOp] = []
    platform_vars: dict[Any, int] = {}

    def resolve_atom(atom: Any) -> str:
        if isinstance(atom, jax_core.Literal):
            return ctx.register_const(atom.val, local_consts, dtype=atom.aval.dtype)
        if atom not in var_map:
            raise ValueError(f"unbound sub-jaxpr variable {atom!r}")
        return var_map[atom]

    def bind_outvars(outvars: Sequence[Any]) -> tuple[str, ...]:
        out_ids: list[str] = []
        for ov in outvars:
            _aval_to_shape_dtype(ov.aval)
            vid = ctx.next_var_id()
            var_map[ov] = vid
            out_ids.append(vid)
        return tuple(out_ids)

    _translate_eqn_sequence(
        ctx,
        jaxpr.eqns,
        var_map=var_map,
        platform_vars=platform_vars,
        local_consts=local_consts,
        ops=ops,
        resolve_atom=resolve_atom,
        bind_outvars=bind_outvars,
        depth=depth,
        active_jvps=active_jvps,
        known_const_atoms=frozenset(k for k, vid in var_map.items() if vid in ctx.const_values),
    )
    outputs = tuple(resolve_atom(ov) for ov in jaxpr.outvars)
    return FunctionSkeleton(
        inputs=tuple(inputs),
        consts=tuple(local_consts),
        ops=tuple(ops),
        outputs=outputs,
    )


def _encode_custom_jvp_rule(
    ctx: _SubIREncodeContext,
    *,
    jvp_jaxpr: jax_core.Jaxpr,
    jvp_consts: Sequence[Any],
    jvp_const_is_dyn: Sequence[bool],
    extra_dyn_avals: Sequence[Any],
    const_avals: Sequence[Any],
    out_avals: Sequence[Any],
    out_zeros: Sequence[bool],
    depth: int,
    active_jvps: frozenset[str],
) -> FunctionSkeleton:
    """Encode ``jvp_jaxpr`` into a canonical ``FunctionSkeleton`` taking ``(*all_args, *float_tangents)``."""
    if depth > MAX_SUB_IR_DEPTH:
        raise ValueError(f"sub-IR nesting depth exceeds {MAX_SUB_IR_DEPTH}")

    inputs: list[TensorSpec] = []
    local_consts: list[TensorSpec] = []
    var_map: dict[Any, str] = {}

    n_jc = len(jvp_consts)
    dyn_jvp_vars: list[Any] = []
    for jc_var, jc_val, is_dyn in zip(jvp_jaxpr.invars[:n_jc], jvp_consts, jvp_const_is_dyn, strict=True):
        if is_dyn:
            dyn_jvp_vars.append(jc_var)
        else:
            var_map[jc_var] = ctx.register_const(jc_val, local_consts)

    for d_var, d_aval in zip(dyn_jvp_vars, extra_dyn_avals, strict=True):
        vid = ctx.next_var_id()
        dshape, ddt = _aval_to_shape_dtype(d_aval)
        inputs.append(TensorSpec(name=vid, shape=dshape, dtype=ddt))
        var_map[d_var] = vid

    for c_aval in const_avals:
        vid = ctx.next_var_id()
        cshape, cdt = _aval_to_shape_dtype(c_aval)
        inputs.append(TensorSpec(name=vid, shape=cshape, dtype=cdt))

    for ivar in jvp_jaxpr.invars[n_jc:]:
        vid = ctx.next_var_id()
        ishape, idt = _aval_to_shape_dtype(ivar.aval)
        inputs.append(TensorSpec(name=vid, shape=ishape, dtype=idt))
        var_map[ivar] = vid

    sub_skel = _encode_body_with_prebound_vars(
        ctx,
        jvp_jaxpr,
        inputs=inputs,
        local_consts=local_consts,
        var_map=var_map,
        depth=depth,
        active_jvps=active_jvps,
    )
    raw_outs = list(sub_skel.outputs)
    n_out = len(out_avals)
    primal_out_ids = raw_outs[:n_out]
    nz_tangent_it = iter(raw_outs[n_out:])

    new_consts = list(sub_skel.consts)
    new_ops = list(sub_skel.ops)
    float_tangent_out_ids: list[str] = []
    for o_aval, is_zero in zip(out_avals, out_zeros, strict=True):
        oshape, odt = _aval_to_shape_dtype(o_aval)
        if odt not in FLOAT_DTYPES:
            if not is_zero:
                next(nz_tangent_it)
            continue
        if is_zero:
            zero_scalar_id = ctx.register_const(np.zeros((), dtype=_ir_to_np_dtype(odt)), new_consts)
            if oshape == ():
                float_tangent_out_ids.append(zero_scalar_id)
            else:
                z_id = ctx.next_var_id()
                new_ops.append(
                    BroadcastInDimOp(
                        args=(zero_scalar_id,),
                        params=BroadcastInDimParams(shape=oshape, broadcast_dimensions=()),
                        out=(z_id,),
                    )
                )
                float_tangent_out_ids.append(z_id)
        else:
            float_tangent_out_ids.append(next(nz_tangent_it))

    return FunctionSkeleton(
        inputs=sub_skel.inputs,
        consts=tuple(new_consts),
        ops=tuple(new_ops),
        outputs=(*primal_out_ids, *float_tangent_out_ids),
    )


def _encode_custom_vjp_fwd(
    ctx: _SubIREncodeContext,
    *,
    fwd_jaxpr: jax_core.Jaxpr,
    fwd_consts: Sequence[Any],
    const_avals: Sequence[Any],
    all_in_avals: Sequence[Any],
    input_fwds: Sequence[int | None],
    num_primal_outs: int,
    depth: int,
    active_jvps: frozenset[str],
) -> tuple[FunctionSkeleton, list[Any]]:
    """Encode ``fwd_jaxpr`` so its outputs are ``(*primal_outs, *full_residuals)``."""
    inputs: list[TensorSpec] = []
    local_consts: list[TensorSpec] = []
    var_map: dict[Any, str] = {}
    all_input_ids: list[str] = []

    n_fc = len(fwd_consts)
    for fc_var, fc_val in zip(fwd_jaxpr.invars[:n_fc], fwd_consts, strict=True):
        var_map[fc_var] = ctx.register_const(fc_val, local_consts)

    for c_aval in const_avals:
        vid = ctx.next_var_id()
        cshape, cdt = _aval_to_shape_dtype(c_aval)
        inputs.append(TensorSpec(name=vid, shape=cshape, dtype=cdt))
        all_input_ids.append(vid)

    for ivar in fwd_jaxpr.invars[n_fc:]:
        vid = ctx.next_var_id()
        ishape, idt = _aval_to_shape_dtype(ivar.aval)
        inputs.append(TensorSpec(name=vid, shape=ishape, dtype=idt))
        var_map[ivar] = vid
        all_input_ids.append(vid)

    sub_skel = _encode_body_with_prebound_vars(
        ctx,
        fwd_jaxpr,
        inputs=inputs,
        local_consts=local_consts,
        var_map=var_map,
        depth=depth,
        active_jvps=active_jvps,
    )
    num_pruned_res = sum(f is None for f in input_fwds)
    raw_outs = list(sub_skel.outputs)
    pruned_res_ids = iter(raw_outs[:num_pruned_res])
    primal_out_ids = raw_outs[num_pruned_res:]
    if len(primal_out_ids) != num_primal_outs:
        raise ValueError(f"custom_vjp fwd primal output count mismatch: {len(primal_out_ids)} != {num_primal_outs}")

    pruned_res_avals = iter([ov.aval for ov in fwd_jaxpr.outvars[:num_pruned_res]])
    full_res_ids: list[str] = []
    full_res_avals: list[Any] = []
    for fwd_idx in input_fwds:
        if fwd_idx is None:
            full_res_ids.append(next(pruned_res_ids))
            full_res_avals.append(next(pruned_res_avals))
        else:
            full_res_ids.append(all_input_ids[fwd_idx])
            full_res_avals.append(all_in_avals[fwd_idx])

    canonical_fwd = FunctionSkeleton(
        inputs=sub_skel.inputs,
        consts=sub_skel.consts,
        ops=sub_skel.ops,
        outputs=(*primal_out_ids, *full_res_ids),
    )
    return canonical_fwd, full_res_avals


def _encode_custom_vjp_bwd(
    ctx: _SubIREncodeContext,
    *,
    bwd_wrapped: Any,
    res_avals: Sequence[Any],
    primal_in_avals: Sequence[Any],
    primal_out_avals: Sequence[Any],
    depth: int,
    active_jvps: frozenset[str],
) -> FunctionSkeleton:
    """Trace and encode ``custom_vjp`` ``bwd`` taking ``(*residuals, *float_out_cotangents)``."""
    n_res = len(res_avals)
    res_specs = [
        jax.ShapeDtypeStruct(
            tuple(int(d) for d in av.shape),
            jax.random.key(0).dtype if jax.dtypes.issubdtype(av.dtype, jax.dtypes.prng_key) else av.dtype,
        )
        for av in res_avals
    ]
    float_ct_specs: list[jax.ShapeDtypeStruct] = []
    out_is_float: list[bool] = []
    for o_av in primal_out_avals:
        _, odt = _aval_to_shape_dtype(o_av)
        if odt in FLOAT_DTYPES:
            out_is_float.append(True)
            float_ct_specs.append(jax.ShapeDtypeStruct(tuple(int(d) for d in o_av.shape), o_av.dtype))
        else:
            out_is_float.append(False)

    def clean_bwd(*res_and_float_cts: Any) -> tuple[Any, ...]:
        res_vals = res_and_float_cts[:n_res]
        f_cts_it = iter(res_and_float_cts[n_res:])
        full_cts: list[Any] = []
        for o_av, is_fl in zip(primal_out_avals, out_is_float, strict=True):
            if is_fl:
                full_cts.append(next(f_cts_it))
            else:
                full_cts.append(ad_util.SymbolicZero(o_av.to_ct_aval()))
        results, _logs = bwd_wrapped.call_wrapped(*res_vals, *full_cts)
        float_in_cts: list[Any] = []
        for r, p_av in zip(results, primal_in_avals, strict=True):
            _, pdt = _aval_to_shape_dtype(p_av)
            if pdt not in FLOAT_DTYPES:
                continue
            if isinstance(r, (ad_util.Zero, ad_util.SymbolicZero)):
                float_in_cts.append(jnp.zeros(p_av.shape, dtype=p_av.dtype))
            else:
                float_in_cts.append(r)
        return tuple(float_in_cts)

    bwd_closed = jax.make_jaxpr(clean_bwd)(*res_specs, *float_ct_specs)
    return ctx.encode_jaxpr(bwd_closed, depth=depth, active_jvps=active_jvps)


def _encode_custom_linear_solve(
    ctx: _SubIREncodeContext,
    *,
    eqn: jax_core.JaxprEqn,
    resolve_atom: Callable[[Any], str],
    bind_outvars: Callable[[Sequence[Any]], tuple[str, ...]],
    depth: int,
    active_jvps: frozenset[str],
) -> CustomJvpOp:
    """Lower ``custom_linear_solve`` into ``CustomJvpOp`` preserving implicit linear-solve derivatives."""
    arg_ids = tuple(resolve_atom(a) for a in eqn.invars)
    in_avals = [a.aval for a in eqn.invars]
    in_specs = [
        jax.ShapeDtypeStruct(
            tuple(int(d) for d in getattr(av, "shape", ())),
            jax.random.key(0).dtype
            if jax.dtypes.issubdtype(getattr(av, "dtype", None), jax.dtypes.prng_key)
            else getattr(av, "dtype", None),
        )
        for av in in_avals
    ]
    in_is_float = [_aval_to_shape_dtype(av)[1] in FLOAT_DTYPES for av in in_avals]
    out_is_float = [_aval_to_shape_dtype(ov.aval)[1] in FLOAT_DTYPES for ov in eqn.outvars]
    float_t_specs = [sp for sp, is_fl in zip(in_specs, in_is_float, strict=True) if is_fl]

    cl = eqn.params["const_lengths"]
    jaxprs = eqn.params["jaxprs"]
    n_mv, n_vm, n_sv, n_tsv = (int(x) for x in cl)
    n_consts_cls = n_mv + n_vm + n_sv + n_tsv

    def cls_primal(*all_args: Any) -> tuple[Any, ...]:
        sv_params = all_args[n_mv + n_vm : n_mv + n_vm + n_sv]
        b_args = all_args[n_consts_cls:]
        return tuple(jax_core.jaxpr_as_fun(jaxprs.solve)(*sv_params, *b_args))

    def cls_jvp(*primals_and_float_tangents: Any) -> tuple[Any, ...]:
        n_in = len(in_specs)
        primals = primals_and_float_tangents[:n_in]
        ft_it = iter(primals_and_float_tangents[n_in:])
        full_tangents: list[Any] = [next(ft_it) if is_fl else None for is_fl in in_is_float]

        x_outs = cls_primal(*primals)
        b_args = primals[n_consts_cls:]
        b_dots = [
            jnp.zeros_like(ba) if bd is None else bd
            for ba, bd in zip(b_args, full_tangents[n_consts_cls:], strict=True)
        ]
        num_x = len(b_args)
        x_leaves = x_outs[:num_x]
        mv_params = primals[:n_mv]
        mv_is_fl = in_is_float[:n_mv]
        if any(mv_is_fl):
            fl_mv_p = tuple(p for p, fl in zip(mv_params, mv_is_fl, strict=True) if fl)
            fl_mv_t = tuple(t for t, fl in zip(full_tangents[:n_mv], mv_is_fl, strict=True) if fl)

            def mv_wrt_floats(*f_mp: Any) -> tuple[Any, ...]:
                f_it = iter(f_mp)
                merged_mp = [next(f_it) if fl else p for p, fl in zip(mv_params, mv_is_fl, strict=True)]
                return tuple(jax_core.jaxpr_as_fun(jaxprs.matvec)(*merged_mp, *x_leaves))

            _, mv_tangents = jax.jvp(mv_wrt_floats, fl_mv_p, fl_mv_t)
            rhs = tuple(bd - mvt for bd, mvt in zip(b_dots, mv_tangents, strict=True))
        else:
            rhs = tuple(b_dots)

        sv_params = primals[n_mv + n_vm : n_mv + n_vm + n_sv]
        dx_outs = tuple(jax_core.jaxpr_as_fun(jaxprs.solve)(*sv_params, *rhs))
        dx_all = (*dx_outs[:num_x], *(jnp.zeros_like(aux) for aux in x_outs[num_x:]))
        float_dx = tuple(dx for dx, is_fl in zip(dx_all, out_is_float, strict=True) if is_fl)
        return (*x_outs, *float_dx)

    primal_closed = jax.make_jaxpr(cls_primal)(*in_specs)
    primal_skel = ctx.encode_jaxpr(primal_closed, depth=depth + 1, active_jvps=active_jvps)
    jvp_closed = jax.make_jaxpr(cls_jvp)(*in_specs, *float_t_specs)
    jvp_skel = ctx.encode_jaxpr(jvp_closed, depth=depth + 1, active_jvps=active_jvps)
    out_ids = bind_outvars(eqn.outvars)
    return CustomJvpOp(
        args=arg_ids,
        params=CustomJvpParams(primal=primal_skel, jvp=jvp_skel, num_consts=0),
        out=out_ids,
    )


def _translate_eqn_sequence(
    ctx: _SubIREncodeContext,
    eqn_list: Sequence[jax_core.JaxprEqn],
    *,
    var_map: dict[Any, str],
    platform_vars: dict[Any, int],
    local_consts: list[TensorSpec],
    ops: list[TensorOp],
    resolve_atom: Callable[[Any], str],
    bind_outvars: Callable[[Sequence[Any]], tuple[str, ...]],
    depth: int,
    active_jvps: frozenset[str],
    known_const_atoms: frozenset[Any],
) -> None:
    """Translate a sequence of JAX equations (flattening ``jit`` and lowering structured/flat primitives)."""
    for eqn in eqn_list:
        prim = eqn.primitive.name

        if prim in _FORBIDDEN_PRIMITIVES:
            raise ValueError(f"forbidden unsafe primitive {prim!r} cannot be serialized to FunctionIR")

        if prim == "jit":
            sub_j = eqn.params["jaxpr"]
            sub_inner = getattr(sub_j, "jaxpr", sub_j)
            for cvar, cval in zip(sub_inner.constvars, getattr(sub_j, "consts", ()), strict=True):
                var_map[cvar] = ctx.register_const(cval, local_consts)
            for sub_in, caller_atom in zip(sub_inner.invars, eqn.invars, strict=True):
                if not isinstance(caller_atom, jax_core.Literal) and caller_atom in platform_vars:
                    platform_vars[sub_in] = platform_vars[caller_atom]
                else:
                    var_map[sub_in] = resolve_atom(caller_atom)
            _translate_eqn_sequence(
                ctx,
                sub_inner.eqns,
                var_map=var_map,
                platform_vars=platform_vars,
                local_consts=local_consts,
                ops=ops,
                resolve_atom=resolve_atom,
                bind_outvars=bind_outvars,
                depth=depth,
                active_jvps=active_jvps,
                known_const_atoms=known_const_atoms,
            )
            for outer_out, sub_out in zip(eqn.outvars, sub_inner.outvars, strict=True):
                if not isinstance(sub_out, jax_core.Literal) and sub_out in platform_vars:
                    platform_vars[outer_out] = platform_vars[sub_out]
                else:
                    var_map[outer_out] = resolve_atom(sub_out)
            continue

        if prim == "platform_index":
            platform_vars[eqn.outvars[0]] = _select_platform_index(eqn.params["platforms"])
            continue

        if prim in ("unvmap_any", "unvmap_all", "unvmap_max"):
            in_atom = eqn.invars[0]
            in_id = resolve_atom(in_atom)
            in_shape, _ = _aval_to_shape_dtype(in_atom.aval)
            if len(in_shape) == 0:
                var_map[eqn.outvars[0]] = in_id
            else:
                red_op = cast(
                    ReduceOpName,
                    {
                        "unvmap_any": "reduce_or",
                        "unvmap_all": "reduce_and",
                        "unvmap_max": "reduce_max",
                    }[prim],
                )
                out_ids = bind_outvars(eqn.outvars)
                ops.append(
                    ReduceOp(
                        op=red_op,
                        args=(in_id,),
                        params=ReduceParams(axes=tuple(range(len(in_shape)))),
                        out=(out_ids[0],),
                    )
                )
            continue

        if prim == "custom_jvp_call":
            matched_err = _match_equinox_error_if_custom_jvp(eqn)
            if matched_err is not None:
                x_atoms, pred_atom, err_msg = matched_err
                pred_id = _coerce_scalar_bool_pred(
                    ctx,
                    pred_atom,
                    resolve_atom=resolve_atom,
                    local_consts=local_consts,
                    ops=ops,
                )
                x_ids = tuple(resolve_atom(a) for a in x_atoms)
                out_ids = bind_outvars(eqn.outvars)
                ops.append(
                    ErrorIfOp(
                        args=(pred_id, *x_ids),
                        params=ErrorIfParams(message=err_msg),
                        out=out_ids,
                    )
                )
                continue

            call_j = eqn.params["call_jaxpr"]
            jvp_fun = eqn.params["jvp_jaxpr_fun"]
            jvp_key = getattr(jvp_fun.debug_info, "func_src_info", None) or str(id(jvp_fun.f))

            if jvp_key in active_jvps:
                # Self-recursive custom_jvp rule (e.g. jax.nn.softmax / logsumexp calling primal on primals):
                # inline call_jaxpr once to break infinite higher-order JVP thunk recursion cleanly.
                call_inner = getattr(call_j, "jaxpr", call_j)
                for cvar, cval in zip(call_inner.constvars, getattr(call_j, "consts", ()), strict=True):
                    var_map[cvar] = ctx.register_const(cval, local_consts)
                for sub_in, caller_atom in zip(call_inner.invars, eqn.invars, strict=True):
                    var_map[sub_in] = resolve_atom(caller_atom)
                _translate_eqn_sequence(
                    ctx,
                    call_inner.eqns,
                    var_map=var_map,
                    platform_vars=platform_vars,
                    local_consts=local_consts,
                    ops=ops,
                    resolve_atom=resolve_atom,
                    bind_outvars=bind_outvars,
                    depth=depth,
                    active_jvps=active_jvps,
                    known_const_atoms=known_const_atoms,
                )
                for outer_out, sub_out in zip(eqn.outvars, call_inner.outvars, strict=True):
                    var_map[outer_out] = resolve_atom(sub_out)
                continue

            nc = int(eqn.params.get("num_consts", 0))
            primal_atoms = eqn.invars[nc:]
            zeros = [getattr(a.aval.to_tangent_aval(), "dtype", None) == jax_dtypes.float0 for a in primal_atoms]
            jvp_jaxpr, jvp_consts, out_zeros = jvp_fun.call_wrapped(*zeros)

            extra_dyn_vars: list[Any] = []
            jvp_const_is_dyn: list[bool] = []
            for jc_val in jvp_consts:
                if isinstance(jc_val, jax_pe.DynamicJaxprTracer):
                    extra_dyn_vars.append(jc_val.val)
                    jvp_const_is_dyn.append(True)
                else:
                    jvp_const_is_dyn.append(False)

            base_arg_ids = [resolve_atom(a) for a in eqn.invars]
            extra_dyn_ids = [resolve_atom(dv) for dv in extra_dyn_vars]
            for closed_atom, closed_id in zip(
                (*eqn.invars[:nc], *extra_dyn_vars),
                (*base_arg_ids[:nc], *extra_dyn_ids),
                strict=True,
            ):
                is_static_const = (
                    isinstance(closed_atom, jax_core.Literal)
                    or closed_atom in known_const_atoms
                    or closed_id in ctx.const_values
                )
                if not is_static_const and _aval_to_shape_dtype(closed_atom.aval)[1] in FLOAT_DTYPES:
                    raise ValueError(
                        "custom_jvp cannot close over dynamic floating-point traced variables; "
                        "pass them as explicit arguments"
                    )
            full_arg_ids = (*extra_dyn_ids, *base_arg_ids)
            total_nc = len(extra_dyn_ids) + nc

            primal_skel_raw = ctx.encode_jaxpr(call_j, depth=depth + 1, active_jvps=active_jvps)
            if extra_dyn_vars:
                extra_specs = [
                    TensorSpec(
                        name=ctx.next_var_id(),
                        shape=_aval_to_shape_dtype(dv.aval)[0],
                        dtype=_aval_to_shape_dtype(dv.aval)[1],
                    )
                    for dv in extra_dyn_vars
                ]
                primal_skel = FunctionSkeleton(
                    inputs=(*extra_specs, *primal_skel_raw.inputs),
                    consts=primal_skel_raw.consts,
                    ops=primal_skel_raw.ops,
                    outputs=primal_skel_raw.outputs,
                )
            else:
                primal_skel = primal_skel_raw

            jvp_skel = _encode_custom_jvp_rule(
                ctx,
                jvp_jaxpr=jvp_jaxpr,
                jvp_consts=jvp_consts,
                jvp_const_is_dyn=jvp_const_is_dyn,
                extra_dyn_avals=[dv.aval for dv in extra_dyn_vars],
                const_avals=[a.aval for a in eqn.invars[:nc]],
                out_avals=[ov.aval for ov in eqn.outvars],
                out_zeros=out_zeros,
                depth=depth + 1,
                active_jvps=active_jvps | {jvp_key},
            )
            out_ids = bind_outvars(eqn.outvars)
            ops.append(
                CustomJvpOp(
                    args=full_arg_ids,
                    params=CustomJvpParams(primal=primal_skel, jvp=jvp_skel, num_consts=total_nc),
                    out=out_ids,
                )
            )
            continue

        if prim == "custom_linear_solve":
            ops.append(
                _encode_custom_linear_solve(
                    ctx,
                    eqn=eqn,
                    resolve_atom=resolve_atom,
                    bind_outvars=bind_outvars,
                    depth=depth,
                    active_jvps=active_jvps,
                )
            )
            continue

        if prim == "custom_vjp_call":
            call_j = eqn.params["call_jaxpr"]
            nc = int(eqn.params.get("num_consts", 0))
            primal_atoms = eqn.invars[nc:]
            primal_avals = [a.aval for a in primal_atoms]
            in_nonzeros = [getattr(av.to_tangent_aval(), "dtype", None) != jax_dtypes.float0 for av in primal_avals]
            fwd_jaxpr, fwd_consts = eqn.params["fwd_jaxpr_thunk"].call_wrapped(*in_nonzeros)
            _out_tree, _res_tree, input_fwds = eqn.params["out_trees"]()

            for fc_val in fwd_consts:
                if isinstance(fc_val, jax_pe.DynamicJaxprTracer):
                    raise ValueError("custom_vjp fwd rule cannot close over outer dynamic traced values")

            arg_ids = tuple(resolve_atom(a) for a in eqn.invars)
            primal_skel = ctx.encode_jaxpr(call_j, depth=depth + 1, active_jvps=active_jvps)
            fwd_skel, res_avals = _encode_custom_vjp_fwd(
                ctx,
                fwd_jaxpr=fwd_jaxpr,
                fwd_consts=fwd_consts,
                const_avals=[a.aval for a in eqn.invars[:nc]],
                all_in_avals=[a.aval for a in eqn.invars],
                input_fwds=input_fwds,
                num_primal_outs=len(eqn.outvars),
                depth=depth + 1,
                active_jvps=active_jvps,
            )
            bwd_skel = _encode_custom_vjp_bwd(
                ctx,
                bwd_wrapped=eqn.params["bwd"],
                res_avals=res_avals,
                primal_in_avals=primal_avals,
                primal_out_avals=[ov.aval for ov in eqn.outvars],
                depth=depth + 1,
                active_jvps=active_jvps,
            )
            out_ids = bind_outvars(eqn.outvars)
            ops.append(
                CustomVjpOp(
                    args=arg_ids,
                    params=CustomVjpParams(primal=primal_skel, fwd=fwd_skel, bwd=bwd_skel, num_consts=nc),
                    out=out_ids,
                )
            )
            continue

        if prim == "cond":
            if not isinstance(eqn.invars[0], jax_core.Literal) and eqn.invars[0] in platform_vars:
                branch_idx = platform_vars[eqn.invars[0]]
                chosen_b = eqn.params["branches"][branch_idx]
                b_inner = getattr(chosen_b, "jaxpr", chosen_b)
                for cvar, cval in zip(b_inner.constvars, getattr(chosen_b, "consts", ()), strict=True):
                    var_map[cvar] = ctx.register_const(cval, local_consts)
                for sub_in, caller_atom in zip(b_inner.invars, eqn.invars[1:], strict=True):
                    var_map[sub_in] = resolve_atom(caller_atom)
                _translate_eqn_sequence(
                    ctx,
                    b_inner.eqns,
                    var_map=var_map,
                    platform_vars=platform_vars,
                    local_consts=local_consts,
                    ops=ops,
                    resolve_atom=resolve_atom,
                    bind_outvars=bind_outvars,
                    depth=depth,
                    active_jvps=active_jvps,
                    known_const_atoms=known_const_atoms,
                )
                for outer_out, sub_out in zip(eqn.outvars, b_inner.outvars, strict=True):
                    var_map[outer_out] = resolve_atom(sub_out)
                continue

            direct_err_msg = _extract_equinox_raises_msg(eqn)
            if direct_err_msg is not None and len(eqn.invars) >= 2:
                pred_id = _coerce_scalar_bool_pred(
                    ctx,
                    eqn.invars[0],
                    resolve_atom=resolve_atom,
                    local_consts=local_consts,
                    ops=ops,
                )
                x_ids = tuple(resolve_atom(a) for a in eqn.invars[1:])
                out_ids = bind_outvars(eqn.outvars)
                ops.append(
                    ErrorIfOp(
                        args=(pred_id, *x_ids),
                        params=ErrorIfParams(message=direct_err_msg),
                        out=out_ids,
                    )
                )
                continue

            arg_ids = tuple(resolve_atom(a) for a in eqn.invars)
            branch_skels = tuple(
                ctx.encode_jaxpr(b, depth=depth + 1, active_jvps=active_jvps) for b in eqn.params["branches"]
            )
            out_ids = bind_outvars(eqn.outvars)
            ops.append(
                CondOp(
                    args=arg_ids,
                    params=CondParams(branches=branch_skels),
                    out=out_ids,
                )
            )
            continue

        if prim == "scan":
            arg_ids = tuple(resolve_atom(a) for a in eqn.invars)
            if "ft_in" in eqn.params:
                c_ft, k_ft, _ = eqn.params["ft_in"].unpack()
                num_consts, num_carry = len(c_ft), len(k_ft)
            else:
                num_consts = int(eqn.params["num_consts"])
                num_carry = int(eqn.params["num_carry"])
            body_skel = ctx.encode_jaxpr(
                eqn.params["jaxpr"],
                depth=depth + 1,
                active_jvps=active_jvps,
            )
            out_ids = bind_outvars(eqn.outvars)
            ops.append(
                ScanOp(
                    args=arg_ids,
                    params=ScanParams(
                        body=body_skel,
                        length=int(eqn.params["length"]),
                        num_consts=num_consts,
                        num_carry=num_carry,
                        reverse=bool(eqn.params.get("reverse", False)),
                        unroll=int(eqn.params.get("unroll", 1)),
                    ),
                    out=out_ids,
                )
            )
            continue

        if prim in ("remat2", "remat"):
            arg_ids = tuple(resolve_atom(a) for a in eqn.invars)
            body_skel = ctx.encode_jaxpr(
                eqn.params["jaxpr"],
                depth=depth + 1,
                active_jvps=active_jvps,
            )
            out_ids = bind_outvars(eqn.outvars)
            ops.append(
                RematOp(
                    args=arg_ids,
                    params=RematParams(
                        body=body_skel,
                        prevent_cse=bool(eqn.params.get("prevent_cse", True)),
                    ),
                    out=out_ids,
                )
            )
            continue

        if prim == "reduce":
            rj = getattr(eqn.params.get("jaxpr"), "jaxpr", eqn.params.get("jaxpr"))
            if (
                rj is None
                or len(eqn.invars) != 2
                or len(rj.eqns) != 1
                or rj.eqns[0].primitive.name not in _REDUCE_MONOID_MAP
            ):
                raise ValueError("arbitrary custom lax.reduce computation is unsupported in FunctionIR")
            red_op_name, bin_op_name = _REDUCE_MONOID_MAP[rj.eqns[0].primitive.name]
            op_id = resolve_atom(eqn.invars[0])
            init_id = resolve_atom(eqn.invars[1])
            axes = tuple(int(a) for a in eqn.params["dimensions"])
            tmp_id = ctx.next_var_id()
            out_ids = bind_outvars(eqn.outvars)
            ops.append(
                ReduceOp(
                    op=red_op_name,
                    args=(op_id,),
                    params=ReduceParams(axes=axes),
                    out=(tmp_id,),
                )
            )
            ops.append(BinaryOp(op=bin_op_name, args=(tmp_id, init_id), out=(out_ids[0],)))
            continue

        ops.append(
            _translate_flat_eqn(
                eqn,
                resolve_atom=resolve_atom,
                bind_outvars=bind_outvars,
                register_const=ctx.register_const,
                next_var_id=ctx.next_var_id,
                local_consts=local_consts,
                ops=ops,
            )
        )
