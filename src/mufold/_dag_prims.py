"""Client-side JAX trace primitives, declarative stage shape inference, and DAG combinators."""

import functools
import types
import weakref
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, cast, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core as jax_core
from jax.extend import core as jax_ext_core

from mufold.ir._eval import _IR_TO_JNP_DTYPE
from mufold.ir.schema import DagIR, StageCallParams
from mufold.stages import StageSpec


@dataclass(frozen=True, slots=True, weakref_slot=True)
class Handle:
    """Reference to a session-resident tensor or opaque server handle."""

    id: str
    shape: tuple[int, ...] | None
    dtype: str | None
    opaque_kind: str | None = None
    binding: str | None = None
    _session_ref: weakref.ref[Any] | None = field(default=None, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        if self.opaque_kind is not None:
            if self.binding is None:
                raise ValueError(f"opaque handle {self.id!r} missing binding")
        elif self.shape is None or self.dtype is None:
            raise ValueError(f"non-opaque handle {self.id!r} must specify shape and dtype")

    @property
    def is_opaque(self) -> bool:
        return self.opaque_kind is not None

    def _require_session(self) -> Any:
        if self._session_ref is None:
            raise RuntimeError(f"handle {self.id!r} is detached from any Session")
        session = self._session_ref()
        if session is None or getattr(session, "_closed", False):
            raise RuntimeError(f"Session for handle {self.id!r} is closed or no longer alive")
        return session

    def fetch(self) -> np.ndarray:
        return self._require_session().fetch(self)

    numpy = fetch

    def item(self) -> Any:
        return self.fetch().item()


@dataclass(frozen=True, slots=True)
class OpaqueToken:
    """Client-side PyTree token tracking SSA dataflow of an opaque handle during tracing."""

    kind: str
    binding: str
    token: Any


jax.tree_util.register_pytree_node(
    OpaqueToken,
    lambda tok: ((tok.token,), (tok.kind, tok.binding)),
    lambda aux, children: OpaqueToken(aux[0], aux[1], children[0]),
)


@dataclass(frozen=True, slots=True)
class TracedDag:
    """Validated ``DagIR`` plus PyTree reconstruction metadata from tracing a user function."""

    dag_ir: DagIR
    out_treedef: Any
    out_vars: tuple[str, ...]
    fetch: bool


class _HashableBox:
    """Identity-hashed wrapper for unhashable primitive params (e.g. JAX arrays)."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other


_OPAQUE_AVAL = jax_core.ShapedArray((), jnp.dtype(jnp.float32))


def _allowed_stage_params(spec: StageSpec) -> set[str]:
    return set(spec.default_params) | ({"fast_inference"} if spec.supports_fast_inference else set())


def _is_opaque_token(obj: Any) -> bool:
    return isinstance(obj, OpaqueToken)


def _opaque_info(obj: Any) -> tuple[str, str] | None:
    return (obj.binding, obj.kind) if isinstance(obj, OpaqueToken) else None


def _rewrap_opaque(op: tuple[str, str] | None, val: Any) -> Any:
    return OpaqueToken(op[1], op[0], val) if op is not None else val


def _token_leaf(val: Any) -> Any:
    return val.token if isinstance(val, OpaqueToken) else val


def _ir_dtype_to_jax(dtype: str) -> Any:
    return jax.random.key(0).dtype if dtype == "prng_key" else _IR_TO_JNP_DTYPE[dtype]


def _handle_to_aval(handle: Handle) -> jax_core.ShapedArray:
    if handle.is_opaque:
        return _OPAQUE_AVAL
    assert handle.shape is not None
    assert handle.dtype is not None
    return jax_core.ShapedArray(handle.shape, _ir_dtype_to_jax(handle.dtype))


def _handle_to_spec(handle: Handle) -> Any:
    if handle.is_opaque:
        assert handle.binding is not None
        assert handle.opaque_kind is not None
        return OpaqueToken(handle.opaque_kind, handle.binding, jax.ShapeDtypeStruct((), jnp.float32))
    av = _handle_to_aval(handle)
    return jax.ShapeDtypeStruct(av.shape, av.dtype)


def _leaf_to_aval(val: Any) -> jax_core.ShapedArray:
    if isinstance(val, OpaqueToken):
        return _OPAQUE_AVAL
    if isinstance(val, Handle):
        return _handle_to_aval(val)
    av = val if isinstance(val, (jax.ShapeDtypeStruct, jax_core.ShapedArray)) else jax_core.typeof(val)
    return jax_core.ShapedArray(tuple(int(d) for d in av.shape), av.dtype)


def _leaf_to_spec(val: Any) -> jax.ShapeDtypeStruct:
    av = _leaf_to_aval(val)
    return jax.ShapeDtypeStruct(av.shape, av.dtype)


def _check_scalar_leaf(val: Any, label: str, kind: Literal["float", "bool", "numeric"]) -> Any:
    leaves = jax.tree.leaves(val, is_leaf=_is_opaque_token)
    if isinstance(val, OpaqueToken) or len(leaves) != 1 or isinstance(leaves[0], OpaqueToken):
        raise ValueError(f"{label} must be a single 0-D {kind} scalar")
    leaf = leaves[0]
    av = _leaf_to_aval(leaf)
    ok = (
        jnp.issubdtype(av.dtype, jnp.floating)
        if kind == "float"
        else (av.dtype == jnp.dtype(jnp.bool_))
        if kind == "bool"
        else (jnp.issubdtype(av.dtype, jnp.floating) or jnp.issubdtype(av.dtype, jnp.integer))
    )
    if av.shape != () or not ok:
        raise ValueError(f"{label} must be a 0-D {kind} scalar, got {av.dtype}{list(av.shape)}")
    return leaf


handle_ref_p = jax_ext_core.Primitive("mufold_handle_ref")
handle_ref_p.multiple_results = False
handle_ref_p.def_abstract_eval(lambda *, handle_id, aval, opaque_info: aval)

stage_call_p = jax_ext_core.Primitive("mufold_stage_call")
stage_call_p.multiple_results = True
stage_call_p.def_abstract_eval(lambda *avals, out_avals, **_: tuple(out_avals))

grad_op_p = jax_ext_core.Primitive("mufold_grad_op")
grad_op_p.multiple_results = True
grad_op_p.def_abstract_eval(lambda *avals, out_avals, grad_avals, **_: (*out_avals, *grad_avals))

loop_op_p = jax_ext_core.Primitive("mufold_loop_op")
loop_op_p.multiple_results = True
loop_op_p.def_abstract_eval(lambda *avals, carry_avals, history_avals, **_: (*carry_avals, *history_avals))

map_op_p = jax_ext_core.Primitive("mufold_map_op")
map_op_p.multiple_results = True
map_op_p.def_abstract_eval(lambda *avals, out_avals, **_: tuple(out_avals))

_DAG_PRIMITIVES = frozenset({handle_ref_p, stage_call_p, grad_op_p, loop_op_p, map_op_p})


_ACTIVE_SESSION_REF: ContextVar[weakref.ref[Any] | None] = ContextVar("mufold_active_session", default=None)


@contextmanager
def _tracing_session(session_ref: weakref.ref[Any]) -> Generator[None]:
    tok = _ACTIVE_SESSION_REF.set(session_ref)
    try:
        yield
    finally:
        _ACTIVE_SESSION_REF.reset(tok)


def _check_handle_session(handle: Handle) -> None:
    active_ref = _ACTIVE_SESSION_REF.get()
    if active_ref is not None and handle._session_ref is not None:
        active = active_ref()
        if active is not None and handle._session_ref() is not active:
            raise ValueError(f"handle {handle.id!r} belongs to a different Session")


def _capture_handle_leaf(handle: Handle) -> Any:
    _check_handle_session(handle)
    op = (handle.binding, handle.opaque_kind) if handle.binding is not None and handle.opaque_kind is not None else None
    tok = handle_ref_p.bind(handle_id=handle.id, aval=_handle_to_aval(handle), opaque_info=op)
    return _rewrap_opaque(op, tok)


def _capture_handles(tree: Any) -> Any:
    return jax.tree.map(
        lambda x: _capture_handle_leaf(x) if isinstance(x, Handle) else x,
        tree,
        is_leaf=lambda x: isinstance(x, (Handle, OpaqueToken)),
    )


def ref(handle: Handle) -> jax.Array:
    """Explicitly reference a session-resident tensor ``Handle`` as a traced ``jax.Array``."""
    if _ACTIVE_SESSION_REF.get() is None:
        raise RuntimeError("dag.ref() can only be called inside session.run / @session.fn tracing")
    if isinstance(handle, OpaqueToken):
        raise ValueError("dag.ref() cannot convert an opaque Handle to a jax.Array")
    if isinstance(handle, jax_core.Tracer):
        return cast(jax.Array, handle)
    if isinstance(handle, Handle):
        if handle.is_opaque:
            raise ValueError("dag.ref() cannot convert an opaque Handle to a jax.Array")
        return cast(jax.Array, _capture_handle_leaf(handle))
    raise TypeError(f"dag.ref() expected a Handle, got {type(handle).__name__}")


def _rebind_cell(cell: types.CellType, walk: Callable[[Any], Any]) -> types.CellType:
    try:
        old = cell.cell_contents
    except ValueError:
        return cell
    new = walk(old)
    return cell if new is old else types.CellType(new)


def _bind_closed_handles(obj: Any) -> Any:
    # Rebind closed-over Handle objects into handle_ref_p tracers so inner JAX traces see SSA inputs.
    captured: dict[str, Any] = {}
    memo: dict[int, Any] = {}
    visiting: set[int] = set()
    walkable = (tuple, list, dict, functools.partial, types.MethodType, types.FunctionType)

    def walk(val: Any) -> Any:
        if isinstance(val, Handle):
            if val.id not in captured:
                captured[val.id] = _capture_handle_leaf(val)
            return captured[val.id]
        oid = id(val)
        if oid in memo:
            return memo[oid]
        if oid in visiting or not isinstance(val, walkable):
            return val
        visiting.add(oid)
        try:
            if isinstance(val, (tuple, list)):
                items = [walk(x) for x in val]
                if not any(a is not b for a, b in zip(items, val, strict=True)):
                    res: Any = val
                elif isinstance(val, list):
                    res = items
                else:
                    res = type(val)._make(items) if hasattr(val, "_fields") else tuple(items)  # type: ignore[attr-defined]
            elif isinstance(val, dict):
                kvs = [(k, walk(v)) for k, v in val.items()]
                res = dict(kvs) if any(nv is not ov for (_, nv), ov in zip(kvs, val.values(), strict=True)) else val
            elif isinstance(val, functools.partial):
                nf, na, nk = walk(val.func), walk(val.args), walk(val.keywords) if val.keywords else val.keywords
                res = (
                    functools.partial(nf, *na, **(nk or {}))
                    if (nf is not val.func or na is not val.args or nk is not val.keywords)
                    else val
                )
            elif isinstance(val, types.MethodType):
                nf = walk(val.__func__)
                res = types.MethodType(nf, val.__self__) if nf is not val.__func__ else val
            else:
                new_cells = tuple(_rebind_cell(c, walk) for c in val.__closure__) if val.__closure__ else None
                cells_changed = bool(val.__closure__) and any(
                    a is not b for a, b in zip(new_cells or (), val.__closure__ or (), strict=True)
                )
                nd = walk(val.__defaults__) if val.__defaults__ is not None else None
                nkw = walk(val.__kwdefaults__) if val.__kwdefaults__ is not None else None
                if cells_changed or nd is not val.__defaults__ or nkw is not val.__kwdefaults__:
                    res = types.FunctionType(
                        val.__code__, val.__globals__, val.__name__, nd, new_cells if cells_changed else val.__closure__
                    )
                    res.__kwdefaults__ = nkw
                    for attr in ("__qualname__", "__annotations__", "__doc__", "__module__"):
                        setattr(res, attr, getattr(val, attr))
                    res.__dict__.update(val.__dict__)
                else:
                    res = val
        finally:
            visiting.discard(oid)
        memo[oid] = res
        return res

    return walk(obj)


def _trace_subbody(
    body_fn: Callable[..., tuple[Any, ...]], specs: Sequence[jax.ShapeDtypeStruct]
) -> tuple[Any, tuple[Any, ...], tuple[int, ...], tuple[int, ...], _HashableBox]:
    closed = jax.make_jaxpr(body_fn)(*specs)
    dyn_vals, dyn_idx, static_idx, static_vals = [], [], [], []
    for idx, c in enumerate(closed.consts):
        if isinstance(c, jax_core.Tracer):
            dyn_vals.append(c)
            dyn_idx.append(idx)
        else:
            static_idx.append(idx)
            static_vals.append(c)
    return closed, tuple(dyn_vals), tuple(dyn_idx), tuple(static_idx), _HashableBox(tuple(static_vals))


def _resolve_symbolic_dim(
    dim: int | str,
    arg_avals: Mapping[str, jax_core.ShapedArray],
    effective_params: Mapping[str, Any],
) -> int:
    if isinstance(dim, int):
        return dim
    if dim.startswith("param:"):
        key = dim.removeprefix("param:")
        if key not in effective_params:
            raise ValueError(f"symbolic shape dim {dim!r} references missing stage param {key!r}")
        return int(effective_params[key])
    if dim.startswith("dim:"):
        parts = dim.removeprefix("dim:").split(":")
        if len(parts) != 2 or parts[0] not in arg_avals:
            raise ValueError(f"symbolic shape dim {dim!r} references unavailable port")
        return int(arg_avals[parts[0]].shape[int(parts[1])])
    raise ValueError(f"unsupported symbolic dimension {dim!r}")


def _infer_stage_outputs(
    spec: StageSpec,
    binding: str,
    arg_avals: Mapping[str, jax_core.ShapedArray],
    effective_params: Mapping[str, Any],
) -> tuple[tuple[str, ...], tuple[jax_core.ShapedArray, ...], tuple[tuple[str, str] | None, ...]]:
    out_ports: list[str] = []
    out_avals: list[jax_core.ShapedArray] = []
    out_opaque: list[tuple[str, str] | None] = []
    non_opaque_args = [av for p, av in arg_avals.items() if not spec.arg_map[p].opaque]

    for port in spec.out:
        if port.enabled_if is not None and not bool(effective_params.get(port.enabled_if, False)):
            continue
        out_ports.append(port.name)
        if port.opaque:
            out_avals.append(_OPAQUE_AVAL)
            out_opaque.append((binding, port.opaque_kind or port.name))
            continue

        dt = (
            _ir_dtype_to_jax(port.dtype)
            if port.dtype is not None
            else (arg_avals[port.name].dtype if port.name in arg_avals else jnp.dtype(jnp.float32))
        )
        if port.shape_from is not None:
            if port.shape_from not in arg_avals:
                raise ValueError(f"port {port.name!r} shape_from={port.shape_from!r} not in stage args")
            shape = tuple(int(d) for d in arg_avals[port.shape_from].shape)
        elif port.shape is not None:
            shape = tuple(_resolve_symbolic_dim(d, arg_avals, effective_params) for d in port.shape)
        elif port.name in arg_avals:
            shape = tuple(int(d) for d in arg_avals[port.name].shape)
        elif len(non_opaque_args) == 1:
            shape = tuple(int(d) for d in non_opaque_args[0].shape)
        else:
            raise ValueError(f"cannot infer output shape for port {port.name!r} of stage {spec.name!r}")

        out_avals.append(jax_core.ShapedArray(shape, dt))
        out_opaque.append(None)

    return tuple(out_ports), tuple(out_avals), tuple(out_opaque)


def bind_stage_call(*, binding: str, spec: StageSpec, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    arg_map, allowed_params = spec.arg_map, _allowed_stage_params(spec)

    port_args: dict[str, Any] = {}
    stage_params: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k in arg_map:
            port_args[k] = _capture_handles(v)
        elif k in allowed_params:
            stage_params[k] = v
        else:
            raise ValueError(
                f"stage {spec.name!r} on binding {binding!r} received unknown port or parameter {k!r}; "
                f"ports={sorted(arg_map)}, params={sorted(allowed_params)}"
            )

    if missing := [p.name for p in spec.args if not p.optional and p.name not in port_args]:
        raise ValueError(f"stage {spec.name!r} missing required input ports: {missing}")

    in_ports: list[str] = []
    in_tokens: list[Any] = []
    arg_avals: dict[str, jax_core.ShapedArray] = {}
    for p in spec.args:
        if p.name not in port_args:
            continue
        val = port_args[p.name]
        if p.opaque:
            if not isinstance(val, OpaqueToken):
                raise ValueError(f"port {p.name!r} on stage {spec.name!r} requires an OpaqueToken")
            if val.binding != binding:
                raise ValueError(
                    f"cross-binding opaque handle on port {p.name!r}: expected {binding!r}, got {val.binding!r}"
                )
            if p.opaque_kind is not None and val.kind != p.opaque_kind:
                raise ValueError(
                    f"wrong opaque handle kind on port {p.name!r}: expected {p.opaque_kind!r}, got {val.kind!r}"
                )
            in_tokens.append(val.token)
            arg_avals[p.name] = _OPAQUE_AVAL
        else:
            if any(isinstance(x, OpaqueToken) for x in jax.tree.leaves(val, is_leaf=_is_opaque_token)):
                raise ValueError(f"port {p.name!r} on stage {spec.name!r} does not accept an opaque handle")
            arr_val = val if isinstance(val, jax_core.Tracer) else jnp.asarray(val)
            in_tokens.append(arr_val)
            arg_avals[p.name] = _leaf_to_aval(arr_val)
        in_ports.append(p.name)

    validated_params = StageCallParams.model_validate({k: v for k, v in stage_params.items() if v is not None})
    effective = {**spec.default_params, **validated_params.document()}
    out_ports, out_avals, out_opaque = _infer_stage_outputs(spec, binding, arg_avals, effective)

    raw_outs = stage_call_p.bind(
        *in_tokens,
        binding=binding,
        stage=spec.name,
        in_ports=tuple(in_ports),
        out_ports=out_ports,
        out_avals=out_avals,
        out_opaque=out_opaque,
        stage_params=validated_params,
    )
    return {pname: _rewrap_opaque(op, oval) for pname, oval, op in zip(out_ports, raw_outs, out_opaque, strict=True)}


def _normalize_argnums(argnums: int | Sequence[int], n_args: int) -> tuple[tuple[int, ...], bool]:
    single = isinstance(argnums, int)
    raw = (argnums,) if single else tuple(argnums)
    if not raw:
        raise ValueError("argnums must be non-empty")
    norm: list[int] = []
    for idx in raw:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"argnums entries must be integers, got {type(idx).__name__}")
        pos = idx + n_args if idx < 0 else idx
        if not (0 <= pos < n_args):
            raise ValueError(f"argnum {idx} out of range for {n_args} arguments")
        if pos in norm:
            raise ValueError(f"duplicate argnum {pos}")
        norm.append(pos)
    return tuple(norm), single


def _make_grad_wrapper(
    fn: Callable[..., Any], *, argnums: int | Sequence[int], has_aux: bool, return_value: bool
) -> Callable[..., Any]:
    def wrapped(*args: Any) -> Any:
        if not args:
            raise ValueError("value_and_grad/grad requires at least one positional argument")
        norm_argnums, single_argnum = _normalize_argnums(argnums, len(args))
        traced_args = tuple(_capture_handles(a) for a in args)

        in_leaves: list[Any] = []
        arg_treedefs: list[Any] = []
        arg_slices: list[slice] = []
        for a in traced_args:
            start = len(in_leaves)
            leaves, td = jax.tree.flatten(a, is_leaf=_is_opaque_token)
            in_leaves.extend(leaves)
            arg_treedefs.append(td)
            arg_slices.append(slice(start, len(in_leaves)))

        in_opaque = tuple(_opaque_info(x) for x in in_leaves)
        in_specs = tuple(_leaf_to_spec(x) for x in in_leaves)
        wrt_indices: list[int] = []
        for pos in norm_argnums:
            for idx in range(arg_slices[pos].start, arg_slices[pos].stop):
                if in_opaque[idx] is None and not jnp.issubdtype(in_specs[idx].dtype, jnp.floating):
                    raise ValueError(
                        f"grad argnum {pos} leaf {idx} must be floating-point or OpaqueToken, got {in_specs[idx].dtype}"
                    )
                wrt_indices.append(idx)
        if not wrt_indices:
            raise ValueError("selected argnums have no differentiable array leaves")

        meta_box: list[tuple[Any, tuple[tuple[str, str] | None, ...], int]] = []

        def body_flat(*flat_args: Any) -> tuple[Any, ...]:
            rebuilt = [
                td.unflatten([_rewrap_opaque(in_opaque[i], flat_args[i]) for i in range(sl.start, sl.stop)])
                for td, sl in zip(arg_treedefs, arg_slices, strict=True)
            ]
            res = _capture_handles(_bind_closed_handles(fn)(*rebuilt))
            if has_aux:
                if not isinstance(res, tuple) or len(res) != 2:
                    raise ValueError("grad/value_and_grad with has_aux=True expects fn to return (loss, aux)")
                loss, aux = res
            else:
                loss, aux = res, None

            loss_leaf = _check_scalar_leaf(loss, "grad loss", "float")
            if has_aux:
                aux_leaves, out_td = jax.tree.flatten(aux, is_leaf=_is_opaque_token)
                all_out = [loss_leaf, *aux_leaves]
            else:
                all_out, out_td = [loss_leaf], None
            meta_box.append((out_td, tuple(_opaque_info(x) for x in all_out), len(all_out)))
            return tuple(_token_leaf(x) for x in all_out)

        closed, dyn_consts, dyn_idx, static_idx, static_box = _trace_subbody(body_flat, in_specs)
        aux_td, out_op, num_all_out = meta_box[0]
        keep_indices = tuple(range(num_all_out)) if return_value else (tuple(range(1, num_all_out)) if has_aux else ())
        raw = grad_op_p.bind(
            *dyn_consts,
            *(_token_leaf(x) for x in in_leaves),
            sub_jaxpr=closed.jaxpr,
            static_consts=static_box,
            dyn_const_indices=dyn_idx,
            static_const_indices=static_idx,
            wrt_invar_indices=tuple(wrt_indices),
            keep_out_indices=keep_indices,
            loss_out_index=0,
            out_avals=tuple(closed.out_avals[i] for i in keep_indices),
            grad_avals=tuple(_leaf_to_aval(in_leaves[i]) for i in wrt_indices),
        )
        kept_vals = [
            _rewrap_opaque(out_op[oi], v) for oi, v in zip(keep_indices, raw[: len(keep_indices)], strict=True)
        ]
        grad_it = iter(raw[len(keep_indices) :])
        grad_trees = [
            arg_treedefs[pos].unflatten(
                [
                    _rewrap_opaque(in_opaque[i], next(grad_it))
                    for i in range(arg_slices[pos].start, arg_slices[pos].stop)
                ]
            )
            for pos in norm_argnums
        ]
        grads = grad_trees[0] if single_argnum else tuple(grad_trees)

        if return_value:
            return ((kept_vals[0], aux_td.unflatten(kept_vals[1:])), grads) if has_aux else (kept_vals[0], grads)
        return (grads, aux_td.unflatten(kept_vals)) if has_aux else grads

    return wrapped


@overload
def value_and_grad[X](
    fn: Callable[[X], jax.Array],
    argnums: Literal[0] = 0,
    has_aux: Literal[False] = False,
) -> Callable[[X], tuple[jax.Array, X]]: ...


@overload
def value_and_grad[X, Aux](
    fn: Callable[[X], tuple[jax.Array, Aux]],
    argnums: Literal[0] = 0,
    *,
    has_aux: Literal[True],
) -> Callable[[X], tuple[tuple[jax.Array, Aux], X]]: ...


@overload
def value_and_grad(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
) -> Callable[..., Any]: ...


def value_and_grad(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Differentiate ``fn`` across stage boundaries and pure JAX ops, lowering to ``GradOp``."""
    return _make_grad_wrapper(fn, argnums=argnums, has_aux=has_aux, return_value=True)


@overload
def grad[X](
    fn: Callable[[X], jax.Array],
    argnums: Literal[0] = 0,
    has_aux: Literal[False] = False,
) -> Callable[[X], X]: ...


@overload
def grad[X, Aux](
    fn: Callable[[X], tuple[jax.Array, Aux]],
    argnums: Literal[0] = 0,
    *,
    has_aux: Literal[True],
) -> Callable[[X], tuple[X, Aux]]: ...


@overload
def grad(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
) -> Callable[..., Any]: ...


def grad(
    fn: Callable[..., Any],
    argnums: int | Sequence[int] = 0,
    has_aux: bool = False,
) -> Callable[..., Any]:
    """Return gradients of ``fn`` across stage boundaries and pure JAX ops, lowering to ``GradOp``."""
    return _make_grad_wrapper(fn, argnums=argnums, has_aux=has_aux, return_value=False)


@overload
def loop[C, H: Mapping[str, Any]](
    body_fn: Callable[[C], tuple[C, H]],
    init_carry: C,
    *,
    max_iters: int,
    track_best: tuple[str, Literal["min", "max"]] | None = None,
    stop_key: str = "stop",
) -> tuple[C, H]: ...


@overload
def loop[C](
    body_fn: Callable[[C], C],
    init_carry: C,
    *,
    max_iters: int,
    track_best: None = None,
    stop_key: str = "stop",
) -> C: ...


def loop(
    body_fn: Callable[[Any], Any],
    init_carry: Any,
    *,
    max_iters: int,
    track_best: tuple[str, Literal["min", "max"]] | None = None,
    stop_key: str = "stop",
) -> Any:
    """Bounded iterative loop across stage boundaries, lowering to ``LoopOp``."""
    if isinstance(max_iters, bool) or not isinstance(max_iters, int) or not (1 <= max_iters <= 10_000):
        raise ValueError(f"max_iters must be an int in [1, 10000], got {max_iters!r}")
    if track_best is not None and not (
        isinstance(track_best, tuple) and len(track_best) == 2 and track_best[1] in ("min", "max")
    ):
        raise ValueError("track_best must be (metric_key, 'min' | 'max')")

    carry_leaves, carry_td = jax.tree.flatten(_capture_handles(init_carry), is_leaf=_is_opaque_token)
    if not carry_leaves:
        raise ValueError("loop init_carry must contain at least one tensor or handle leaf")
    carry_opaque = tuple(_opaque_info(x) for x in carry_leaves)
    carry_avals = tuple(_leaf_to_aval(x) for x in carry_leaves)
    carry_specs = tuple(_leaf_to_spec(x) for x in carry_leaves)

    meta_box: list[tuple[Any, int | None, int | None, tuple[int, ...]]] = []

    def body_flat(*flat_carry: Any) -> tuple[Any, ...]:
        res = _capture_handles(
            _bind_closed_handles(body_fn)(
                carry_td.unflatten([_rewrap_opaque(op, v) for v, op in zip(flat_carry, carry_opaque, strict=True)])
            )
        )
        if (
            isinstance(res, tuple)
            and len(res) == 2
            and isinstance(res[1], dict)
            and jax.tree.structure(res[0], is_leaf=_is_opaque_token) == carry_td
        ):
            next_carry, aux_dict = res
        elif jax.tree.structure(res, is_leaf=_is_opaque_token) == carry_td:
            next_carry, aux_dict = res, None
        else:
            raise ValueError("loop body_fn must return next_carry matching init_carry, or (next_carry, aux_dict)")

        next_leaves = jax.tree.leaves(next_carry, is_leaf=_is_opaque_token)
        for idx, (nl, c_op, c_av) in enumerate(zip(next_leaves, carry_opaque, carry_avals, strict=True)):
            if (n_op := _opaque_info(nl)) != c_op:
                raise ValueError(f"loop carry leaf {idx} opaque type changed: {c_op} -> {n_op}")
            n_av = _leaf_to_aval(nl)
            if n_av.shape != c_av.shape or n_av.dtype != c_av.dtype:
                raise ValueError(
                    f"loop carry leaf {idx} shape/dtype mismatch: init {c_av.dtype}{list(c_av.shape)} vs "
                    f"next {n_av.dtype}{list(n_av.shape)}"
                )

        out_tokens = [_token_leaf(nl) for nl in next_leaves]
        stop_idx = tb_idx = None
        hist_indices: list[int] = []
        hist_td: Any = None

        if aux_dict is None:
            if track_best is not None:
                raise ValueError("track_best requires loop body_fn to return (next_carry, aux_dict)")
        else:
            if stop_key in aux_dict:
                sv = _check_scalar_leaf(aux_dict[stop_key], f"loop stop_key {stop_key!r}", "bool")
                stop_idx = len(out_tokens)
                out_tokens.append(sv)

            hist_dict = {k: v for k, v in aux_dict.items() if k != stop_key}
            tb_target: Any = None
            if track_best is not None:
                mkey = track_best[0]
                if mkey not in hist_dict:
                    raise ValueError(f"track_best key {mkey!r} not found in loop aux_dict keys {sorted(hist_dict)}")
                tb_target = _check_scalar_leaf(hist_dict[mkey], f"track_best metric {mkey!r}", "numeric")

            hist_leaves, hist_td = jax.tree.flatten(hist_dict, is_leaf=_is_opaque_token)
            for hl in hist_leaves:
                if isinstance(hl, OpaqueToken):
                    raise ValueError("loop aux_dict history cannot contain OpaqueToken values")
                out_idx = len(out_tokens)
                if tb_target is not None and hl is tb_target and tb_idx is None:
                    tb_idx = out_idx
                hist_indices.append(out_idx)
                out_tokens.append(hl)

        meta_box.append((hist_td, stop_idx, tb_idx, tuple(hist_indices)))
        return tuple(out_tokens)

    closed, dyn_consts, dyn_idx, static_idx, static_box = _trace_subbody(body_flat, carry_specs)
    hist_td, stop_idx, tb_idx, hist_indices = meta_box[0]
    hist_avals = tuple(
        jax_core.ShapedArray((max_iters, *closed.out_avals[i].shape), closed.out_avals[i].dtype) for i in hist_indices
    )
    raw = loop_op_p.bind(
        *dyn_consts,
        *(_token_leaf(x) for x in carry_leaves),
        sub_jaxpr=closed.jaxpr,
        static_consts=static_box,
        dyn_const_indices=dyn_idx,
        static_const_indices=static_idx,
        num_carry=len(carry_leaves),
        max_iters=max_iters,
        stop_out_index=stop_idx,
        track_best_out_index=tb_idx,
        track_best_mode=None if track_best is None else track_best[1],
        history_out_indices=hist_indices,
        carry_avals=carry_avals,
        history_avals=hist_avals,
    )
    final_carry = carry_td.unflatten(
        [_rewrap_opaque(op, v) for v, op in zip(raw[: len(carry_leaves)], carry_opaque, strict=True)]
    )
    return (final_carry, hist_td.unflatten(raw[len(carry_leaves) :])) if hist_td is not None else final_carry


def _expand_in_axes(xs: tuple[Any, ...], in_axes: Any) -> list[int | None]:
    if in_axes is None or isinstance(in_axes, int):
        axes_per_arg: tuple[Any, ...] = (in_axes,) * len(xs)
    elif isinstance(in_axes, (tuple, list)):
        axes_per_arg = tuple(in_axes)
    elif len(xs) == 1:
        axes_per_arg = (in_axes,)
    else:
        raise ValueError(f"in_axes must be int, None, or sequence matching {len(xs)} arguments")
    if len(axes_per_arg) != len(xs):
        raise ValueError(f"in_axes length {len(axes_per_arg)} does not match argument count {len(xs)}")
    flat_axes: list[int | None] = []

    def walk(arg: Any, ax_spec: Any) -> None:
        if ax_spec is None or isinstance(ax_spec, int):
            if isinstance(ax_spec, bool):
                raise TypeError("in_axes entries must be int or None, not bool")
            flat_axes.extend([ax_spec] * len(jax.tree.leaves(arg, is_leaf=_is_opaque_token)))
        elif isinstance(arg, dict) and isinstance(ax_spec, dict) and set(arg) == set(ax_spec):
            for k in sorted(arg):
                walk(arg[k], ax_spec[k])
        elif isinstance(arg, (tuple, list)) and isinstance(ax_spec, (tuple, list)) and len(arg) == len(ax_spec):
            for a_i, ax_i in zip(arg, ax_spec, strict=True):
                walk(a_i, ax_i)
        else:
            raise ValueError(f"in_axes spec {ax_spec!r} does not match argument structure")

    for arg, ax_spec in zip(xs, axes_per_arg, strict=True):
        walk(arg, ax_spec)
    return flat_axes


def map[**P, R](
    fn: Callable[P, R],
    *,
    in_axes: Any = 0,
    microbatch_size: int = 1,
) -> Callable[P, R]:
    """Map ``fn`` across a batch axis with microbatching across stage boundaries, lowering to ``MapOp``."""
    if isinstance(microbatch_size, bool) or not isinstance(microbatch_size, int) or not (1 <= microbatch_size <= 1024):
        raise ValueError(f"microbatch_size must be an int in [1, 1024], got {microbatch_size!r}")

    def mapped(*xs: Any) -> Any:
        if not xs:
            raise ValueError("map requires at least one positional argument")
        traced_xs = tuple(_capture_handles(x) for x in xs)
        all_leaves, xs_td = jax.tree.flatten(traced_xs, is_leaf=_is_opaque_token)
        flat_axes = _expand_in_axes(traced_xs, in_axes)

        mapped_positions: list[int] = []
        mapped_axes: list[int] = []
        mapped_outer: list[Any] = []
        sliced_specs: list[jax.ShapeDtypeStruct] = []
        batch_size: int | None = None

        for idx, (leaf, raw_ax) in enumerate(zip(all_leaves, flat_axes, strict=True)):
            if raw_ax is None:
                continue
            if isinstance(leaf, OpaqueToken):
                raise ValueError("map cannot slice an OpaqueToken along a batch axis (use in_axes=None)")
            av = _leaf_to_aval(leaf)
            ndim = len(av.shape)
            ax = raw_ax + ndim if raw_ax < 0 else raw_ax
            if not (0 <= ax < ndim):
                raise ValueError(f"map axis {raw_ax} out of bounds for shape {av.shape}")
            size = int(av.shape[ax])
            if size < 1:
                raise ValueError(f"map batch dimension must be >= 1, got {size}")
            if batch_size is None:
                batch_size = size
            elif size != batch_size:
                raise ValueError(f"map batch size mismatch: got {size}, expected {batch_size}")
            mapped_positions.append(idx)
            mapped_axes.append(raw_ax)
            mapped_outer.append(leaf)
            sl_shape = (
                av.shape[:ax] + av.shape[ax + 1 :]
                if microbatch_size == 1
                else (*av.shape[:ax], min(microbatch_size, size), *av.shape[ax + 1 :])
            )
            sliced_specs.append(jax.ShapeDtypeStruct(sl_shape, av.dtype))

        if batch_size is None:
            raise ValueError("map requires at least one mapped input axis (not all None)")

        pos_to_m = {pos: mi for mi, pos in enumerate(mapped_positions)}
        td_box: list[Any] = []

        def body_flat(*elem_leaves: Any) -> tuple[Any, ...]:
            merged = [elem_leaves[pos_to_m[i]] if i in pos_to_m else all_leaves[i] for i in range(len(all_leaves))]
            out_leaves, out_td = jax.tree.flatten(
                _capture_handles(_bind_closed_handles(fn)(*xs_td.unflatten(merged))), is_leaf=_is_opaque_token
            )
            if any(isinstance(x, OpaqueToken) for x in out_leaves):
                raise ValueError("map body cannot return an OpaqueToken")
            td_box.append(out_td)
            return tuple(out_leaves)

        closed, dyn_consts, dyn_idx, static_idx, static_box = _trace_subbody(body_flat, sliced_specs)
        mb_len = min(microbatch_size, batch_size)
        out_avals: list[jax_core.ShapedArray] = []
        for av in closed.out_avals:
            if microbatch_size == 1:
                out_avals.append(jax_core.ShapedArray((batch_size, *av.shape), av.dtype))
            else:
                if len(av.shape) < 1 or int(av.shape[0]) != mb_len:
                    raise ValueError(
                        f"map microbatch_size={microbatch_size} requires body output shape[0]=={mb_len}, got {av.shape}"
                    )
                out_avals.append(jax_core.ShapedArray((batch_size, *av.shape[1:]), av.dtype))

        raw = map_op_p.bind(
            *dyn_consts,
            *mapped_outer,
            sub_jaxpr=closed.jaxpr,
            static_consts=static_box,
            dyn_const_indices=dyn_idx,
            static_const_indices=static_idx,
            mapped_axes=tuple(mapped_axes),
            microbatch_size=microbatch_size,
            batch_size=batch_size,
            out_avals=tuple(out_avals),
        )
        return td_box[0].unflatten(raw)

    return cast(Callable[P, R], mapped)
