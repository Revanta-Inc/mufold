"""Client-side JAX ``0.12+`` jaxpr -> ``FunctionIR`` translator with skeleton/constant separation."""

import base64
import math
from collections.abc import Callable, Iterator, Sequence
from itertools import count
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core as jax_core

from ._encode_ops import (
    _BANNED_DTYPE_NAMES,
    _aval_to_shape_dtype,
    _ir_to_np_dtype,
    _jax_dtype_to_ir,
)
from ._encode_subir import _translate_eqn_sequence
from .schema import (
    FLOAT_DTYPES,
    INT_BOUNDS,
    MAX_CONST_ELEMENTS,
    MAX_RANK,
    MAX_SUB_IR_DEPTH,
    BytesConst,
    ConstValue,
    DType,
    FunctionIR,
    FunctionSkeleton,
    NonFiniteConst,
    ScalarConst,
    TensorOp,
    TensorSpec,
    TreeDict,
    TreeLeaf,
    TreeList,
    TreeNode,
    TreeNone,
    TreeTuple,
    sanitize_fn_name,
)

MIN_JAX_VERSION: tuple[int, int] = (0, 12)


def _require_supported_jax() -> None:
    """Verify ``jax>=0.12.0`` is active at runtime."""
    parts = jax.__version__.split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (IndexError, ValueError) as exc:
        raise RuntimeError(f"unable to parse jax.__version__={jax.__version__!r}") from exc
    if (major, minor) < MIN_JAX_VERSION:
        min_ver = f"{MIN_JAX_VERSION[0]}.{MIN_JAX_VERSION[1]}.0"
        raise RuntimeError(f"mufold.ir requires jax>={min_ver}, found jax=={jax.__version__}")


def _check_and_normalize_input_leaf(leaf: Any) -> Any:
    if isinstance(leaf, jax.ShapeDtypeStruct):
        dt = _jax_dtype_to_ir(leaf.dtype)
        shape = tuple(int(d) for d in leaf.shape)
        if len(shape) > MAX_RANK:
            raise ValueError(f"input rank {len(shape)} exceeds {MAX_RANK}")
        if dt == "prng_key":
            key0 = jax.random.key(0)
            return jax.ShapeDtypeStruct(shape, key0.dtype)
        return jax.ShapeDtypeStruct(shape, _ir_to_np_dtype(dt))

    if isinstance(leaf, (jax.Array, np.ndarray, np.generic)):
        if isinstance(leaf, jax.Array) and jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            if leaf.ndim > MAX_RANK:
                raise ValueError(f"input rank {leaf.ndim} exceeds {MAX_RANK}")
            return leaf
        np_dt = np.dtype(leaf.dtype)
        if np_dt.name in _BANNED_DTYPE_NAMES:
            raise ValueError(f"banned 64-bit/complex input dtype {np_dt.name!r}")
        if leaf.ndim > MAX_RANK:
            raise ValueError(f"input rank {leaf.ndim} exceeds {MAX_RANK}")
        if np_dt == np.dtype("int64"):
            arr64 = np.asarray(leaf)
            lo, hi = INT_BOUNDS["i32"]
            if arr64.size > 0 and (int(arr64.min()) < lo or int(arr64.max()) > hi):
                raise ValueError("int64 input value overflows int32 range")
            return jnp.asarray(arr64, dtype=jnp.int32)
        if np_dt == np.dtype("uint64"):
            arr_u64 = np.asarray(leaf)
            _, u_hi = INT_BOUNDS["u32"]
            if arr_u64.size > 0 and int(arr_u64.max()) > u_hi:
                raise ValueError("uint64 input value overflows uint32 range")
            return jnp.asarray(arr_u64, dtype=jnp.uint32)
        _jax_dtype_to_ir(np_dt)
        return leaf

    if isinstance(leaf, bool):
        return jnp.asarray(leaf, dtype=jnp.bool_)
    if isinstance(leaf, int):
        lo, hi = INT_BOUNDS["i32"]
        if not (lo <= leaf <= hi):
            raise ValueError(f"Python int input {leaf} overflows int32 range")
        return jnp.asarray(leaf, dtype=jnp.int32)
    if isinstance(leaf, float):
        return jnp.asarray(leaf, dtype=jnp.float32)

    raise TypeError(f"unsupported input leaf type {type(leaf).__name__!r}")


def _is_tensor_leaf(obj: Any) -> bool:
    return isinstance(obj, (jax.Array, np.ndarray, np.generic, jax.ShapeDtypeStruct, bool, int, float))


def _encode_tree_metadata(obj: Any, idx_iter: Iterator[int]) -> TreeNode | None:
    if obj is None:
        return TreeNone()
    if _is_tensor_leaf(obj):
        return TreeLeaf(index=next(idx_iter))
    if type(obj) is tuple:
        items: list[TreeNode] = []
        for elem in obj:
            sub = _encode_tree_metadata(elem, idx_iter)
            if sub is None:
                return None
            items.append(sub)
        return TreeTuple(items=tuple(items))
    if type(obj) is list:
        l_items: list[TreeNode] = []
        for elem in obj:
            sub = _encode_tree_metadata(elem, idx_iter)
            if sub is None:
                return None
            l_items.append(sub)
        return TreeList(items=tuple(l_items))
    if type(obj) is dict:
        str_items: list[tuple[str, Any]] = []
        for k, elem in obj.items():
            if type(k) is not str:
                return None
            str_items.append((k, elem))
        d_items: dict[str, TreeNode] = {}
        for k, elem in sorted(str_items, key=lambda kv: kv[0]):
            sub = _encode_tree_metadata(elem, idx_iter)
            if sub is None:
                return None
            d_items[k] = sub
        return TreeDict(items=d_items)
    return None


def encode_const_array(val: Any, *, dtype: Any = None) -> tuple[tuple[int, ...], DType, ConstValue]:
    """Encode a concrete JAX/NumPy constant or literal value into ``(shape, dtype, ConstValue)``."""
    if isinstance(val, jax.Array) and jax.dtypes.issubdtype(val.dtype, jax.dtypes.prng_key):
        shape = tuple(int(d) for d in val.shape)
        if math.prod(shape) > MAX_CONST_ELEMENTS:
            raise ValueError(f"PRNG key constant has {math.prod(shape)} elements > {MAX_CONST_ELEMENTS}")
        raw_u32 = np.asarray(jax.random.key_data(val), dtype="<u4")
        b64 = base64.b64encode(raw_u32.tobytes()).decode("ascii")
        return shape, "prng_key", BytesConst(value=b64)

    if dtype is not None:
        target_np_dt = np.dtype(dtype)
        if target_np_dt.name in _BANNED_DTYPE_NAMES:
            raise ValueError(f"banned 64-bit/complex constant dtype {target_np_dt.name!r}")
        if target_np_dt in (np.dtype("int64"), np.dtype("uint64")):
            arr = np.asarray(val)
        else:
            arr = np.asarray(val, dtype=target_np_dt)
    else:
        arr = np.asarray(val)
    shape = tuple(int(d) for d in arr.shape)
    if len(shape) > MAX_RANK:
        raise ValueError(f"constant rank {len(shape)} exceeds {MAX_RANK}")
    if arr.size > MAX_CONST_ELEMENTS:
        raise ValueError(f"constant array has {arr.size} elements > {MAX_CONST_ELEMENTS}")

    np_dt = arr.dtype
    if np_dt.name in _BANNED_DTYPE_NAMES:
        raise ValueError(f"banned 64-bit/complex constant dtype {np_dt.name!r}")

    if np_dt == np.dtype("int64"):
        lo, hi = INT_BOUNDS["i32"]
        if arr.size > 0 and (int(arr.min()) < lo or int(arr.max()) > hi):
            raise ValueError("int64 constant overflows int32 range")
        arr = arr.astype(np.int32)
        np_dt = arr.dtype
    elif np_dt == np.dtype("uint64"):
        _, u_hi = INT_BOUNDS["u32"]
        if arr.size > 0 and int(arr.max()) > u_hi:
            raise ValueError("uint64 constant overflows uint32 range")
        arr = arr.astype(np.uint32)
        np_dt = arr.dtype

    ir_dt = _jax_dtype_to_ir(np_dt)

    if shape == ():
        if ir_dt == "bool":
            return (), "bool", ScalarConst(value=bool(arr.item()))
        if ir_dt in INT_BOUNDS:
            return (), ir_dt, ScalarConst(value=int(arr.item()))
        if ir_dt == "bf16":
            f_val = float(arr.astype(np.float32).item())
            if np.isnan(f_val):
                return (), "bf16", NonFiniteConst(value="nan")
            if np.isinf(f_val):
                return (), "bf16", NonFiniteConst(value="-inf" if f_val < 0 else "inf")
            le_bytes = arr.view(np.uint16).astype("<u2", copy=False).tobytes()
            return (), "bf16", BytesConst(value=base64.b64encode(le_bytes).decode("ascii"))
        if ir_dt in FLOAT_DTYPES:
            f_val = float(arr.item())
            if np.isnan(f_val):
                return (), ir_dt, NonFiniteConst(value="nan")
            if np.isinf(f_val):
                return (), ir_dt, NonFiniteConst(value="-inf" if f_val < 0 else "inf")
            return (), ir_dt, ScalarConst(value=f_val)

    if ir_dt == "bf16":
        le_bytes = np.ascontiguousarray(arr).view(np.uint16).astype("<u2", copy=False).tobytes()
    elif ir_dt == "bool":
        le_bytes = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    else:
        le_dt = np_dt.newbyteorder("<")
        le_bytes = np.ascontiguousarray(arr, dtype=le_dt).tobytes()

    return shape, ir_dt, BytesConst(value=base64.b64encode(le_bytes).decode("ascii"))


class _EncodeContext:
    """Shared constant table and unique identifier allocator across nested sub-skeletons."""

    def __init__(self) -> None:
        self._var_counter = count(0)
        self._const_counter = count(0)
        self.const_values: dict[str, ConstValue] = {}

    def next_var_id(self) -> str:
        return f"v{next(self._var_counter)}"

    def register_const(self, val: Any, local_consts: list[TensorSpec], *, dtype: Any = None) -> str:
        cname = f"c{next(self._const_counter)}"
        shape, dt, cval = encode_const_array(val, dtype=dtype)
        local_consts.append(TensorSpec(name=cname, shape=shape, dtype=dt))
        self.const_values[cname] = cval
        return cname

    def encode_jaxpr(
        self,
        jaxpr_like: Any,
        *,
        leading_consts: Sequence[Any] = (),
        depth: int = 0,
        active_jvps: frozenset[str] = frozenset(),
        known_const_atoms: frozenset[Any] = frozenset(),
    ) -> FunctionSkeleton:
        if depth > MAX_SUB_IR_DEPTH:
            raise ValueError(f"sub-IR nesting depth exceeds {MAX_SUB_IR_DEPTH}")

        inner = getattr(jaxpr_like, "jaxpr", jaxpr_like)
        attached_consts: Sequence[Any] = getattr(jaxpr_like, "consts", ())

        inputs: list[TensorSpec] = []
        local_consts: list[TensorSpec] = []
        ops: list[TensorOp] = []
        var_map: dict[Any, str] = {}
        platform_vars: dict[Any, int] = {}

        for cvar, cval in zip(inner.constvars, attached_consts, strict=True):
            var_map[cvar] = self.register_const(cval, local_consts)

        n_lead = len(leading_consts)
        for lvar, lval in zip(inner.invars[:n_lead], leading_consts, strict=True):
            var_map[lvar] = self.register_const(lval, local_consts)

        for ivar in inner.invars[n_lead:]:
            vid = self.next_var_id()
            ishape, idt = _aval_to_shape_dtype(ivar.aval)
            inputs.append(TensorSpec(name=vid, shape=ishape, dtype=idt))
            var_map[ivar] = vid

        def resolve_atom(atom: Any) -> str:
            if isinstance(atom, jax_core.Literal):
                return self.register_const(atom.val, local_consts, dtype=atom.aval.dtype)
            if atom not in var_map:
                raise ValueError(f"unbound jaxpr variable {atom!r}")
            return var_map[atom]

        def bind_outvars(outvars: Sequence[Any]) -> tuple[str, ...]:
            out_ids: list[str] = []
            for ov in outvars:
                _aval_to_shape_dtype(ov.aval)
                vid = self.next_var_id()
                var_map[ov] = vid
                out_ids.append(vid)
            return tuple(out_ids)

        _translate_eqn_sequence(
            self,
            inner.eqns,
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
        outputs = tuple(resolve_atom(ov) for ov in inner.outvars)
        return FunctionSkeleton(
            inputs=tuple(inputs),
            consts=tuple(local_consts),
            ops=tuple(ops),
            outputs=outputs,
        )


def trace(fn: Callable[..., Any], *, name: str | None = None) -> Callable[..., FunctionIR]:
    """Trace a pure JAX function into a validated, skeleton-separated ``FunctionIR``.

    Curried like ``jax.make_jaxpr``: ``ir.trace(fn, name="my_fn")(*args, **kwargs) -> FunctionIR``.
    """
    _require_supported_jax()
    fn_name = sanitize_fn_name(name if name is not None else getattr(fn, "__name__", None))

    def tracer(*specs_or_arrays: Any, **kwargs: Any) -> FunctionIR:
        norm_args, norm_kwargs = jax.tree.map(
            _check_and_normalize_input_leaf,
            (specs_or_arrays, kwargs),
            is_leaf=_is_tensor_leaf,
        )
        in_tree = _encode_tree_metadata((norm_args, norm_kwargs), count(0))

        closed_jaxpr, out_shape_tree = jax.make_jaxpr(fn, return_shape=True)(*norm_args, **norm_kwargs)
        for out_leaf in jax.tree.leaves(out_shape_tree, is_leaf=_is_tensor_leaf):
            _aval_to_shape_dtype(out_leaf)
        out_tree = _encode_tree_metadata(out_shape_tree, count(0))

        ctx = _EncodeContext()
        skeleton = ctx.encode_jaxpr(closed_jaxpr)
        return FunctionIR(
            name=fn_name,
            skeleton=skeleton,
            const_values=ctx.const_values,
            in_tree=in_tree,
            out_tree=out_tree,
        )

    return tracer


__all__ = [
    "encode_const_array",
    "trace",
]
