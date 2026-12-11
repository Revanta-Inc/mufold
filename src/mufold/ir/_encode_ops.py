"""Primitive tensor-op translators and dtype/parameter helpers for JAX -> ``FunctionIR`` encoding."""

from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast

import jax
import ml_dtypes
import numpy as np
from jax._src import core as jax_core

from .schema import (
    MAX_RANK,
    ArgExtremaOp,
    ArgExtremaParams,
    BinaryOp,
    BinaryOpName,
    BitcastConvertTypeOp,
    BitcastParams,
    BroadcastInDimOp,
    BroadcastInDimParams,
    CastParams,
    ClampOp,
    ConcatenateOp,
    ConcatenateParams,
    ConvertElementTypeOp,
    CumReduceOp,
    CumReduceParams,
    DotGeneralOp,
    DotGeneralParams,
    DType,
    DynamicSliceOp,
    DynamicSliceParams,
    DynamicUpdateSliceOp,
    EighOp,
    EighParams,
    GatherOp,
    GatherParams,
    IndexDType,
    IntegerPowOp,
    IntegerPowParams,
    IotaOp,
    IotaParams,
    LuOp,
    NumericDType,
    OobMode,
    PadOp,
    PadParams,
    PrecisionLevel,
    RandomBitsOp,
    RandomBitsParams,
    RandomSplitOp,
    RandomSplitParams,
    ReduceOp,
    ReduceOpName,
    ReduceParams,
    ReshapeOp,
    ReshapeParams,
    RevOp,
    RevParams,
    RoundingMode,
    RoundOp,
    RoundParams,
    ScatterOp,
    ScatterOpName,
    ScatterParams,
    SelectNOp,
    SliceOp,
    SliceParams,
    SortOp,
    SortParams,
    SplitOp,
    SplitParams,
    SqueezeOp,
    SqueezeParams,
    StackOp,
    StackParams,
    SvdOp,
    SvdParams,
    TensorOp,
    TensorSpec,
    TileOp,
    TileParams,
    TopKOp,
    TopKParams,
    TransposeOp,
    TransposeParams,
    TriangularSolveOp,
    TriangularSolveParams,
    UnaryOp,
    UnaryOpName,
    UnstackOp,
    UnstackParams,
)

_BANNED_DTYPE_NAMES: frozenset[str] = frozenset({"float64", "complex64", "complex128"})

_DTYPE_TO_IR: dict[np.dtype[Any], DType] = {
    np.dtype("bool"): "bool",
    np.dtype("int8"): "i8",
    np.dtype("uint8"): "u8",
    np.dtype("int16"): "i16",
    np.dtype("uint16"): "u16",
    np.dtype("int32"): "i32",
    np.dtype("uint32"): "u32",
    np.dtype("float16"): "f16",
    np.dtype(ml_dtypes.bfloat16): "bf16",
    np.dtype("float32"): "f32",
}

_IR_TO_NP: dict[str, np.dtype[Any]] = {v: k for k, v in _DTYPE_TO_IR.items()}

_FORBIDDEN_PRIMITIVES: frozenset[str] = frozenset(
    {
        "pure_callback",
        "io_callback",
        "debug_callback",
        "ffi_call",
        "custom_call",
        "pallas_call",
        "triton_kernel_call",
    }
)

_UNARY_PRIMS: frozenset[str] = frozenset(
    {
        "neg",
        "abs",
        "square",
        "exp",
        "log",
        "log1p",
        "expm1",
        "sqrt",
        "rsqrt",
        "cbrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "logistic",
        "erf",
        "erfc",
        "erf_inv",
        "floor",
        "ceil",
        "sign",
        "is_finite",
        "not",
        "copy",
        "stop_gradient",
        "random_seed",
        "random_wrap",
        "random_unwrap",
    }
)

_BINARY_PRIMS: frozenset[str] = frozenset(
    {
        "add",
        "sub",
        "mul",
        "div",
        "rem",
        "pow",
        "atan2",
        "max",
        "min",
        "nextafter",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and",
        "or",
        "xor",
        "shift_left",
        "shift_right_logical",
        "shift_right_arithmetic",
        "random_fold_in",
    }
)

_REDUCE_PRIMS: frozenset[str] = frozenset(
    {
        "reduce_sum",
        "reduce_max",
        "reduce_min",
        "reduce_prod",
        "reduce_and",
        "reduce_or",
        "reduce_xor",
    }
)

_REDUCE_MONOID_MAP: dict[str, tuple[ReduceOpName, BinaryOpName]] = {
    "add": ("reduce_sum", "add"),
    "mul": ("reduce_prod", "mul"),
    "max": ("reduce_max", "max"),
    "min": ("reduce_min", "min"),
    "and": ("reduce_and", "and"),
    "or": ("reduce_or", "or"),
    "xor": ("reduce_xor", "xor"),
}

_SCATTER_OP_MAP: dict[str, str] = {
    "scatter": "scatter_set",
    "scatter-add": "scatter_add",
    "scatter-max": "scatter_max",
    "scatter-min": "scatter_min",
    "scatter-mul": "scatter_mul",
}


class _RegisterConstFn(Protocol):
    def __call__(self, val: Any, local_consts: list[TensorSpec], *, dtype: Any = None) -> str: ...


def _jax_dtype_to_ir(dtype: Any, *, canonicalize_64bit_int: bool = True) -> DType:
    if jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
        return "prng_key"
    np_dt = np.dtype(dtype)
    if np_dt.name in _BANNED_DTYPE_NAMES:
        raise ValueError(f"banned 64-bit/complex dtype {np_dt.name!r} in FunctionIR")
    if canonicalize_64bit_int:
        if np_dt == np.dtype("int64"):
            return "i32"
        if np_dt == np.dtype("uint64"):
            return "u32"
    mapped = _DTYPE_TO_IR.get(np_dt)
    if mapped is None:
        raise ValueError(f"unsupported dtype {dtype!r} in FunctionIR")
    return mapped


def _ir_to_np_dtype(dt: DType) -> np.dtype[Any]:
    return _IR_TO_NP[dt]


def _aval_to_shape_dtype(aval: Any) -> tuple[tuple[int, ...], DType]:
    if not hasattr(aval, "shape") or not hasattr(aval, "dtype"):
        raise ValueError(f"unsupported abstract value {aval!r}")
    shape = tuple(int(d) for d in aval.shape)
    if len(shape) > MAX_RANK:
        raise ValueError(f"tensor rank {len(shape)} exceeds maximum supported rank {MAX_RANK}")
    return shape, _jax_dtype_to_ir(aval.dtype)


def _precision_to_ir(prec: Any) -> PrecisionLevel | tuple[PrecisionLevel, PrecisionLevel] | None:
    if prec is None:
        return None

    def one(p: Any) -> PrecisionLevel:
        name = getattr(p, "name", str(p)).lower()
        if "highest" in name or name == "2":
            return "highest"
        if "high" in name or name == "1":
            return "high"
        return "default"

    if isinstance(prec, tuple):
        if len(prec) != 2:
            raise ValueError(f"unexpected dot_general precision tuple {prec!r}")
        return (one(prec[0]), one(prec[1]))
    return one(prec)


def _mode_to_oob(raw_mode: Any) -> OobMode:
    if raw_mode is None:
        return "clip"
    mode_name = getattr(raw_mode, "name", str(raw_mode)).upper()
    if "FILL_OR_DROP" in mode_name:
        return "fill_or_drop"
    return "clip"


def _normalize_index_vector_dim(
    *,
    idx_id: str,
    idx_aval: Any,
    dn: Any,
    indices_batching_dims: tuple[int, ...],
    next_var_id: Callable[[], str],
    ops: list[TensorOp],
) -> tuple[str, tuple[int, ...]]:
    idx_shape, _ = _aval_to_shape_dtype(idx_aval)
    idx_rank = len(idx_shape)
    raw_ivd = getattr(dn, "index_vector_dim", None)
    if raw_ivd is None:
        return idx_id, indices_batching_dims
    ivd = int(raw_ivd)
    if ivd == idx_rank - 1:
        return idx_id, indices_batching_dims
    if ivd == idx_rank:
        if idx_rank + 1 > MAX_RANK:
            raise ValueError(f"expanded index tensor rank {idx_rank + 1} exceeds {MAX_RANK}")
        new_id = next_var_id()
        ops.append(
            BroadcastInDimOp(
                args=(idx_id,),
                params=BroadcastInDimParams(
                    shape=(*idx_shape, 1),
                    broadcast_dimensions=tuple(range(idx_rank)),
                ),
                out=(new_id,),
            )
        )
        return new_id, indices_batching_dims
    if 0 <= ivd < idx_rank - 1:
        perm = (*range(ivd), *range(ivd + 1, idx_rank), ivd)
        new_id = next_var_id()
        ops.append(
            TransposeOp(
                args=(idx_id,),
                params=TransposeParams(permutation=perm),
                out=(new_id,),
            )
        )
        shifted_batch = tuple(b - 1 if b > ivd else b for b in indices_batching_dims)
        return new_id, shifted_batch
    raise ValueError(f"invalid index_vector_dim={ivd} for indices rank {idx_rank}")


def _translate_flat_eqn(
    eqn: jax_core.JaxprEqn,
    *,
    resolve_atom: Callable[[Any], str],
    bind_outvars: Callable[[Sequence[Any]], tuple[str, ...]],
    register_const: _RegisterConstFn,
    next_var_id: Callable[[], str],
    local_consts: list[TensorSpec],
    ops: list[TensorOp],
) -> TensorOp:
    prim = eqn.primitive.name
    if prim == "add_any":
        prim = "add"

    arg_ids = tuple(resolve_atom(a) for a in eqn.invars)
    out_ids = bind_outvars(eqn.outvars)
    p = eqn.params

    if prim in _UNARY_PRIMS:
        if p.get("accuracy") is not None:
            raise ValueError(f"custom accuracy={p['accuracy']!r} on {prim!r} is unsupported")
        return UnaryOp(op=cast(UnaryOpName, prim), args=(arg_ids[0],), out=(out_ids[0],))

    if prim == "round":
        rm = p.get("rounding_method", jax.lax.RoundingMethod.TO_NEAREST_EVEN)
        rm_str: RoundingMode = "away_from_zero" if "AWAY" in getattr(rm, "name", str(rm)).upper() else "to_nearest_even"
        return RoundOp(
            args=(arg_ids[0],),
            params=RoundParams(mode=rm_str),
            out=(out_ids[0],),
        )

    if prim in _BINARY_PRIMS:
        if prim == "mul" and p.get("out_dtype") is not None:
            out_dt = _jax_dtype_to_ir(p["out_dtype"])
            _, in_dt = _aval_to_shape_dtype(eqn.invars[0].aval)
            if out_dt != in_dt:
                a0 = next_var_id()
                a1 = next_var_id()
                raise ValueError(f"mul with out_dtype={out_dt} != {in_dt} requires explicit cast ({a0}, {a1})")
        return BinaryOp(op=cast(BinaryOpName, prim), args=(arg_ids[0], arg_ids[1]), out=(out_ids[0],))

    if prim == "clamp":
        return ClampOp(args=(arg_ids[0], arg_ids[1], arg_ids[2]), out=(out_ids[0],))

    if prim == "select_n":
        return SelectNOp(args=arg_ids, out=(out_ids[0],))

    if prim == "integer_pow":
        exponent = int(p["y"])
        return IntegerPowOp(args=(arg_ids[0],), params=IntegerPowParams(exponent=exponent), out=(out_ids[0],))

    if prim == "convert_element_type":
        new_dt = _jax_dtype_to_ir(p["new_dtype"])
        if new_dt == "prng_key":
            raise ValueError("cannot convert_element_type to prng_key")
        return ConvertElementTypeOp(
            args=(arg_ids[0],),
            params=CastParams(new_dtype=new_dt),
            out=(out_ids[0],),
        )

    if prim == "bitcast_convert_type":
        new_dt = _jax_dtype_to_ir(p["new_dtype"], canonicalize_64bit_int=False)
        if new_dt in ("bool", "prng_key"):
            raise ValueError(f"cannot bitcast_convert_type to {new_dt}")
        return BitcastConvertTypeOp(
            args=(arg_ids[0],),
            params=BitcastParams(new_dtype=new_dt),
            out=(out_ids[0],),
        )

    if prim in _REDUCE_PRIMS:
        axes = tuple(int(a) for a in p["axes"])
        return ReduceOp(
            op=cast(ReduceOpName, prim),
            args=(arg_ids[0],),
            params=ReduceParams(axes=axes),
            out=(out_ids[0],),
        )

    if prim in ("argmax", "argmin"):
        axes = tuple(int(a) for a in p["axes"])
        idx_dt = _jax_dtype_to_ir(p["index_dtype"])
        if idx_dt not in ("i32", "u32"):
            raise ValueError(f"{prim} unsupported index_dtype {idx_dt}")
        idx_dt_typed: IndexDType = "u32" if idx_dt == "u32" else "i32"
        return ArgExtremaOp(
            op=prim,
            args=(arg_ids[0],),
            params=ArgExtremaParams(axis=axes[0], index_dtype=idx_dt_typed),
            out=(out_ids[0],),
        )

    if prim in ("cumsum", "cumprod"):
        return CumReduceOp(
            op=prim,
            args=(arg_ids[0],),
            params=CumReduceParams(axis=int(p["axis"]), reverse=bool(p.get("reverse", False))),
            out=(out_ids[0],),
        )

    if prim == "sort":
        return SortOp(
            args=arg_ids,
            params=SortParams(
                axis=int(p["dimension"]),
                is_stable=bool(p.get("is_stable", True)),
                num_keys=int(p.get("num_keys", 1)),
            ),
            out=out_ids,
        )

    if prim == "top_k":
        return TopKOp(
            args=(arg_ids[0],),
            params=TopKParams(
                k=int(p["k"]),
                axis=int(p.get("axis", -1)),
                is_stable=bool(p.get("is_stable", True)),
            ),
            out=(out_ids[0], out_ids[1]),
        )

    if prim == "dot_general":
        (lhs_c, rhs_c), (lhs_b, rhs_b) = p["dimension_numbers"]
        pref_dt: NumericDType | None = None
        if p.get("preferred_element_type") is not None:
            cand_dt = _jax_dtype_to_ir(p["preferred_element_type"])
            if cand_dt in ("bool", "prng_key"):
                raise ValueError(f"dot_general preferred_element_type cannot be {cand_dt}")
            pref_dt = cand_dt
        return DotGeneralOp(
            args=(arg_ids[0], arg_ids[1]),
            params=DotGeneralParams(
                lhs_contracting_dims=tuple(int(x) for x in lhs_c),
                rhs_contracting_dims=tuple(int(x) for x in rhs_c),
                lhs_batch_dims=tuple(int(x) for x in lhs_b),
                rhs_batch_dims=tuple(int(x) for x in rhs_b),
                precision=_precision_to_ir(p.get("precision")),
                preferred_element_type=pref_dt,
            ),
            out=(out_ids[0],),
        )

    if prim == "eigh":
        if p.get("subset_by_index") is not None:
            raise ValueError("eigh subset_by_index is unsupported in FunctionIR")
        return EighOp(
            args=(arg_ids[0],),
            params=EighParams(
                lower=bool(p.get("lower", True)),
                sort_eigenvalues=bool(p.get("sort_eigenvalues", True)),
            ),
            out=(out_ids[0], out_ids[1]),
        )

    if prim == "svd":
        if p.get("subset_by_index") is not None:
            raise ValueError("svd subset_by_index is unsupported in FunctionIR")
        return SvdOp(
            args=(arg_ids[0],),
            params=SvdParams(
                full_matrices=bool(p.get("full_matrices", True)),
                compute_uv=bool(p.get("compute_uv", True)),
            ),
            out=out_ids,
        )

    if prim == "lu":
        return LuOp(args=(arg_ids[0],), out=(out_ids[0], out_ids[1], out_ids[2]))

    if prim == "triangular_solve":
        return TriangularSolveOp(
            args=(arg_ids[0], arg_ids[1]),
            params=TriangularSolveParams(
                left_side=bool(p.get("left_side", True)),
                lower=bool(p.get("lower", False)),
                transpose_a=bool(p.get("transpose_a", False)),
                conjugate_a=bool(p.get("conjugate_a", False)),
                unit_diagonal=bool(p.get("unit_diagonal", False)),
            ),
            out=(out_ids[0],),
        )

    if prim == "reshape":
        dims = None if p.get("dimensions") is None else tuple(int(x) for x in p["dimensions"])
        return ReshapeOp(
            args=(arg_ids[0],),
            params=ReshapeParams(new_sizes=tuple(int(x) for x in p["new_sizes"]), dimensions=dims),
            out=(out_ids[0],),
        )

    if prim == "broadcast_in_dim":
        return BroadcastInDimOp(
            args=(arg_ids[0],),
            params=BroadcastInDimParams(
                shape=tuple(int(x) for x in p["shape"]),
                broadcast_dimensions=tuple(int(x) for x in p["broadcast_dimensions"]),
            ),
            out=(out_ids[0],),
        )

    if prim == "transpose":
        return TransposeOp(
            args=(arg_ids[0],),
            params=TransposeParams(permutation=tuple(int(x) for x in p["permutation"])),
            out=(out_ids[0],),
        )

    if prim == "squeeze":
        return SqueezeOp(
            args=(arg_ids[0],),
            params=SqueezeParams(axes=tuple(int(x) for x in p["dimensions"])),
            out=(out_ids[0],),
        )

    if prim == "concatenate":
        return ConcatenateOp(
            args=arg_ids,
            params=ConcatenateParams(axis=int(p["dimension"])),
            out=(out_ids[0],),
        )

    if prim == "split":
        return SplitOp(
            args=(arg_ids[0],),
            params=SplitParams(sizes=tuple(int(x) for x in p["sizes"]), axis=int(p["axis"])),
            out=out_ids,
        )

    if prim == "stack":
        return StackOp(args=arg_ids, params=StackParams(axis=int(p["axis"])), out=(out_ids[0],))

    if prim == "unstack":
        return UnstackOp(args=(arg_ids[0],), params=UnstackParams(axis=int(p["axis"])), out=out_ids)

    if prim == "tile":
        return TileOp(
            args=(arg_ids[0],),
            params=TileParams(reps=tuple(int(x) for x in p["reps"])),
            out=(out_ids[0],),
        )

    if prim == "slice":
        strides = None if p.get("strides") is None else tuple(int(x) for x in p["strides"])
        return SliceOp(
            args=(arg_ids[0],),
            params=SliceParams(
                start_indices=tuple(int(x) for x in p["start_indices"]),
                limit_indices=tuple(int(x) for x in p["limit_indices"]),
                strides=strides,
            ),
            out=(out_ids[0],),
        )

    if prim == "dynamic_slice":
        return DynamicSliceOp(
            args=arg_ids,
            params=DynamicSliceParams(slice_sizes=tuple(int(x) for x in p["slice_sizes"])),
            out=(out_ids[0],),
        )

    if prim == "dynamic_update_slice":
        return DynamicUpdateSliceOp(args=arg_ids, out=(out_ids[0],))

    if prim == "gather":
        dn = p["dimension_numbers"]
        oob_mode = _mode_to_oob(p.get("mode"))
        idx_batch = tuple(int(x) for x in dn.start_indices_batching_dims)
        norm_idx_id, norm_idx_batch = _normalize_index_vector_dim(
            idx_id=arg_ids[1],
            idx_aval=eqn.invars[1].aval,
            dn=dn,
            indices_batching_dims=idx_batch,
            next_var_id=next_var_id,
            ops=ops,
        )
        _, op_ir_dt = _aval_to_shape_dtype(eqn.invars[0].aval)
        if oob_mode == "fill_or_drop" and op_ir_dt == "prng_key":
            oob_mode = "clip"
        gather_args: tuple[str, ...] = (arg_ids[0], norm_idx_id)
        if oob_mode == "fill_or_drop" and p.get("fill_value") is not None:
            fv_id = register_const(
                p["fill_value"],
                local_consts,
                dtype=getattr(eqn.invars[0].aval, "dtype", None),
            )
            gather_args = (arg_ids[0], norm_idx_id, fv_id)
        return GatherOp(
            args=gather_args,
            params=GatherParams(
                offset_dims=tuple(int(x) for x in dn.offset_dims),
                collapsed_slice_dims=tuple(int(x) for x in dn.collapsed_slice_dims),
                start_index_map=tuple(int(x) for x in dn.start_index_map),
                operand_batching_dims=tuple(int(x) for x in dn.operand_batching_dims),
                start_indices_batching_dims=norm_idx_batch,
                slice_sizes=tuple(int(x) for x in p["slice_sizes"]),
                oob_mode=oob_mode,
            ),
            out=(out_ids[0],),
        )

    if prim in _SCATTER_OP_MAP:
        scatter_op = _SCATTER_OP_MAP[prim]
        if prim == "scatter" and p.get("update_jaxpr") is not None:
            uj = getattr(p["update_jaxpr"], "jaxpr", p["update_jaxpr"])
            if len(uj.eqns) == 1 and uj.eqns[0].primitive.name in ("add", "max", "min", "mul"):
                scatter_op = f"scatter_{uj.eqns[0].primitive.name}"
            elif len(uj.eqns) == 0 and uj.outvars[0] == uj.invars[-1]:
                scatter_op = "scatter_set"
            else:
                raise ValueError("arbitrary custom scatter update_jaxpr is forbidden in FunctionIR")
        dn = p["dimension_numbers"]
        oob_mode = _mode_to_oob(p.get("mode"))
        idx_batch = tuple(int(x) for x in dn.scatter_indices_batching_dims)
        norm_idx_id, norm_idx_batch = _normalize_index_vector_dim(
            idx_id=arg_ids[1],
            idx_aval=eqn.invars[1].aval,
            dn=dn,
            indices_batching_dims=idx_batch,
            next_var_id=next_var_id,
            ops=ops,
        )
        return ScatterOp(
            op=cast(ScatterOpName, scatter_op),
            args=(arg_ids[0], norm_idx_id, arg_ids[2]),
            params=ScatterParams(
                update_window_dims=tuple(int(x) for x in dn.update_window_dims),
                inserted_window_dims=tuple(int(x) for x in dn.inserted_window_dims),
                scatter_dims_to_operand_dims=tuple(int(x) for x in dn.scatter_dims_to_operand_dims),
                operand_batching_dims=tuple(int(x) for x in dn.operand_batching_dims),
                scatter_indices_batching_dims=norm_idx_batch,
                oob_mode=oob_mode,
            ),
            out=(out_ids[0],),
        )

    if prim == "pad":
        pad_cfg = tuple((int(lo), int(hi), int(inter)) for lo, hi, inter in p["padding_config"])
        return PadOp(
            args=(arg_ids[0], arg_ids[1]),
            params=PadParams(padding_config=pad_cfg),
            out=(out_ids[0],),
        )

    if prim == "rev":
        return RevOp(
            args=(arg_ids[0],),
            params=RevParams(axes=tuple(int(x) for x in p["dimensions"])),
            out=(out_ids[0],),
        )

    if prim == "iota":
        iota_dt = _jax_dtype_to_ir(p["dtype"])
        if iota_dt in ("bool", "prng_key"):
            raise ValueError(f"iota dtype cannot be {iota_dt}")
        return IotaOp(
            params=IotaParams(
                dtype=iota_dt,
                shape=tuple(int(x) for x in p["shape"]),
                axis=int(p["dimension"]),
            ),
            out=(out_ids[0],),
        )

    if prim == "random_split":
        return RandomSplitOp(
            args=(arg_ids[0],),
            params=RandomSplitParams(shape=tuple(int(x) for x in p["shape"])),
            out=(out_ids[0],),
        )

    if prim == "random_bits":
        if int(p.get("num_streams", 1)) != 1 or len(out_ids) != 1:
            raise ValueError("random_bits with num_streams != 1 is unsupported")
        bw = int(p["bit_width"])
        if bw not in (8, 16, 32):
            raise ValueError(f"unsupported random_bits bit_width={bw}")
        return RandomBitsOp(
            args=(arg_ids[0],),
            params=RandomBitsParams(
                bit_width=bw,
                shape=tuple(int(x) for x in p["shape"]),
            ),
            out=(out_ids[0],),
        )

    raise ValueError(f"unsupported JAX primitive {prim!r} in FunctionIR")
