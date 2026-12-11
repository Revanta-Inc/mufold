"""Pure-JAX ``FunctionSkeleton`` interpreter with bounds-safe indexing and custom AD reconstruction."""

import math
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from .schema import (
    FLOAT_DTYPES,
    ArgExtremaOp,
    BinaryOp,
    BitcastConvertTypeOp,
    BroadcastInDimOp,
    BytesConst,
    ClampOp,
    ConcatenateOp,
    CondOp,
    ConstValue,
    ConvertElementTypeOp,
    CumReduceOp,
    CustomJvpOp,
    CustomVjpOp,
    DotGeneralOp,
    DynamicSliceOp,
    DynamicUpdateSliceOp,
    EighOp,
    ErrorIfOp,
    FunctionSkeleton,
    GatherOp,
    GatherParams,
    IntegerPowOp,
    IotaOp,
    LuOp,
    NonFiniteConst,
    PadOp,
    PrecisionLevel,
    RandomBitsOp,
    RandomSplitOp,
    ReduceOp,
    RematOp,
    ReshapeOp,
    RevOp,
    RoundOp,
    ScalarConst,
    ScanOp,
    ScatterOp,
    SelectNOp,
    SliceOp,
    SortOp,
    SplitOp,
    SqueezeOp,
    StackOp,
    SvdOp,
    TensorSpec,
    TileOp,
    TopKOp,
    TransposeOp,
    TriangularSolveOp,
    UnaryOp,
    UnstackOp,
    validate_const_value,
)

_IR_TO_NP_DTYPE: dict[str, Any] = {
    "bool": np.bool_,
    "i8": np.int8,
    "u8": np.uint8,
    "i16": np.int16,
    "u16": np.uint16,
    "i32": np.int32,
    "u32": np.uint32,
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "f32": np.float32,
}

_IR_TO_JNP_DTYPE: dict[str, Any] = {
    "bool": jnp.bool_,
    "i8": jnp.int8,
    "u8": jnp.uint8,
    "i16": jnp.int16,
    "u16": jnp.uint16,
    "i32": jnp.int32,
    "u32": jnp.uint32,
    "f16": jnp.float16,
    "bf16": jnp.bfloat16,
    "f32": jnp.float32,
}

_UNARY_OPS: dict[str, Callable[[jax.Array], jax.Array]] = {
    "neg": lax.neg,
    "abs": lax.abs,
    "square": lax.square,
    "exp": lax.exp,
    "log": lax.log,
    "log1p": lax.log1p,
    "expm1": lax.expm1,
    "sqrt": lax.sqrt,
    "rsqrt": lax.rsqrt,
    "cbrt": lax.cbrt,
    "sin": lax.sin,
    "cos": lax.cos,
    "tan": lax.tan,
    "asin": lax.asin,
    "acos": lax.acos,
    "atan": lax.atan,
    "sinh": lax.sinh,
    "cosh": lax.cosh,
    "tanh": lax.tanh,
    "asinh": lax.asinh,
    "acosh": lax.acosh,
    "atanh": lax.atanh,
    "logistic": lax.logistic,
    "erf": lax.erf,
    "erfc": lax.erfc,
    "erf_inv": lax.erf_inv,
    "floor": lax.floor,
    "ceil": lax.ceil,
    "sign": lax.sign,
    "is_finite": lax.is_finite,
    "not": lax.bitwise_not,
    "stop_gradient": lax.stop_gradient,
}

_BINARY_OPS: dict[str, Callable[[jax.Array, jax.Array], jax.Array]] = {
    "add": lax.add,
    "sub": lax.sub,
    "mul": lax.mul,
    "div": lax.div,
    "rem": lax.rem,
    "pow": lax.pow,
    "atan2": lax.atan2,
    "max": lax.max,
    "min": lax.min,
    "nextafter": lax.nextafter,
    "eq": lax.eq,
    "ne": lax.ne,
    "lt": lax.lt,
    "le": lax.le,
    "gt": lax.gt,
    "ge": lax.ge,
    "and": lax.bitwise_and,
    "or": lax.bitwise_or,
    "xor": lax.bitwise_xor,
    "shift_left": lax.shift_left,
    "shift_right_logical": lax.shift_right_logical,
    "shift_right_arithmetic": lax.shift_right_arithmetic,
}


def decode_const_value(spec: TensorSpec, val: ConstValue) -> jax.Array:
    """Materialize a validated ``ConstValue`` into a ``jax.Array`` matching ``spec``."""
    validate_const_value(spec, val)
    if isinstance(val, ScalarConst):
        return jnp.asarray(val.value, dtype=_IR_TO_JNP_DTYPE[spec.dtype]).reshape(())
    if isinstance(val, NonFiniteConst):
        nf_float = {"-inf": -np.inf, "inf": np.inf, "nan": np.nan}[val.value]
        return jnp.asarray(nf_float, dtype=_IR_TO_JNP_DTYPE[spec.dtype]).reshape(())
    if isinstance(val, BytesConst):
        raw = val.raw_bytes()
        if spec.dtype == "prng_key":
            u32 = np.frombuffer(raw, dtype="<u4").reshape((*spec.shape, 2))
            return jax.random.wrap_key_data(jnp.asarray(u32, dtype=jnp.uint32))
        if spec.dtype == "bf16":
            u16 = np.frombuffer(raw, dtype="<u2").copy()
            bf = u16.view(ml_dtypes.bfloat16).reshape(spec.shape)
            return jnp.asarray(bf, dtype=jnp.bfloat16)
        if spec.dtype == "bool":
            b_arr = (np.frombuffer(raw, dtype=np.uint8) != 0).reshape(spec.shape)
            return jnp.asarray(b_arr, dtype=jnp.bool_)
        le_dt = np.dtype(_IR_TO_NP_DTYPE[spec.dtype]).newbyteorder("<")
        arr = np.frombuffer(raw, dtype=le_dt).astype(_IR_TO_NP_DTYPE[spec.dtype], copy=False).reshape(spec.shape)
        return jnp.asarray(arr, dtype=_IR_TO_JNP_DTYPE[spec.dtype])
    raise TypeError(f"unsupported ConstValue {type(val).__name__}")


def _vmap_n(fn: Callable[..., Any], ndim: int) -> Callable[..., Any]:
    out = fn
    for _ in range(ndim):
        out = jax.vmap(out)
    return out


def _ir_precision_to_lax(
    prec: PrecisionLevel | tuple[PrecisionLevel, PrecisionLevel] | None,
) -> lax.Precision | tuple[lax.Precision, lax.Precision] | None:
    if prec is None:
        return None
    table = {
        "default": lax.Precision.DEFAULT,
        "high": lax.Precision.HIGH,
        "highest": lax.Precision.HIGHEST,
    }
    if isinstance(prec, tuple):
        return (table[prec[0]], table[prec[1]])
    return table[prec]


def _array_matches_spec(arr: jax.Array, spec: TensorSpec) -> bool:
    if tuple(arr.shape) != spec.shape:
        return False
    if spec.dtype == "prng_key":
        return bool(jax.dtypes.issubdtype(arr.dtype, jax.dtypes.prng_key))
    return np.dtype(arr.dtype) == np.dtype(_IR_TO_NP_DTYPE[spec.dtype])


def _eval_gather_fill_with_value(
    op_arr: jax.Array,
    idx_arr: jax.Array,
    fill_val: jax.Array,
    gp: GatherParams,
    gdn: lax.GatherDimensionNumbers,
) -> jax.Array:
    """Evaluate a 3-arg ``GatherOp`` (``oob_mode='fill_or_drop'``) with a dynamic ``fill_value`` tensor."""
    window_dims = [
        sz
        for ax, sz in enumerate(gp.slice_sizes)
        if ax not in gp.collapsed_slice_dims and ax not in gp.operand_batching_dims
    ]
    batch_dims = list(idx_arr.shape[:-1])
    out_rank = len(batch_dims) + len(gp.offset_dims)
    offset_set = set(gp.offset_dims)
    w_it = iter(window_dims)
    b_it = iter(batch_dims)
    out_shape = tuple(next(w_it) if d in offset_set else next(b_it) for d in range(out_rank))
    if math.prod(out_shape) == 0:
        return lax.gather(
            op_arr,
            idx_arr,
            dimension_numbers=gdn,
            slice_sizes=gp.slice_sizes,
            unique_indices=False,
            indices_are_sorted=False,
            mode=lax.GatherScatterMode.FILL_OR_DROP,
            fill_value=None,
        )
    if not gp.start_index_map:
        in_bounds = jnp.ones(idx_arr.shape[:-1], dtype=jnp.bool_)
    else:
        cmp_dt = jnp.uint32 if idx_arr.dtype == jnp.uint32 else jnp.int32
        idx_cmp = idx_arr if idx_arr.dtype == cmp_dt else idx_arr.astype(cmp_dt)
        upper = jnp.asarray([op_arr.shape[d] - gp.slice_sizes[d] for d in gp.start_index_map], dtype=cmp_dt)
        in_bounds = jnp.all((idx_cmp >= jnp.asarray(0, dtype=cmp_dt)) & (idx_cmp <= upper), axis=-1)
    clipped = lax.gather(
        op_arr,
        idx_arr,
        dimension_numbers=gdn,
        slice_sizes=gp.slice_sizes,
        unique_indices=False,
        indices_are_sorted=False,
        mode=lax.GatherScatterMode.CLIP,
    )
    batch_dims_in_output = tuple(d for d in range(out_rank) if d not in offset_set)
    bcast_mask = lax.broadcast_in_dim(in_bounds, clipped.shape, batch_dims_in_output)
    return lax.select(bcast_mask, clipped, jnp.broadcast_to(fill_val, clipped.shape))


def _eval_skeleton(
    skeleton: FunctionSkeleton,
    const_arrays: Mapping[str, jax.Array],
    *flat_inputs: jax.Array,
) -> tuple[jax.Array, ...]:
    """Pure-JAX interpreter over ``FunctionSkeleton`` with mandatory bounds-safe gather/scatter modes."""
    if len(flat_inputs) != len(skeleton.inputs):
        raise ValueError(f"expected {len(skeleton.inputs)} inputs, got {len(flat_inputs)}")

    env: dict[str, jax.Array] = {}
    for spec, val in zip(skeleton.inputs, flat_inputs, strict=True):
        env[spec.name] = val
    for cspec in skeleton.consts:
        env[cspec.name] = const_arrays[cspec.name]

    for op in skeleton.ops:
        args = [env[v] for v in op.args]

        if isinstance(op, UnaryOp):
            x = args[0]
            if op.op in _UNARY_OPS:
                env[op.out[0]] = _UNARY_OPS[op.op](x)
            elif op.op == "copy":
                if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
                    env[op.out[0]] = jax.random.wrap_key_data(jnp.copy(jax.random.key_data(x)))
                else:
                    env[op.out[0]] = jnp.copy(x)
            elif op.op == "random_seed":
                env[op.out[0]] = _vmap_n(jax.random.key, x.ndim)(x)
            elif op.op == "random_unwrap":
                env[op.out[0]] = jax.random.key_data(x)
            elif op.op == "random_wrap":
                env[op.out[0]] = jax.random.wrap_key_data(x)
            else:
                raise ValueError(f"unhandled unary op {op.op!r}")

        elif isinstance(op, RoundOp):
            rm = (
                lax.RoundingMethod.AWAY_FROM_ZERO
                if op.params.mode == "away_from_zero"
                else lax.RoundingMethod.TO_NEAREST_EVEN
            )
            env[op.out[0]] = lax.round(args[0], rm)

        elif isinstance(op, BinaryOp):
            a, b = args
            if op.op in _BINARY_OPS:
                env[op.out[0]] = _BINARY_OPS[op.op](a, b)
            elif op.op == "random_fold_in":
                out_shape = jnp.broadcast_shapes(a.shape, b.shape)
                a_bcast = jnp.broadcast_to(a, out_shape) if a.shape != out_shape else a
                b_bcast = jnp.broadcast_to(b, out_shape) if b.shape != out_shape else b
                env[op.out[0]] = _vmap_n(jax.random.fold_in, len(out_shape))(a_bcast, b_bcast)
            else:
                raise ValueError(f"unhandled binary op {op.op!r}")

        elif isinstance(op, ClampOp):
            env[op.out[0]] = lax.clamp(args[0], args[1], args[2])

        elif isinstance(op, SelectNOp):
            env[op.out[0]] = lax.select_n(args[0], *args[1:])

        elif isinstance(op, IntegerPowOp):
            env[op.out[0]] = lax.integer_pow(args[0], op.params.exponent)

        elif isinstance(op, ConvertElementTypeOp):
            env[op.out[0]] = lax.convert_element_type(args[0], _IR_TO_JNP_DTYPE[op.params.new_dtype])

        elif isinstance(op, BitcastConvertTypeOp):
            env[op.out[0]] = lax.bitcast_convert_type(args[0], _IR_TO_JNP_DTYPE[op.params.new_dtype])

        elif isinstance(op, ReduceOp):
            x = args[0]
            axes = op.params.axes
            if not axes:
                env[op.out[0]] = x
            elif op.op == "reduce_sum":
                env[op.out[0]] = jnp.sum(x, axis=axes, dtype=x.dtype)
            elif op.op == "reduce_prod":
                env[op.out[0]] = jnp.prod(x, axis=axes, dtype=x.dtype)
            elif op.op == "reduce_max":
                env[op.out[0]] = jnp.max(x, axis=axes)
            elif op.op == "reduce_min":
                env[op.out[0]] = jnp.min(x, axis=axes)
            elif op.op == "reduce_and":
                init_and = jnp.bool_(True) if x.dtype == jnp.bool_ else ~jnp.zeros((), dtype=x.dtype)
                env[op.out[0]] = lax.reduce(x, init_and, lax.bitwise_and, axes)
            elif op.op == "reduce_or":
                init_or = jnp.bool_(False) if x.dtype == jnp.bool_ else jnp.zeros((), dtype=x.dtype)
                env[op.out[0]] = lax.reduce(x, init_or, lax.bitwise_or, axes)
            elif op.op == "reduce_xor":
                init_xor = jnp.bool_(False) if x.dtype == jnp.bool_ else jnp.zeros((), dtype=x.dtype)
                env[op.out[0]] = lax.reduce(x, init_xor, lax.bitwise_xor, axes)
            else:
                raise ValueError(f"unhandled reduce op {op.op!r}")

        elif isinstance(op, ArgExtremaOp):
            idx_dt = _IR_TO_JNP_DTYPE[op.params.index_dtype]
            fn_ext = lax.argmax if op.op == "argmax" else lax.argmin
            env[op.out[0]] = fn_ext(args[0], op.params.axis, idx_dt)

        elif isinstance(op, CumReduceOp):
            fn_cum = lax.cumsum if op.op == "cumsum" else lax.cumprod
            env[op.out[0]] = fn_cum(args[0], axis=op.params.axis, reverse=op.params.reverse)

        elif isinstance(op, SortOp):
            if len(args) == 1:
                env[op.out[0]] = lax.sort(
                    args[0],
                    dimension=op.params.axis,
                    is_stable=op.params.is_stable,
                )
            else:
                sorted_outs = lax.sort(
                    tuple(args),
                    dimension=op.params.axis,
                    is_stable=op.params.is_stable,
                    num_keys=op.params.num_keys,
                )
                for ov, val in zip(op.out, sorted_outs, strict=True):
                    env[ov] = val

        elif isinstance(op, TopKOp):
            vals, idxs = lax.top_k(
                args[0],
                op.params.k,
                axis=op.params.axis,
                is_stable=op.params.is_stable,
            )
            env[op.out[0]] = vals
            env[op.out[1]] = idxs

        elif isinstance(op, DotGeneralOp):
            p = op.params
            dnums = ((p.lhs_contracting_dims, p.rhs_contracting_dims), (p.lhs_batch_dims, p.rhs_batch_dims))
            pref = None if p.preferred_element_type is None else _IR_TO_JNP_DTYPE[p.preferred_element_type]
            env[op.out[0]] = lax.dot_general(
                args[0],
                args[1],
                dimension_numbers=dnums,
                precision=_ir_precision_to_lax(p.precision),
                preferred_element_type=pref,
            )

        elif isinstance(op, EighOp):
            vecs, eigvals = lax.linalg.eigh(
                args[0],
                lower=op.params.lower,
                symmetrize_input=False,
                sort_eigenvalues=op.params.sort_eigenvalues,
            )
            env[op.out[0]] = vecs
            env[op.out[1]] = eigvals

        elif isinstance(op, SvdOp):
            if op.params.compute_uv:
                u, s, vh = lax.linalg.svd(
                    args[0],
                    full_matrices=op.params.full_matrices,
                    compute_uv=True,
                )
                env[op.out[0]] = s
                env[op.out[1]] = u
                env[op.out[2]] = vh
            else:
                s_only = lax.linalg.svd(
                    args[0],
                    full_matrices=op.params.full_matrices,
                    compute_uv=False,
                )
                env[op.out[0]] = s_only

        elif isinstance(op, LuOp):
            lu_mat, pivots, perm = lax.linalg.lu(args[0])
            env[op.out[0]] = lu_mat
            env[op.out[1]] = pivots
            env[op.out[2]] = perm

        elif isinstance(op, TriangularSolveOp):
            tp = op.params
            env[op.out[0]] = lax.linalg.triangular_solve(
                args[0],
                args[1],
                left_side=tp.left_side,
                lower=tp.lower,
                transpose_a=tp.transpose_a,
                conjugate_a=tp.conjugate_a,
                unit_diagonal=tp.unit_diagonal,
            )

        elif isinstance(op, ReshapeOp):
            env[op.out[0]] = lax.reshape(args[0], op.params.new_sizes, op.params.dimensions)

        elif isinstance(op, BroadcastInDimOp):
            env[op.out[0]] = lax.broadcast_in_dim(
                args[0],
                op.params.shape,
                op.params.broadcast_dimensions,
            )

        elif isinstance(op, TransposeOp):
            env[op.out[0]] = lax.transpose(args[0], op.params.permutation)

        elif isinstance(op, SqueezeOp):
            env[op.out[0]] = lax.squeeze(args[0], op.params.axes)

        elif isinstance(op, ConcatenateOp):
            env[op.out[0]] = lax.concatenate(args, op.params.axis)

        elif isinstance(op, SplitOp):
            for ov, part in zip(op.out, lax.split(args[0], op.params.sizes, axis=op.params.axis), strict=True):
                env[ov] = part

        elif isinstance(op, StackOp):
            env[op.out[0]] = jnp.stack(args, axis=op.params.axis)

        elif isinstance(op, UnstackOp):
            for ov, part in zip(op.out, jnp.unstack(args[0], axis=op.params.axis), strict=True):
                env[ov] = part

        elif isinstance(op, TileOp):
            env[op.out[0]] = lax.tile(args[0], op.params.reps)

        elif isinstance(op, SliceOp):
            env[op.out[0]] = lax.slice(
                args[0],
                op.params.start_indices,
                op.params.limit_indices,
                op.params.strides,
            )

        elif isinstance(op, DynamicSliceOp):
            env[op.out[0]] = lax.dynamic_slice(args[0], args[1:], op.params.slice_sizes)

        elif isinstance(op, DynamicUpdateSliceOp):
            env[op.out[0]] = lax.dynamic_update_slice(args[0], args[1], args[2:])

        elif isinstance(op, GatherOp):
            gp = op.params
            gdn = lax.GatherDimensionNumbers(
                offset_dims=gp.offset_dims,
                collapsed_slice_dims=gp.collapsed_slice_dims,
                start_index_map=gp.start_index_map,
                operand_batching_dims=gp.operand_batching_dims,
                start_indices_batching_dims=gp.start_indices_batching_dims,
            )
            if gp.oob_mode == "fill_or_drop" and len(args) == 3:
                env[op.out[0]] = _eval_gather_fill_with_value(args[0], args[1], args[2], gp, gdn)
            elif gp.oob_mode == "fill_or_drop":
                env[op.out[0]] = lax.gather(
                    args[0],
                    args[1],
                    dimension_numbers=gdn,
                    slice_sizes=gp.slice_sizes,
                    unique_indices=False,
                    indices_are_sorted=False,
                    mode=lax.GatherScatterMode.FILL_OR_DROP,
                    fill_value=None,
                )
            else:
                env[op.out[0]] = lax.gather(
                    args[0],
                    args[1],
                    dimension_numbers=gdn,
                    slice_sizes=gp.slice_sizes,
                    unique_indices=False,
                    indices_are_sorted=False,
                    mode=lax.GatherScatterMode.CLIP,
                )

        elif isinstance(op, ScatterOp):
            sp = op.params
            sdn = lax.ScatterDimensionNumbers(
                update_window_dims=sp.update_window_dims,
                inserted_window_dims=sp.inserted_window_dims,
                scatter_dims_to_operand_dims=sp.scatter_dims_to_operand_dims,
                operand_batching_dims=sp.operand_batching_dims,
                scatter_indices_batching_dims=sp.scatter_indices_batching_dims,
            )
            scatter_fn = {
                "scatter_set": lax.scatter,
                "scatter_add": lax.scatter_add,
                "scatter_max": lax.scatter_max,
                "scatter_min": lax.scatter_min,
                "scatter_mul": lax.scatter_mul,
            }[op.op]
            scatter_mode = (
                lax.GatherScatterMode.FILL_OR_DROP if sp.oob_mode == "fill_or_drop" else lax.GatherScatterMode.CLIP
            )
            env[op.out[0]] = scatter_fn(
                args[0],
                args[1],
                args[2],
                dimension_numbers=sdn,
                unique_indices=False,
                indices_are_sorted=False,
                mode=scatter_mode,
            )

        elif isinstance(op, PadOp):
            env[op.out[0]] = lax.pad(args[0], args[1], op.params.padding_config)

        elif isinstance(op, RevOp):
            env[op.out[0]] = lax.rev(args[0], op.params.axes)

        elif isinstance(op, IotaOp):
            env[op.out[0]] = lax.broadcasted_iota(
                _IR_TO_JNP_DTYPE[op.params.dtype],
                op.params.shape,
                op.params.axis,
            )

        elif isinstance(op, RandomSplitOp):
            k_in = args[0]
            split_shape = op.params.shape
            env[op.out[0]] = _vmap_n(lambda k, shp=split_shape: jax.random.split(k, shp), k_in.ndim)(k_in)

        elif isinstance(op, RandomBitsOp):
            k_in = args[0]
            bits_dt = {8: jnp.uint8, 16: jnp.uint16, 32: jnp.uint32}[op.params.bit_width]
            b_shape = op.params.shape
            env[op.out[0]] = _vmap_n(
                lambda k, shp=b_shape, dt=bits_dt: jax.random.bits(k, shp, dt),
                k_in.ndim,
            )(k_in)

        elif isinstance(op, ErrorIfOp):
            checked = eqx.error_if(tuple(args[1:]), args[0], op.params.message)
            for ov, val in zip(op.out, checked, strict=True):
                env[ov] = val

        elif isinstance(op, CondOp):
            index_val = jnp.asarray(args[0], dtype=jnp.int32)
            operands = args[1:]
            branch_fns = [
                (lambda c_dict, *ops, b_skel=b: _eval_skeleton(b_skel, c_dict, *ops)) for b in op.params.branches
            ]
            cond_outs = lax.switch(index_val, branch_fns, dict(const_arrays), *operands)
            for ov, val in zip(op.out, cond_outs, strict=True):
                env[ov] = val

        elif isinstance(op, ScanOp):
            scp = op.params
            nc, nk = scp.num_consts, scp.num_carry
            env_consts = tuple(args[:nc])
            carry_init = tuple(args[nc : nc + nk])
            xs_vals = tuple(args[nc + nk :])
            c_dict = dict(const_arrays)

            def scan_body(
                carry: tuple[jax.Array, ...],
                x_slice: tuple[jax.Array, ...],
                body_skel: FunctionSkeleton = scp.body,
                cd: dict[str, jax.Array] = c_dict,
                ec: tuple[jax.Array, ...] = env_consts,
                n_carry: int = nk,
            ) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
                step_outs = _eval_skeleton(body_skel, cd, *ec, *carry, *x_slice)
                return tuple(step_outs[:n_carry]), tuple(step_outs[n_carry:])

            final_carry, ys = lax.scan(
                scan_body,
                carry_init,
                xs_vals,
                length=scp.length,
                reverse=scp.reverse,
                unroll=scp.unroll,
            )
            for ov, val in zip(op.out, (*final_carry, *ys), strict=True):
                env[ov] = val

        elif isinstance(op, RematOp):
            body_skel = op.params.body
            remat_fn = jax.checkpoint(
                lambda c_dict, *xs, bs=body_skel: _eval_skeleton(bs, c_dict, *xs),
                prevent_cse=op.params.prevent_cse,
            )
            remat_outs = remat_fn(dict(const_arrays), *args)
            for ov, val in zip(op.out, remat_outs, strict=True):
                env[ov] = val

        elif isinstance(op, CustomJvpOp):
            jvp_outs = _eval_custom_jvp_op(op, dict(const_arrays), args)
            for ov, val in zip(op.out, jvp_outs, strict=True):
                env[ov] = val

        elif isinstance(op, CustomVjpOp):
            vjp_outs = _eval_custom_vjp_op(op, dict(const_arrays), args)
            for ov, val in zip(op.out, vjp_outs, strict=True):
                env[ov] = val

        else:
            raise ValueError(f"unsupported tensor op {type(op).__name__}")

    return tuple(env[v] for v in skeleton.outputs)


def _eval_custom_jvp_op(
    op: CustomJvpOp,
    const_arrays: dict[str, jax.Array],
    args: list[jax.Array],
) -> tuple[jax.Array, ...]:
    p = op.params
    nc = p.num_consts
    in_specs = p.primal.inputs
    out_avals = p.primal.output_avals()
    primal_is_float = [sp.dtype in FLOAT_DTYPES for sp in in_specs[nc:]]
    out_is_float = [dt in FLOAT_DTYPES for _, dt in out_avals]

    env_consts = tuple(args[:nc])
    nonfloat_primals = tuple(a for a, is_fl in zip(args[nc:], primal_is_float, strict=True) if not is_fl)
    float_primals = tuple(a for a, is_fl in zip(args[nc:], primal_is_float, strict=True) if is_fl)

    def merge_inputs(
        ec: tuple[jax.Array, ...],
        nf: tuple[jax.Array, ...],
        fp: tuple[jax.Array, ...],
    ) -> list[jax.Array]:
        nf_it = iter(nf)
        fp_it = iter(fp)
        merged = list(ec)
        for is_fl in primal_is_float:
            merged.append(next(fp_it) if is_fl else next(nf_it))
        return merged

    @jax.custom_jvp
    def cjvp_wrapper(
        nondiff_bundle: tuple[dict[str, jax.Array], tuple[jax.Array, ...], tuple[jax.Array, ...]],
        fp: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, ...]:
        c_dict, ec, nf = nondiff_bundle
        full_in = merge_inputs(ec, nf, fp)
        return _eval_skeleton(p.primal, c_dict, *full_in)

    @cjvp_wrapper.defjvp
    def cjvp_rule(
        primals: tuple[
            tuple[dict[str, jax.Array], tuple[jax.Array, ...], tuple[jax.Array, ...]],
            tuple[jax.Array, ...],
        ],
        tangents: tuple[Any, tuple[jax.Array, ...]],
    ) -> tuple[tuple[jax.Array, ...], tuple[Any, ...]]:
        nondiff_bundle, fp = primals
        _nd_t, ft = tangents
        c_dict, ec, nf = nondiff_bundle
        full_in = merge_inputs(ec, nf, fp)
        all_jvp_outs = _eval_skeleton(p.jvp, c_dict, *full_in, *ft)
        n_out = len(out_avals)
        p_outs = all_jvp_outs[:n_out]
        ft_it = iter(all_jvp_outs[n_out:])
        t_outs: list[Any] = []
        for (oshape, _), is_fl in zip(out_avals, out_is_float, strict=True):
            if is_fl:
                t_outs.append(next(ft_it))
            else:
                t_outs.append(np.zeros(oshape, dtype=jax.dtypes.float0))
        return tuple(p_outs), tuple(t_outs)

    return cjvp_wrapper((const_arrays, env_consts, nonfloat_primals), float_primals)


def _eval_custom_vjp_op(
    op: CustomVjpOp,
    const_arrays: dict[str, jax.Array],
    args: list[jax.Array],
) -> tuple[jax.Array, ...]:
    p = op.params
    nc = p.num_consts
    in_specs = p.primal.inputs
    out_avals = p.primal.output_avals()
    n_out = len(out_avals)
    primal_is_float = [sp.dtype in FLOAT_DTYPES for sp in in_specs[nc:]]
    out_is_float = [dt in FLOAT_DTYPES for _, dt in out_avals]

    env_consts = tuple(args[:nc])
    nonfloat_primals = tuple(a for a, is_fl in zip(args[nc:], primal_is_float, strict=True) if not is_fl)
    float_primals = tuple(a for a, is_fl in zip(args[nc:], primal_is_float, strict=True) if is_fl)

    def merge_inputs(
        ec: tuple[jax.Array, ...],
        nf: tuple[jax.Array, ...],
        fp: tuple[jax.Array, ...],
    ) -> list[jax.Array]:
        nf_it = iter(nf)
        fp_it = iter(fp)
        merged = list(ec)
        for is_fl in primal_is_float:
            merged.append(next(fp_it) if is_fl else next(nf_it))
        return merged

    @jax.custom_vjp
    def cvjp_wrapper(
        nondiff_bundle: tuple[dict[str, jax.Array], tuple[jax.Array, ...], tuple[jax.Array, ...]],
        fp: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, ...]:
        c_dict, ec, nf = nondiff_bundle
        full_in = merge_inputs(ec, nf, fp)
        return _eval_skeleton(p.primal, c_dict, *full_in)

    def cvjp_fwd(
        nondiff_bundle: tuple[dict[str, jax.Array], tuple[jax.Array, ...], tuple[jax.Array, ...]],
        fp: tuple[jax.Array, ...],
    ) -> tuple[tuple[jax.Array, ...], tuple[dict[str, jax.Array], tuple[jax.Array, ...]]]:
        c_dict, ec, nf = nondiff_bundle
        full_in = merge_inputs(ec, nf, fp)
        fwd_outs = _eval_skeleton(p.fwd, c_dict, *full_in)
        p_outs = tuple(fwd_outs[:n_out])
        residuals = tuple(fwd_outs[n_out:])
        return p_outs, (c_dict, residuals)

    def cvjp_bwd(
        saved: tuple[dict[str, jax.Array], tuple[jax.Array, ...]],
        cts_out: tuple[Any, ...],
    ) -> tuple[None, tuple[jax.Array, ...]]:
        c_dict, residuals = saved
        float_cts_out = tuple(ct for ct, is_fl in zip(cts_out, out_is_float, strict=True) if is_fl)
        float_cts_in = _eval_skeleton(p.bwd, c_dict, *residuals, *float_cts_out)
        return (None, tuple(float_cts_in))

    cvjp_wrapper.defvjp(cvjp_fwd, cvjp_bwd)
    return cvjp_wrapper((const_arrays, env_consts, nonfloat_primals), float_primals)
