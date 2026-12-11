"""Static abstract shape/dtype inference and structural invariant verification for ``FunctionSkeleton``."""

import math
from typing import TYPE_CHECKING, cast

from ._ops import (
    ArgExtremaOp,
    BinaryOp,
    BitcastConvertTypeOp,
    BroadcastInDimOp,
    ClampOp,
    ConcatenateOp,
    CondOp,
    ConvertElementTypeOp,
    CumReduceOp,
    CustomJvpOp,
    CustomVjpOp,
    DotGeneralOp,
    DynamicSliceOp,
    DynamicUpdateSliceOp,
    EighOp,
    ErrorIfOp,
    GatherOp,
    IntegerPowOp,
    IotaOp,
    LuOp,
    PadOp,
    RandomBitsOp,
    RandomSplitOp,
    ReduceOp,
    RematOp,
    ReshapeOp,
    RevOp,
    RoundOp,
    ScanOp,
    ScatterOp,
    SelectNOp,
    SliceOp,
    SortOp,
    SplitOp,
    SqueezeOp,
    StackOp,
    SvdOp,
    TensorOp,
    TileOp,
    TopKOp,
    TransposeOp,
    TriangularSolveOp,
    UnaryOp,
    UnstackOp,
)
from ._types import (
    BITWISE_DTYPES,
    DTYPE_BYTE_SIZE,
    FLOAT_DTYPES,
    INT_DTYPES,
    MAX_DIM_SIZE,
    MAX_RANK,
    MAX_SMALL_LINALG_BATCH,
    MAX_SMALL_LINALG_DIM,
    MAX_TENSOR_BYTES,
    SIGNED_INT_DTYPES,
    UNSIGNED_INT_DTYPES,
    AbstractVal,
    DType,
)

if TYPE_CHECKING:
    from .schema import FunctionSkeleton


def _lax_broadcast_shape(s1: tuple[int, ...], s2: tuple[int, ...], op: str) -> tuple[int, ...]:
    if s1 == ():
        return s2
    if s2 == ():
        return s1
    if len(s1) != len(s2):
        raise ValueError(f"{op}: rank mismatch {s1} vs {s2} without explicit broadcast_in_dim")
    out: list[int] = []
    for d1, d2 in zip(s1, s2, strict=True):
        if d1 == d2:
            out.append(d1)
        elif d1 == 1:
            out.append(d2)
        elif d2 == 1:
            out.append(d1)
        else:
            raise ValueError(f"{op}: incompatible shapes {s1} and {s2}")
    return tuple(out)


def _check_unique_axes(axes: tuple[int, ...], rank: int, label: str) -> None:
    if len(set(axes)) != len(axes):
        raise ValueError(f"{label}: duplicate axes in {axes}")
    for ax in axes:
        if not (0 <= ax < rank):
            raise ValueError(f"{label}: axis {ax} out of bounds for rank {rank}")


def _resolve_axis(axis: int, rank: int, label: str) -> int:
    resolved = axis + rank if axis < 0 else axis
    if not (0 <= resolved < rank):
        raise ValueError(f"{label}: axis {axis} out of bounds for rank {rank}")
    return resolved


def _sub_skeleton_depth(skel: "FunctionSkeleton") -> int:
    max_child = 0
    for op in skel.ops:
        if isinstance(op, CondOp):
            for branch in op.params.branches:
                max_child = max(max_child, 1 + _sub_skeleton_depth(branch))
        elif isinstance(op, (ScanOp, RematOp)):
            max_child = max(max_child, 1 + _sub_skeleton_depth(op.params.body))
        elif isinstance(op, CustomJvpOp):
            max_child = max(
                max_child,
                1 + _sub_skeleton_depth(op.params.primal),
                1 + _sub_skeleton_depth(op.params.jvp),
            )
        elif isinstance(op, CustomVjpOp):
            max_child = max(
                max_child,
                1 + _sub_skeleton_depth(op.params.primal),
                1 + _sub_skeleton_depth(op.params.fwd),
                1 + _sub_skeleton_depth(op.params.bwd),
            )
    return max_child


def _infer_op_outputs(op: TensorOp, env: dict[str, AbstractVal]) -> list[AbstractVal]:
    def get_var(v: str) -> AbstractVal:
        if v not in env:
            raise ValueError(f"op {op.op!r} references undefined or post-defined SSA variable {v!r}")
        return env[v]

    arg_avals = [get_var(v) for v in op.args]

    if isinstance(op, UnaryOp):
        s0, dt0 = arg_avals[0]
        if op.op in ("stop_gradient", "copy"):
            return [(s0, dt0)]
        if op.op == "random_seed":
            if dt0 not in INT_DTYPES:
                raise ValueError(f"random_seed expects integer seed, got {dt0}")
            return [(s0, "prng_key")]
        if op.op == "random_unwrap":
            if dt0 != "prng_key":
                raise ValueError(f"random_unwrap expects prng_key, got {dt0}")
            if len(s0) + 1 > MAX_RANK:
                raise ValueError(f"random_unwrap output rank exceeds {MAX_RANK}")
            return [((*s0, 2), "u32")]
        if op.op == "random_wrap":
            if dt0 != "u32" or len(s0) < 1 or s0[-1] != 2:
                raise ValueError(f"random_wrap expects u32[..., 2], got {dt0}{list(s0)}")
            return [(s0[:-1], "prng_key")]
        if dt0 == "prng_key":
            raise ValueError(f"op {op.op!r} does not accept prng_key")
        if op.op == "not":
            if dt0 not in BITWISE_DTYPES:
                raise ValueError(f"not expects bool or integer dtype, got {dt0}")
            return [(s0, dt0)]
        if op.op == "is_finite":
            if dt0 not in FLOAT_DTYPES:
                raise ValueError(f"is_finite expects floating dtype, got {dt0}")
            return [(s0, "bool")]
        if op.op == "abs":
            if dt0 == "bool" or dt0 in UNSIGNED_INT_DTYPES:
                raise ValueError(f"abs does not accept {dt0}")
            return [(s0, dt0)]
        if op.op in ("neg", "square", "sign"):
            if dt0 == "bool":
                raise ValueError(f"{op.op} does not accept bool")
            return [(s0, dt0)]
        if dt0 not in FLOAT_DTYPES:
            raise ValueError(f"op {op.op!r} expects floating dtype, got {dt0}")
        return [(s0, dt0)]

    if isinstance(op, RoundOp):
        s0, dt0 = arg_avals[0]
        if dt0 not in FLOAT_DTYPES:
            raise ValueError(f"round expects floating dtype, got {dt0}")
        return [(s0, dt0)]

    if isinstance(op, BinaryOp):
        (s0, dt0), (s1, dt1) = arg_avals
        if op.op == "random_fold_in":
            if dt0 != "prng_key" or dt1 not in INT_DTYPES:
                raise ValueError(f"random_fold_in expects (prng_key, integer), got ({dt0}, {dt1})")
            out_shape = _lax_broadcast_shape(s0, s1, "random_fold_in")
            return [(out_shape, "prng_key")]
        if dt0 != dt1 or dt0 == "prng_key":
            raise ValueError(f"{op.op}: mismatched or unsupported operand dtypes ({dt0}, {dt1})")
        out_shape = _lax_broadcast_shape(s0, s1, op.op)
        if op.op in ("eq", "ne", "lt", "le", "gt", "ge"):
            return [(out_shape, "bool")]
        if op.op in ("and", "or", "xor"):
            if dt0 not in BITWISE_DTYPES:
                raise ValueError(f"{op.op} expects bool or integer dtype, got {dt0}")
            return [(out_shape, dt0)]
        if op.op in ("shift_left", "shift_right_logical", "shift_right_arithmetic"):
            if dt0 not in INT_DTYPES:
                raise ValueError(f"{op.op} expects integer dtype, got {dt0}")
            return [(out_shape, dt0)]
        if op.op in ("atan2", "pow", "nextafter") and dt0 not in FLOAT_DTYPES:
            raise ValueError(f"{op.op} expects floating dtype, got {dt0}")
        if op.op in ("add", "sub", "mul", "div", "rem") and dt0 == "bool":
            raise ValueError(f"{op.op} does not accept bool")
        return [(out_shape, dt0)]

    if isinstance(op, ClampOp):
        (s_min, dt_min), (s_x, dt_x), (s_max, dt_max) = arg_avals
        if dt_min != dt_x or dt_max != dt_x or dt_x in ("bool", "prng_key"):
            raise ValueError(f"clamp: invalid dtypes ({dt_min}, {dt_x}, {dt_max})")
        if s_min not in ((), s_x) or s_max not in ((), s_x):
            raise ValueError(f"clamp: min/max shapes {s_min}, {s_max} incompatible with {s_x}")
        return [(s_x, dt_x)]

    if isinstance(op, SelectNOp):
        s_w, dt_w = arg_avals[0]
        cases = arg_avals[1:]
        if dt_w == "bool" and len(cases) != 2:
            raise ValueError(f"select_n with bool predicate requires 2 cases, got {len(cases)}")
        if dt_w not in ("bool", *INT_DTYPES):
            raise ValueError(f"select_n predicate must be bool or integer, got {dt_w}")
        c_shape, c_dtype = cases[0]
        for cs, cd in cases[1:]:
            if cs != c_shape or cd != c_dtype:
                raise ValueError(f"select_n cases must share identical shape and dtype, got {cases}")
        if s_w not in ((), c_shape):
            raise ValueError(f"select_n predicate shape {s_w} incompatible with case shape {c_shape}")
        return [(c_shape, c_dtype)]

    if isinstance(op, IntegerPowOp):
        s0, dt0 = arg_avals[0]
        if dt0 in ("bool", "prng_key"):
            raise ValueError(f"integer_pow does not accept {dt0}")
        if dt0 in INT_DTYPES and op.params.exponent < 0:
            raise ValueError(f"integer_pow negative exponent={op.params.exponent} is invalid for integer dtype {dt0}")
        return [(s0, dt0)]

    if isinstance(op, ConvertElementTypeOp):
        s0, dt0 = arg_avals[0]
        if dt0 == "prng_key":
            raise ValueError("convert_element_type does not accept prng_key")
        return [(s0, op.params.new_dtype)]

    if isinstance(op, BitcastConvertTypeOp):
        s0, dt0 = arg_avals[0]
        if dt0 in ("bool", "prng_key"):
            raise ValueError(f"bitcast_convert_type does not accept {dt0}")
        b_in = DTYPE_BYTE_SIZE[dt0]
        b_out = DTYPE_BYTE_SIZE[op.params.new_dtype]
        if b_in == b_out:
            return [(s0, op.params.new_dtype)]
        if b_in > b_out:
            if b_in % b_out != 0 or len(s0) + 1 > MAX_RANK:
                raise ValueError(f"invalid bitcast from {dt0}{list(s0)} to {op.params.new_dtype}")
            return [((*s0, b_in // b_out), op.params.new_dtype)]
        if not s0 or b_out % b_in != 0 or s0[-1] != b_out // b_in:
            raise ValueError(f"invalid bitcast from {dt0}{list(s0)} to {op.params.new_dtype}")
        return [(s0[:-1], op.params.new_dtype)]

    if isinstance(op, ReduceOp):
        s0, dt0 = arg_avals[0]
        if dt0 == "prng_key":
            raise ValueError(f"{op.op} does not accept prng_key")
        if op.op in ("reduce_and", "reduce_or", "reduce_xor") and dt0 not in BITWISE_DTYPES:
            raise ValueError(f"{op.op} requires bool or integer dtype, got {dt0}")
        if op.op in ("reduce_sum", "reduce_prod") and dt0 == "bool":
            raise ValueError(f"{op.op} does not accept bool")
        _check_unique_axes(op.params.axes, len(s0), op.op)
        if op.op in ("reduce_max", "reduce_min") and any(s0[ax] == 0 for ax in op.params.axes):
            raise ValueError(f"{op.op} cannot reduce over zero-length axis in shape {s0}")
        axis_set = set(op.params.axes)
        out_shape = tuple(d for i, d in enumerate(s0) if i not in axis_set)
        return [(out_shape, dt0)]

    if isinstance(op, ArgExtremaOp):
        s0, dt0 = arg_avals[0]
        if dt0 == "prng_key" or not s0:
            raise ValueError(f"{op.op} requires non-scalar numeric operand")
        ax = op.params.axis
        _check_unique_axes((ax,), len(s0), op.op)
        if s0[ax] < 1:
            raise ValueError(f"{op.op} requires axis size >= 1, got {s0}")
        out_shape = tuple(d for i, d in enumerate(s0) if i != ax)
        return [(out_shape, op.params.index_dtype)]

    if isinstance(op, CumReduceOp):
        s0, dt0 = arg_avals[0]
        if dt0 in ("bool", "prng_key") or not s0:
            raise ValueError(f"{op.op} requires non-scalar numeric operand, got {dt0}{list(s0)}")
        _check_unique_axes((op.params.axis,), len(s0), op.op)
        return [(s0, dt0)]

    if isinstance(op, SortOp):
        if len(op.args) != len(op.out):
            raise ValueError(f"sort: args count {len(op.args)} != out count {len(op.out)}")
        if op.params.num_keys > len(op.args):
            raise ValueError(f"sort: num_keys {op.params.num_keys} > args count {len(op.args)}")
        s0, dt0 = arg_avals[0]
        if not s0 or dt0 == "prng_key":
            raise ValueError(f"sort requires rank >= 1 non-key operand, got {dt0}{list(s0)}")
        _resolve_axis(op.params.axis, len(s0), "sort")
        for si, dti in arg_avals[1:]:
            if si != s0 or dti == "prng_key":
                raise ValueError(f"sort operands must share shape {s0} and non-key dtypes")
        return list(arg_avals)

    if isinstance(op, TopKOp):
        s0, dt0 = arg_avals[0]
        if not s0 or dt0 == "prng_key":
            raise ValueError(f"top_k requires rank >= 1 numeric operand, got {dt0}{list(s0)}")
        ax = _resolve_axis(op.params.axis, len(s0), "top_k")
        if op.params.k > s0[ax]:
            raise ValueError(f"top_k k={op.params.k} exceeds dimension size {s0[ax]} along axis {ax}")
        out_shape = tuple(op.params.k if i == ax else d for i, d in enumerate(s0))
        return [(out_shape, dt0), (out_shape, "i32")]

    if isinstance(op, DotGeneralOp):
        (lhs_s, lhs_dt), (rhs_s, rhs_dt) = arg_avals
        if lhs_dt in ("bool", "prng_key") or rhs_dt in ("bool", "prng_key"):
            raise ValueError(f"dot_general does not accept ({lhs_dt}, {rhs_dt})")
        if (lhs_dt in FLOAT_DTYPES) != (rhs_dt in FLOAT_DTYPES):
            raise ValueError(f"dot_general operand category mismatch ({lhs_dt}, {rhs_dt})")
        p = op.params
        if p.preferred_element_type is None:
            if lhs_dt != rhs_dt:
                raise ValueError(
                    f"dot_general requires matching dtypes or preferred_element_type, got ({lhs_dt}, {rhs_dt})"
                )
        else:
            pref = p.preferred_element_type
            min_width = max(DTYPE_BYTE_SIZE[lhs_dt], DTYPE_BYTE_SIZE[rhs_dt])
            if DTYPE_BYTE_SIZE[pref] < min_width:
                raise ValueError(
                    f"dot_general preferred_element_type {pref!r} is narrower than operands ({lhs_dt}, {rhs_dt})"
                )
            if lhs_dt in FLOAT_DTYPES:
                if pref not in FLOAT_DTYPES:
                    raise ValueError(
                        f"dot_general floating operands ({lhs_dt}, {rhs_dt}) require floating preferred_element_type"
                    )
                if "bf16" in (lhs_dt, rhs_dt) and pref == "f16":
                    raise ValueError("dot_general cannot narrow bf16 exponent range to f16")
            else:
                if pref not in INT_DTYPES:
                    raise ValueError(
                        f"dot_general integer operands ({lhs_dt}, {rhs_dt}) require integer preferred_element_type"
                    )
                has_signed = lhs_dt in SIGNED_INT_DTYPES or rhs_dt in SIGNED_INT_DTYPES
                if has_signed and pref not in SIGNED_INT_DTYPES:
                    raise ValueError(
                        f"dot_general signed operands ({lhs_dt}, {rhs_dt}) require signed preferred_element_type"
                    )
                if not has_signed and pref not in UNSIGNED_INT_DTYPES:
                    raise ValueError(
                        f"dot_general unsigned operands ({lhs_dt}, {rhs_dt}) require unsigned preferred_element_type"
                    )
        _check_unique_axes((*p.lhs_batch_dims, *p.lhs_contracting_dims), len(lhs_s), "dot_general.lhs")
        _check_unique_axes((*p.rhs_batch_dims, *p.rhs_contracting_dims), len(rhs_s), "dot_general.rhs")
        if len(p.lhs_batch_dims) != len(p.rhs_batch_dims):
            raise ValueError("dot_general: batch dims count mismatch")
        if len(p.lhs_contracting_dims) != len(p.rhs_contracting_dims):
            raise ValueError("dot_general: contracting dims count mismatch")
        for lb, rb in zip(p.lhs_batch_dims, p.rhs_batch_dims, strict=True):
            if lhs_s[lb] != rhs_s[rb]:
                raise ValueError(f"dot_general: batch dim mismatch {lhs_s[lb]} vs {rhs_s[rb]}")
        for lc, rc in zip(p.lhs_contracting_dims, p.rhs_contracting_dims, strict=True):
            if lhs_s[lc] != rhs_s[rc]:
                raise ValueError(f"dot_general: contracting dim mismatch {lhs_s[lc]} vs {rhs_s[rc]}")
        batch_shape = tuple(lhs_s[b] for b in p.lhs_batch_dims)
        lhs_skip = set(p.lhs_batch_dims) | set(p.lhs_contracting_dims)
        rhs_skip = set(p.rhs_batch_dims) | set(p.rhs_contracting_dims)
        lhs_free = tuple(d for i, d in enumerate(lhs_s) if i not in lhs_skip)
        rhs_free = tuple(d for i, d in enumerate(rhs_s) if i not in rhs_skip)
        out_shape = (*batch_shape, *lhs_free, *rhs_free)
        if len(out_shape) > MAX_RANK:
            raise ValueError(f"dot_general output rank {len(out_shape)} exceeds {MAX_RANK}")
        out_dt: DType = p.preferred_element_type if p.preferred_element_type is not None else lhs_dt
        return [(out_shape, out_dt)]

    if isinstance(op, EighOp):
        s0, dt0 = arg_avals[0]
        if dt0 not in FLOAT_DTYPES:
            raise ValueError(f"eigh requires floating dtype, got {dt0}")
        if len(s0) < 2 or s0[-2] != s0[-1]:
            raise ValueError(f"eigh requires square matrix [..., N, N], got {s0}")
        if s0[-1] > MAX_SMALL_LINALG_DIM:
            raise ValueError(f"eigh matrix dimension {s0[-1]} exceeds {MAX_SMALL_LINALG_DIM} limit")
        if math.prod(s0[:-2]) > MAX_SMALL_LINALG_BATCH:
            raise ValueError(f"eigh batch size {math.prod(s0[:-2])} exceeds {MAX_SMALL_LINALG_BATCH} limit")
        return [(s0, dt0), (s0[:-1], dt0)]

    if isinstance(op, SvdOp):
        s0, dt0 = arg_avals[0]
        if dt0 not in FLOAT_DTYPES or len(s0) < 2:
            raise ValueError(f"svd requires floating matrix [..., M, N], got {dt0}{list(s0)}")
        m, n = s0[-2], s0[-1]
        if m > MAX_SMALL_LINALG_DIM or n > MAX_SMALL_LINALG_DIM:
            raise ValueError(f"svd matrix dimensions ({m}, {n}) exceed {MAX_SMALL_LINALG_DIM} limit")
        if math.prod(s0[:-2]) > MAX_SMALL_LINALG_BATCH:
            raise ValueError(f"svd batch size {math.prod(s0[:-2])} exceeds {MAX_SMALL_LINALG_BATCH} limit")
        k = min(m, n)
        batch = s0[:-2]
        if not op.params.compute_uv:
            if len(op.out) != 1:
                raise ValueError("svd with compute_uv=False produces 1 output (s,)")
            return [((*batch, k), dt0)]
        if len(op.out) != 3:
            raise ValueError("svd with compute_uv=True produces 3 outputs (s, u, vh)")
        u_shape = (*batch, m, m) if op.params.full_matrices else (*batch, m, k)
        vh_shape = (*batch, n, n) if op.params.full_matrices else (*batch, k, n)
        return [((*batch, k), dt0), (u_shape, dt0), (vh_shape, dt0)]

    if isinstance(op, LuOp):
        s0, dt0 = arg_avals[0]
        if dt0 not in FLOAT_DTYPES or len(s0) < 2:
            raise ValueError(f"lu requires floating matrix [..., M, N], got {dt0}{list(s0)}")
        m, n = s0[-2], s0[-1]
        if m > MAX_SMALL_LINALG_DIM or n > MAX_SMALL_LINALG_DIM:
            raise ValueError(f"lu matrix dimensions ({m}, {n}) exceed {MAX_SMALL_LINALG_DIM} limit")
        if math.prod(s0[:-2]) > MAX_SMALL_LINALG_BATCH:
            raise ValueError(f"lu batch size {math.prod(s0[:-2])} exceeds {MAX_SMALL_LINALG_BATCH} limit")
        k = min(m, n)
        batch = s0[:-2]
        return [(s0, dt0), ((*batch, k), "i32"), ((*batch, m), "i32")]

    if isinstance(op, TriangularSolveOp):
        (sa, dta), (sb, dtb) = arg_avals
        if dta not in FLOAT_DTYPES or dta != dtb or len(sa) < 2 or len(sb) != len(sa):
            raise ValueError(f"triangular_solve: invalid inputs {dta}{list(sa)} and {dtb}{list(sb)}")
        if sa[-2] != sa[-1] or sa[-1] > MAX_SMALL_LINALG_DIM:
            raise ValueError(f"triangular_solve matrix {sa} must be square and <= {MAX_SMALL_LINALG_DIM}")
        if math.prod(sa[:-2]) > MAX_SMALL_LINALG_BATCH:
            raise ValueError(f"triangular_solve batch size {math.prod(sa[:-2])} exceeds {MAX_SMALL_LINALG_BATCH} limit")
        match_dim = sb[-2] if op.params.left_side else sb[-1]
        if sa[:-2] != sb[:-2] or match_dim != sa[-1]:
            raise ValueError(f"triangular_solve shape mismatch between a={sa} and b={sb}")
        return [(sb, dtb)]

    if isinstance(op, ReshapeOp):
        s0, dt0 = arg_avals[0]
        if op.params.dimensions is not None:
            if dt0 == "prng_key":
                raise ValueError("reshape with dimensions permutation is not supported for prng_key")
            if len(op.params.dimensions) != len(s0):
                raise ValueError(f"reshape dimensions {op.params.dimensions} must permute all {len(s0)} axes")
            _check_unique_axes(op.params.dimensions, len(s0), "reshape")
        if math.prod(s0) != math.prod(op.params.new_sizes):
            raise ValueError(f"reshape element count mismatch: {s0} vs {op.params.new_sizes}")
        return [(op.params.new_sizes, dt0)]

    if isinstance(op, BroadcastInDimOp):
        s0, dt0 = arg_avals[0]
        bdims = op.params.broadcast_dimensions
        target = op.params.shape
        if len(bdims) != len(s0):
            raise ValueError(f"broadcast_in_dim: len(broadcast_dimensions)={len(bdims)} != rank {len(s0)}")
        _check_unique_axes(bdims, len(target), "broadcast_in_dim")
        for in_d, out_ax in zip(s0, bdims, strict=True):
            if in_d not in (1, target[out_ax]):
                raise ValueError(f"broadcast_in_dim: cannot broadcast {s0} into {target} via {bdims}")
        return [(target, dt0)]

    if isinstance(op, TransposeOp):
        s0, dt0 = arg_avals[0]
        perm = op.params.permutation
        if len(perm) != len(s0):
            raise ValueError(f"transpose permutation {perm} does not match rank {len(s0)}")
        _check_unique_axes(perm, len(s0), "transpose")
        return [(tuple(s0[p] for p in perm), dt0)]

    if isinstance(op, SqueezeOp):
        s0, dt0 = arg_avals[0]
        dims = op.params.axes
        _check_unique_axes(dims, len(s0), "squeeze")
        for d in dims:
            if s0[d] != 1:
                raise ValueError(f"squeeze axis {d} has size {s0[d]} != 1 in shape {s0}")
        dim_set = set(dims)
        return [(tuple(d for i, d in enumerate(s0) if i not in dim_set), dt0)]

    if isinstance(op, ConcatenateOp):
        s0, dt0 = arg_avals[0]
        ax = op.params.axis
        _check_unique_axes((ax,), len(s0), "concatenate")
        total = s0[ax]
        for si, dti in arg_avals[1:]:
            if dti != dt0 or len(si) != len(s0):
                raise ValueError("concatenate operands must share rank and dtype")
            for i, (a, b) in enumerate(zip(s0, si, strict=True)):
                if i != ax and a != b:
                    raise ValueError(f"concatenate non-concat axis {i} mismatch: {s0} vs {si}")
            total += si[ax]
        out_shape = tuple(total if i == ax else d for i, d in enumerate(s0))
        return [(out_shape, dt0)]

    if isinstance(op, SplitOp):
        s0, dt0 = arg_avals[0]
        ax = op.params.axis
        _check_unique_axes((ax,), len(s0), "split")
        if len(op.params.sizes) != len(op.out):
            raise ValueError(f"split sizes length {len(op.params.sizes)} != out length {len(op.out)}")
        if sum(op.params.sizes) != s0[ax]:
            raise ValueError(f"split sizes {op.params.sizes} do not sum to {s0[ax]}")
        return [(tuple(sz if i == ax else d for i, d in enumerate(s0)), dt0) for sz in op.params.sizes]

    if isinstance(op, StackOp):
        s0, dt0 = arg_avals[0]
        ax = op.params.axis
        if len(s0) + 1 > MAX_RANK or not (0 <= ax <= len(s0)):
            raise ValueError(f"stack axis {ax} invalid for operand shape {s0}")
        for si, dti in arg_avals[1:]:
            if si != s0 or dti != dt0:
                raise ValueError(f"stack operands must share shape {s0} and dtype {dt0}")
        out_shape = (*s0[:ax], len(arg_avals), *s0[ax:])
        return [(out_shape, dt0)]

    if isinstance(op, UnstackOp):
        s0, dt0 = arg_avals[0]
        ax = op.params.axis
        _check_unique_axes((ax,), len(s0), "unstack")
        if s0[ax] != len(op.out):
            raise ValueError(f"unstack axis size {s0[ax]} != out length {len(op.out)}")
        elem_shape = (*s0[:ax], *s0[ax + 1 :])
        return [(elem_shape, dt0) for _ in range(len(op.out))]

    if isinstance(op, TileOp):
        s0, dt0 = arg_avals[0]
        if len(op.params.reps) != len(s0):
            raise ValueError(f"tile reps {op.params.reps} length != rank {len(s0)}")
        return [(tuple(d * r for d, r in zip(s0, op.params.reps, strict=True)), dt0)]

    if isinstance(op, SliceOp):
        s0, dt0 = arg_avals[0]
        starts = op.params.start_indices
        limits = op.params.limit_indices
        strides = op.params.strides if op.params.strides is not None else (1,) * len(s0)
        if not (len(starts) == len(limits) == len(strides) == len(s0)):
            raise ValueError(f"slice indices rank mismatch for shape {s0}")
        out_dims: list[int] = []
        for st, lim, step, dim in zip(starts, limits, strides, s0, strict=True):
            if step < 1 or not (0 <= st <= lim <= dim):
                raise ValueError(f"invalid slice [{st}:{lim}:{step}] for dimension size {dim}")
            out_dims.append((lim - st + step - 1) // step)
        return [(tuple(out_dims), dt0)]

    if isinstance(op, DynamicSliceOp):
        s0, dt0 = arg_avals[0]
        idx_avals = arg_avals[1:]
        sizes = op.params.slice_sizes
        if len(idx_avals) != len(s0) or len(sizes) != len(s0):
            raise ValueError(f"dynamic_slice expects {len(s0)} scalar indices and slice_sizes, got {len(idx_avals)}")
        for ishp, idt in idx_avals:
            if ishp != () or idt not in INT_DTYPES:
                raise ValueError(f"dynamic_slice start index must be 0-D integer, got {idt}{list(ishp)}")
        if len({idt for _, idt in idx_avals}) > 1:
            raise ValueError("dynamic_slice start_indices must all share the same integer dtype")
        for sz, dim in zip(sizes, s0, strict=True):
            if not (0 <= sz <= dim):
                raise ValueError(f"dynamic_slice size {sz} exceeds operand dimension {dim}")
        return [(sizes, dt0)]

    if isinstance(op, DynamicUpdateSliceOp):
        (s0, dt0), (su, dtu) = arg_avals[0], arg_avals[1]
        idx_avals = arg_avals[2:]
        if dtu != dt0 or len(su) != len(s0) or len(idx_avals) != len(s0):
            raise ValueError("dynamic_update_slice rank or dtype mismatch")
        for ishp, idt in idx_avals:
            if ishp != () or idt not in INT_DTYPES:
                raise ValueError(f"dynamic_update_slice index must be 0-D integer, got {idt}{list(ishp)}")
        if len({idt for _, idt in idx_avals}) > 1:
            raise ValueError("dynamic_update_slice start_indices must all share the same integer dtype")
        for u_dim, op_dim in zip(su, s0, strict=True):
            if not (0 <= u_dim <= op_dim):
                raise ValueError(f"dynamic_update_slice update dim {u_dim} exceeds operand dim {op_dim}")
        return [(s0, dt0)]

    if isinstance(op, GatherOp):
        (op_s, op_dt), (idx_s, idx_dt) = arg_avals[0], arg_avals[1]
        if idx_dt not in INT_DTYPES or not idx_s:
            raise ValueError(f"gather start_indices must be rank >= 1 integer tensor, got {idx_dt}{list(idx_s)}")
        p = op.params
        if p.oob_mode == "fill_or_drop" and op_dt == "prng_key":
            raise ValueError("gather with oob_mode='fill_or_drop' does not support prng_key")
        if len(arg_avals) == 3:
            if p.oob_mode != "fill_or_drop":
                raise ValueError("gather fill_value argument requires oob_mode='fill_or_drop'")
            fv_s, fv_dt = arg_avals[2]
            if fv_s != () or fv_dt != op_dt:
                raise ValueError(f"gather fill_value must be 0-D {op_dt}, got {fv_dt}{list(fv_s)}")
        if len(p.slice_sizes) != len(op_s):
            raise ValueError(f"gather slice_sizes {p.slice_sizes} rank != operand rank {len(op_s)}")
        if idx_s[-1] != len(p.start_index_map):
            raise ValueError(f"gather index vector size {idx_s[-1]} != len(start_index_map) {len(p.start_index_map)}")
        _check_unique_axes((*p.collapsed_slice_dims, *p.operand_batching_dims), len(op_s), "gather.collapsed_or_batch")
        _check_unique_axes((*p.start_index_map, *p.operand_batching_dims), len(op_s), "gather.index_map_or_batch")
        _check_unique_axes(p.start_indices_batching_dims, len(idx_s) - 1, "gather.indices_batch")
        if tuple(sorted(p.collapsed_slice_dims)) != p.collapsed_slice_dims:
            raise ValueError(f"gather collapsed_slice_dims must be strictly sorted: {p.collapsed_slice_dims}")
        if tuple(sorted(p.operand_batching_dims)) != p.operand_batching_dims:
            raise ValueError(f"gather operand_batching_dims must be strictly sorted: {p.operand_batching_dims}")
        if len(p.operand_batching_dims) != len(p.start_indices_batching_dims):
            raise ValueError("gather batching dims length mismatch")
        for ob, ib in zip(p.operand_batching_dims, p.start_indices_batching_dims, strict=True):
            if op_s[ob] != idx_s[ib]:
                raise ValueError(
                    f"gather batching dim size mismatch: operand[{ob}]={op_s[ob]} vs indices[{ib}]={idx_s[ib]}"
                )
        for ax in (*p.collapsed_slice_dims, *p.operand_batching_dims):
            if p.slice_sizes[ax] != 1:
                raise ValueError(f"gather collapsed/batched axis {ax} must have slice_size 1, got {p.slice_sizes[ax]}")
        for sz, dim in zip(p.slice_sizes, op_s, strict=True):
            if sz > dim:
                raise ValueError(f"gather slice_size {sz} exceeds operand dim {dim}")
        batch_dims = list(idx_s[:-1])
        window_dims = [
            sz
            for ax, sz in enumerate(p.slice_sizes)
            if ax not in p.collapsed_slice_dims and ax not in p.operand_batching_dims
        ]
        if len(window_dims) != len(p.offset_dims):
            raise ValueError(f"gather offset_dims {p.offset_dims} length != {len(window_dims)}")
        out_rank = len(batch_dims) + len(p.offset_dims)
        if out_rank > MAX_RANK:
            raise ValueError(f"gather output rank {out_rank} exceeds {MAX_RANK}")
        _check_unique_axes(p.offset_dims, out_rank, "gather.offset_dims")
        if tuple(sorted(p.offset_dims)) != p.offset_dims:
            raise ValueError(f"gather offset_dims must be sorted: {p.offset_dims}")
        offset_set = set(p.offset_dims)
        w_it = iter(window_dims)
        b_it = iter(batch_dims)
        out_shape = tuple(next(w_it) if d in offset_set else next(b_it) for d in range(out_rank))
        return [(out_shape, op_dt)]

    if isinstance(op, ScatterOp):
        (op_s, op_dt), (idx_s, idx_dt), (upd_s, upd_dt) = arg_avals
        if op_dt != upd_dt or op_dt == "prng_key":
            raise ValueError(f"{op.op} operand/updates dtype mismatch ({op_dt}, {upd_dt})")
        if op.op in ("scatter_add", "scatter_mul") and op_dt == "bool":
            raise ValueError(f"{op.op} does not accept bool")
        if idx_dt not in INT_DTYPES or not idx_s:
            raise ValueError(f"{op.op} indices must be rank >= 1 integer tensor, got {idx_dt}{list(idx_s)}")
        p = op.params
        if idx_s[-1] != len(p.scatter_dims_to_operand_dims):
            raise ValueError(f"{op.op} index vector size {idx_s[-1]} != {len(p.scatter_dims_to_operand_dims)}")
        _check_unique_axes((*p.inserted_window_dims, *p.operand_batching_dims), len(op_s), f"{op.op}.inserted")
        _check_unique_axes(
            (*p.scatter_dims_to_operand_dims, *p.operand_batching_dims),
            len(op_s),
            f"{op.op}.scatter_dims",
        )
        _check_unique_axes(p.update_window_dims, len(upd_s), f"{op.op}.update_window")
        _check_unique_axes(p.scatter_indices_batching_dims, len(idx_s) - 1, f"{op.op}.indices_batch")
        if tuple(sorted(p.update_window_dims)) != p.update_window_dims:
            raise ValueError(f"{op.op} update_window_dims must be strictly sorted: {p.update_window_dims}")
        if tuple(sorted(p.inserted_window_dims)) != p.inserted_window_dims:
            raise ValueError(f"{op.op} inserted_window_dims must be strictly sorted: {p.inserted_window_dims}")
        if tuple(sorted(p.operand_batching_dims)) != p.operand_batching_dims:
            raise ValueError(f"{op.op} operand_batching_dims must be strictly sorted: {p.operand_batching_dims}")
        if len(p.operand_batching_dims) != len(p.scatter_indices_batching_dims):
            raise ValueError(f"{op.op} batching dims length mismatch")
        for ob, ib in zip(p.operand_batching_dims, p.scatter_indices_batching_dims, strict=True):
            if op_s[ob] != idx_s[ib]:
                raise ValueError(
                    f"{op.op} batching dim size mismatch: operand[{ob}]={op_s[ob]} vs indices[{ib}]={idx_s[ib]}"
                )
        for ax in (*p.inserted_window_dims, *p.scatter_dims_to_operand_dims):
            if op_s[ax] == 0:
                raise ValueError(f"{op.op} indexed/inserted operand axis {ax} cannot have size 0 in {op_s}")
        expected_upd_rank = (len(idx_s) - 1) + len(p.update_window_dims)
        if len(upd_s) != expected_upd_rank:
            raise ValueError(f"{op.op} updates rank {len(upd_s)} != expected {expected_upd_rank}")
        if len(op_s) != len(p.update_window_dims) + len(p.inserted_window_dims) + len(p.operand_batching_dims):
            raise ValueError(f"{op.op} window dimension partition does not match operand rank {len(op_s)}")
        upd_w_set = set(p.update_window_dims)
        upd_non_window = tuple(d for ax, d in enumerate(upd_s) if ax not in upd_w_set)
        if upd_non_window != idx_s[:-1]:
            raise ValueError(
                f"{op.op} updates non-window dims {upd_non_window} != scatter_indices batch dims {idx_s[:-1]}"
            )
        op_non_window = set(p.inserted_window_dims) | set(p.operand_batching_dims)
        op_window_sizes = tuple(d for ax, d in enumerate(op_s) if ax not in op_non_window)
        upd_window_sizes = tuple(upd_s[ax] for ax in p.update_window_dims)
        for uw, ow in zip(upd_window_sizes, op_window_sizes, strict=True):
            if uw > ow:
                raise ValueError(
                    f"{op.op} update window size {uw} exceeds operand window size {ow} "
                    f"({upd_window_sizes} vs {op_window_sizes})"
                )
        return [(op_s, op_dt)]

    if isinstance(op, PadOp):
        (op_s, op_dt), (pv_s, pv_dt) = arg_avals
        if pv_s != () or pv_dt != op_dt or op_dt == "prng_key":
            raise ValueError(f"pad requires scalar padding value matching {op_dt}, got {pv_dt}{list(pv_s)}")
        if len(op.params.padding_config) != len(op_s):
            raise ValueError(f"pad padding_config length {len(op.params.padding_config)} != rank {len(op_s)}")
        out_dims_pad: list[int] = []
        for dim, (lo, hi, interior) in zip(op_s, op.params.padding_config, strict=True):
            new_d = dim + lo + hi + max(dim - 1, 0) * interior
            if new_d < 0:
                raise ValueError(f"pad produces negative dimension size {new_d}")
            out_dims_pad.append(new_d)
        return [(tuple(out_dims_pad), op_dt)]

    if isinstance(op, RevOp):
        s0, dt0 = arg_avals[0]
        _check_unique_axes(op.params.axes, len(s0), "rev")
        return [(s0, dt0)]

    if isinstance(op, IotaOp):
        if not op.params.shape:
            raise ValueError("iota shape must have rank >= 1")
        _check_unique_axes((op.params.axis,), len(op.params.shape), "iota")
        return [(op.params.shape, op.params.dtype)]

    if isinstance(op, RandomSplitOp):
        s0, dt0 = arg_avals[0]
        if dt0 != "prng_key":
            raise ValueError(f"random_split requires prng_key, got {dt0}")
        out_shape = (*s0, *op.params.shape)
        if len(out_shape) > MAX_RANK:
            raise ValueError(f"random_split output rank {len(out_shape)} exceeds {MAX_RANK}")
        return [(out_shape, "prng_key")]

    if isinstance(op, RandomBitsOp):
        s0, dt0 = arg_avals[0]
        if dt0 != "prng_key":
            raise ValueError(f"random_bits requires prng_key, got {dt0}")
        out_shape = (*s0, *op.params.shape)
        if len(out_shape) > MAX_RANK:
            raise ValueError(f"random_bits output rank {len(out_shape)} exceeds {MAX_RANK}")
        bits_dt = cast(DType, {8: "u8", 16: "u16", 32: "u32"}[op.params.bit_width])
        return [(out_shape, bits_dt)]

    if isinstance(op, ErrorIfOp):
        (pred_s, pred_dt), val_avals = arg_avals[0], arg_avals[1:]
        if pred_s != () or pred_dt != "bool":
            raise ValueError(f"error_if args[0] (predicate) must be 0-D bool, got {pred_dt}{list(pred_s)}")
        if any(dt == "prng_key" for _, dt in val_avals):
            raise ValueError("error_if value args cannot have dtype prng_key")
        if len(op.out) != len(val_avals):
            raise ValueError(f"error_if out count {len(op.out)} != value args count {len(val_avals)}")
        return list(val_avals)

    if isinstance(op, CondOp):
        (pred_s, pred_dt), operands = arg_avals[0], arg_avals[1:]
        if pred_s != () or pred_dt not in ("bool", "i32", "u32"):
            raise ValueError(f"cond index/predicate must be 0-D bool/i32/u32, got {pred_dt}{list(pred_s)}")
        if pred_dt == "bool" and len(op.params.branches) != 2:
            raise ValueError("cond with bool predicate must have exactly 2 branches")
        ref_outs: list[AbstractVal] | None = None
        for idx, branch in enumerate(op.params.branches):
            b_ins = [(sp.shape, sp.dtype) for sp in branch.inputs]
            if b_ins != operands:
                raise ValueError(f"cond branch {idx} inputs {b_ins} != operands {operands}")
            b_outs = branch.output_avals()
            if ref_outs is None:
                ref_outs = b_outs
            elif b_outs != ref_outs:
                raise ValueError(f"cond branch {idx} outputs {b_outs} != branch 0 outputs {ref_outs}")
        assert ref_outs is not None
        if len(ref_outs) != len(op.out):
            raise ValueError(f"cond output count {len(op.out)} != branch output count {len(ref_outs)}")
        return ref_outs

    if isinstance(op, ScanOp):
        p = op.params
        nc, nk = p.num_consts, p.num_carry
        if nc + nk > len(arg_avals):
            raise ValueError(f"scan num_consts ({nc}) + num_carry ({nk}) exceeds args count {len(arg_avals)}")
        const_avals = arg_avals[:nc]
        carry_avals = arg_avals[nc : nc + nk]
        xs_avals = arg_avals[nc + nk :]
        for xs_s, _ in xs_avals:
            if not xs_s or xs_s[0] != p.length:
                raise ValueError(f"scan xs shape {xs_s} must have leading dimension length={p.length}")
        expected_body_in = [*const_avals, *carry_avals, *((s[1:], dt) for s, dt in xs_avals)]
        actual_body_in = [(sp.shape, sp.dtype) for sp in p.body.inputs]
        if actual_body_in != expected_body_in:
            raise ValueError(f"scan body inputs {actual_body_in} != expected {expected_body_in}")
        body_outs = p.body.output_avals()
        if len(body_outs) < nk:
            raise ValueError(f"scan body outputs {len(body_outs)} < num_carry {nk}")
        if body_outs[:nk] != carry_avals:
            raise ValueError(f"scan carry output mismatch: {body_outs[:nk]} != {carry_avals}")
        ys_avals: list[AbstractVal] = []
        for y_s, y_dt in body_outs[nk:]:
            if len(y_s) + 1 > MAX_RANK:
                raise ValueError(f"scan ys rank exceeds {MAX_RANK}")
            ys_avals.append(((p.length, *y_s), y_dt))
        total_outs = [*carry_avals, *ys_avals]
        if len(total_outs) != len(op.out):
            raise ValueError(f"scan out count {len(op.out)} != {len(total_outs)}")
        return total_outs

    if isinstance(op, RematOp):
        body_in = [(sp.shape, sp.dtype) for sp in op.params.body.inputs]
        if body_in != arg_avals:
            raise ValueError(f"remat body inputs {body_in} != args {arg_avals}")
        body_outs = op.params.body.output_avals()
        if len(body_outs) != len(op.out):
            raise ValueError(f"remat out count {len(op.out)} != {len(body_outs)}")
        return body_outs

    if isinstance(op, CustomJvpOp):
        p = op.params
        if p.num_consts > len(arg_avals):
            raise ValueError(f"custom_jvp num_consts {p.num_consts} > args count {len(arg_avals)}")
        primal_in = [(sp.shape, sp.dtype) for sp in p.primal.inputs]
        if primal_in != arg_avals:
            raise ValueError(f"custom_jvp primal inputs {primal_in} != args {arg_avals}")
        primal_outs = p.primal.output_avals()
        if len(primal_outs) != len(op.out):
            raise ValueError(f"custom_jvp out count {len(op.out)} != {len(primal_outs)}")
        diff_in = [(s, dt) for s, dt in arg_avals[p.num_consts :] if dt in FLOAT_DTYPES]
        diff_out = [(s, dt) for s, dt in primal_outs if dt in FLOAT_DTYPES]
        jvp_in = [(sp.shape, sp.dtype) for sp in p.jvp.inputs]
        expected_jvp_in = [*arg_avals, *diff_in]
        if jvp_in != expected_jvp_in:
            raise ValueError(f"custom_jvp jvp inputs {jvp_in} != expected {expected_jvp_in}")
        jvp_outs = p.jvp.output_avals()
        expected_jvp_outs = [*primal_outs, *diff_out]
        if jvp_outs != expected_jvp_outs:
            raise ValueError(f"custom_jvp jvp outputs {jvp_outs} != expected {expected_jvp_outs}")
        return primal_outs

    if isinstance(op, CustomVjpOp):
        p = op.params
        if p.num_consts > len(arg_avals):
            raise ValueError(f"custom_vjp num_consts {p.num_consts} > args count {len(arg_avals)}")
        primal_in = [(sp.shape, sp.dtype) for sp in p.primal.inputs]
        fwd_in = [(sp.shape, sp.dtype) for sp in p.fwd.inputs]
        if primal_in != arg_avals or fwd_in != arg_avals:
            raise ValueError("custom_vjp primal and fwd inputs must match args")
        primal_outs = p.primal.output_avals()
        if len(primal_outs) != len(op.out):
            raise ValueError(f"custom_vjp out count {len(op.out)} != {len(primal_outs)}")
        fwd_outs = p.fwd.output_avals()
        n_out = len(primal_outs)
        if len(fwd_outs) < n_out or fwd_outs[:n_out] != primal_outs:
            raise ValueError("custom_vjp fwd outputs must start with primal outputs followed by residuals")
        res_avals = fwd_outs[n_out:]
        diff_out = [(s, dt) for s, dt in primal_outs if dt in FLOAT_DTYPES]
        diff_in = [(s, dt) for s, dt in arg_avals[p.num_consts :] if dt in FLOAT_DTYPES]
        bwd_in = [(sp.shape, sp.dtype) for sp in p.bwd.inputs]
        if bwd_in != [*res_avals, *diff_out]:
            raise ValueError(f"custom_vjp bwd inputs {bwd_in} != expected {[*res_avals, *diff_out]}")
        bwd_outs = p.bwd.output_avals()
        if bwd_outs != diff_in:
            raise ValueError(f"custom_vjp bwd outputs {bwd_outs} != expected {diff_in}")
        return primal_outs

    raise ValueError(f"unsupported tensor op type {type(op).__name__}")


def _check_aval_bounds(shape: tuple[int, ...], dt: DType, label: str) -> None:
    if len(shape) > MAX_RANK:
        raise ValueError(f"{label}: rank {len(shape)} exceeds {MAX_RANK}")
    for dim in shape:
        if not (0 <= dim <= MAX_DIM_SIZE):
            raise ValueError(f"{label}: dimension {dim} exceeds [0, {MAX_DIM_SIZE}]")
    nbytes = math.prod(shape) * DTYPE_BYTE_SIZE[dt]
    if nbytes > MAX_TENSOR_BYTES:
        raise ValueError(f"{label}: tensor size {nbytes} bytes exceeds {MAX_TENSOR_BYTES} byte limit")
