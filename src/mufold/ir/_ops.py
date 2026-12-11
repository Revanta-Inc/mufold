"""Tagged-union ``TensorOp`` and parameter models for ``FunctionSkeleton``."""

from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from ._types import (
    MAX_RANK,
    Axes,
    Axis,
    Count,
    DimSize,
    IndexDType,
    IndexList,
    NumericDType,
    OobMode,
    PadWidth,
    PrecisionLevel,
    RoundingMode,
    ScalarDType,
    Shape,
    SignedAxis,
    VarId,
    VarList,
    VarPair,
    VarSingle,
    VarTriple,
    _IRModel,
    _strip_null_default,
    _TupleCoerce,
)

if TYPE_CHECKING:
    from .schema import FunctionSkeleton


class NoParams(_IRModel):
    pass


type UnaryOpName = Literal[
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
]

type BinaryOpName = Literal[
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
]

type ReduceOpName = Literal[
    "reduce_sum",
    "reduce_max",
    "reduce_min",
    "reduce_prod",
    "reduce_and",
    "reduce_or",
    "reduce_xor",
]

type ScatterOpName = Literal["scatter_set", "scatter_add", "scatter_max", "scatter_min", "scatter_mul"]


class UnaryOp(_IRModel):
    op: UnaryOpName
    args: VarSingle
    params: NoParams = Field(default_factory=NoParams)
    out: VarSingle


class RoundParams(_IRModel):
    mode: RoundingMode = "to_nearest_even"


class RoundOp(_IRModel):
    op: Literal["round"] = "round"
    args: VarSingle
    params: RoundParams = Field(default_factory=RoundParams)
    out: VarSingle


class BinaryOp(_IRModel):
    op: BinaryOpName
    args: VarPair
    params: NoParams = Field(default_factory=NoParams)
    out: VarSingle


class ClampOp(_IRModel):
    op: Literal["clamp"] = "clamp"
    args: VarTriple
    params: NoParams = Field(default_factory=NoParams)
    out: VarSingle


class SelectNOp(_IRModel):
    op: Literal["select_n"] = "select_n"
    args: Annotated[tuple[VarId, ...], Field(min_length=2, max_length=65), _TupleCoerce]
    params: NoParams = Field(default_factory=NoParams)
    out: VarSingle


class IntegerPowParams(_IRModel):
    exponent: Annotated[int, Field(ge=-1024, le=1024)]


class IntegerPowOp(_IRModel):
    op: Literal["integer_pow"] = "integer_pow"
    args: VarSingle
    params: IntegerPowParams
    out: VarSingle


class CastParams(_IRModel):
    new_dtype: ScalarDType


class ConvertElementTypeOp(_IRModel):
    op: Literal["convert_element_type"] = "convert_element_type"
    args: VarSingle
    params: CastParams
    out: VarSingle


class BitcastParams(_IRModel):
    new_dtype: NumericDType


class BitcastConvertTypeOp(_IRModel):
    op: Literal["bitcast_convert_type"] = "bitcast_convert_type"
    args: VarSingle
    params: BitcastParams
    out: VarSingle


class ReduceParams(_IRModel):
    axes: Axes


class ReduceOp(_IRModel):
    op: ReduceOpName
    args: VarSingle
    params: ReduceParams
    out: VarSingle


class ArgExtremaParams(_IRModel):
    axis: Axis
    index_dtype: IndexDType = "i32"


class ArgExtremaOp(_IRModel):
    op: Literal["argmax", "argmin"]
    args: VarSingle
    params: ArgExtremaParams
    out: VarSingle


class CumReduceParams(_IRModel):
    axis: Axis
    reverse: bool = False


class CumReduceOp(_IRModel):
    op: Literal["cumsum", "cumprod"]
    args: VarSingle
    params: CumReduceParams
    out: VarSingle


class SortParams(_IRModel):
    axis: SignedAxis = -1
    is_stable: bool = True
    num_keys: Annotated[int, Field(ge=1, le=16)] = 1


class SortOp(_IRModel):
    op: Literal["sort"] = "sort"
    args: Annotated[tuple[VarId, ...], Field(min_length=1, max_length=16), _TupleCoerce]
    params: SortParams = Field(default_factory=SortParams)
    out: Annotated[tuple[VarId, ...], Field(min_length=1, max_length=16), _TupleCoerce]


class TopKParams(_IRModel):
    k: DimSize
    axis: SignedAxis = -1
    is_stable: bool = True


class TopKOp(_IRModel):
    op: Literal["top_k"] = "top_k"
    args: VarSingle
    params: TopKParams
    out: VarPair


type PrecisionPair = Annotated[tuple[PrecisionLevel, PrecisionLevel], Field(min_length=2, max_length=2), _TupleCoerce]


class DotGeneralParams(_IRModel):
    lhs_contracting_dims: Axes
    rhs_contracting_dims: Axes
    lhs_batch_dims: Axes = ()
    rhs_batch_dims: Axes = ()
    precision: PrecisionLevel | PrecisionPair | SkipJsonSchema[None] = Field(
        default=None, json_schema_extra=_strip_null_default
    )
    preferred_element_type: NumericDType | SkipJsonSchema[None] = Field(
        default=None, json_schema_extra=_strip_null_default
    )


class DotGeneralOp(_IRModel):
    op: Literal["dot_general"] = "dot_general"
    args: VarPair
    params: DotGeneralParams
    out: VarSingle


class EighParams(_IRModel):
    lower: bool = True
    sort_eigenvalues: bool = True


class EighOp(_IRModel):
    op: Literal["eigh"] = "eigh"
    args: VarSingle
    params: EighParams = Field(default_factory=EighParams)
    out: VarPair


class SvdParams(_IRModel):
    full_matrices: bool = True
    compute_uv: bool = True


class SvdOp(_IRModel):
    op: Literal["svd"] = "svd"
    args: VarSingle
    params: SvdParams = Field(default_factory=SvdParams)
    out: Annotated[tuple[VarId, ...], Field(min_length=1, max_length=3), _TupleCoerce]


class LuOp(_IRModel):
    op: Literal["lu"] = "lu"
    args: VarSingle
    params: NoParams = Field(default_factory=NoParams)
    out: VarTriple


class TriangularSolveParams(_IRModel):
    left_side: bool = True
    lower: bool = False
    transpose_a: bool = False
    conjugate_a: bool = False
    unit_diagonal: bool = False


class TriangularSolveOp(_IRModel):
    op: Literal["triangular_solve"] = "triangular_solve"
    args: VarPair
    params: TriangularSolveParams = Field(default_factory=TriangularSolveParams)
    out: VarSingle


class ReshapeParams(_IRModel):
    new_sizes: Shape
    dimensions: Axes | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)


class ReshapeOp(_IRModel):
    op: Literal["reshape"] = "reshape"
    args: VarSingle
    params: ReshapeParams
    out: VarSingle


class BroadcastInDimParams(_IRModel):
    shape: Shape
    broadcast_dimensions: Axes


class BroadcastInDimOp(_IRModel):
    op: Literal["broadcast_in_dim"] = "broadcast_in_dim"
    args: VarSingle
    params: BroadcastInDimParams
    out: VarSingle


class TransposeParams(_IRModel):
    permutation: Axes


class TransposeOp(_IRModel):
    op: Literal["transpose"] = "transpose"
    args: VarSingle
    params: TransposeParams
    out: VarSingle


class SqueezeParams(_IRModel):
    axes: Axes


class SqueezeOp(_IRModel):
    op: Literal["squeeze"] = "squeeze"
    args: VarSingle
    params: SqueezeParams
    out: VarSingle


class ConcatenateParams(_IRModel):
    axis: Axis


class ConcatenateOp(_IRModel):
    op: Literal["concatenate"] = "concatenate"
    args: Annotated[tuple[VarId, ...], Field(min_length=1, max_length=256), _TupleCoerce]
    params: ConcatenateParams
    out: VarSingle


class SplitParams(_IRModel):
    sizes: Annotated[tuple[DimSize, ...], Field(min_length=1, max_length=256), _TupleCoerce]
    axis: Axis


class SplitOp(_IRModel):
    op: Literal["split"] = "split"
    args: VarSingle
    params: SplitParams
    out: Annotated[tuple[VarId, ...], Field(min_length=1, max_length=256), _TupleCoerce]


class StackParams(_IRModel):
    axis: Axis


class StackOp(_IRModel):
    op: Literal["stack"] = "stack"
    args: Annotated[tuple[VarId, ...], Field(min_length=1, max_length=256), _TupleCoerce]
    params: StackParams
    out: VarSingle


class UnstackParams(_IRModel):
    axis: Axis


class UnstackOp(_IRModel):
    op: Literal["unstack"] = "unstack"
    args: VarSingle
    params: UnstackParams
    out: Annotated[tuple[VarId, ...], Field(min_length=1, max_length=256), _TupleCoerce]


class TileParams(_IRModel):
    reps: IndexList


class TileOp(_IRModel):
    op: Literal["tile"] = "tile"
    args: VarSingle
    params: TileParams
    out: VarSingle


class SliceParams(_IRModel):
    start_indices: IndexList
    limit_indices: IndexList
    strides: IndexList | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)


class SliceOp(_IRModel):
    op: Literal["slice"] = "slice"
    args: VarSingle
    params: SliceParams
    out: VarSingle


class DynamicSliceParams(_IRModel):
    slice_sizes: Shape


class DynamicSliceOp(_IRModel):
    op: Literal["dynamic_slice"] = "dynamic_slice"
    args: Annotated[tuple[VarId, ...], Field(min_length=1, max_length=MAX_RANK + 1), _TupleCoerce]
    params: DynamicSliceParams
    out: VarSingle


class DynamicUpdateSliceOp(_IRModel):
    op: Literal["dynamic_update_slice"] = "dynamic_update_slice"
    args: Annotated[tuple[VarId, ...], Field(min_length=2, max_length=MAX_RANK + 2), _TupleCoerce]
    params: NoParams = Field(default_factory=NoParams)
    out: VarSingle


class GatherParams(_IRModel):
    offset_dims: Axes
    collapsed_slice_dims: Axes
    start_index_map: Axes
    operand_batching_dims: Axes = ()
    start_indices_batching_dims: Axes = ()
    slice_sizes: Shape
    oob_mode: OobMode = "clip"


class GatherOp(_IRModel):
    op: Literal["gather"] = "gather"
    args: Annotated[tuple[VarId, ...], Field(min_length=2, max_length=3), _TupleCoerce]
    params: GatherParams
    out: VarSingle


class ScatterParams(_IRModel):
    update_window_dims: Axes
    inserted_window_dims: Axes
    scatter_dims_to_operand_dims: Axes
    operand_batching_dims: Axes = ()
    scatter_indices_batching_dims: Axes = ()
    oob_mode: OobMode = "clip"


class ScatterOp(_IRModel):
    op: ScatterOpName
    args: VarTriple
    params: ScatterParams
    out: VarSingle


type AxisPadding = Annotated[tuple[PadWidth, PadWidth, DimSize], Field(min_length=3, max_length=3), _TupleCoerce]


class PadParams(_IRModel):
    padding_config: Annotated[tuple[AxisPadding, ...], Field(max_length=MAX_RANK), _TupleCoerce]


class PadOp(_IRModel):
    op: Literal["pad"] = "pad"
    args: VarPair
    params: PadParams
    out: VarSingle


class RevParams(_IRModel):
    axes: Axes


class RevOp(_IRModel):
    op: Literal["rev"] = "rev"
    args: VarSingle
    params: RevParams
    out: VarSingle


class IotaParams(_IRModel):
    dtype: NumericDType
    shape: Shape
    axis: Axis


class IotaOp(_IRModel):
    op: Literal["iota"] = "iota"
    args: Annotated[tuple[VarId, ...], Field(max_length=0), _TupleCoerce] = ()
    params: IotaParams
    out: VarSingle


class RandomSplitParams(_IRModel):
    shape: Shape


class RandomSplitOp(_IRModel):
    op: Literal["random_split"] = "random_split"
    args: VarSingle
    params: RandomSplitParams
    out: VarSingle


class RandomBitsParams(_IRModel):
    bit_width: Literal[8, 16, 32] = 32
    shape: Shape


class RandomBitsOp(_IRModel):
    op: Literal["random_bits"] = "random_bits"
    args: VarSingle
    params: RandomBitsParams
    out: VarSingle


class ErrorIfParams(_IRModel):
    message: Annotated[str, Field(max_length=512)]


class ErrorIfOp(_IRModel):
    op: Literal["error_if"] = "error_if"
    args: Annotated[tuple[VarId, ...], Field(min_length=2), _TupleCoerce]
    params: ErrorIfParams
    out: Annotated[tuple[VarId, ...], Field(min_length=1), _TupleCoerce]


class CondParams(_IRModel):
    branches: Annotated[tuple["FunctionSkeleton", ...], Field(min_length=2, max_length=16), _TupleCoerce]


class CondOp(_IRModel):
    op: Literal["cond"] = "cond"
    args: Annotated[tuple[VarId, ...], Field(min_length=1), _TupleCoerce]
    params: CondParams
    out: VarList


class ScanParams(_IRModel):
    body: "FunctionSkeleton"
    length: DimSize
    num_consts: Count = 0
    num_carry: Count
    reverse: bool = False
    unroll: Annotated[int, Field(ge=1, le=64)] = 1


class ScanOp(_IRModel):
    op: Literal["scan"] = "scan"
    args: VarList
    params: ScanParams
    out: VarList


class RematParams(_IRModel):
    body: "FunctionSkeleton"
    prevent_cse: bool = True


class RematOp(_IRModel):
    op: Literal["remat"] = "remat"
    args: VarList
    params: RematParams
    out: VarList


class CustomJvpParams(_IRModel):
    primal: "FunctionSkeleton"
    jvp: "FunctionSkeleton"
    num_consts: Count = 0


class CustomJvpOp(_IRModel):
    op: Literal["custom_jvp"] = "custom_jvp"
    args: VarList
    params: CustomJvpParams
    out: VarList


class CustomVjpParams(_IRModel):
    primal: "FunctionSkeleton"
    fwd: "FunctionSkeleton"
    bwd: "FunctionSkeleton"
    num_consts: Count = 0


class CustomVjpOp(_IRModel):
    op: Literal["custom_vjp"] = "custom_vjp"
    args: VarList
    params: CustomVjpParams
    out: VarList


type TensorOp = Annotated[
    UnaryOp
    | RoundOp
    | BinaryOp
    | ClampOp
    | SelectNOp
    | IntegerPowOp
    | ConvertElementTypeOp
    | BitcastConvertTypeOp
    | ReduceOp
    | ArgExtremaOp
    | CumReduceOp
    | SortOp
    | TopKOp
    | DotGeneralOp
    | EighOp
    | SvdOp
    | LuOp
    | TriangularSolveOp
    | ReshapeOp
    | BroadcastInDimOp
    | TransposeOp
    | SqueezeOp
    | ConcatenateOp
    | SplitOp
    | StackOp
    | UnstackOp
    | TileOp
    | SliceOp
    | DynamicSliceOp
    | DynamicUpdateSliceOp
    | GatherOp
    | ScatterOp
    | PadOp
    | RevOp
    | IotaOp
    | RandomSplitOp
    | RandomBitsOp
    | ErrorIfOp
    | CondOp
    | ScanOp
    | RematOp
    | CustomJvpOp
    | CustomVjpOp,
    Field(discriminator="op"),
]
