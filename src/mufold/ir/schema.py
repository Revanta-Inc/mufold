"""Strict, frozen Pydantic v2 wire schemas and structural validators for ``FunctionIR`` and ``DagIR``."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import ConfigDict, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from ._infer import _check_aval_bounds, _infer_op_outputs, _sub_skeleton_depth
from ._ops import (
    ArgExtremaOp,
    ArgExtremaParams,
    AxisPadding,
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
    CondOp,
    CondParams,
    ConvertElementTypeOp,
    CumReduceOp,
    CumReduceParams,
    CustomJvpOp,
    CustomJvpParams,
    CustomVjpOp,
    CustomVjpParams,
    DotGeneralOp,
    DotGeneralParams,
    DynamicSliceOp,
    DynamicSliceParams,
    DynamicUpdateSliceOp,
    EighOp,
    EighParams,
    ErrorIfOp,
    ErrorIfParams,
    GatherOp,
    GatherParams,
    IntegerPowOp,
    IntegerPowParams,
    IotaOp,
    IotaParams,
    LuOp,
    NoParams,
    PadOp,
    PadParams,
    PrecisionPair,
    RandomBitsOp,
    RandomBitsParams,
    RandomSplitOp,
    RandomSplitParams,
    ReduceOp,
    ReduceOpName,
    ReduceParams,
    RematOp,
    RematParams,
    ReshapeOp,
    ReshapeParams,
    RevOp,
    RevParams,
    RoundOp,
    RoundParams,
    ScanOp,
    ScanParams,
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
from ._types import (
    _FN_ID_RE,
    _STAGE_CALL_PARAMS_SCHEMA_EXTRA,
    _STAGE_PARAM_KEY_RE,
    BITWISE_DTYPES,
    DTYPE_BYTE_SIZE,
    FLOAT_DTYPES,
    FLOAT_MAX_FINITE,
    INT_BOUNDS,
    INT_DTYPES,
    IR_VERSION,
    MAX_CONST_ELEMENTS,
    MAX_DIM_SIZE,
    MAX_JSON_DEPTH,
    MAX_OPS_PER_SKELETON,
    MAX_RANK,
    MAX_SMALL_LINALG_BATCH,
    MAX_SMALL_LINALG_DIM,
    MAX_SUB_IR_DEPTH,
    MAX_TENSOR_BYTES,
    MAX_TREE_DEPTH,
    MAX_WIRE_BYTES,
    SIGNED_INT_DTYPES,
    UNSIGNED_INT_DTYPES,
    AbstractVal,
    Axes,
    Axis,
    BindingName,
    BytesConst,
    ConstValue,
    ConstValueMap,
    Count,
    DimSize,
    DType,
    FnId,
    FnName,
    HandleId,
    HandleList,
    HandleMap,
    IndexDType,
    IndexList,
    MapAxes,
    NonFiniteConst,
    NumericDType,
    OobMode,
    PadWidth,
    PortBindingMap,
    PortName,
    PrecisionLevel,
    RoundingMode,
    ScalarConst,
    ScalarDType,
    Shape,
    SignedAxis,
    StageName,
    TensorSpec,
    TensorSpecList,
    TreeDict,
    TreeLeaf,
    TreeList,
    TreeNode,
    TreeNodeList,
    TreeNone,
    TreeTuple,
    VarId,
    VarList,
    VarMap,
    VarPair,
    VarSingle,
    VarTriple,
    _IRModel,
    _normalize_stage_param,
    _strip_null_default,
    _TupleCoerce,
    _validate_tree_indices,
    make_fn_id,
    sanitize_fn_name,
    validate_const_value,
)


class FunctionSkeleton(_IRModel):
    inputs: TensorSpecList = ()
    consts: TensorSpecList = ()
    ops: Annotated[tuple[TensorOp, ...], Field(max_length=MAX_OPS_PER_SKELETON), _TupleCoerce] = ()
    outputs: VarList = ()

    @model_validator(mode="after")
    def _validate_skeleton(self) -> Self:
        if _sub_skeleton_depth(self) > MAX_SUB_IR_DEPTH:
            raise ValueError(f"sub-IR nesting depth exceeds {MAX_SUB_IR_DEPTH}")
        self._build_env()
        self.all_const_specs()
        return self

    def _build_env(self) -> dict[str, AbstractVal]:
        env: dict[str, AbstractVal] = {}
        for spec in self.inputs:
            if spec.name in env:
                raise ValueError(f"duplicate input variable {spec.name!r}")
            _check_aval_bounds(spec.shape, spec.dtype, f"input {spec.name!r}")
            env[spec.name] = (spec.shape, spec.dtype)
        for spec in self.consts:
            if spec.name in env:
                raise ValueError(f"duplicate const variable {spec.name!r}")
            if spec.numel > MAX_CONST_ELEMENTS:
                raise ValueError(f"const {spec.name!r} has {spec.numel} elements > {MAX_CONST_ELEMENTS}")
            _check_aval_bounds(spec.shape, spec.dtype, f"const {spec.name!r}")
            env[spec.name] = (spec.shape, spec.dtype)
        for op in self.ops:
            inferred = _infer_op_outputs(op, env)
            if len(inferred) != len(op.out):
                raise ValueError(f"op {op.op!r} produced {len(inferred)} outputs for {len(op.out)} binders")
            for out_var, aval in zip(op.out, inferred, strict=True):
                if out_var in env:
                    raise ValueError(f"SSA violation: variable {out_var!r} defined more than once")
                _check_aval_bounds(aval[0], aval[1], f"{op.op} output {out_var!r}")
                env[out_var] = aval
        for out_var in self.outputs:
            if out_var not in env:
                raise ValueError(f"skeleton output {out_var!r} is not defined")
        return env

    def output_avals(self) -> list[AbstractVal]:
        env = self._build_env()
        return [env[v] for v in self.outputs]

    def all_const_specs(self) -> dict[str, TensorSpec]:
        specs: dict[str, TensorSpec] = {}

        def collect(skel: FunctionSkeleton) -> None:
            for sp in skel.consts:
                prev = specs.get(sp.name)
                if prev is not None and (prev.shape != sp.shape or prev.dtype != sp.dtype):
                    raise ValueError(f"conflicting TensorSpec for constant {sp.name!r}: {prev} vs {sp}")
                specs[sp.name] = sp
            for op in skel.ops:
                if isinstance(op, CondOp):
                    for branch in op.params.branches:
                        collect(branch)
                elif isinstance(op, (ScanOp, RematOp)):
                    collect(op.params.body)
                elif isinstance(op, CustomJvpOp):
                    collect(op.params.primal)
                    collect(op.params.jvp)
                elif isinstance(op, CustomVjpOp):
                    collect(op.params.primal)
                    collect(op.params.fwd)
                    collect(op.params.bwd)

        collect(self)
        return specs

    def digest(self) -> str:
        """Canonical SHA-256 hex digest of this structural skeleton."""
        canonical = json.dumps(self.document(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


class FunctionIR(_IRModel):
    ir_version: Literal[1] = IR_VERSION
    name: FnName = "fn"
    skeleton: FunctionSkeleton
    const_values: ConstValueMap = Field(
        default_factory=dict,
        description="Constant tensor payloads keyed by skeleton const name (const_var -> ConstValue).",
    )
    in_tree: TreeNode | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)
    out_tree: TreeNode | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)

    @model_validator(mode="after")
    def _validate_function_ir(self) -> Self:
        const_specs = self.skeleton.all_const_specs()
        missing = set(const_specs) - set(self.const_values)
        extra = set(self.const_values) - set(const_specs)
        if missing:
            raise ValueError(f"missing const_values for declared skeleton constants: {sorted(missing)}")
        if extra:
            raise ValueError(f"unexpected const_values not declared in skeleton: {sorted(extra)}")
        for cname, cspec in const_specs.items():
            validate_const_value(cspec, self.const_values[cname])
        if self.in_tree is not None:
            seen_in: set[int] = set()
            _validate_tree_indices(self.in_tree, len(self.skeleton.inputs), seen_in)
            if len(seen_in) != len(self.skeleton.inputs):
                raise ValueError("in_tree does not cover all skeleton inputs")
        if self.out_tree is not None:
            seen_out: set[int] = set()
            _validate_tree_indices(self.out_tree, len(self.skeleton.outputs), seen_out)
        return self


type FunctionMap = dict[FnName, FunctionIR]


class StageCallParams(_IRModel):
    model_config = ConfigDict(
        extra="allow",
        frozen=True,
        strict=True,
        json_schema_extra=_STAGE_CALL_PARAMS_SCHEMA_EXTRA,
    )
    fast_inference: bool | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)

    @model_validator(mode="before")
    @classmethod
    def _normalize_extras(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if len(data) > 64:
            raise ValueError(f"stage params count {len(data)} exceeds 64")
        out: dict[str, Any] = {}
        for k, v in data.items():
            if k == "fast_inference":
                if v is None:
                    raise ValueError("stage param 'fast_inference' cannot be None")
                out[k] = v
            else:
                if not isinstance(k, str) or not _STAGE_PARAM_KEY_RE.fullmatch(k):
                    raise ValueError(f"invalid stage param name {k!r}")
                out[k] = _normalize_stage_param(v)
        return out


class CallFnOp(_IRModel):
    op: Literal["call_fn"] = "call_fn"
    fn: FnId | FnName | FunctionIR
    const_values: ConstValueMap | SkipJsonSchema[None] = Field(
        default=None,
        description="Optional constant overrides (const_var -> ConstValue).",
        json_schema_extra=_strip_null_default,
    )
    args: VarList = ()
    out: VarList = ()


class CallStageOp(_IRModel):
    op: Literal["call_stage"] = "call_stage"
    binding: BindingName | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)
    stage: StageName
    args: PortBindingMap = Field(
        default_factory=dict,
        description="Stage input port bindings (port_name -> arg_var).",
    )
    params: StageCallParams = Field(default_factory=StageCallParams)
    out: PortBindingMap = Field(
        description="Stage output port bindings (port_name -> out_var).",
        json_schema_extra={"minProperties": 1},
    )

    @model_validator(mode="after")
    def _check_out_ports(self) -> Self:
        if not self.out:
            raise ValueError("call_stage 'out' must bind at least one output port")
        return self


class TrackBest(_IRModel):
    var: VarId
    mode: Literal["min", "max"] = "min"


class LoopOp(_IRModel):
    op: Literal["loop"] = "loop"
    max_iters: Annotated[int, Field(ge=1, le=10_000)]
    carry: VarMap = Field(
        description="Initial loop carry bindings (loop_carry_var -> outer_init_var).",
        json_schema_extra={"minProperties": 1},
    )
    carry_next: VarMap = Field(
        description="Next-iteration carry bindings produced in body (loop_carry_var -> body_var).",
        json_schema_extra={"minProperties": 1},
    )
    body: "DagBody"
    stop_if: VarId | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)
    track_best: TrackBest | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)
    history: VarList = ()
    out: VarMap = Field(
        description="Loop output bindings from carry or history (loop_var -> outer_out_var).",
        json_schema_extra={"minProperties": 1},
    )

    @model_validator(mode="after")
    def _check_loop_bindings(self) -> Self:
        if not self.carry:
            raise ValueError("loop 'carry' must be non-empty")
        if not self.carry_next:
            raise ValueError("loop 'carry_next' must be non-empty")
        if set(self.carry_next) != set(self.carry):
            raise ValueError("loop 'carry_next' keys must match 'carry' keys")
        if len(set(self.history)) != len(self.history):
            raise ValueError("loop 'history' must not contain duplicates")
        if not self.out:
            raise ValueError("loop 'out' must be non-empty")
        valid_ports = set(self.carry) | set(self.history)
        if unknown_ports := (set(self.out) - valid_ports):
            raise ValueError(f"loop 'out' keys {sorted(unknown_ports)} not in carry or history")
        return self


class MapOp(_IRModel):
    op: Literal["map"] = "map"
    xs: VarMap = Field(
        description="Mapped slice bindings (body_elem_var -> outer_batch_var).",
        json_schema_extra={"minProperties": 1},
    )
    axes: MapAxes | SkipJsonSchema[None] = Field(
        default=None,
        description="Mapped batch axis per body element variable (body_elem_var -> axis).",
        json_schema_extra=_strip_null_default,
    )
    microbatch_size: Annotated[int, Field(ge=1, le=1024)] = 1
    body: "DagBody"
    out: VarList

    @model_validator(mode="after")
    def _check_map_bindings(self) -> Self:
        if not self.xs:
            raise ValueError("map 'xs' must be non-empty")
        if self.axes is not None and (unknown_axes := (set(self.axes) - set(self.xs))):
            raise ValueError(f"map unknown variables in 'axes': {sorted(unknown_axes)}")
        return self


class GradOp(_IRModel):
    op: Literal["grad"] = "grad"
    body: "DagBody"
    grad_of: VarId | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)
    cotangents: VarMap | SkipJsonSchema[None] = Field(
        default=None,
        description="Mapping of target_var -> cotangent_var in scope.",
        json_schema_extra=_strip_null_default,
    )
    grad_out: VarMap = Field(
        description="Mapping of wrt_var -> outer_grad_var bound in enclosing scope.",
        json_schema_extra={"minProperties": 1},
    )
    out: VarList = ()

    @model_validator(mode="after")
    def _check_grad_bindings(self) -> Self:
        if (self.grad_of is None) == (self.cotangents is None):
            raise ValueError("grad must specify exactly one of 'grad_of' or 'cotangents'")
        if self.cotangents is not None and not self.cotangents:
            raise ValueError("grad 'cotangents' must be non-empty when set")
        if not self.grad_out:
            raise ValueError("grad 'grad_out' must be non-empty")
        if len(self.out) != len(self.body.outputs):
            raise ValueError(f"grad 'out' count {len(self.out)} must match body.outputs count {len(self.body.outputs)}")
        grad_out_vals = list(self.grad_out.values())
        if len(set(self.out)) != len(self.out):
            raise ValueError("grad 'out' must not contain duplicates")
        if len(set(grad_out_vals)) != len(grad_out_vals):
            raise ValueError("grad 'grad_out' values must not contain duplicates")
        if overlap := (set(self.out) & set(grad_out_vals)):
            raise ValueError(f"grad 'out' and 'grad_out' values overlap on {sorted(overlap)}")
        return self


type DagOp = Annotated[CallFnOp | CallStageOp | LoopOp | MapOp | GradOp, Field(discriminator="op")]
type DagOpList = Annotated[tuple[DagOp, ...], Field(max_length=4096), _TupleCoerce]


class DagBody(_IRModel):
    """Scoped execution block for ``loop``, ``map``, and ``grad`` (excludes top-level session envelope fields)."""

    functions: FunctionMap | SkipJsonSchema[None] = Field(
        default=None,
        description="DAG-local function table (local_fn_name -> FunctionIR).",
        json_schema_extra=_strip_null_default,
    )
    ops: DagOpList = ()
    outputs: VarList = ()


def _validate_dag_scope(
    dag: "DagIR | DagBody",
    *,
    inherited_vars: set[str],
    inherited_fns: dict[str, FunctionIR],
    depth: int,
) -> set[str]:
    if depth > MAX_SUB_IR_DEPTH:
        raise ValueError(f"DagIR nesting depth exceeds {MAX_SUB_IR_DEPTH}")

    local_fns = dict(inherited_fns)
    if dag.functions is not None:
        local_fns.update(dag.functions)

    defined: set[str] = set(inherited_vars)
    if isinstance(dag, DagIR):
        for var_name in dag.inputs:
            if var_name in defined:
                raise ValueError(f"DagIR input {var_name!r} shadows an existing SSA variable")
            defined.add(var_name)

    def require_defined(var_name: str, context: str) -> None:
        if var_name not in defined:
            raise ValueError(f"{context} references undefined or cyclic SSA variable {var_name!r}")

    def register_output(var_name: str, context: str) -> None:
        if var_name in defined:
            raise ValueError(f"{context} redefines SSA variable {var_name!r}")
        defined.add(var_name)

    for idx, op in enumerate(dag.ops):
        ctx = f"ops[{idx}] ({op.op})"
        if isinstance(op, CallFnOp):
            for arg in op.args:
                require_defined(arg, ctx)
            resolved_ir: FunctionIR | None = None
            if isinstance(op.fn, FunctionIR):
                resolved_ir = op.fn
            elif ":" in op.fn:
                if not _FN_ID_RE.fullmatch(op.fn):
                    raise ValueError(f"{ctx}: invalid FnId {op.fn!r}")
            else:
                if op.fn not in local_fns:
                    raise ValueError(
                        f"{ctx}: function reference {op.fn!r} is neither a '<name>:<base32>' FnId "
                        "nor declared in functions"
                    )
                resolved_ir = local_fns[op.fn]
            if resolved_ir is not None:
                if len(op.args) != len(resolved_ir.skeleton.inputs):
                    raise ValueError(f"{ctx}: expected {len(resolved_ir.skeleton.inputs)} args, got {len(op.args)}")
                if len(op.out) != len(resolved_ir.skeleton.outputs):
                    raise ValueError(f"{ctx}: expected {len(resolved_ir.skeleton.outputs)} outputs, got {len(op.out)}")
                if op.const_values is not None:
                    const_specs = resolved_ir.skeleton.all_const_specs()
                    for ck, cv in op.const_values.items():
                        if ck not in const_specs:
                            raise ValueError(f"{ctx}: unknown constant override {ck!r}")
                        validate_const_value(const_specs[ck], cv)
            for out_var in op.out:
                register_output(out_var, ctx)

        elif isinstance(op, CallStageOp):
            for in_var in op.args.values():
                require_defined(in_var, ctx)
            for out_var in op.out.values():
                register_output(out_var, ctx)

        elif isinstance(op, LoopOp):
            for init_src in op.carry.values():
                require_defined(init_src, ctx)
            if shadow_carry := (defined & set(op.carry)):
                raise ValueError(f"{ctx}: carry keys {sorted(shadow_carry)} shadow outer SSA variables")
            body_inherited = defined | set(op.carry)
            body_defined = _validate_dag_scope(
                op.body,
                inherited_vars=body_inherited,
                inherited_fns=local_fns,
                depth=depth + 1,
            )
            body_local_vars = body_defined - body_inherited
            for ck, nxt_var in op.carry_next.items():
                if nxt_var not in body_local_vars:
                    raise ValueError(f"{ctx}: carry_next[{ck!r}]={nxt_var!r} must be produced inside body")
            if op.stop_if is not None and op.stop_if not in body_local_vars:
                raise ValueError(f"{ctx}: stop_if {op.stop_if!r} must be produced inside body")
            if op.track_best is not None and op.track_best.var not in body_local_vars:
                raise ValueError(f"{ctx}: track_best.var {op.track_best.var!r} must be produced inside body")
            for hv in op.history:
                if hv not in body_local_vars:
                    raise ValueError(f"{ctx}: history var {hv!r} must be produced inside body")
            for out_var in op.out.values():
                register_output(out_var, ctx)

        elif isinstance(op, MapOp):
            for src_var in op.xs.values():
                require_defined(src_var, ctx)
            if shadow_xs := (defined & set(op.xs)):
                raise ValueError(f"{ctx}: xs keys {sorted(shadow_xs)} shadow outer SSA variables")
            body_inherited = defined | set(op.xs)
            _validate_dag_scope(
                op.body,
                inherited_vars=body_inherited,
                inherited_fns=local_fns,
                depth=depth + 1,
            )
            if len(op.out) != len(op.body.outputs):
                raise ValueError(f"{ctx}: out count {len(op.out)} must match body.outputs count {len(op.body.outputs)}")
            for out_var in op.out:
                register_output(out_var, ctx)

        elif isinstance(op, GradOp):
            body_defined = _validate_dag_scope(
                op.body,
                inherited_vars=defined,
                inherited_fns=local_fns,
                depth=depth + 1,
            )
            if op.grad_of is not None:
                if op.grad_of not in body_defined:
                    raise ValueError(f"{ctx}: grad_of references undefined or cyclic SSA variable {op.grad_of!r}")
            else:
                assert op.cotangents is not None
                for target_var, ct_var in op.cotangents.items():
                    if target_var not in body_defined:
                        raise ValueError(
                            f"{ctx}: cotangents references undefined or cyclic SSA variable {target_var!r}"
                        )
                    if ct_var not in body_defined:
                        raise ValueError(f"{ctx}: cotangents references undefined or cyclic SSA variable {ct_var!r}")
            for wrt_var in op.grad_out:
                if wrt_var not in body_defined:
                    raise ValueError(f"{ctx}: grad_out references undefined or cyclic SSA variable {wrt_var!r}")
            for out_var in op.out:
                register_output(out_var, ctx)
            for grad_var in op.grad_out.values():
                register_output(grad_var, ctx)

    for v in dag.outputs:
        require_defined(v, "outputs")
    if isinstance(dag, DagIR):
        for v in dag.fetch:
            require_defined(v, "fetch")
        if dag.grad_of is not None and dag.cotangents is not None:
            raise ValueError("DagIR cannot specify both 'grad_of' and 'cotangents'")
        if dag.grad_of is not None:
            require_defined(dag.grad_of, "grad_of")
            if not dag.grad_wrt:
                raise ValueError("DagIR with 'grad_of' must specify non-empty 'grad_wrt'")
        if dag.cotangents is not None:
            if not dag.cotangents:
                raise ValueError("DagIR 'cotangents' must be non-empty when set")
            for target_var, ct_var in dag.cotangents.items():
                require_defined(target_var, "cotangents")
                require_defined(ct_var, "cotangents")
            if not dag.grad_wrt:
                raise ValueError("DagIR with 'cotangents' must specify non-empty 'grad_wrt'")
        if dag.grad_wrt:
            if dag.grad_of is None and dag.cotangents is None:
                raise ValueError("DagIR with 'grad_wrt' must specify 'grad_of' or 'cotangents'")
            if len(set(dag.grad_wrt)) != len(dag.grad_wrt):
                raise ValueError("DagIR 'grad_wrt' must not contain duplicates")
            for wrt_var in dag.grad_wrt:
                require_defined(wrt_var, "grad_wrt")

    return defined


class DagIR(DagBody):
    """Top-level task-agnostic execution DAG envelope."""

    ir_version: Literal[1] = IR_VERSION
    inputs: HandleMap = Field(
        default_factory=dict,
        description="DAG input bindings (dag_var -> session_handle_id).",
    )
    fetch: VarList = ()
    grad_of: VarId | SkipJsonSchema[None] = Field(default=None, json_schema_extra=_strip_null_default)
    cotangents: VarMap | SkipJsonSchema[None] = Field(
        default=None,
        description="Output cotangent seeds for non-scalar VJP (target_var -> cotangent_var).",
        json_schema_extra=_strip_null_default,
    )
    grad_wrt: VarList = ()
    release: HandleList = ()

    @model_validator(mode="after")
    def _validate_dag(self) -> Self:
        _validate_dag_scope(self, inherited_vars=set(), inherited_fns={}, depth=0)
        return self


_REBUILD_NAMESPACE: dict[str, Any] = {
    "FunctionSkeleton": FunctionSkeleton,
    "FunctionIR": FunctionIR,
    "DagBody": DagBody,
    "DagIR": DagIR,
}

CondParams.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
ScanParams.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
RematParams.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
CustomJvpParams.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
CustomVjpParams.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
CondOp.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
ScanOp.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
RematOp.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
CustomJvpOp.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
CustomVjpOp.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
FunctionSkeleton.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
FunctionIR.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
LoopOp.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
MapOp.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
GradOp.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
DagBody.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)
DagIR.model_rebuild(_types_namespace=_REBUILD_NAMESPACE)

SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"


def _rewrite_external_fn_ir_refs(node: Any) -> Any:
    if isinstance(node, dict):
        if node.get("$ref") == "#/$defs/FunctionIR":
            return {
                k: ("function_ir.schema.yaml" if k == "$ref" else _rewrite_external_fn_ir_refs(v))
                for k, v in node.items()
            }
        return {k: _rewrite_external_fn_ir_refs(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_rewrite_external_fn_ir_refs(item) for item in node]
    return node


def _collect_local_def_refs(node: Any, out: set[str]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            out.add(ref.removeprefix("#/$defs/"))
        for val in node.values():
            _collect_local_def_refs(val, out)
    elif isinstance(node, list):
        for item in node:
            _collect_local_def_refs(item, out)


def function_ir_schema() -> dict[str, Any]:
    """Generate the canonical Draft 2020-12 JSON Schema for ``FunctionIR``."""
    schema = FunctionIR.model_json_schema()
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}


def dag_ir_schema(*, bundle: bool = False) -> dict[str, Any]:
    """Generate the canonical Draft 2020-12 JSON Schema for ``DagIR``.

    When ``bundle=False`` (default), ``FunctionIR`` references point to ``function_ir.schema.yaml`` and
    ``$defs`` only reachable from ``FunctionIR`` are pruned. When ``bundle=True``, all ``$defs`` are inlined.
    """
    schema = DagIR.model_json_schema()
    if bundle:
        return {"$schema": "https://json-schema.org/draft/2020-12/schema", **schema}

    rewritten: dict[str, Any] = _rewrite_external_fn_ir_refs(schema)
    defs = rewritten.get("$defs")
    if isinstance(defs, dict):
        root_without_defs = {k: v for k, v in rewritten.items() if k != "$defs"}
        pending: set[str] = set()
        _collect_local_def_refs(root_without_defs, pending)
        reachable: set[str] = set()
        while pending:
            name = pending.pop()
            if name in reachable or name not in defs:
                continue
            reachable.add(name)
            _collect_local_def_refs(defs[name], pending)
        rewritten["$defs"] = {k: v for k, v in defs.items() if k in reachable}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", **rewritten}


def export_schemas(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Write ``function_ir.schema.yaml`` and ``dag_ir.schema.yaml`` to ``out_dir``."""
    target_dir = SCHEMAS_DIR if out_dir is None else out_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    fn_path = target_dir / "function_ir.schema.yaml"
    dag_path = target_dir / "dag_ir.schema.yaml"
    fn_path.write_text(
        yaml.safe_dump(function_ir_schema(), sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    dag_path.write_text(
        yaml.safe_dump(dag_ir_schema(bundle=False), sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    return fn_path, dag_path


__all__ = [
    "BITWISE_DTYPES",
    "DTYPE_BYTE_SIZE",
    "FLOAT_DTYPES",
    "FLOAT_MAX_FINITE",
    "INT_BOUNDS",
    "INT_DTYPES",
    "IR_VERSION",
    "MAX_CONST_ELEMENTS",
    "MAX_DIM_SIZE",
    "MAX_JSON_DEPTH",
    "MAX_OPS_PER_SKELETON",
    "MAX_RANK",
    "MAX_SMALL_LINALG_BATCH",
    "MAX_SMALL_LINALG_DIM",
    "MAX_SUB_IR_DEPTH",
    "MAX_TENSOR_BYTES",
    "MAX_TREE_DEPTH",
    "MAX_WIRE_BYTES",
    "SCHEMAS_DIR",
    "SIGNED_INT_DTYPES",
    "UNSIGNED_INT_DTYPES",
    "AbstractVal",
    "ArgExtremaOp",
    "ArgExtremaParams",
    "Axes",
    "Axis",
    "AxisPadding",
    "BinaryOp",
    "BinaryOpName",
    "BindingName",
    "BitcastConvertTypeOp",
    "BitcastParams",
    "BroadcastInDimOp",
    "BroadcastInDimParams",
    "BytesConst",
    "CallFnOp",
    "CallStageOp",
    "CastParams",
    "ClampOp",
    "ConcatenateOp",
    "ConcatenateParams",
    "CondOp",
    "CondParams",
    "ConstValue",
    "ConstValueMap",
    "ConvertElementTypeOp",
    "Count",
    "CumReduceOp",
    "CumReduceParams",
    "CustomJvpOp",
    "CustomJvpParams",
    "CustomVjpOp",
    "CustomVjpParams",
    "DType",
    "DagBody",
    "DagIR",
    "DagOp",
    "DagOpList",
    "DimSize",
    "DotGeneralOp",
    "DotGeneralParams",
    "DynamicSliceOp",
    "DynamicSliceParams",
    "DynamicUpdateSliceOp",
    "EighOp",
    "EighParams",
    "ErrorIfOp",
    "ErrorIfParams",
    "FnId",
    "FnName",
    "FunctionIR",
    "FunctionMap",
    "FunctionSkeleton",
    "GatherOp",
    "GatherParams",
    "GradOp",
    "HandleId",
    "HandleList",
    "HandleMap",
    "IndexDType",
    "IndexList",
    "IntegerPowOp",
    "IntegerPowParams",
    "IotaOp",
    "IotaParams",
    "LoopOp",
    "LuOp",
    "MapAxes",
    "MapOp",
    "NoParams",
    "NonFiniteConst",
    "NumericDType",
    "OobMode",
    "PadOp",
    "PadParams",
    "PadWidth",
    "PortBindingMap",
    "PortName",
    "PrecisionLevel",
    "PrecisionPair",
    "RandomBitsOp",
    "RandomBitsParams",
    "RandomSplitOp",
    "RandomSplitParams",
    "ReduceOp",
    "ReduceOpName",
    "ReduceParams",
    "RematOp",
    "RematParams",
    "ReshapeOp",
    "ReshapeParams",
    "RevOp",
    "RevParams",
    "RoundOp",
    "RoundParams",
    "RoundingMode",
    "ScalarConst",
    "ScalarDType",
    "ScanOp",
    "ScanParams",
    "ScatterOp",
    "ScatterOpName",
    "ScatterParams",
    "SelectNOp",
    "Shape",
    "SignedAxis",
    "SliceOp",
    "SliceParams",
    "SortOp",
    "SortParams",
    "SplitOp",
    "SplitParams",
    "SqueezeOp",
    "SqueezeParams",
    "StackOp",
    "StackParams",
    "StageCallParams",
    "StageName",
    "SvdOp",
    "SvdParams",
    "TensorOp",
    "TensorSpec",
    "TensorSpecList",
    "TileOp",
    "TileParams",
    "TopKOp",
    "TopKParams",
    "TrackBest",
    "TransposeOp",
    "TransposeParams",
    "TreeDict",
    "TreeLeaf",
    "TreeList",
    "TreeNode",
    "TreeNodeList",
    "TreeNone",
    "TreeTuple",
    "TriangularSolveOp",
    "TriangularSolveParams",
    "UnaryOp",
    "UnaryOpName",
    "UnstackOp",
    "UnstackParams",
    "VarId",
    "VarList",
    "VarMap",
    "VarPair",
    "VarSingle",
    "VarTriple",
    "dag_ir_schema",
    "export_schemas",
    "function_ir_schema",
    "make_fn_id",
    "sanitize_fn_name",
    "validate_const_value",
]
