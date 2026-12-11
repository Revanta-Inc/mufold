"""Task-agnostic JSON tensor-op & stage-DAG intermediate representation (``jax>=0.12.0``)."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .schema import (
    IR_VERSION,
    SCHEMAS_DIR,
    BytesConst,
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
    NonFiniteConst,
    ScalarConst,
    StageCallParams,
    TensorSpec,
    TrackBest,
    dag_ir_schema,
    export_schemas,
    function_ir_schema,
)

if TYPE_CHECKING:
    from .decode import (
        CompiledFunction,
        FunctionCache,
        compile,
        evaluate,
    )
    from .encode import trace

__all__ = [
    "IR_VERSION",
    "SCHEMAS_DIR",
    "BytesConst",
    "CallFnOp",
    "CallStageOp",
    "CompiledFunction",
    "ConstValue",
    "DagBody",
    "DagIR",
    "DagOp",
    "FunctionCache",
    "FunctionIR",
    "FunctionSkeleton",
    "GradOp",
    "LoopOp",
    "MapOp",
    "NonFiniteConst",
    "ScalarConst",
    "StageCallParams",
    "TensorSpec",
    "TrackBest",
    "compile",
    "dag_ir_schema",
    "evaluate",
    "export_schemas",
    "function_ir_schema",
    "trace",
]

_LAZY_MODULES: dict[str, str] = {
    "CompiledFunction": ".decode",
    "FunctionCache": ".decode",
    "compile": ".decode",
    "evaluate": ".decode",
    "trace": ".encode",
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_LAZY_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
