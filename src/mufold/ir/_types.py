"""Core constants, wire base model, constrained type aliases, constants, and PyTree metadata models."""

import base64
import contextlib
import json
import math
import re
import secrets
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from pydantic.json_schema import (
    DEFAULT_REF_TEMPLATE,
    GenerateJsonSchema,
    JsonSchemaMode,
    JsonSchemaValue,
)

IR_VERSION: Literal[1] = 1
MAX_WIRE_BYTES = 2 * 1024 * 1024
MAX_JSON_DEPTH = 32
MAX_TREE_DEPTH = 16
MAX_RANK = 8
MAX_DIM_SIZE = 67_108_864
MAX_TENSOR_BYTES = 16 * (1024**3)
MAX_CONST_ELEMENTS = 65_536
MAX_SUB_IR_DEPTH = 4
MAX_SMALL_LINALG_DIM = 64
MAX_SMALL_LINALG_BATCH = 65_536
MAX_OPS_PER_SKELETON = 16_384

_BASE32_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"
_BASE32_TOKEN_RE = re.compile(r"^[a-z2-7]{8}$")
_FN_ID_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,31}:[a-z2-7]{8}$")
_FN_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,31}$")
_JSON_STRUCT_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"|[\[\]{}]')


def _list_to_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


_TupleCoerce = BeforeValidator(_list_to_tuple)

type VarId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]
type FnName = Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]
type FnId = Annotated[str, Field(min_length=10, max_length=41, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,31}:[a-z2-7]{8}$")]
type BindingName = Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]
type StageName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]
type HandleId = Annotated[
    str,
    Field(min_length=1, max_length=49, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,31}(:[a-z2-7]{6,16})?$"),
]
type PortName = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")]

type DimSize = Annotated[int, Field(ge=0, le=MAX_DIM_SIZE)]
type Count = Annotated[int, Field(ge=0, le=65_536)]
type Axis = Annotated[int, Field(ge=0, le=MAX_RANK - 1)]
type SignedAxis = Annotated[int, Field(ge=-MAX_RANK, le=MAX_RANK - 1)]
type PadWidth = Annotated[int, Field(ge=-MAX_DIM_SIZE, le=MAX_DIM_SIZE)]
type Shape = Annotated[tuple[DimSize, ...], Field(max_length=MAX_RANK), _TupleCoerce]
type Axes = Annotated[tuple[Axis, ...], Field(max_length=MAX_RANK), _TupleCoerce]
type IndexList = Annotated[tuple[DimSize, ...], Field(max_length=MAX_RANK), _TupleCoerce]
type VarList = Annotated[tuple[VarId, ...], _TupleCoerce]
type VarSingle = Annotated[tuple[VarId], Field(min_length=1, max_length=1), _TupleCoerce]
type VarPair = Annotated[tuple[VarId, VarId], Field(min_length=2, max_length=2), _TupleCoerce]
type VarTriple = Annotated[tuple[VarId, VarId, VarId], Field(min_length=3, max_length=3), _TupleCoerce]
type HandleMap = dict[VarId, HandleId]
type HandleList = Annotated[tuple[HandleId, ...], _TupleCoerce]
type VarMap = dict[VarId, VarId]
type PortBindingMap = dict[PortName, VarId]
type MapAxes = dict[VarId, SignedAxis]

type DType = Literal["bool", "i8", "u8", "i16", "u16", "i32", "u32", "f16", "bf16", "f32", "prng_key"]
type ScalarDType = Literal["bool", "i8", "u8", "i16", "u16", "i32", "u32", "f16", "bf16", "f32"]
type NumericDType = Literal["i8", "u8", "i16", "u16", "i32", "u32", "f16", "bf16", "f32"]
type IndexDType = Literal["i32", "u32"]
type PrecisionLevel = Literal["default", "high", "highest"]
type RoundingMode = Literal["away_from_zero", "to_nearest_even"]
type OobMode = Literal["clip", "fill_or_drop"]
type AbstractVal = tuple[tuple[int, ...], DType]

FLOAT_DTYPES: frozenset[str] = frozenset({"f16", "bf16", "f32"})
SIGNED_INT_DTYPES: frozenset[str] = frozenset({"i8", "i16", "i32"})
UNSIGNED_INT_DTYPES: frozenset[str] = frozenset({"u8", "u16", "u32"})
INT_DTYPES: frozenset[str] = SIGNED_INT_DTYPES | UNSIGNED_INT_DTYPES
BITWISE_DTYPES: frozenset[str] = INT_DTYPES | frozenset({"bool"})

DTYPE_BYTE_SIZE: dict[str, int] = {
    "bool": 1,
    "i8": 1,
    "u8": 1,
    "i16": 2,
    "u16": 2,
    "i32": 4,
    "u32": 4,
    "f16": 2,
    "bf16": 2,
    "f32": 4,
    "prng_key": 8,
}

INT_BOUNDS: dict[str, tuple[int, int]] = {
    "i8": (-128, 127),
    "u8": (0, 255),
    "i16": (-32_768, 32_767),
    "u16": (0, 65_535),
    "i32": (-2_147_483_648, 2_147_483_647),
    "u32": (0, 4_294_967_295),
}

FLOAT_MAX_FINITE: dict[str, float] = {
    "f16": 65_504.0,
    "bf16": 3.3895313892515355e38,
    "f32": 3.4028234663852886e38,
}


def _reject_dup_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, val in pairs:
        if key in seen:
            raise ValueError(f"duplicate JSON object key {key!r}")
        seen[key] = val
    return seen


def _reject_nonfinite_json_token(token: str) -> Any:
    raise ValueError(f"non-RFC 8259 bare JSON token {token!r} is forbidden")


def _preflight_validate_wire_json(raw_bytes: bytes) -> None:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return
    depth = 0
    for match in _JSON_STRUCT_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok in ("{", "["):
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise ValueError(f"JSON nesting depth exceeds {MAX_JSON_DEPTH}")
        elif tok in ("}", "]"):
            depth = max(0, depth - 1)
    with contextlib.suppress(json.JSONDecodeError):
        json.loads(
            text,
            object_pairs_hook=_reject_dup_json_keys,
            parse_constant=_reject_nonfinite_json_token,
        )


def sanitize_fn_name(name: str | None) -> str:
    """Normalize a Python callable name into a valid ``FnName`` (defaulting to ``'fn'``)."""
    if not name or name == "<lambda>":
        return "fn"
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_")
    if not cleaned or cleaned == "lambda":
        return "fn"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned[:32]


def make_fn_id(name: str, token: str | None = None) -> str:
    """Create a session-scoped ``<name>:<base32>`` function ID."""
    clean_name = sanitize_fn_name(name)
    if not _FN_NAME_RE.fullmatch(clean_name):
        raise ValueError(f"invalid function name {name!r}")
    if token is None:
        token = "".join(secrets.choice(_BASE32_ALPHABET) for _ in range(8))
    elif not _BASE32_TOKEN_RE.fullmatch(token):
        raise ValueError(f"token must be 8 lowercase RFC 4648 base32 characters [a-z2-7], got {token!r}")
    return f"{clean_name}:{token}"


_STAGE_PARAM_KEY_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$")
_STAGE_PARAM_SCALAR_SCHEMA: dict[str, Any] = {
    "anyOf": [
        {"type": "boolean"},
        {"type": "integer", "minimum": INT_BOUNDS["i32"][0], "maximum": INT_BOUNDS["i32"][1]},
        {"type": "number"},
        {"type": "string", "maxLength": 256},
    ]
}
_STAGE_CALL_PARAMS_SCHEMA_EXTRA: dict[str, Any] = {
    "maxProperties": 64,
    "additionalProperties": {
        "anyOf": [
            *_STAGE_PARAM_SCALAR_SCHEMA["anyOf"],
            {"type": "array", "maxItems": MAX_CONST_ELEMENTS, "items": _STAGE_PARAM_SCALAR_SCHEMA},
        ]
    },
}


def _validate_stage_scalar(val: Any) -> bool | int | float | str:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        lo, hi = INT_BOUNDS["i32"]
        if not (lo <= val <= hi):
            raise ValueError(f"stage param int {val} overflows int32 range [{lo}, {hi}]")
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"stage param float must be finite, got {val!r}")
        return val
    if isinstance(val, str):
        if len(val) > 256:
            raise ValueError(f"stage param str length {len(val)} exceeds 256")
        return val
    raise ValueError(f"unsupported stage param scalar type {type(val).__name__!r}")


def _normalize_stage_param(val: Any) -> bool | int | float | str | tuple[bool | int | float | str, ...]:
    if isinstance(val, (list, tuple)):
        if len(val) > MAX_CONST_ELEMENTS:
            raise ValueError(f"stage param sequence length {len(val)} exceeds {MAX_CONST_ELEMENTS}")
        return tuple(_validate_stage_scalar(x) for x in val)
    return _validate_stage_scalar(val)


def _strip_null_default(schema: dict[str, Any]) -> None:
    if schema.get("default") is None:
        schema.pop("default", None)


class _CleanJsonSchema(GenerateJsonSchema):
    """Suppress redundant auto-generated field/``$defs`` titles when names are already self-explanatory."""

    def field_title_should_be_set(self, schema: Any) -> bool:
        return False

    def generate(self, schema: Any, mode: JsonSchemaMode = "validation") -> JsonSchemaValue:
        json_schema = super().generate(schema, mode=mode)
        defs = json_schema.get("$defs")
        if isinstance(defs, dict):
            for def_name, def_schema in defs.items():
                if isinstance(def_schema, dict) and def_schema.get("title") == def_name:
                    def_schema.pop("title", None)
            if isinstance(scp := defs.get("StageCallParams"), dict) and "PortName" in defs:
                scp["propertyNames"] = {"$ref": "#/$defs/PortName"}
        return json_schema


class _IRModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
    )

    @classmethod
    def model_json_schema(
        cls,
        by_alias: bool | None = None,
        ref_template: str = DEFAULT_REF_TEMPLATE,
        schema_generator: type[GenerateJsonSchema] = _CleanJsonSchema,
        mode: JsonSchemaMode = "validation",
        *,
        union_format: Literal["any_of", "primitive_type_array"] = "any_of",
    ) -> dict[str, Any]:
        return super().model_json_schema(
            by_alias=by_alias,
            ref_template=ref_template,
            schema_generator=schema_generator,
            mode=mode,
            union_format=union_format,
        )

    def document(self) -> dict[str, Any]:
        """Plain JSON-compatible dictionary excluding ``None`` optional fields."""
        return self.model_dump(mode="json", exclude_none=True)

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        *,
        strict: bool | None = None,
        extra: Any = None,
        context: Any = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        if isinstance(json_data, str):
            if len(json_data) > MAX_WIRE_BYTES:
                raise ValueError(f"IR JSON payload exceeds {MAX_WIRE_BYTES} byte limit ({len(json_data)} chars)")
            raw_bytes = json_data.encode("utf-8")
        else:
            if len(json_data) > MAX_WIRE_BYTES:
                raise ValueError(f"IR JSON payload exceeds {MAX_WIRE_BYTES} byte limit ({len(json_data)} bytes)")
            raw_bytes = bytes(json_data)
        if len(raw_bytes) > MAX_WIRE_BYTES:
            raise ValueError(f"IR JSON payload exceeds {MAX_WIRE_BYTES} byte limit ({len(raw_bytes)} bytes)")
        _preflight_validate_wire_json(raw_bytes)
        return super().model_validate_json(
            raw_bytes,
            strict=strict,
            extra=extra,
            context=context,
            by_alias=by_alias,
            by_name=by_name,
        )


class TensorSpec(_IRModel):
    name: VarId
    shape: Shape
    dtype: DType

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * DTYPE_BYTE_SIZE[self.dtype]


type TensorSpecList = Annotated[tuple[TensorSpec, ...], _TupleCoerce]


class ScalarConst(_IRModel):
    encoding: Literal["scalar"] = "scalar"
    value: bool | int | float

    @model_validator(mode="after")
    def _check_finite(self) -> Self:
        if isinstance(self.value, bool):
            return self
        try:
            as_f64 = float(self.value)
        except OverflowError as exc:
            raise ValueError("ScalarConst numeric value overflows float64") from exc
        if not math.isfinite(as_f64) or abs(as_f64) > FLOAT_MAX_FINITE["f32"]:
            raise ValueError(
                "ScalarConst value must be finite and within float32/int32 range; "
                "use encoding='non_finite' for inf/-inf/nan"
            )
        return self


class NonFiniteConst(_IRModel):
    encoding: Literal["non_finite"] = "non_finite"
    value: Literal["-inf", "inf", "nan"]


class BytesConst(_IRModel):
    encoding: Literal["base64_le"] = "base64_le"
    value: Annotated[str, Field(max_length=700_000)]

    @model_validator(mode="after")
    def _check_b64(self) -> Self:
        try:
            base64.b64decode(self.value, validate=True)
        except Exception as exc:
            raise ValueError(f"invalid base64 payload in BytesConst: {exc}") from exc
        return self

    def raw_bytes(self) -> bytes:
        return base64.b64decode(self.value, validate=True)


type ConstValue = Annotated[ScalarConst | NonFiniteConst | BytesConst, Field(discriminator="encoding")]
type ConstValueMap = dict[VarId, ConstValue]


def validate_const_value(spec: TensorSpec, val: ConstValue) -> None:
    """Validate that a ``ConstValue`` matches a ``TensorSpec``'s shape, dtype, and byte length."""
    if spec.numel > MAX_CONST_ELEMENTS:
        raise ValueError(f"constant {spec.name!r} has {spec.numel} elements > {MAX_CONST_ELEMENTS}")
    if isinstance(val, ScalarConst):
        if spec.shape != ():
            raise ValueError(f"constant {spec.name!r} has non-scalar shape {spec.shape}; use encoding='base64_le'")
        if spec.dtype == "prng_key":
            raise ValueError(f"constant {spec.name!r} of dtype prng_key must use encoding='base64_le'")
        if spec.dtype == "bool":
            if not isinstance(val.value, bool):
                raise ValueError(f"bool constant {spec.name!r} requires boolean value, got {type(val.value).__name__}")
            return
        if isinstance(val.value, bool):
            raise ValueError(f"numeric constant {spec.name!r} ({spec.dtype}) cannot be a boolean")
        if spec.dtype in INT_DTYPES:
            if not isinstance(val.value, int):
                raise ValueError(f"integer constant {spec.name!r} ({spec.dtype}) requires int, got {val.value!r}")
            lo, hi = INT_BOUNDS[spec.dtype]
            if not (lo <= val.value <= hi):
                raise ValueError(f"integer constant {spec.name!r} value {val.value} out of range for {spec.dtype}")
            return
        if spec.dtype in FLOAT_DTYPES:
            try:
                f64 = float(val.value)
            except OverflowError as exc:
                raise ValueError(f"float constant {spec.name!r} overflows float64") from exc
            max_fin = FLOAT_MAX_FINITE[spec.dtype]
            if not math.isfinite(f64) or abs(f64) > max_fin:
                raise ValueError(
                    f"float constant {spec.name!r} value {val.value!r} overflows finite {spec.dtype} range"
                )
            return
        return
    if isinstance(val, NonFiniteConst):
        if spec.shape != ():
            raise ValueError(f"non_finite constant {spec.name!r} must be scalar shape (), got {spec.shape}")
        if spec.dtype not in FLOAT_DTYPES:
            raise ValueError(f"non_finite constant {spec.name!r} requires float dtype, got {spec.dtype}")
        return
    if isinstance(val, BytesConst):
        raw = val.raw_bytes()
        expected = spec.nbytes
        if len(raw) != expected:
            raise ValueError(
                f"constant {spec.name!r} ({spec.dtype}{list(spec.shape)}) expected {expected} bytes, got {len(raw)}"
            )


class TreeLeaf(_IRModel):
    kind: Literal["leaf"] = "leaf"
    index: Count


class TreeNone(_IRModel):
    kind: Literal["none"] = "none"


class TreeTuple(_IRModel):
    kind: Literal["tuple"] = "tuple"
    items: "TreeNodeList" = ()

    @model_validator(mode="after")
    def _check_depth(self) -> Self:
        _check_tree_depth(self)
        return self


class TreeList(_IRModel):
    kind: Literal["list"] = "list"
    items: "TreeNodeList" = ()

    @model_validator(mode="after")
    def _check_depth(self) -> Self:
        _check_tree_depth(self)
        return self


class TreeDict(_IRModel):
    kind: Literal["dict"] = "dict"
    items: dict[str, "TreeNode"] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_depth(self) -> Self:
        _check_tree_depth(self)
        return self


type TreeNode = Annotated[TreeLeaf | TreeNone | TreeTuple | TreeList | TreeDict, Field(discriminator="kind")]
type TreeNodeList = Annotated[tuple[TreeNode, ...], _TupleCoerce]


def _check_tree_depth(root: TreeNode) -> None:
    stack: list[tuple[TreeNode, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_TREE_DEPTH:
            raise ValueError(f"TreeNode nesting depth exceeds {MAX_TREE_DEPTH}")
        if isinstance(node, (TreeTuple, TreeList)):
            for child in node.items:
                stack.append((child, depth + 1))
        elif isinstance(node, TreeDict):
            for child in node.items.values():
                stack.append((child, depth + 1))


def _validate_tree_indices(node: TreeNode, num_leaves: int, seen: set[int]) -> None:
    _check_tree_depth(node)
    stack: list[TreeNode] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, TreeLeaf):
            if cur.index >= num_leaves:
                raise ValueError(f"PyTree leaf index {cur.index} out of range for {num_leaves} leaves")
            seen.add(cur.index)
        elif isinstance(cur, (TreeTuple, TreeList)):
            stack.extend(cur.items)
        elif isinstance(cur, TreeDict):
            stack.extend(cur.items.values())


TreeTuple.model_rebuild()
TreeList.model_rebuild()
TreeDict.model_rebuild()
