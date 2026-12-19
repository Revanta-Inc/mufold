"""Schema validation and YAML scoping tests for ``GradOp``, ``DagBody``, and ``StageCallParams``."""

import json
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

import mufold.ir as ir
from mufold.ir import _types as ir_types


def _base_grad_dag(**grad_overrides: Any) -> dict[str, Any]:
    grad_op: dict[str, Any] = {
        "op": "grad",
        "body": {
            "ops": [
                {"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["h"]},
                {"op": "call_fn", "fn": "loss:bbbbbbbb", "args": ["h"], "out": ["loss_inner"]},
            ],
            "outputs": ["loss_inner"],
        },
        "grad_of": "loss_inner",
        "grad_out": {"x": "g_x", "h": "g_h"},
        "out": ["loss"],
    }
    for k, v in grad_overrides.items():
        if v is None:
            grad_op.pop(k, None)
        else:
            grad_op[k] = v
    return {"ir_version": 1, "inputs": {"x": "h_x", "ct": "h_ct"}, "ops": [grad_op], "outputs": ["g_x"]}


def test_grad_op_valid_forms_nested_loop_map_and_roundtrip() -> None:
    dag = ir.DagIR.model_validate_json(json.dumps(_base_grad_dag()))
    assert isinstance(dag.ops[0], ir.GradOp)
    assert ir.DagIR.model_validate(dag.document()) == dag

    # Gradients-only (empty out) and binding outer name equal to inner local name.
    grad_only = _base_grad_dag(
        body={"ops": [{"op": "call_fn", "fn": "loss:bbbbbbbb", "args": ["x"], "out": ["l"]}]},
        grad_of="l",
        grad_out={"x": "l"},
        out=[],
    )
    grad_only["outputs"] = ["l"]
    ir.DagIR.model_validate(grad_only)

    # General cotangents mode.
    ir.DagIR.model_validate(
        _base_grad_dag(
            body={"ops": [{"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["y"]}], "outputs": ["y"]},
            grad_of=None,
            cotangents={"y": "ct"},
            grad_out={"x": "g_x"},
            out=["y_out"],
        )
    )

    # GradOp nested inside LoopOp (optimization loop) and MapOp (per-candidate grad).
    nested_dag = {
        "ir_version": 1,
        "inputs": {"p0": "h_p0", "batch": "h_b"},
        "ops": [
            {
                "op": "loop",
                "max_iters": 5,
                "carry": {"p": "p0"},
                "carry_next": {"p": "p_next"},
                "body": {
                    "ops": [
                        {
                            "op": "grad",
                            "body": {
                                "ops": [{"op": "call_fn", "fn": "fwd:aaaaaaaa", "args": ["p"], "out": ["l"]}],
                                "outputs": ["l"],
                            },
                            "grad_of": "l",
                            "grad_out": {"p": "g_p"},
                            "out": ["step_loss"],
                        },
                        {"op": "call_fn", "fn": "opt:bbbbbbbb", "args": ["p", "g_p"], "out": ["p_next"]},
                    ]
                },
                "track_best": {"var": "step_loss", "mode": "min"},
                "history": ["step_loss"],
                "out": {"p": "p_best", "step_loss": "loss_hist"},
            },
            {
                "op": "map",
                "xs": {"cand": "batch"},
                "microbatch_size": 1,
                "body": {
                    "ops": [
                        {
                            "op": "grad",
                            "body": {
                                "ops": [{"op": "call_fn", "fn": "fwd:aaaaaaaa", "args": ["cand"], "out": ["cl"]}],
                                "outputs": ["cl"],
                            },
                            "grad_of": "cl",
                            "grad_out": {"cand": "cg"},
                            "out": ["cl_out"],
                        }
                    ],
                    "outputs": ["cl_out", "cg"],
                },
                "out": ["losses", "grads"],
            },
        ],
        "outputs": ["p_best", "loss_hist", "losses", "grads"],
    }
    parsed = ir.DagIR.model_validate_json(json.dumps(nested_dag))
    assert ir.DagIR.model_validate(parsed.document()) == parsed


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"grad_of": None}, "exactly one of 'grad_of' or 'cotangents'", id="no-seed"),
        pytest.param({"cotangents": {"h": "ct"}}, "exactly one of 'grad_of' or 'cotangents'", id="both-seeds"),
        pytest.param({"grad_of": None, "cotangents": {}}, "'cotangents' must be non-empty", id="empty-ct"),
        pytest.param({"grad_out": {}}, "'grad_out' must be non-empty", id="empty-grad-out"),
        pytest.param({"out": []}, r"must match body\.outputs count", id="out-len-mismatch"),
        pytest.param(
            {
                "body": {
                    "ops": [{"op": "call_fn", "fn": "loss:bbbbbbbb", "args": ["x"], "out": ["l"]}],
                    "outputs": ["l", "l"],
                },
                "grad_of": "l",
                "grad_out": {"x": "g_x"},
                "out": ["o", "o"],
            },
            "'out' must not contain duplicates",
            id="dup-out",
        ),
        pytest.param({"grad_out": {"x": "g_dup", "h": "g_dup"}}, "must not contain duplicates", id="dup-grad-out"),
        pytest.param({"grad_out": {"x": "loss"}}, "overlap", id="out-grad-out-overlap"),
        pytest.param({"out": ["x"]}, "redefines SSA variable", id="out-shadows-outer"),
        pytest.param({"grad_out": {"x": "x"}}, "redefines SSA variable", id="grad-out-shadows-outer"),
        pytest.param({"grad_of": "missing_var"}, "undefined or cyclic SSA variable", id="undef-grad-of"),
        pytest.param(
            {"grad_of": None, "cotangents": {"missing_target": "ct"}},
            "undefined or cyclic SSA variable",
            id="undef-ct-target",
        ),
        pytest.param(
            {"grad_of": None, "cotangents": {"h": "missing_seed"}},
            "undefined or cyclic SSA variable",
            id="undef-ct-seed",
        ),
        pytest.param({"grad_out": {"missing_wrt": "g_x"}}, "undefined or cyclic SSA variable", id="undef-wrt"),
    ],
)
def test_grad_op_validation_errors(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        ir.DagIR.model_validate(_base_grad_dag(**overrides))


def test_grad_op_nesting_limit_and_dag_body_purity() -> None:
    for dead_field, val in [("grad_of", "h"), ("cotangents", {"h": "ct"}), ("grad_wrt", ["x"])]:
        bad = _base_grad_dag()
        bad["ops"][0]["body"][dead_field] = val
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ir.DagIR.model_validate(bad)

    body: dict[str, Any] = {"ops": [], "outputs": []}
    for i in range(ir_types.MAX_SUB_IR_DEPTH + 1):
        body = {
            "ops": [{"op": "grad", "body": body, "grad_of": "x", "grad_out": {"x": f"g{i}"}, "out": []}],
            "outputs": [],
        }
    with pytest.raises(ValidationError, match="DagIR nesting depth exceeds"):
        ir.DagIR.model_validate({"ir_version": 1, "inputs": {"x": "h_x"}, **body})

    dag_schema = yaml.safe_load((ir.SCHEMAS_DIR / "dag_ir.schema.yaml").read_text(encoding="utf-8"))
    assert set(dag_schema["$defs"]["DagBody"]["properties"]) == {"functions", "ops", "outputs"}
    assert dag_schema["$defs"]["StageCallParams"]["propertyNames"] == {"$ref": "#/$defs/PortName"}


def test_stage_call_params_strict_validation_and_immutability() -> None:
    ok = ir.StageCallParams.model_validate(
        {"remat": False, "num_samples": 2, "lr": 0.1, "rows": [0, 1, 2], "straight_through": ("residues",)}
    )
    assert ok.model_extra == {
        "remat": False,
        "num_samples": 2,
        "lr": 0.1,
        "rows": (0, 1, 2),
        "straight_through": ("residues",),
    }
    assert hash(ok) is not None
    assert ir.StageCallParams.model_validate_json(ok.model_dump_json(exclude_none=True)) == ok

    for bad_payload in (
        {"remat": None},
        {"rows": None},
        {"nested_dict": {"a": 1}},
        {"nested_list": [[1, 2]]},
        {"nan_val": float("nan")},
        {"inf_val": float("inf")},
        {"huge_str": "x" * 257},
        {"huge_int": 2**32},
        {"1bad_key": 1},
        {"bad-key": 1},
        {f"p{i}": i for i in range(65)},
    ):
        with pytest.raises(ValidationError):
            ir.StageCallParams.model_validate(bad_payload)
