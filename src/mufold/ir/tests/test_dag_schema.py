"""Schema validation and YAML export tests for ``GradOp`` and pure ``DagBody`` scoping."""

import json
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

import mufold.ir as ir
from mufold.ir import schema as ir_schema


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
    grad_op.update(grad_overrides)
    return {
        "ir_version": 1,
        "inputs": {"x": "h_x", "ct": "h_ct"},
        "ops": [grad_op],
        "outputs": ["g_x"],
    }


def test_grad_op_valid_forms_nested_loop_map_and_roundtrip() -> None:
    # 1. Standard grad_of with outer + inner wrt vars and forwarded body output.
    dag = ir.DagIR.model_validate_json(json.dumps(_base_grad_dag()))
    assert isinstance(dag.ops[0], ir.GradOp)
    assert ir.DagIR.model_validate(dag.document()) == dag

    # 2. Empty out / empty body.outputs (gradients only), plus binding outer name equal to inner local name.
    grad_only = _base_grad_dag(
        body={"ops": [{"op": "call_fn", "fn": "loss:bbbbbbbb", "args": ["x"], "out": ["l"]}]},
        grad_of="l",
        grad_out={"x": "l"},
        out=[],
    )
    grad_only["outputs"] = ["l"]
    _ = ir.DagIR.model_validate(grad_only)

    # 3. General cotangents mode.
    ct_dag = _base_grad_dag(
        body={"ops": [{"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["y"]}], "outputs": ["y"]},
        grad_of=None,
        cotangents={"y": "ct"},
        grad_out={"x": "g_x"},
        out=["y_out"],
    )
    del ct_dag["ops"][0]["grad_of"]
    _ = ir.DagIR.model_validate(ct_dag)

    # 4. GradOp nested inside LoopOp (1-RPC optimization loop) and inside MapOp (microbatched per-candidate grad).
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


def test_grad_op_validation_errors_and_dag_body_grad_rejection() -> None:
    # 1. Neither grad_of nor cotangents.
    no_seed = _base_grad_dag()
    del no_seed["ops"][0]["grad_of"]
    with pytest.raises(ValidationError, match="exactly one of 'grad_of' or 'cotangents'"):
        ir.DagIR.model_validate(no_seed)

    # 2. Both grad_of and cotangents.
    both_seed = _base_grad_dag(cotangents={"h": "ct"})
    with pytest.raises(ValidationError, match="exactly one of 'grad_of' or 'cotangents'"):
        ir.DagIR.model_validate(both_seed)

    # 3. Empty cotangents / empty grad_out.
    empty_ct = _base_grad_dag(cotangents={})
    del empty_ct["ops"][0]["grad_of"]
    with pytest.raises(ValidationError, match="'cotangents' must be non-empty"):
        ir.DagIR.model_validate(empty_ct)

    with pytest.raises(ValidationError, match="'grad_out' must be non-empty"):
        ir.DagIR.model_validate(_base_grad_dag(grad_out={}))

    # 4. out length mismatch, duplicates, out/grad_out overlap, and outer shadowing.
    with pytest.raises(ValidationError, match=r"must match body\.outputs count"):
        ir.DagIR.model_validate(_base_grad_dag(out=[]))

    dup_out = _base_grad_dag(
        body={"ops": [{"op": "call_fn", "fn": "loss:bbbbbbbb", "args": ["x"], "out": ["l"]}], "outputs": ["l", "l"]},
        grad_of="l",
        grad_out={"x": "g_x"},
        out=["o", "o"],
    )
    with pytest.raises(ValidationError, match="'out' must not contain duplicates"):
        ir.DagIR.model_validate(dup_out)

    with pytest.raises(ValidationError, match="'grad_out' values must not contain duplicates"):
        ir.DagIR.model_validate(_base_grad_dag(grad_out={"x": "g_dup", "h": "g_dup"}))

    with pytest.raises(ValidationError, match="overlap"):
        ir.DagIR.model_validate(_base_grad_dag(grad_out={"x": "loss"}))

    with pytest.raises(ValidationError, match="redefines SSA variable"):
        ir.DagIR.model_validate(_base_grad_dag(out=["x"]))

    with pytest.raises(ValidationError, match="redefines SSA variable"):
        ir.DagIR.model_validate(_base_grad_dag(grad_out={"x": "x"}))

    # 5. Undefined grad_of, cotangents target/seed, and grad_out wrt key.
    with pytest.raises(ValidationError, match="undefined or cyclic SSA variable"):
        ir.DagIR.model_validate(_base_grad_dag(grad_of="missing_var"))

    bad_ct_target = _base_grad_dag(cotangents={"missing_target": "ct"})
    del bad_ct_target["ops"][0]["grad_of"]
    with pytest.raises(ValidationError, match="undefined or cyclic SSA variable"):
        ir.DagIR.model_validate(bad_ct_target)

    bad_ct_seed = _base_grad_dag(cotangents={"h": "missing_seed"})
    del bad_ct_seed["ops"][0]["grad_of"]
    with pytest.raises(ValidationError, match="undefined or cyclic SSA variable"):
        ir.DagIR.model_validate(bad_ct_seed)

    with pytest.raises(ValidationError, match="undefined or cyclic SSA variable"):
        ir.DagIR.model_validate(_base_grad_dag(grad_out={"missing_wrt": "g_x"}))

    # 6. DagBody strictly rejects grad_of / cotangents / grad_wrt (only allowed on DagIR or GradOp).
    for dead_field, val in [("grad_of", "h"), ("cotangents", {"h": "ct"}), ("grad_wrt", ["x"])]:
        bad_grad_body = _base_grad_dag()
        bad_grad_body["ops"][0]["body"][dead_field] = val
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ir.DagIR.model_validate(bad_grad_body)

        bad_map_body = {
            "ir_version": 1,
            "inputs": {"x": "h_x", "ct": "h_ct"},
            "ops": [
                {
                    "op": "map",
                    "xs": {"xi": "x"},
                    "body": {"ops": [], "outputs": ["xi"], dead_field: val},
                    "out": ["ys"],
                }
            ],
            "outputs": ["ys"],
        }
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ir.DagIR.model_validate(bad_map_body)

    # 7. GradOp counts toward MAX_SUB_IR_DEPTH nesting limit.
    body: dict[str, Any] = {"ops": [], "outputs": []}
    for i in range(ir_schema.MAX_SUB_IR_DEPTH + 1):
        body = {
            "ops": [{"op": "grad", "body": body, "grad_of": "x", "grad_out": {"x": f"g{i}"}, "out": []}],
            "outputs": [],
        }
    with pytest.raises(ValidationError, match="DagIR nesting depth exceeds"):
        ir.DagIR.model_validate({"ir_version": 1, "inputs": {"x": "h_x"}, **body})


def test_dag_schema_yaml_grad_op_and_pure_dag_body() -> None:
    dag_schema = yaml.safe_load((ir.SCHEMAS_DIR / "dag_ir.schema.yaml").read_text(encoding="utf-8"))
    dag_body_props = set(dag_schema["$defs"]["DagBody"]["properties"])
    assert dag_body_props == {"functions", "ops", "outputs"}
    for removed in ("grad_of", "cotangents", "grad_wrt"):
        assert removed not in dag_body_props
        assert removed in dag_schema["properties"]

    grad_def = dag_schema["$defs"]["GradOp"]
    assert dag_schema["$defs"]["DagOp"]["discriminator"]["mapping"]["grad"] == "#/$defs/GradOp"
    assert grad_def["properties"]["grad_out"]["minProperties"] == 1
    assert set(grad_def["required"]) == {"body", "grad_out"}

    scp_def = dag_schema["$defs"]["StageCallParams"]
    assert scp_def["propertyNames"] == {"$ref": "#/$defs/PortName"}
    assert scp_def["maxProperties"] == 64
    assert "anyOf" in scp_def["additionalProperties"]


def test_stage_call_params_strict_validation_and_immutability() -> None:
    ok = ir.StageCallParams.model_validate(
        {"fast_inference": False, "num_samples": 2, "lr": 0.1, "rows": [0, 1, 2], "straight_through": ("residues",)}
    )
    assert ok.model_extra == {"num_samples": 2, "lr": 0.1, "rows": (0, 1, 2), "straight_through": ("residues",)}
    assert hash(ok) is not None
    rt = ir.StageCallParams.model_validate_json(ok.model_dump_json(exclude_none=True))
    assert rt == ok

    for bad_payload in (
        {"fast_inference": None},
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
