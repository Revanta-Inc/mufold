"""Schema, lazy-import, YAML zero-drift, FunctionCache GC, DagIR, and wire/raw-JSON safety tests."""

import copy
import gc
import json
import subprocess
import sys
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import pytest
import yaml
from pydantic import ValidationError

import mufold.ir as ir
from mufold.ir import _types as ir_types
from mufold.ir import schema as ir_schema

EXPECTED_PUBLIC_API = {
    "IR_VERSION",
    "SCHEMAS_DIR",
    "FunctionIR",
    "FunctionSkeleton",
    "DagIR",
    "DagBody",
    "TensorSpec",
    "DagOp",
    "CallFnOp",
    "CallStageOp",
    "StageCallParams",
    "GradOp",
    "LoopOp",
    "TrackBest",
    "MapOp",
    "ConstValue",
    "ScalarConst",
    "NonFiniteConst",
    "BytesConst",
    "CompiledFunction",
    "FunctionCache",
    "trace",
    "compile",
    "evaluate",
    "export_schemas",
    "function_ir_schema",
    "dag_ir_schema",
}


def _op_skel(
    inputs: Sequence[tuple[str, list[int], str]],
    op: str,
    args: list[str],
    params: dict[str, Any] | None = None,
    *,
    consts: Sequence[tuple[str, list[int], str]] = (),
) -> dict[str, Any]:
    op_doc: dict[str, Any] = {"op": op, "args": args, "out": ["y"]}
    if params is not None:
        op_doc["params"] = params
    return {
        "inputs": [{"name": n, "shape": s, "dtype": d} for n, s, d in inputs],
        "consts": [{"name": n, "shape": s, "dtype": d} for n, s, d in consts],
        "ops": [op_doc],
        "outputs": ["y"],
    }


def _base_loop_dag() -> dict[str, Any]:
    return {
        "ir_version": 1,
        "inputs": {"x0": "h_x0"},
        "ops": [
            {
                "op": "loop",
                "max_iters": 4,
                "carry": {"c": "x0"},
                "carry_next": {"c": "c_next"},
                "body": {"ops": [{"op": "call_fn", "fn": "step:aaaaaaaa", "args": ["c"], "out": ["c_next", "h"]}]},
                "track_best": {"var": "h", "mode": "max"},
                "history": ["h"],
                "out": {"c": "c_final", "h": "h_seq"},
            }
        ],
        "outputs": ["c_final"],
    }


def _base_map_dag() -> dict[str, Any]:
    return {
        "ir_version": 1,
        "inputs": {"batch": "h_b"},
        "ops": [
            {
                "op": "map",
                "xs": {"item": "batch"},
                "axes": {"item": 0},
                "body": {
                    "ops": [{"op": "call_fn", "fn": "f:aaaaaaaa", "args": ["item"], "out": ["y"]}],
                    "outputs": ["y"],
                },
                "out": ["ys"],
            }
        ],
        "outputs": ["ys"],
    }


def test_public_api_and_lazy_imports() -> None:
    assert set(ir.__all__) == EXPECTED_PUBLIC_API
    src_root = str(Path(ir.__file__).resolve().parents[2])

    # Importing mufold.ir and schema models must load 0 jax or equinox modules.
    lazy_code = (
        f"import sys; sys.path.insert(0, {src_root!r}); "
        "import mufold.ir as ir; "
        "from mufold.ir import DagIR, FunctionIR, FunctionSkeleton; "
        "eager = [m for m in sys.modules if m == 'jax' or m.startswith('jax.') "
        "or m == 'equinox' or m.startswith('equinox.')]; "
        "assert not eager, f'mufold.ir import eagerly loaded {eager}'"
    )
    res_lazy = subprocess.run([sys.executable, "-c", lazy_code], capture_output=True, text=True, check=False)
    assert res_lazy.returncode == 0, res_lazy.stderr

    trace_code = (
        f"import sys; sys.path.insert(0, {src_root!r}); "
        "import mufold.ir; _ = mufold.ir.trace; "
        "heavy = [m for m in sys.modules if m.startswith(('mufold.models', 'mufold.nn', 'mufold.steering', "
        "'mufold.design', 'rdkit', 'biotite', 'scipy', 'highpairformer'))]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    res_trace = subprocess.run([sys.executable, "-c", trace_code], capture_output=True, text=True, check=False)
    assert res_trace.returncode == 0, res_trace.stderr


def test_checked_in_yaml_schemas_have_zero_drift_and_bundle_mode() -> None:
    fn_text = (ir.SCHEMAS_DIR / "function_ir.schema.yaml").read_text(encoding="utf-8")
    dag_text = (ir.SCHEMAS_DIR / "dag_ir.schema.yaml").read_text(encoding="utf-8")
    expected_fn = ir.function_ir_schema()
    expected_dag = ir.dag_ir_schema(bundle=False)
    bundled_dag = ir.dag_ir_schema(bundle=True)
    bundled_dag_text = yaml.safe_dump(bundled_dag, sort_keys=True, allow_unicode=True)

    assert fn_text == yaml.safe_dump(expected_fn, sort_keys=True, allow_unicode=True)
    assert dag_text == yaml.safe_dump(expected_dag, sort_keys=True, allow_unicode=True)

    for text in (fn_text, dag_text, bundled_dag_text):
        assert "null" not in text

    assert [line.strip() for line in fn_text.splitlines() if "title:" in line] == ["title: FunctionIR"]
    assert [line.strip() for line in dag_text.splitlines() if "title:" in line] == ["title: DagIR"]
    assert [line.strip() for line in bundled_dag_text.splitlines() if "title:" in line] == ["title: DagIR"]

    assert "$ref: function_ir.schema.yaml" in dag_text
    for pruned_def in ("FunctionIR", "FunctionSkeleton", "TensorOp", "TensorSpec", "GatherOp"):
        assert pruned_def not in expected_dag["$defs"]
        assert pruned_def in bundled_dag["$defs"]
    assert "function_ir.schema.yaml" not in bundled_dag_text


def test_fn_id_and_function_cache_lru_gc() -> None:
    assert ir_schema.sanitize_fn_name("<lambda>") == "fn"
    assert ir_schema.sanitize_fn_name("123_my-loss!") == "_123_my_loss"
    assert ir_schema.make_fn_id("apply_delta", token="k4m7x2q7") == "apply_delta:k4m7x2q7"
    random_fid = ir_schema.make_fn_id("my_loss")
    assert random_fid.startswith("my_loss:")
    assert len(random_fid) == len("my_loss:") + 8
    with pytest.raises(ValueError, match="base32"):
        ir_schema.make_fn_id("bad", token="INVALID1")

    cache = ir.FunctionCache(maxsize=2)
    ir1_a = ir.trace(lambda x: x + 1.0, name="step")(jnp.ones((3,), dtype=jnp.float32))
    ir1_b = ir.trace(lambda x: x + 9.0, name="step")(jnp.ones((3,), dtype=jnp.float32))
    ir2 = ir.trace(lambda x: jnp.sin(x), name="s")(jnp.ones((3,), dtype=jnp.float32))
    ir3 = ir.trace(lambda x: jnp.cos(x) * 2.0, name="c")(jnp.ones((4,), dtype=jnp.float32))

    fid1, c1 = cache.register(ir1_a)
    fid1_dup, c1_dup = cache.register(ir1_b)
    assert fid1 == fid1_dup
    assert c1 is c1_dup
    assert cache.get(fid1) is c1
    assert cache.compile_count == 1

    fid2, c2 = cache.register(ir2)
    ref2 = weakref.ref(c2)
    del c2
    _ = cache.get_or_compile(ir1_a.skeleton)  # Refresh ir1 in LRU so ir2 is evicted next.
    assert cache.hit_count == 2
    fid3, _ = cache.register(ir3)
    gc.collect()

    assert len(cache) == 2
    assert cache.compile_count == 3
    assert ref2() is None, "Evicted CompiledFunction leaked via strong reference in FunctionCache"
    assert cache.get(fid2) is None
    assert cache.get(fid1) is c1
    assert cache.get(fid3) is not None


def test_dag_ir_roundtrip_and_cotangents() -> None:
    add_ir = ir.trace(lambda p, z: z + p, name="apply_pert")(jnp.ones((4, 4, 8)), jnp.ones((4, 4, 8)))
    scale_ir = ir.trace(lambda d: d * 0.5, name="scale_d")(jnp.ones((4, 4, 16)))

    dag_payload = {
        "ir_version": 1,
        "inputs": {"params": "h_p0:abcd2345", "s0": "h_s0", "z0": "h_z0", "emb": "h_emb", "k0": "h_k0", "xs": "h_xs"},
        "functions": {"local_scale": scale_ir.document()},
        "ops": [
            {"op": "call_fn", "fn": add_ir.document(), "args": ["params", "z0"], "out": ["z_pert"]},
            {
                "op": "call_stage",
                "binding": "fold",
                "stage": "trunk_step",
                "args": {"s": "s0", "z": "z_pert", "embedded": "emb", "key": "k0"},
                "params": {"fast_inference": False},
                "out": {"s": "s1", "z": "z1", "distogram_logits": "d1"},
            },
            {"op": "call_fn", "fn": "local_scale", "args": ["d1"], "out": ["d_scaled"]},
            {
                "op": "call_fn",
                "fn": "my_loss:k4m7x2q7",
                "const_values": {"c0": {"encoding": "scalar", "value": 0.25}},
                "args": ["d_scaled", "params"],
                "out": ["loss", "stop_flag"],
            },
            {
                "op": "loop",
                "max_iters": 10,
                "carry": {"c_z": "z1"},
                "carry_next": {"c_z": "c_z_next"},
                "body": {
                    "ops": [
                        {
                            "op": "call_fn",
                            "fn": "step_fn:abcdefgh",
                            "args": ["c_z", "params"],
                            "out": ["c_z_next", "step_loss", "done"],
                        }
                    ]
                },
                "stop_if": "done",
                "track_best": {"var": "step_loss", "mode": "min"},
                "history": ["step_loss"],
                "out": {"c_z": "z_loop", "step_loss": "hist_l"},
            },
            {
                "op": "map",
                "xs": {"x_item": "xs"},
                "axes": {"x_item": 0},
                "microbatch_size": 2,
                "body": {
                    "ops": [
                        {
                            "op": "call_stage",
                            "stage": "embed_sequence",
                            "args": {"seq": "x_item"},
                            "out": {"embedded": "item_emb"},
                        }
                    ],
                    "outputs": ["item_emb"],
                },
                "out": ["mapped_emb"],
            },
        ],
        "outputs": ["loss", "z_loop", "mapped_emb"],
        "fetch": ["loss", "hist_l"],
        "grad_of": "loss",
        "grad_wrt": ["params"],
        "release": ["h_old:zzzz2222"],
    }
    dag = ir.DagIR.model_validate_json(json.dumps(dag_payload))
    assert ir.DagIR.model_validate(dag.document()) == dag

    ir.DagIR.model_validate(
        {
            "ir_version": 1,
            "inputs": {"x": "h_x", "ct_y": "h_ct"},
            "ops": [{"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["y"]}],
            "outputs": ["y"],
            "cotangents": {"y": "ct_y"},
            "grad_wrt": ["x"],
        }
    )
    ir.DagIR.model_validate(_base_loop_dag())
    ir.DagIR.model_validate(_base_map_dag())


def _mut(base: dict[str, Any], op_patch: dict[str, Any]) -> dict[str, Any]:
    doc = copy.deepcopy(base)
    doc["ops"][0].update(op_patch)
    return doc


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        pytest.param(
            _mut(_base_loop_dag(), {"body": {**_base_loop_dag()["ops"][0]["body"], "ir_version": 1}}),
            "Extra inputs are not permitted",
            id="loop-body-envelope-field",
        ),
        pytest.param(
            _mut(_base_map_dag(), {"body": {**_base_map_dag()["ops"][0]["body"], "fetch": ["y"]}}),
            "Extra inputs are not permitted",
            id="map-body-envelope-field",
        ),
        pytest.param(
            {
                "ir_version": 1,
                "inputs": {"x": "h_x", "ct_y": "h_ct"},
                "ops": [{"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["y"]}],
                "outputs": ["y"],
                "cotangents": {"missing_target": "ct_y"},
                "grad_wrt": ["x"],
            },
            "undefined or cyclic SSA variable",
            id="cotangent-missing-target",
        ),
        pytest.param(
            {
                "ir_version": 1,
                "inputs": {"x": "h_x", "ct_y": "h_ct"},
                "ops": [{"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["y"]}],
                "outputs": ["y"],
                "cotangents": {"y": "missing_seed"},
                "grad_wrt": ["x"],
            },
            "undefined or cyclic SSA variable",
            id="cotangent-missing-seed",
        ),
        pytest.param(
            {
                "ir_version": 1,
                "inputs": {"x": "h_x"},
                "ops": [
                    {"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x", "v_future"], "out": ["v_now"]},
                    {"op": "call_fn", "fn": "f2:bbbbbbbb", "args": ["v_now"], "out": ["v_future"]},
                ],
                "outputs": ["v_future"],
            },
            "undefined or cyclic SSA variable",
            id="cyclic-ssa",
        ),
        pytest.param(
            {
                "ir_version": 1,
                "inputs": {"x": "h_x"},
                "ops": [
                    {"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["y"]},
                    {"op": "call_fn", "fn": "f2:bbbbbbbb", "args": ["y"], "out": ["y"]},
                ],
                "outputs": ["y"],
            },
            "redefines SSA variable",
            id="dup-ssa",
        ),
        pytest.param(
            {
                "ir_version": 1,
                "inputs": {"x": "h_x"},
                "ops": [{"op": "call_fn", "fn": "undeclared_fn", "args": ["x"], "out": ["y"]}],
                "outputs": ["y"],
            },
            "neither a '<name>:<base32>' FnId nor declared",
            id="undeclared-fn",
        ),
        pytest.param(_mut(_base_loop_dag(), {"carry_next": {"wrong": "c_next"}}), "keys must match", id="loop-cn-keys"),
        pytest.param(_mut(_base_loop_dag(), {"carry_next": {"c": "x0"}}), "produced inside body", id="loop-cn-outer"),
        pytest.param(_mut(_base_loop_dag(), {"out": {"unknown": "c_final"}}), "not in carry or history", id="loop-out"),
        pytest.param(_mut(_base_loop_dag(), {"history": ["h", "h"]}), "duplicates", id="loop-dup-history"),
        pytest.param(
            _mut(_base_loop_dag(), {"carry": {"x0": "x0"}, "carry_next": {"x0": "c_next"}, "out": {"x0": "c_final"}}),
            "shadow outer SSA variables",
            id="loop-shadow-carry",
        ),
        pytest.param(_mut(_base_loop_dag(), {"stop_if": "x0"}), "produced inside body", id="loop-outer-stop"),
        pytest.param(
            _mut(_base_loop_dag(), {"track_best": {"var": "x0", "mode": "min"}}),
            "produced inside body",
            id="loop-outer-track",
        ),
        pytest.param(_mut(_base_map_dag(), {"axes": {"item": ir_types.MAX_RANK}}), None, id="map-oob-axis"),
        pytest.param(_mut(_base_map_dag(), {"axes": {"item": None}}), None, id="map-none-axis"),
        pytest.param(
            _mut(_base_map_dag(), {"xs": {"batch": "batch"}, "axes": {"batch": 0}}),
            "shadow outer SSA variables",
            id="map-shadow-xs",
        ),
        pytest.param(_mut(_base_map_dag(), {"out": ["y1", "y2"]}), r"must match body\.outputs count", id="map-out-len"),
    ],
)
def test_dag_ir_invalid_cases(payload: dict[str, Any], match: str | None) -> None:
    with pytest.raises(ValidationError, match=match):
        ir.DagIR.model_validate(payload)


def test_dim_bounds_tensor_byte_ceiling_and_linalg_batch_cap() -> None:
    for huge_dim in (ir_types.MAX_DIM_SIZE + 1, 2**65):
        with pytest.raises(ValidationError):
            ir.TensorSpec.model_validate({"name": "v0", "shape": [huge_dim], "dtype": "f32"})

    opendde = ir.FunctionSkeleton.model_validate(_op_skel([("pair", [2048, 2048, 384], "f32")], "neg", ["pair"]))
    assert opendde.inputs[0].nbytes == 6 * (1024**3)

    bombs = [
        _op_skel([], "iota", [], {"dtype": "f32", "shape": [4096, 4096, 512], "axis": 0}),
        _op_skel(
            [("s", [], "f32")], "broadcast_in_dim", ["s"], {"shape": [4096, 4096, 512], "broadcast_dimensions": []}
        ),
        _op_skel([("v0", [1024, 1024], "f32")], "tile", ["v0"], {"reps": [4, 2048]}),
        _op_skel([("k", [], "prng_key")], "random_bits", ["k"], {"bit_width": 32, "shape": [4096, 4096, 512]}),
    ]
    for bomb in bombs:
        with pytest.raises(ValidationError, match="exceeds"):
            ir.FunctionSkeleton.model_validate(bomb)

    big_m = [{"name": "m", "shape": [ir_types.MAX_SMALL_LINALG_BATCH + 1, 2, 2], "dtype": "f32"}]
    for linalg_op in (
        {"op": "eigh", "args": ["m"], "out": ["y", "w"]},
        {"op": "svd", "args": ["m"], "params": {"compute_uv": False}, "out": ["y"]},
        {"op": "lu", "args": ["m"], "out": ["y", "piv", "perm"]},
        {"op": "triangular_solve", "args": ["m", "m"], "out": ["y"]},
    ):
        with pytest.raises(ValidationError, match="batch size"):
            ir.FunctionSkeleton.model_validate({"inputs": big_m, "consts": [], "ops": [linalg_op], "outputs": ["y"]})


def test_wire_json_hardening_and_tree_depth_cap() -> None:
    huge_str = '{"ir_version":1,"pad":"' + ("a" * (ir_types.MAX_WIRE_BYTES + 10)) + '"}'
    with pytest.raises(ValueError, match="chars"):
        ir.FunctionIR.model_validate_json(huge_str)

    multibyte_str = '{"ir_version":1,"pad":"' + ("\u00e9" * (ir_types.MAX_WIRE_BYTES // 2 + 100)) + '"}'
    assert len(multibyte_str) < ir_types.MAX_WIRE_BYTES
    with pytest.raises(ValueError, match="bytes"):
        ir.FunctionIR.model_validate_json(multibyte_str)

    with pytest.raises(ValueError, match="bytes"):
        ir.FunctionIR.model_validate_json(b'{"p":"' + b"x" * (ir_types.MAX_WIRE_BYTES + 16) + b'"}')

    base_json = ir.trace(lambda x: -x)(jnp.ones((2,), dtype=jnp.float32)).model_dump_json(exclude_none=True)
    for dup_prefix in ('{"name":"fn","name":"other",', '{"name":"fn","\\u006eame":"other",'):
        with pytest.raises(ValueError, match="duplicate JSON object key"):
            ir.FunctionIR.model_validate_json(dup_prefix + base_json[1:])

    deep_json = "[" * (ir_types.MAX_JSON_DEPTH + 1) + "]" * (ir_types.MAX_JSON_DEPTH + 1)
    with pytest.raises(ValueError, match="JSON nesting depth exceeds"):
        ir.FunctionIR.model_validate_json(deep_json)

    for bad_tok in ("NaN", "Infinity", "-Infinity"):
        raw = (
            '{"ir_version":1,"name":"fn","skeleton":{"inputs":[],"consts":[{"name":"c0","shape":[],"dtype":"f32"}],'
            '"ops":[],"outputs":["c0"]},"const_values":{"c0":{"encoding":"scalar","value":' + bad_tok + "}}}"
        )
        with pytest.raises(ValueError, match="non-RFC 8259 bare JSON token"):
            ir.FunctionIR.model_validate_json(raw)

    def nested_tree(depth: int) -> dict[str, Any]:
        node: dict[str, Any] = {"kind": "leaf", "index": 0}
        for _ in range(depth):
            node = {"kind": "tuple", "items": [node]}
        return node

    ir_types.TreeTuple.model_validate(nested_tree(ir_types.MAX_TREE_DEPTH))
    with pytest.raises(ValidationError, match="TreeNode nesting depth exceeds"):
        ir_types.TreeTuple.model_validate(nested_tree(ir_types.MAX_TREE_DEPTH + 1))


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        pytest.param(
            _op_skel(
                [("pred", [], "bool")],
                "cond",
                ["pred"],
                {
                    "branches": [
                        {
                            "inputs": [],
                            "consts": [{"name": "c0", "shape": [3], "dtype": "f32"}],
                            "ops": [],
                            "outputs": ["c0"],
                        },
                        {
                            "inputs": [],
                            "consts": [{"name": "c1", "shape": [3], "dtype": "f32"}],
                            "ops": [],
                            "outputs": ["c1"],
                        },
                    ]
                },
                consts=[("c0", [2], "f32")],
            ),
            "conflicting TensorSpec for constant 'c0'",
            id="cond-const-conflict",
        ),
        pytest.param(
            _op_skel([("v0", [4], "f32")], "neg", ["v_missing"]),
            "undefined or post-defined SSA variable",
            id="undef-ssa",
        ),
        pytest.param(
            _op_skel([("v0", [4], "f32")], "reshape", ["v0"], {"new_sizes": [2, 3]}),
            "reshape element count mismatch",
            id="reshape-count",
        ),
        pytest.param(
            _op_skel([("k", [2, 3], "prng_key")], "reshape", ["k"], {"new_sizes": [3, 2], "dimensions": [1, 0]}),
            "prng_key",
            id="reshape-prng-dims",
        ),
        pytest.param(
            _op_skel([("k", [], "prng_key"), ("p", [], "bool")], "error_if", ["p", "k"], {"message": "bad"}),
            "prng_key",
            id="error-if-prng",
        ),
        pytest.param(
            _op_skel([("p", [2], "bool"), ("x", [2], "f32")], "error_if", ["p", "x"], {"message": "bad"}),
            "0-D bool",
            id="error-if-nonscalar-pred",
        ),
        pytest.param(
            _op_skel(
                [("op", [4, 5, 3], "f32"), ("idx", [2, 1], "i32"), ("upd", [2, 5, 3], "f32")],
                "scatter_add",
                ["op", "idx", "upd"],
                {"update_window_dims": [2, 1], "inserted_window_dims": [0], "scatter_dims_to_operand_dims": [0]},
            ),
            "strictly sorted",
            id="scatter-unsorted",
        ),
        pytest.param(
            _op_skel(
                [("op", [4, 5], "f32"), ("idx", [2, 1], "i32"), ("upd", [3, 5], "f32")],
                "scatter_add",
                ["op", "idx", "upd"],
                {"update_window_dims": [1], "inserted_window_dims": [0], "scatter_dims_to_operand_dims": [0]},
            ),
            "non-window dims",
            id="scatter-non-window",
        ),
        pytest.param(
            _op_skel(
                [("op", [4, 5], "f32"), ("idx", [2, 1], "i32"), ("upd", [2, 6], "f32")],
                "scatter_add",
                ["op", "idx", "upd"],
                {"update_window_dims": [1], "inserted_window_dims": [0], "scatter_dims_to_operand_dims": [0]},
            ),
            "exceeds operand window size",
            id="scatter-window-too-big",
        ),
        pytest.param(
            _op_skel(
                [("op", [0, 5], "f32"), ("idx", [2, 1], "i32"), ("upd", [2, 5], "f32")],
                "scatter_add",
                ["op", "idx", "upd"],
                {"update_window_dims": [1], "inserted_window_dims": [0], "scatter_dims_to_operand_dims": [0]},
            ),
            "cannot have size 0",
            id="scatter-zero-axis",
        ),
        pytest.param(
            _op_skel(
                [("op", [2, 4], "f32"), ("idx", [3, 1], "i32"), ("upd", [3], "f32")],
                "scatter_set",
                ["op", "idx", "upd"],
                {
                    "update_window_dims": [],
                    "inserted_window_dims": [1],
                    "scatter_dims_to_operand_dims": [1],
                    "operand_batching_dims": [0],
                    "scatter_indices_batching_dims": [0],
                },
            ),
            "batching dim size mismatch",
            id="scatter-batch-mismatch",
        ),
        pytest.param(
            _op_skel(
                [("op", [4, 4, 3], "f32"), ("idx", [2, 2], "i32")],
                "gather",
                ["op", "idx"],
                {
                    "offset_dims": [1],
                    "collapsed_slice_dims": [1, 0],
                    "start_index_map": [0, 1],
                    "slice_sizes": [1, 1, 3],
                },
            ),
            "strictly sorted",
            id="gather-unsorted",
        ),
        pytest.param(
            _op_skel(
                [("op", [2, 4, 3], "f32"), ("idx", [5, 1], "i32")],
                "gather",
                ["op", "idx"],
                {
                    "offset_dims": [1],
                    "collapsed_slice_dims": [1],
                    "start_index_map": [1],
                    "operand_batching_dims": [0],
                    "start_indices_batching_dims": [0],
                    "slice_sizes": [1, 1, 3],
                },
            ),
            "batching dim size mismatch",
            id="gather-batch-mismatch",
        ),
        pytest.param(
            _op_skel(
                [("x", [4, 4], "f32"), ("i0", [], "i32"), ("i1", [], "u32")],
                "dynamic_slice",
                ["x", "i0", "i1"],
                {"slice_sizes": [2, 2]},
            ),
            "same integer dtype",
            id="dyn-slice-mixed-idx",
        ),
        pytest.param(
            _op_skel(
                [("x", [4, 4], "f32"), ("u", [2, 2], "f32"), ("i0", [], "i32"), ("i1", [], "u32")],
                "dynamic_update_slice",
                ["x", "u", "i0", "i1"],
            ),
            "same integer dtype",
            id="dyn-update-slice-mixed-idx",
        ),
        pytest.param(_op_skel([("x", [2], "u32")], "abs", ["x"]), "abs does not accept u32", id="abs-u32"),
        pytest.param(
            _op_skel([("x", [2], "i32")], "integer_pow", ["x"], {"exponent": -1}),
            "negative exponent",
            id="int-pow-neg",
        ),
        pytest.param(
            _op_skel([("x", [4], "bool")], "bitcast_convert_type", ["x"], {"new_dtype": "u8"}),
            "bitcast_convert_type does not accept bool",
            id="bitcast-bool",
        ),
        pytest.param(
            _op_skel(
                [("a", [2, 3], "f32"), ("b", [3, 2], "f32")],
                "dot_general",
                ["a", "b"],
                {"lhs_contracting_dims": [1], "rhs_contracting_dims": [0], "preferred_element_type": "f16"},
            ),
            "narrower",
            id="dot-narrow-pref",
        ),
        pytest.param(
            _op_skel(
                [("a", [2, 3], "f32"), ("b", [3, 2], "f32")],
                "dot_general",
                ["a", "b"],
                {"lhs_contracting_dims": [1], "rhs_contracting_dims": [0], "preferred_element_type": "i32"},
            ),
            "floating preferred_element_type",
            id="dot-int-pref-for-float",
        ),
    ],
)
def test_raw_json_skeleton_invariants(payload: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        ir.FunctionSkeleton.model_validate(payload)


def test_reduce_and_unsigned_ints() -> None:
    for ir_dt, jnp_dt, vals, expected in [
        ("u8", jnp.uint8, [0b11110011, 0b10110001], 0b10110001),
        ("u16", jnp.uint16, [0xFF0F, 0x0FFF], 0x0F0F),
        ("u32", jnp.uint32, [0xFFFF00FF, 0x0FFF000F], 0x0FFF000F),
    ]:
        skel = ir.FunctionSkeleton.model_validate(_op_skel([("x", [2], ir_dt)], "reduce_and", ["x"], {"axes": [0]}))
        assert int(ir.evaluate(ir.FunctionIR(skeleton=skel), jnp.array(vals, dtype=jnp_dt))) == expected


def test_scalar_const_overflow_rejection() -> None:
    with pytest.raises(ValidationError, match="overflows float64"):
        ir.ScalarConst(value=10**400)
    with pytest.raises(ValidationError, match="finite"):
        ir.ScalarConst(value=1e100)
    with pytest.raises(ValueError, match="overflows finite f16"):
        ir_schema.validate_const_value(ir.TensorSpec(name="c", shape=(), dtype="f16"), ir.ScalarConst(value=100_000.0))
    with pytest.raises(ValueError, match="overflows finite bf16"):
        ir_schema.validate_const_value(ir.TensorSpec(name="c", shape=(), dtype="bf16"), ir.ScalarConst(value=3.40e38))
