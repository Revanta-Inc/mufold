"""Schema, lazy-import, YAML zero-drift, FunctionCache weakref GC, DagIR, and wire/raw-JSON safety tests."""

import gc
import json
import subprocess
import sys
import weakref
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import pytest
import yaml
from pydantic import ValidationError

import mufold.ir as ir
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


def test_worktree_resolution_line_limits_public_api_and_lazy_imports() -> None:
    ir_path = Path(ir.__file__).resolve()
    assert "mufold-json-ir" in ir_path.parts, f"Expected mufold-json-ir worktree, got {ir_path}"
    assert set(ir.__all__) == EXPECTED_PUBLIC_API

    ir_dir = ir_path.parent
    py_files = sorted(ir_dir.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        line_count = len(py_file.read_text(encoding="utf-8").splitlines())
        assert line_count < 1000, f"{py_file.relative_to(ir_dir)} has {line_count} lines (>= 1000)"

    src_root = str(ir_path.parents[2])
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

    code = (
        f"import sys; sys.path.insert(0, {src_root!r}); "
        "import mufold.ir; "
        "_ = mufold.ir.trace; "
        "heavy = [m for m in sys.modules if m.startswith(('mufold.models', 'mufold.nn', 'mufold.steering', "
        "'mufold.design', 'rdkit', 'biotite', 'scipy', 'highpairformer'))]; "
        "assert not heavy, f'Unexpected heavy imports: {heavy}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_checked_in_yaml_schemas_have_zero_drift_and_bundle_mode() -> None:
    fn_schema_path = ir.SCHEMAS_DIR / "function_ir.schema.yaml"
    dag_schema_path = ir.SCHEMAS_DIR / "dag_ir.schema.yaml"
    assert fn_schema_path.is_file()
    assert dag_schema_path.is_file()
    assert not (ir.SCHEMAS_DIR / "function_ir.schema.json").exists()
    assert not (ir.SCHEMAS_DIR / "dag_ir.schema.json").exists()

    fn_text = fn_schema_path.read_text(encoding="utf-8")
    dag_text = dag_schema_path.read_text(encoding="utf-8")
    expected_fn = ir.function_ir_schema()
    expected_dag = ir.dag_ir_schema(bundle=False)
    bundled_dag = ir.dag_ir_schema(bundle=True)
    bundled_dag_text = yaml.safe_dump(bundled_dag, sort_keys=True, allow_unicode=True)

    assert yaml.safe_load(fn_text) == expected_fn
    assert yaml.safe_load(dag_text) == expected_dag
    assert fn_text == yaml.safe_dump(expected_fn, sort_keys=True, allow_unicode=True)
    assert dag_text == yaml.safe_dump(expected_dag, sort_keys=True, allow_unicode=True)

    for text in (fn_text, dag_text, bundled_dag_text):
        assert "null" not in text

    # Root-only title across all generated schemas.
    assert [line.strip() for line in fn_text.splitlines() if "title:" in line] == ["title: FunctionIR"]
    assert [line.strip() for line in dag_text.splitlines() if "title:" in line] == ["title: DagIR"]
    assert [line.strip() for line in bundled_dag_text.splitlines() if "title:" in line] == ["title: DagIR"]

    # External $ref in unbundled dag_ir.schema.yaml + pruned FunctionIR-only $defs.
    assert "$ref: function_ir.schema.yaml" in dag_text
    for pruned_def in ("FunctionIR", "FunctionSkeleton", "TensorOp", "TensorSpec", "GatherOp"):
        assert pruned_def not in expected_dag["$defs"]
        assert pruned_def in bundled_dag["$defs"]
    assert "function_ir.schema.yaml" not in bundled_dag_text

    # Semantic $defs present and leaky/legacy $defs absent.
    for fn_def in (
        "Axis",
        "SignedAxis",
        "Axes",
        "Count",
        "IndexList",
        "AxisPadding",
        "PadWidth",
        "ScalarDType",
        "NumericDType",
        "CastParams",
        "BitcastParams",
        "NoParams",
        "TensorOp",
    ):
        assert fn_def in expected_fn["$defs"]
    for dag_def in (
        "BindingName",
        "StageName",
        "PortBindingMap",
        "VarMap",
        "VarList",
        "MapAxes",
        "TrackBest",
        "CallFnOp",
        "CallStageOp",
        "GradOp",
        "LoopOp",
        "MapOp",
        "DagBody",
    ):
        assert dag_def in expected_dag["$defs"]
    for removed_def in (
        "BoundedVarTuple256",
        "SortVarTuple",
        "NonEmptyVarTuple",
        "NonEmptyVarBindingMap",
        "ArithDType",
        "EmptyParams",
        "TypeConvertParams",
    ):
        assert removed_def not in expected_fn["$defs"]
        assert removed_def not in bundled_dag["$defs"]


def test_fn_id_and_lru_function_cache() -> None:
    assert ir_schema.sanitize_fn_name("<lambda>") == "fn"
    assert ir_schema.sanitize_fn_name("123_my-loss!") == "_123_my_loss"
    fid = ir_schema.make_fn_id("apply_delta", token="k4m7x2q7")
    assert fid == "apply_delta:k4m7x2q7"
    random_fid = ir_schema.make_fn_id("my_loss")
    assert random_fid.startswith("my_loss:")
    assert len(random_fid) == len("my_loss:") + 8

    with pytest.raises(ValueError, match="base32"):
        ir_schema.make_fn_id("bad", token="INVALID1")

    cache = ir.FunctionCache(maxsize=2)
    ir1 = ir.trace(lambda x: x + 1.0)(jnp.ones((3,)))
    ir2 = ir.trace(lambda x: jnp.sin(x))(jnp.ones((3,)))
    ir3 = ir.trace(lambda x: jnp.cos(x) * 2.0)(jnp.ones((4,)))

    reg_id, c1 = cache.register(ir1, token="aaaaaaaa")
    assert reg_id == "fn:aaaaaaaa"
    assert cache.get(reg_id) is c1
    assert cache.compile_count == 1

    _ = cache.get_or_compile(ir2.skeleton)
    assert len(cache) == 2
    _ = cache.get_or_compile(ir1.skeleton)  # Refresh ir1 in LRU
    assert cache.hit_count == 1
    _ = cache.get_or_compile(ir3.skeleton)  # Evicts ir2
    assert len(cache) == 2
    assert cache.compile_count == 3


def test_p0_function_cache_fn_id_eviction_and_weakref_gc() -> None:
    cache = ir.FunctionCache(maxsize=1)
    ir1_a = ir.trace(lambda x: x + 1.0, name="step")(jnp.ones((3,), dtype=jnp.float32))
    ir1_b = ir.trace(lambda x: x + 9.0, name="step")(jnp.ones((3,), dtype=jnp.float32))
    ir2 = ir.trace(lambda x: jnp.sin(x) * 2.0, name="other")(jnp.ones((4,), dtype=jnp.float32))

    fid1, c1 = cache.register(ir1_a)
    fid1_dup, c1_dup = cache.register(ir1_b)
    assert fid1 == fid1_dup
    assert c1 is c1_dup
    assert cache.get(fid1) is c1

    ref1 = weakref.ref(c1)
    del c1, c1_dup

    fid2, _ = cache.register(ir2)
    gc.collect()

    assert ref1() is None, "Evicted CompiledFunction leaked via strong reference in FunctionCache"
    assert cache.get(fid1) is None
    assert cache.get(fid2) is not None


def test_dag_ir_validation_envelope_separation_and_cotangents() -> None:
    add_ir = ir.trace(lambda p, z: z + p, name="apply_pert")(jnp.ones((4, 4, 8)), jnp.ones((4, 4, 8)))
    scale_ir = ir.trace(lambda d: d * 0.5, name="scale_d")(jnp.ones((4, 4, 16)))

    dag_payload = {
        "ir_version": 1,
        "inputs": {
            "params": "h_p0:abcd2345",
            "s0": "h_s0",
            "z0": "h_z0",
            "emb": "h_emb",
            "k0": "h_k0",
            "xs_batch": "h_xs",
        },
        "functions": {"local_scale": scale_ir.document()},
        "ops": [
            {
                "op": "call_fn",
                "fn": add_ir.document(),
                "args": ["params", "z0"],
                "out": ["z_pert"],
            },
            {
                "op": "call_stage",
                "binding": "fold",
                "stage": "trunk_step",
                "args": {"s": "s0", "z": "z_pert", "embedded": "emb", "key": "k0"},
                "params": {"fast_inference": False},
                "out": {"s": "s1", "z": "z1", "distogram_logits": "d1"},
            },
            {
                "op": "call_fn",
                "fn": "local_scale",
                "args": ["d1"],
                "out": ["d_scaled"],
            },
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
                    ],
                },
                "stop_if": "done",
                "track_best": {"var": "step_loss", "mode": "min"},
                "history": ["step_loss"],
                "out": {"c_z": "z_loop", "step_loss": "hist_l"},
            },
            {
                "op": "map",
                "xs": {"x_item": "xs_batch"},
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
    dag2 = ir.DagIR.model_validate(dag.document())
    assert dag2 == dag

    # Nested DagBody inside LoopOp / MapOp must reject envelope fields (ir_version, inputs, fetch, release).
    for envelope_field, bad_val in [
        ("ir_version", 1),
        ("inputs", {"x": "h_x"}),
        ("fetch", ["c_z_next"]),
        ("release", ["h_old"]),
    ]:
        bad_loop_env = json.loads(json.dumps(dag_payload))
        bad_loop_env["ops"][4]["body"][envelope_field] = bad_val
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ir.DagIR.model_validate(bad_loop_env)

        bad_map_env = json.loads(json.dumps(dag_payload))
        bad_map_env["ops"][5]["body"][envelope_field] = bad_val
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ir.DagIR.model_validate(bad_map_env)

    # Cotangents must validate both target SSA key and cotangent seed SSA value in scope.
    valid_ct_dag = {
        "ir_version": 1,
        "inputs": {"x": "h_x", "ct_y": "h_ct"},
        "ops": [{"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["y"]}],
        "outputs": ["y"],
        "cotangents": {"y": "ct_y"},
        "grad_wrt": ["x"],
    }
    _ = ir.DagIR.model_validate(valid_ct_dag)

    for bad_ct in ({"missing_target": "ct_y"}, {"y": "missing_seed"}):
        bad_ct_dag = {**valid_ct_dag, "cotangents": bad_ct}
        with pytest.raises(ValidationError, match="undefined or cyclic SSA variable"):
            ir.DagIR.model_validate(bad_ct_dag)

    cyclic_dag = {
        "ir_version": 1,
        "inputs": {"x": "h_x"},
        "ops": [
            {"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x", "v_future"], "out": ["v_now"]},
            {"op": "call_fn", "fn": "f2:bbbbbbbb", "args": ["v_now"], "out": ["v_future"]},
        ],
        "outputs": ["v_future"],
    }
    with pytest.raises(ValidationError, match="undefined or cyclic SSA variable"):
        ir.DagIR.model_validate_json(json.dumps(cyclic_dag))

    dup_ssa_dag = {
        "ir_version": 1,
        "inputs": {"x": "h_x"},
        "ops": [
            {"op": "call_fn", "fn": "f1:aaaaaaaa", "args": ["x"], "out": ["y"]},
            {"op": "call_fn", "fn": "f2:bbbbbbbb", "args": ["y"], "out": ["y"]},
        ],
        "outputs": ["y"],
    }
    with pytest.raises(ValidationError, match="redefines SSA variable"):
        ir.DagIR.model_validate_json(json.dumps(dup_ssa_dag))

    bad_fn_dag = {
        "ir_version": 1,
        "inputs": {"x": "h_x"},
        "ops": [{"op": "call_fn", "fn": "undeclared_fn", "args": ["x"], "out": ["y"]}],
        "outputs": ["y"],
    }
    with pytest.raises(ValidationError, match="neither a '<name>:<base32>' FnId nor declared"):
        ir.DagIR.model_validate_json(json.dumps(bad_fn_dag))


def test_p1_dag_loop_map_and_standalone_skeleton_validation() -> None:
    valid_loop = {
        "ir_version": 1,
        "inputs": {"x0": "h_x0"},
        "ops": [
            {
                "op": "loop",
                "max_iters": 4,
                "carry": {"c": "x0"},
                "carry_next": {"c": "c_next"},
                "body": {
                    "ops": [{"op": "call_fn", "fn": "step:aaaaaaaa", "args": ["c"], "out": ["c_next", "h"]}],
                },
                "track_best": {"var": "h", "mode": "max"},
                "history": ["h"],
                "out": {"c": "c_final", "h": "h_seq"},
            }
        ],
        "outputs": ["c_final"],
    }
    _ = ir.DagIR.model_validate(valid_loop)

    bad_carry_next_keys = json.loads(json.dumps(valid_loop))
    bad_carry_next_keys["ops"][0]["carry_next"] = {"wrong_key": "c_next"}
    with pytest.raises(ValidationError, match="'carry_next' keys must match 'carry' keys"):
        ir.DagIR.model_validate(bad_carry_next_keys)

    bad_carry_next_val = json.loads(json.dumps(valid_loop))
    bad_carry_next_val["ops"][0]["carry_next"] = {"c": "x0"}
    with pytest.raises(ValidationError, match="must be produced inside body"):
        ir.DagIR.model_validate(bad_carry_next_val)

    bad_dict_port = json.loads(json.dumps(valid_loop))
    bad_dict_port["ops"][0]["out"] = {"unknown_port": "c_final"}
    with pytest.raises(ValidationError, match="not in carry or history"):
        ir.DagIR.model_validate(bad_dict_port)

    dup_hist = json.loads(json.dumps(valid_loop))
    dup_hist["ops"][0]["history"] = ["h", "h"]
    with pytest.raises(ValidationError, match="'history' must not contain duplicates"):
        ir.DagIR.model_validate(dup_hist)

    shadow_carry = json.loads(json.dumps(valid_loop))
    shadow_carry["ops"][0]["carry"] = {"x0": "x0"}
    shadow_carry["ops"][0]["carry_next"] = {"x0": "c_next"}
    shadow_carry["ops"][0]["out"] = {"x0": "c_final", "h": "h_seq"}
    with pytest.raises(ValidationError, match="shadow outer SSA variables"):
        ir.DagIR.model_validate(shadow_carry)

    outer_stop = json.loads(json.dumps(valid_loop))
    outer_stop["ops"][0]["stop_if"] = "x0"
    with pytest.raises(ValidationError, match="must be produced inside body"):
        ir.DagIR.model_validate(outer_stop)

    outer_track = json.loads(json.dumps(valid_loop))
    outer_track["ops"][0]["track_best"] = {"var": "x0", "mode": "min"}
    with pytest.raises(ValidationError, match="must be produced inside body"):
        ir.DagIR.model_validate(outer_track)

    base_map = {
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
    _ = ir.DagIR.model_validate(base_map)

    oob_axis_map = json.loads(json.dumps(base_map))
    oob_axis_map["ops"][0]["axes"] = {"item": ir_schema.MAX_RANK}
    with pytest.raises(ValidationError):
        ir.DagIR.model_validate(oob_axis_map)

    all_none_map = json.loads(json.dumps(base_map))
    all_none_map["ops"][0]["axes"] = {"item": None}
    with pytest.raises(ValidationError):
        ir.DagIR.model_validate(all_none_map)

    shadow_xs_map = json.loads(json.dumps(base_map))
    shadow_xs_map["ops"][0]["xs"] = {"batch": "batch"}
    shadow_xs_map["ops"][0]["axes"] = {"batch": 0}
    with pytest.raises(ValidationError, match="shadow outer SSA variables"):
        ir.DagIR.model_validate(shadow_xs_map)

    bad_map_out = json.loads(json.dumps(base_map))
    bad_map_out["ops"][0]["out"] = ["y1", "y2"]
    with pytest.raises(ValidationError, match=r"must match body\.outputs count"):
        ir.DagIR.model_validate(bad_map_out)

    with pytest.raises(ValidationError, match="conflicting TensorSpec for constant 'c0'"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [{"name": "pred", "shape": [], "dtype": "bool"}],
                "consts": [{"name": "c0", "shape": [2], "dtype": "f32"}],
                "ops": [
                    {
                        "op": "cond",
                        "args": ["pred"],
                        "params": {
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
                        "out": ["out0"],
                    }
                ],
                "outputs": ["out0"],
            }
        )


def test_p0_dim_bounds_tensor_byte_ceiling_and_linalg_batch_cap() -> None:
    for huge_dim in (ir_schema.MAX_DIM_SIZE + 1, 2**65):
        with pytest.raises(ValidationError):
            ir.TensorSpec.model_validate({"name": "v0", "shape": [huge_dim], "dtype": "f32"})

    opendde_skel = ir.FunctionSkeleton.model_validate(
        {
            "inputs": [{"name": "pair", "shape": [2048, 2048, 384], "dtype": "f32"}],
            "consts": [],
            "ops": [{"op": "neg", "args": ["pair"], "out": ["out0"]}],
            "outputs": ["out0"],
        }
    )
    assert opendde_skel.inputs[0].nbytes == 6 * (1024**3)

    for bomb_payload in (
        {
            "inputs": [],
            "consts": [],
            "ops": [
                {
                    "op": "iota",
                    "args": [],
                    "params": {"dtype": "f32", "shape": [4096, 4096, 512], "axis": 0},
                    "out": ["bomb"],
                }
            ],
            "outputs": ["bomb"],
        },
        {
            "inputs": [{"name": "s", "shape": [], "dtype": "f32"}],
            "consts": [],
            "ops": [
                {
                    "op": "broadcast_in_dim",
                    "args": ["s"],
                    "params": {"shape": [4096, 4096, 512], "broadcast_dimensions": []},
                    "out": ["bomb"],
                }
            ],
            "outputs": ["bomb"],
        },
        {
            "inputs": [{"name": "v0", "shape": [1024, 1024], "dtype": "f32"}],
            "consts": [],
            "ops": [{"op": "tile", "args": ["v0"], "params": {"reps": [4, 2048]}, "out": ["bomb"]}],
            "outputs": ["bomb"],
        },
        {
            "inputs": [{"name": "k", "shape": [], "dtype": "prng_key"}],
            "consts": [],
            "ops": [
                {
                    "op": "random_bits",
                    "args": ["k"],
                    "params": {"bit_width": 32, "shape": [4096, 4096, 512]},
                    "out": ["bomb"],
                }
            ],
            "outputs": ["bomb"],
        },
    ):
        with pytest.raises(ValidationError, match="exceeds"):
            ir.FunctionSkeleton.model_validate(bomb_payload)

    for linalg_op in (
        {"op": "eigh", "args": ["m"], "out": ["v", "w"]},
        {"op": "svd", "args": ["m"], "params": {"compute_uv": False}, "out": ["s"]},
        {"op": "lu", "args": ["m"], "out": ["lu_m", "piv", "perm"]},
        {"op": "triangular_solve", "args": ["m", "m"], "out": ["x"]},
    ):
        with pytest.raises(ValidationError, match="batch size"):
            ir.FunctionSkeleton.model_validate(
                {
                    "inputs": [{"name": "m", "shape": [ir_schema.MAX_SMALL_LINALG_BATCH + 1, 2, 2], "dtype": "f32"}],
                    "consts": [],
                    "ops": [linalg_op],
                    "outputs": [linalg_op["out"][0]],
                }
            )


def test_p0_wire_json_hardening_and_tree_depth_cap() -> None:
    huge_str = '{"ir_version":1,"pad":"' + ("a" * (ir_schema.MAX_WIRE_BYTES + 10)) + '"}'
    with pytest.raises(ValueError, match="chars"):
        ir.FunctionIR.model_validate_json(huge_str)

    multibyte_str = '{"ir_version":1,"pad":"' + ("\u00e9" * (ir_schema.MAX_WIRE_BYTES // 2 + 100)) + '"}'
    assert len(multibyte_str) < ir_schema.MAX_WIRE_BYTES
    with pytest.raises(ValueError, match="bytes"):
        ir.FunctionIR.model_validate_json(multibyte_str)

    base_json = ir.trace(lambda x: -x)(jnp.ones((2,), dtype=jnp.float32)).model_dump_json(exclude_none=True)
    dup_key_json = '{"name":"fn","name":"other",' + base_json[1:]
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        ir.FunctionIR.model_validate_json(dup_key_json)

    unicode_dup_json = '{"name":"fn","\\u006eame":"other",' + base_json[1:]
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        ir.FunctionIR.model_validate_json(unicode_dup_json)

    deep_json = "[" * (ir_schema.MAX_JSON_DEPTH + 1) + "]" * (ir_schema.MAX_JSON_DEPTH + 1)
    with pytest.raises(ValueError, match="JSON nesting depth exceeds"):
        ir.FunctionIR.model_validate_json(deep_json)

    for bad_tok in ("NaN", "Infinity", "-Infinity"):
        raw = (
            '{"ir_version":1,"name":"fn","skeleton":{"inputs":[],"consts":[{"name":"c0","shape":[],"dtype":"f32"}],'
            '"ops":[],"outputs":["c0"]},"const_values":{"c0":{"encoding":"scalar","value":' + bad_tok + "}}}"
        )
        with pytest.raises(ValueError, match="non-RFC 8259 bare JSON token"):
            ir.FunctionIR.model_validate_json(raw)

    def build_nested_tree_dict(depth: int) -> dict[str, Any]:
        node: dict[str, Any] = {"kind": "leaf", "index": 0}
        for _ in range(depth):
            node = {"kind": "tuple", "items": [node]}
        return node

    _ = ir_schema.TreeTuple.model_validate(build_nested_tree_dict(ir_schema.MAX_TREE_DEPTH))
    with pytest.raises(ValidationError, match="TreeNode nesting depth exceeds"):
        ir_schema.TreeTuple.model_validate(build_nested_tree_dict(ir_schema.MAX_TREE_DEPTH + 1))


def test_p0_all_nine_raw_json_validation_gaps() -> None:
    # Gap 1: ReshapeOp forbids dimensions != None on prng_key
    with pytest.raises(ValidationError, match="prng_key"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [{"name": "k", "shape": [2, 3], "dtype": "prng_key"}],
                "consts": [],
                "ops": [
                    {
                        "op": "reshape",
                        "args": ["k"],
                        "params": {"new_sizes": [3, 2], "dimensions": [1, 0]},
                        "out": ["k_out"],
                    }
                ],
                "outputs": ["k_out"],
            }
        )

    # Gap 2: ErrorIfOp requires 0-D bool args[0], rejects prng_key in value args, and bounds message <= 512
    with pytest.raises(ValidationError, match="prng_key"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [
                    {"name": "k", "shape": [], "dtype": "prng_key"},
                    {"name": "p", "shape": [], "dtype": "bool"},
                ],
                "consts": [],
                "ops": [{"op": "error_if", "args": ["p", "k"], "params": {"message": "bad"}, "out": ["k2"]}],
                "outputs": ["k2"],
            }
        )
    with pytest.raises(ValidationError, match="0-D bool"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [
                    {"name": "p_vec", "shape": [2], "dtype": "bool"},
                    {"name": "x", "shape": [2], "dtype": "f32"},
                ],
                "consts": [],
                "ops": [{"op": "error_if", "args": ["p_vec", "x"], "params": {"message": "bad"}, "out": ["x2"]}],
                "outputs": ["x2"],
            }
        )
    with pytest.raises(ValidationError):
        ir_schema.ErrorIfParams.model_validate({"message": "x" * 513})

    # Gap 3: ReduceOp(op="reduce_and") works on unsigned ints (u8, u16, u32) without NumPy 2.0 OverflowError
    for ir_dt, jnp_dt, vals, expected in [
        ("u8", jnp.uint8, [0b11110011, 0b10110001], 0b10110001),
        ("u16", jnp.uint16, [0xFF0F, 0x0FFF], 0x0F0F),
        ("u32", jnp.uint32, [0xFFFF00FF, 0x0FFF000F], 0x0FFF000F),
    ]:
        skel = ir.FunctionSkeleton.model_validate(
            {
                "inputs": [{"name": "x", "shape": [2], "dtype": ir_dt}],
                "consts": [],
                "ops": [{"op": "reduce_and", "args": ["x"], "params": {"axes": [0]}, "out": ["y"]}],
                "outputs": ["y"],
            }
        )
        assert int(ir.evaluate(ir.FunctionIR(skeleton=skel), jnp.array(vals, dtype=jnp_dt))) == expected

    # Gap 4: ScatterOp sortedness, batching equality, upd window/non-window shapes, and non-zero axis checks
    for bad_scatter, match_pat in [
        (
            {
                "inputs": [
                    {"name": "op", "shape": [4, 5, 3], "dtype": "f32"},
                    {"name": "idx", "shape": [2, 1], "dtype": "i32"},
                    {"name": "upd", "shape": [2, 5, 3], "dtype": "f32"},
                ],
                "ops": [
                    {
                        "op": "scatter_add",
                        "args": ["op", "idx", "upd"],
                        "params": {
                            "update_window_dims": [2, 1],
                            "inserted_window_dims": [0],
                            "scatter_dims_to_operand_dims": [0],
                        },
                        "out": ["y"],
                    }
                ],
            },
            "strictly sorted",
        ),
        (
            {
                "inputs": [
                    {"name": "op", "shape": [4, 5], "dtype": "f32"},
                    {"name": "idx", "shape": [2, 1], "dtype": "i32"},
                    {"name": "upd", "shape": [3, 5], "dtype": "f32"},
                ],
                "ops": [
                    {
                        "op": "scatter_add",
                        "args": ["op", "idx", "upd"],
                        "params": {
                            "update_window_dims": [1],
                            "inserted_window_dims": [0],
                            "scatter_dims_to_operand_dims": [0],
                        },
                        "out": ["y"],
                    }
                ],
            },
            "non-window dims",
        ),
        (
            {
                "inputs": [
                    {"name": "op", "shape": [4, 5], "dtype": "f32"},
                    {"name": "idx", "shape": [2, 1], "dtype": "i32"},
                    {"name": "upd", "shape": [2, 6], "dtype": "f32"},
                ],
                "ops": [
                    {
                        "op": "scatter_add",
                        "args": ["op", "idx", "upd"],
                        "params": {
                            "update_window_dims": [1],
                            "inserted_window_dims": [0],
                            "scatter_dims_to_operand_dims": [0],
                        },
                        "out": ["y"],
                    }
                ],
            },
            "exceeds operand window size",
        ),
        (
            {
                "inputs": [
                    {"name": "op", "shape": [0, 5], "dtype": "f32"},
                    {"name": "idx", "shape": [2, 1], "dtype": "i32"},
                    {"name": "upd", "shape": [2, 5], "dtype": "f32"},
                ],
                "ops": [
                    {
                        "op": "scatter_add",
                        "args": ["op", "idx", "upd"],
                        "params": {
                            "update_window_dims": [1],
                            "inserted_window_dims": [0],
                            "scatter_dims_to_operand_dims": [0],
                        },
                        "out": ["y"],
                    }
                ],
            },
            "cannot have size 0",
        ),
        (
            {
                "inputs": [
                    {"name": "op", "shape": [2, 4], "dtype": "f32"},
                    {"name": "idx", "shape": [3, 1], "dtype": "i32"},
                    {"name": "upd", "shape": [3], "dtype": "f32"},
                ],
                "ops": [
                    {
                        "op": "scatter_set",
                        "args": ["op", "idx", "upd"],
                        "params": {
                            "update_window_dims": [],
                            "inserted_window_dims": [1],
                            "scatter_dims_to_operand_dims": [1],
                            "operand_batching_dims": [0],
                            "scatter_indices_batching_dims": [0],
                        },
                        "out": ["y"],
                    }
                ],
            },
            "batching dim size mismatch",
        ),
    ]:
        with pytest.raises(ValidationError, match=match_pat):
            ir.FunctionSkeleton.model_validate({**bad_scatter, "consts": [], "outputs": ["y"]})

    # Gap 5: GatherOp unsorted collapsed_slice_dims / batching dim size mismatch
    for bad_gather, g_match in [
        (
            {
                "inputs": [
                    {"name": "op", "shape": [4, 4, 3], "dtype": "f32"},
                    {"name": "idx", "shape": [2, 2], "dtype": "i32"},
                ],
                "ops": [
                    {
                        "op": "gather",
                        "args": ["op", "idx"],
                        "params": {
                            "offset_dims": [1],
                            "collapsed_slice_dims": [1, 0],
                            "start_index_map": [0, 1],
                            "slice_sizes": [1, 1, 3],
                        },
                        "out": ["y"],
                    }
                ],
            },
            "strictly sorted",
        ),
        (
            {
                "inputs": [
                    {"name": "op", "shape": [2, 4, 3], "dtype": "f32"},
                    {"name": "idx", "shape": [5, 1], "dtype": "i32"},
                ],
                "ops": [
                    {
                        "op": "gather",
                        "args": ["op", "idx"],
                        "params": {
                            "offset_dims": [1],
                            "collapsed_slice_dims": [1],
                            "start_index_map": [1],
                            "operand_batching_dims": [0],
                            "start_indices_batching_dims": [0],
                            "slice_sizes": [1, 1, 3],
                        },
                        "out": ["y"],
                    }
                ],
            },
            "batching dim size mismatch",
        ),
    ]:
        with pytest.raises(ValidationError, match=g_match):
            ir.FunctionSkeleton.model_validate({**bad_gather, "consts": [], "outputs": ["y"]})

    # Gap 6: DynamicSliceOp & DynamicUpdateSliceOp reject mixed index dtypes (i32 + u32)
    with pytest.raises(ValidationError, match="same integer dtype"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [
                    {"name": "x", "shape": [4, 4], "dtype": "f32"},
                    {"name": "i0", "shape": [], "dtype": "i32"},
                    {"name": "i1", "shape": [], "dtype": "u32"},
                ],
                "consts": [],
                "ops": [
                    {
                        "op": "dynamic_slice",
                        "args": ["x", "i0", "i1"],
                        "params": {"slice_sizes": [2, 2]},
                        "out": ["y"],
                    }
                ],
                "outputs": ["y"],
            }
        )
    with pytest.raises(ValidationError, match="same integer dtype"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [
                    {"name": "x", "shape": [4, 4], "dtype": "f32"},
                    {"name": "u", "shape": [2, 2], "dtype": "f32"},
                    {"name": "i0", "shape": [], "dtype": "i32"},
                    {"name": "i1", "shape": [], "dtype": "u32"},
                ],
                "consts": [],
                "ops": [{"op": "dynamic_update_slice", "args": ["x", "u", "i0", "i1"], "out": ["y"]}],
                "outputs": ["y"],
            }
        )

    # Gap 7: UnaryOp("abs") rejects unsigned ints; IntegerPowOp rejects exponent < 0 on integer dtypes
    with pytest.raises(ValidationError, match="abs does not accept u32"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [{"name": "x", "shape": [2], "dtype": "u32"}],
                "consts": [],
                "ops": [{"op": "abs", "args": ["x"], "out": ["y"]}],
                "outputs": ["y"],
            }
        )
    with pytest.raises(ValidationError, match="negative exponent"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [{"name": "x", "shape": [2], "dtype": "i32"}],
                "consts": [],
                "ops": [{"op": "integer_pow", "args": ["x"], "params": {"exponent": -1}, "out": ["y"]}],
                "outputs": ["y"],
            }
        )

    # Gap 8: NumericDType excludes "bool" from IotaParams, BitcastParams, and DotGeneralParams.preferred_element_type
    with pytest.raises(ValidationError):
        ir_schema.IotaParams.model_validate({"dtype": "bool", "shape": [4], "axis": 0})
    with pytest.raises(ValidationError):
        ir_schema.BitcastParams.model_validate({"new_dtype": "bool"})
    with pytest.raises(ValidationError, match="bitcast_convert_type does not accept bool"):
        ir.FunctionSkeleton.model_validate(
            {
                "inputs": [{"name": "x", "shape": [4], "dtype": "bool"}],
                "consts": [],
                "ops": [{"op": "bitcast_convert_type", "args": ["x"], "params": {"new_dtype": "u8"}, "out": ["y"]}],
                "outputs": ["y"],
            }
        )
    with pytest.raises(ValidationError):
        ir_schema.DotGeneralParams.model_validate(
            {"lhs_contracting_dims": [1], "rhs_contracting_dims": [0], "preferred_element_type": "bool"}
        )
    for bad_pref in ("f16", "i32"):
        with pytest.raises(ValidationError):
            ir.FunctionSkeleton.model_validate(
                {
                    "inputs": [
                        {"name": "a", "shape": [2, 3], "dtype": "f32"},
                        {"name": "b", "shape": [3, 2], "dtype": "f32"},
                    ],
                    "consts": [],
                    "ops": [
                        {
                            "op": "dot_general",
                            "args": ["a", "b"],
                            "params": {
                                "lhs_contracting_dims": [1],
                                "rhs_contracting_dims": [0],
                                "preferred_element_type": bad_pref,
                            },
                            "out": ["c"],
                        }
                    ],
                    "outputs": ["c"],
                }
            )

    # Gap 9: ScalarConst float overflow (10**400, 1e100 for f32/bf16, 100000.0 for f16)
    with pytest.raises(ValidationError, match="overflows float64"):
        ir.ScalarConst(value=10**400)
    with pytest.raises(ValidationError, match="finite"):
        ir.ScalarConst(value=1e100)
    with pytest.raises(ValueError, match="overflows finite f16"):
        ir_schema.validate_const_value(ir.TensorSpec(name="c", shape=(), dtype="f16"), ir.ScalarConst(value=100_000.0))
    with pytest.raises(ValueError, match="overflows finite bf16"):
        ir_schema.validate_const_value(ir.TensorSpec(name="c", shape=(), dtype="bf16"), ir.ScalarConst(value=3.40e38))
