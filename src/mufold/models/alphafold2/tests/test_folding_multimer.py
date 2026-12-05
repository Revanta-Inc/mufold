from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.folding_multimer import (
    FoldIteration,
    InvariantPointAttention,
    MultiRigidSidechain,
    PointProjection,
    QuatRigid,
    StructureModule,
)
from mufold.models.alphafold2.model.geometry import Rigid3Array, Vec3Array
from mufold.models.alphafold2.nn import load_params
from mufold.models.alphafold2.tests.parity import Fixture, assert_close, build, load_fixture, parity
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

TOL = {"atol": 1e-6, "rtol": 1e-6}
WEIGHTS = repo_path("alphafold2", "params_model_1_multimer_v3.safetensors")
SCOPE = "alphafold/alphafold_iteration/structure_module"


def _flatten(tree: Any, prefix: str = "") -> dict[str, np.ndarray]:
    if isinstance(tree, Vec3Array | Rigid3Array):
        return {prefix: np.asarray(tree.to_array())}
    if isinstance(tree, Mapping):
        flat: dict[str, np.ndarray] = {}
        for key, value in tree.items():
            flat.update(_flatten(value, f"{prefix}/{key}" if prefix else str(key)))
        return flat
    return {prefix: np.asarray(tree)}


def _compare(actual: Any, f: Fixture, tol: Mapping[str, float] = TOL) -> None:
    flat = _flatten(actual)
    assert set(flat) == set(f.outputs), (sorted(flat), sorted(f.outputs))
    for name, expected in f.outputs.items():
        assert flat[name].dtype.kind == expected.dtype.kind, name
        assert_close(flat[name], expected, **tol, what=f"{f.name}:{name}")


def _dims(f: Fixture) -> tuple[Any, int, int]:
    c = f.config.model
    return (
        c.heads.structure_module,
        c.embeddings_and_evoformer.seq_channel,
        c.embeddings_and_evoformer.pair_channel,
    )


@parity("multimer_quat_rigid")
def test_quat_rigid():
    f = load_fixture("multimer_quat_rigid")
    sm, _, _ = _dims(f)
    module = build(lambda key: QuatRigid(sm.num_channel, key=key), f)
    _compare(module(f.inputs["act"]).to_array(), f)


@parity("multimer_point_projection")
def test_point_projection(on_cpu):
    f = load_fixture("multimer_point_projection")
    sm, _, _ = _dims(f)
    module = build(lambda key: PointProjection(f.extra["num_points"], sm.num_channel, key=key), f)
    rigids = Rigid3Array.from_array(f.inputs["rigids"])
    points_global, points_local = module.project(f.inputs["activations"], rigids)
    np.testing.assert_array_equal(module(f.inputs["activations"], rigids).to_array(), points_global.to_array())
    _compare({"global": points_global, "local": points_local}, f)


@parity("multimer_invariant_point_attention")
def test_invariant_point_attention(on_cpu):
    f = load_fixture("multimer_invariant_point_attention")
    sm, _, c_z = _dims(f)
    module = build(lambda key: InvariantPointAttention(sm, c_z, key=key), f)
    i = f.inputs
    out = module(i["inputs_1d"], i["inputs_2d"], i["mask"], Rigid3Array.from_array(i["rigid"]))
    _compare(out, f)


def test_ipa_masked_query_still_attends():
    f = load_fixture("multimer_invariant_point_attention")
    sm, _, c_z = _dims(f)
    module = build(lambda key: InvariantPointAttention(sm, c_z, key=key), f)
    i = f.inputs
    assert i["mask"][-1, 0] == 0.0
    masked_row = f.output[-1]
    assert np.abs(masked_row).max() > 1.0
    unmasked = module(i["inputs_1d"], i["inputs_2d"], jnp.ones_like(i["mask"]), Rigid3Array.from_array(i["rigid"]))
    np.testing.assert_allclose(masked_row, unmasked[-1], atol=1e-2)


@parity("multimer_rigid_sidechain")
def test_rigid_sidechain(on_cpu):
    f = load_fixture("multimer_rigid_sidechain")
    sm, c_s, _ = _dims(f)
    module = build(lambda key: MultiRigidSidechain(sm.sidechain, (sm.num_channel, c_s), key=key), f)
    i = f.inputs
    out = module(Rigid3Array.from_array(i["rigid"]), [i["act"], i["initial_act"]], i["aatype"])
    _compare(out, f)


def _fold_iteration(f: Fixture) -> Callable[..., Any]:
    sm, c_s, c_z = _dims(f)
    module = build(lambda key: FoldIteration(sm, c_s, c_z, key=key), f)
    i = f.inputs

    def run(act: jax.Array, rigid: jax.Array) -> dict[str, Any]:
        new, out = module(
            {"act": act, "rigid": Rigid3Array.from_array(rigid)},
            aatype=i["aatype"],
            sequence_mask=i["sequence_mask"],
            update_rigid=True,
            initial_act=i["initial_act"],
            static_feat_2d=i["static_feat_2d"],
        )
        return {"activations": new, "outputs": out}

    return run


@parity("multimer_fold_iteration")
def test_fold_iteration(on_cpu):
    f = load_fixture("multimer_fold_iteration")
    _compare(_fold_iteration(f)(f.inputs["act"], f.inputs["rigid"]), f)


def _compare_jit(actual: Any, f: Fixture, real: Any, residue_axis: Callable[[str], int]) -> None:
    flat = _flatten(actual)
    assert set(flat) == set(f.outputs), (sorted(flat), sorted(f.outputs))
    for name, expected in f.outputs.items():
        axis = residue_axis(name)
        scale = float(np.abs(expected).max())
        for rows, rel in ((real, 1e-5), (~real, 1e-2)):
            assert_close(
                np.compress(rows, flat[name], axis=axis),
                np.compress(rows, expected, axis=axis),
                atol=rel * scale,
                rtol=rel,
                what=f"{f.name}:{name} ({'real' if rel == 1e-5 else 'padded'} residues)",
            )


def test_fold_iteration_jit():
    f = load_fixture("multimer_fold_iteration")
    out = jax.jit(_fold_iteration(f))(f.inputs["act"], f.inputs["rigid"])
    _compare_jit(out, f, f.inputs["sequence_mask"][:, 0] > 0, lambda name: 0)


def _structure_module(f: Fixture) -> StructureModule:
    sm, c_s, c_z = _dims(f)
    return build(lambda key: StructureModule(sm, c_s, c_z, key=key), f)


def _inputs(i: Mapping[str, jax.Array]) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        {"single": i["single"], "pair": i["pair"]},
        {"aatype": i["aatype"], "seq_mask": i["seq_mask"]},
    )


@parity("multimer_structure_module")
def test_structure_module(on_cpu):
    f = load_fixture("multimer_structure_module")
    out = _flatten(_structure_module(f)(*_inputs(f.inputs), unroll=True))
    _compare(out, f)
    pad = f.inputs["seq_mask"] == 0
    unk = f.inputs["aatype"] == 20
    assert pad.sum() == 1
    assert unk.sum() == 1
    assert np.abs(out["final_atom14_positions"][pad]).max() > 1.0
    assert not out["final_atom14_mask"][pad].any()
    assert not out["final_atom_positions"][pad].any()
    assert not out["final_atom_mask"][pad].any()
    assert not out["final_atom_mask"][unk].any()
    assert not out["final_atom_positions"][unk].any()
    np.testing.assert_array_equal(out["final_rigids"], out["traj"][-1])
    np.testing.assert_array_equal(out["final_atom14_positions"], out["sidechains/atom_pos"][-1])


def _stacked_axis(name: str) -> int:
    return 1 if name.startswith(("traj", "sidechains/")) else 0


def test_structure_module_scan_jit():
    f = load_fixture("multimer_structure_module")
    out = eqx.filter_jit(_structure_module(f))(*_inputs(f.inputs))
    _compare_jit(out, f, f.inputs["seq_mask"] > 0, _stacked_axis)


def test_structure_module_vmaps():
    f = load_fixture("multimer_structure_module")
    module = _structure_module(f)
    representations, batch = _inputs(f.inputs)
    single = jnp.stack([representations["single"], representations["single"][::-1]])

    def positions(s: jax.Array) -> jax.Array:
        return module({**representations, "single": s}, batch)["final_atom_positions"]

    batched = eqx.filter_jit(jax.vmap(positions))(single)
    once = eqx.filter_jit(positions)(representations["single"])
    real = f.inputs["seq_mask"] > 0
    scale = float(np.abs(once).max())
    np.testing.assert_allclose(batched[0][real], once[real], atol=1e-5 * scale, rtol=1e-5)


@pytest.fixture(scope="module")
def real_structure_module() -> StructureModule:
    c = model_config("model_1_multimer_v3").model
    shaped = eqx.filter_eval_shape(
        lambda key: StructureModule(
            c.heads.structure_module,
            c.embeddings_and_evoformer.seq_channel,
            c.embeddings_and_evoformer.pair_channel,
            key=key,
        ),
        jax.random.key(0),
    )
    return load_params(shaped, WEIGHTS, scope=SCOPE, strict=True)


def test_real_checkpoint_forward(real_structure_module: StructureModule):
    f = load_fixture("multimer_structure_module")
    i = dict(f.inputs)
    i["single"] = i["single"] * 0.5
    out = eqx.filter_jit(real_structure_module)(*_inputs(i))
    for name, value in _flatten(out).items():
        assert np.isfinite(value).all(), name
    norms = np.linalg.norm(np.asarray(out["sidechains"]["angles_sin_cos"]), axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    rot = np.asarray(out["final_rigids"])[..., :3]
    eye = np.einsum("nji,njk->nik", rot, rot)
    np.testing.assert_allclose(eye, np.broadcast_to(np.eye(3), eye.shape), atol=1e-5)
    assert jnp.abs(out["final_atom_positions"]).max() > 1.0
