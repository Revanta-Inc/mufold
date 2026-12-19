from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists, join

from mufold.models.alphafold2.config import is_multimer, model_config
from mufold.models.alphafold2.model import folding as mono_folding
from mufold.models.alphafold2.model import folding_multimer as multi_folding
from mufold.models.alphafold2.model.geometry import Rigid3Array
from mufold.models.alphafold2.model.heads import (
    DistogramHead,
    ExperimentallyResolvedHead,
    MaskedMsaHead,
    PredictedAlignedErrorHead,
    PredictedLDDTHead,
)
from mufold.models.alphafold2.nn import load_params
from mufold.models.alphafold2.tests.parity import Fixture, assert_close, build, load_fixture
from mufold.models.alphafold2.tests.test_all_atom import compare, flatten, load_function_fixture
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

TOL: dict[str, Any] = {"atol": 1e-6, "rtol": 1e-6}
REAL_ROWS = {"atol": 1e-3, "rtol": 1e-5}
PADDING_ROWS = {"atol": 1e-1, "rtol": 1e-3}
REAL_WEIGHT_TOL = {"atol": 3e-2, "rtol": 1e-4}
SCOPE = "alphafold/alphafold_iteration/structure_module"


def _structure_module(mode: str, f: Fixture):
    if mode == "monomer":
        sm = model_config("model_1_ptm").model.heads.structure_module
        return build(lambda key: mono_folding.StructureModule(sm, 384, 128, key=key), f)
    c = f.config.model
    sm = c.heads.structure_module
    c_s, c_z = c.embeddings_and_evoformer.seq_channel, c.embeddings_and_evoformer.pair_channel
    return build(lambda key: multi_folding.StructureModule(sm, c_s, c_z, key=key), f)


def _residue_axis(key: str) -> int | None:
    if "breaks" in key or "bin_edges" in key:
        return None
    return 1 if key.split("/")[-1] == "traj" or "sidechains" in key or "masked_msa" in key else 0


def _compare_by_residue(
    actual: object,
    expected: Mapping[str, np.ndarray],
    real_mask: np.ndarray,
    *,
    real: dict[str, float],
    padded: dict[str, float],
    what: str,
) -> None:
    flat = flatten(actual)
    assert set(flat) == set(expected), sorted(set(flat) ^ set(expected))
    for key, want in expected.items():
        got = flat[key]
        if not np.issubdtype(want.dtype, np.floating):
            np.testing.assert_array_equal(got, want, err_msg=f"{what}:{key}")
            continue
        axis = _residue_axis(key)
        if axis is None:
            assert_close(got, want, what=f"{what}:{key}", **TOL)
            continue
        for mask, tol in ((real_mask, real), (~real_mask, padded)):
            assert_close(
                np.compress(mask, got, axis=axis),
                np.compress(mask, want, axis=axis),
                what=f"{what}:{key}",
                **tol,
            )


def _inputs(mode: str, x: Mapping[str, jax.Array]) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    reps = {"single": x["single"], "pair": x["pair"]}
    if mode == "monomer":
        return reps, {k: v for k, v in x.items() if k not in ("single", "pair")}
    return reps, {"aatype": x["aatype"], "seq_mask": x["seq_mask"]}


@pytest.mark.parametrize("mode", ["monomer", "multimer"])
def test_structure_module(mode: str, on_cpu):
    fixture_name = "folding_structure_module" if mode == "monomer" else "multimer_structure_module"
    f = load_fixture(fixture_name)
    module = _structure_module(mode, f)
    reps, batch = _inputs(mode, f.inputs)
    if mode == "monomer":
        out = module(reps, batch)
        real = np.asarray(batch["seq_mask"]) > 0
        _compare_by_residue(out, f.outputs, real, real=REAL_ROWS, padded=PADDING_ROWS, what=f.name)
        return
    out = flatten(module(reps, batch, unroll=True))
    compare(out, f.outputs, what=f.name, **TOL)
    pad = np.asarray(f.inputs["seq_mask"]) == 0
    unk = np.asarray(f.inputs["aatype"]) == 20
    assert pad.sum() == 1
    assert unk.sum() == 1
    assert np.abs(out["final_atom14_positions"][pad]).max() > 1.0
    for key in ("final_atom14_mask", "final_atom_positions", "final_atom_mask"):
        assert not out[key][pad].any()
    assert not out["final_atom_mask"][unk].any()
    assert not out["final_atom_positions"][unk].any()
    np.testing.assert_array_equal(out["final_rigids"], out["traj"][-1])
    np.testing.assert_array_equal(out["final_atom14_positions"], out["sidechains/atom_pos"][-1])


@pytest.mark.parametrize("mode", ["monomer", "multimer"])
def test_structure_module_jit(mode: str):
    fixture_name = "folding_structure_module" if mode == "monomer" else "multimer_structure_module"
    f = load_fixture(fixture_name)
    module = _structure_module(mode, f)
    reps, batch = _inputs(mode, {k: jnp.asarray(v) for k, v in f.inputs.items()})
    out = eqx.filter_jit(module)(reps, batch)
    real = np.asarray(batch["seq_mask"]) > 0
    if mode == "monomer":
        expected = load_function_fixture("folding_structure_module_jit").outputs
        _compare_by_residue(out, expected, real, real=REAL_ROWS, padded=PADDING_ROWS, what=f"{f.name}_jit")
        return
    flat = flatten(out)
    assert set(flat) == set(f.outputs), (sorted(flat), sorted(f.outputs))
    for name, expected in f.outputs.items():
        axis = 1 if name.startswith(("traj", "sidechains/")) else 0
        scale = float(np.abs(expected).max())
        for rows, rel in ((real, 1e-5), (~real, 1e-2)):
            assert_close(
                np.compress(rows, flat[name], axis=axis),
                np.compress(rows, expected, axis=axis),
                atol=rel * scale,
                rtol=rel,
                what=f"{f.name}:{name}",
            )


def test_structure_module_unrolled_is_bit_identical(on_cpu):
    f = load_fixture("folding_structure_module")
    x = {k: jnp.asarray(v) for k, v in f.inputs.items()}
    m = _structure_module("monomer", f)
    sequence_mask = x["seq_mask"][:, None]
    act = m.single_layer_norm(x["single"])
    initial_act, act = act, m.initial_projection(act)
    affine = mono_folding.generate_new_affine(sequence_mask).to_tensor()
    act_2d = m.pair_layer_norm(x["pair"])
    for _ in range(m.num_layer):
        new, _ = m.fold_iteration({"act": act, "affine": affine}, sequence_mask, initial_act, act_2d, x["aatype"])
        act, affine = new["act"], new["affine"]
    np.testing.assert_array_equal(act, f.outputs["representations/structure_module"])
    np.testing.assert_array_equal(affine[:, :4], f.outputs["traj"][-1, :, :4])


def test_structure_module_padding_is_inert():
    f = load_fixture("folding_structure_module")
    x = {k: jnp.asarray(v) for k, v in f.inputs.items()}
    n_real = int(x["seq_mask"].sum())
    module = _structure_module("monomer", f)
    full = module({"single": x["single"], "pair": x["pair"]}, x)
    cut = {k: v[:n_real] for k, v in x.items() if k != "pair"}
    cropped = module({"single": cut.pop("single"), "pair": x["pair"][:n_real, :n_real]}, cut)
    np.testing.assert_allclose(full["final_atom_positions"][:n_real], cropped["final_atom_positions"], atol=1e-3)


def _randomize(module, seed: int):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.2, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        module,
    )


def test_ipa_masked_query_still_attends():
    cfg = model_config("model_1_multimer_v3").model.heads.structure_module.replace(
        {"num_channel": 16, "num_head": 2, "num_scalar_qk": 4, "num_scalar_v": 4, "num_point_qk": 2, "num_point_v": 2}
    )
    module = _randomize(multi_folding.InvariantPointAttention(cfg, 8, key=jax.random.key(0)), seed=1)
    rng = np.random.default_rng(2)
    n = 5
    act = jnp.asarray(rng.normal(size=(n, 16)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(n, n, 8)), jnp.float32)
    mask = jnp.ones((n, 1), jnp.float32).at[-1, 0].set(0.0)
    rigid = Rigid3Array.identity((n,))
    masked_out = module(act, pair, mask, rigid)
    unmasked_out = module(act, pair, jnp.ones_like(mask), rigid)
    assert float(jnp.abs(masked_out[-1]).max()) > 0.1
    assert float(jnp.abs(masked_out[-1] - unmasked_out[-1]).max()) > 1e-4


def test_structure_module_vmaps():
    cfg = model_config("model_1_multimer_v3").model.heads.structure_module.replace(
        {"num_channel": 16, "num_head": 2, "num_layer": 2, "sidechain.num_channel": 16}
    )
    module = _randomize(multi_folding.StructureModule(cfg, 16, 8, key=jax.random.key(0)), seed=3)
    rng = np.random.default_rng(4)
    n = 6
    single_0 = jnp.asarray(rng.normal(size=(n, 16)), jnp.float32)
    pair = jnp.asarray(rng.normal(size=(n, n, 8)), jnp.float32)
    batch = {
        "aatype": jnp.array([0, 3, 7, 12, 19, 0], jnp.int32),
        "seq_mask": jnp.array([1, 1, 1, 1, 1, 0], jnp.float32),
    }
    single = jnp.stack([single_0, single_0[::-1]])

    def positions(s: jax.Array) -> jax.Array:
        return module({"single": s, "pair": pair}, batch)["final_atom_positions"]

    batched = eqx.filter_jit(jax.vmap(positions))(single)
    once = eqx.filter_jit(positions)(single_0)
    real = np.asarray(batch["seq_mask"]) > 0
    scale = float(np.abs(once).max())
    np.testing.assert_allclose(batched[0][real], once[real], atol=1e-5 * scale, rtol=1e-5)


@pytest.mark.parametrize("preset", ["model_1", "model_3_ptm", "model_5", "model_1_multimer_v3"])
def test_real_checkpoint_structure_module_loads(preset: str):
    path = join(repo_path("alphafold2"), f"params_{preset}.safetensors")
    if not exists(path):
        pytest.skip("released weights not in weights/alphafold2/")
    cfg = model_config(preset).model
    e = cfg.embeddings_and_evoformer
    cls = multi_folding.StructureModule if is_multimer(preset) else mono_folding.StructureModule
    shaped = eqx.filter_eval_shape(
        lambda key: cls(cfg.heads.structure_module, e.seq_channel, e.pair_channel, key=key),
        jax.random.key(0),
    )
    load_params(shaped, path, scope=SCOPE, strict=True)


def _run_real_monomer(modules: dict[str, Any], reps: dict[str, jax.Array], batch: dict) -> dict:
    reps = dict(reps)
    out = {"structure_module": modules["structure_module"](reps, batch)}
    reps["structure_module"] = out["structure_module"]["representations"]["structure_module"]
    for name in ("predicted_lddt", "predicted_aligned_error", "distogram", "experimentally_resolved", "masked_msa"):
        out[name] = modules[f"{name}_head"](reps)
    return out


@pytest.mark.parametrize("mode", ["eager", "jit"])
def test_real_weights_monomer(mode: str):
    weights = repo_path("alphafold2", "params_model_1_ptm.safetensors")
    if not exists(weights):
        pytest.skip("released weights not in weights/alphafold2/")
    f = load_function_fixture("folding_real_weights")
    cfg = model_config("model_1_ptm").model
    heads, e = cfg.heads, cfg.embeddings_and_evoformer
    sm = heads.structure_module
    makers = {
        "structure_module": lambda key: mono_folding.StructureModule(sm, e.seq_channel, e.pair_channel, key=key),
        "predicted_lddt_head": lambda key: PredictedLDDTHead(heads.predicted_lddt, sm.num_channel, key=key),
        "predicted_aligned_error_head": lambda key: PredictedAlignedErrorHead(
            heads.predicted_aligned_error, e.pair_channel, key=key
        ),
        "distogram_head": lambda key: DistogramHead(heads.distogram, e.pair_channel, key=key),
        "experimentally_resolved_head": lambda key: ExperimentallyResolvedHead(
            heads.experimentally_resolved, e.seq_channel, key=key
        ),
        "masked_msa_head": lambda key: MaskedMsaHead(heads.masked_msa, e.msa_channel, key=key),
    }
    modules = {
        name: load_params(
            eqx.filter_eval_shape(make, jax.random.key(0)),
            weights,
            scope=f"alphafold/alphafold_iteration/{name}",
            strict=True,
        )
        for name, make in makers.items()
    }
    x = f.jnp_inputs
    reps = {"single": x.pop("single"), "pair": x.pop("pair"), "msa": x.pop("msa")}
    run = jax.jit(_run_real_monomer) if mode == "jit" else _run_real_monomer
    out = flatten(run(modules, reps, x))
    expected = {k.removeprefix(f"{mode}/"): v for k, v in f.outputs.items() if k.startswith(mode)}
    assert set(out) == set(expected)
    loose = {k for k in expected if k.startswith(("structure_module/", "predicted_lddt/"))}
    real = np.asarray(x["seq_mask"]) > 0
    _compare_by_residue(
        {k: out[k] for k in loose},
        {k: expected[k] for k in loose},
        real,
        real=REAL_WEIGHT_TOL,
        padded=PADDING_ROWS,
        what=f"{f.name}/{mode}",
    )
    compare(
        {k: v for k, v in out.items() if k not in loose},
        {k: v for k, v in expected.items() if k not in loose},
        what=f"{f.name}/{mode}",
        **TOL,
    )


def test_real_checkpoint_multimer_forward():
    weights = repo_path("alphafold2", "params_model_1_multimer_v3.safetensors")
    if not exists(weights):
        pytest.skip("released weights not in weights/alphafold2/")
    c = model_config("model_1_multimer_v3").model
    shaped = eqx.filter_eval_shape(
        lambda key: multi_folding.StructureModule(
            c.heads.structure_module,
            c.embeddings_and_evoformer.seq_channel,
            c.embeddings_and_evoformer.pair_channel,
            key=key,
        ),
        jax.random.key(0),
    )
    module = load_params(shaped, weights, scope=SCOPE, strict=True)
    f = load_fixture("multimer_structure_module")
    i = dict(f.inputs)
    i["single"] = i["single"] * 0.5
    out = eqx.filter_jit(module)(*_inputs("multimer", i))
    for name, value in flatten(out).items():
        assert np.isfinite(value).all(), name
    norms = np.linalg.norm(np.asarray(out["sidechains"]["angles_sin_cos"]), axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    rot = np.asarray(out["final_rigids"])[..., :3]
    eye = np.einsum("nji,njk->nik", rot, rot)
    np.testing.assert_allclose(eye, np.broadcast_to(np.eye(3), eye.shape), atol=1e-5)
    assert jnp.abs(out["final_atom_positions"]).max() > 1.0
