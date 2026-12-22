from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.models.alphafold2.config import model_config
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
from mufold.models.alphafold2.tests.parity import Fixture, build, compare, flatten, load_fixture
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import randomize_tree
from mufold.weights import repo_path

TOL: dict[str, float] = {"atol": 1e-6, "rtol": 1e-6}
REAL_WEIGHT_TOL = {"atol": 3e-2, "rtol": 1e-4}
REAL_WEIGHT_PADDING = {"atol": 1e-1, "rtol": 1e-3}


def _structure_module(mode: str, f: Fixture):
    c = model_config("model_1_ptm" if mode == "monomer" else f.meta["preset"]).model
    e = c.embeddings_and_evoformer
    cls = mono_folding.StructureModule if mode == "monomer" else multi_folding.StructureModule
    return build(lambda key: cls(c.heads.structure_module, e.seq_channel, e.pair_channel, key=key), f)


def _residue_axis(key: str) -> int | None:
    if "breaks" in key or "bin_edges" in key:
        return None
    return 1 if key.split("/")[-1] == "traj" or "sidechains" in key or "masked_msa" in key else 0


def _by_residue(tree: dict[str, np.ndarray], keep: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v if (axis := _residue_axis(k)) is None else np.compress(keep, v, axis=axis) for k, v in tree.items()}


def _inputs(mode: str, x: dict[str, jax.Array]) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
    reps = {"single": x["single"], "pair": x["pair"]}
    keep = set(x) - set(reps) if mode == "monomer" else {"aatype", "seq_mask"}
    return reps, {k: x[k] for k in keep}


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("mode", ["monomer", "multimer"])
def test_structure_module(mode: str, jit: bool):
    f = load_fixture("modules", "folding_structure_module" if mode == "monomer" else "multimer_structure_module")
    module = _structure_module(mode, f)
    out = flatten((eqx.filter_jit(module) if jit else module)(*_inputs(mode, f.jnp_inputs)))
    assert set(out) == set(f.outputs)
    real = f.inputs["seq_mask"] > 0
    for key, want in f.outputs.items():
        scale = float(np.abs(want).max())
        for rows, rel in ((real, 2e-5), (~real, 1e-2)):
            compare(_by_residue({key: out[key]}, rows), _by_residue({key: want}, rows), atol=rel * scale, rtol=rel)


def test_structure_module_padding_is_inert():
    f = load_fixture("modules", "folding_structure_module")
    x = f.jnp_inputs
    n_real = int(x["seq_mask"].sum())
    module = _structure_module("monomer", f)
    full = module({"single": x["single"], "pair": x["pair"]}, x)
    cut = {k: v[:n_real] for k, v in x.items() if k != "pair"}
    cropped = module({"single": cut.pop("single"), "pair": x["pair"][:n_real, :n_real]}, cut)
    np.testing.assert_allclose(full["final_atom_positions"][:n_real], cropped["final_atom_positions"], atol=1e-3)


def test_ipa_masked_query_still_attends():
    cfg = model_config("model_1_multimer_v3").model.heads.structure_module.replace(
        {"num_channel": 16, "num_head": 2, "num_scalar_qk": 4, "num_scalar_v": 4, "num_point_qk": 2, "num_point_v": 2}
    )
    module = randomize_tree(multi_folding.InvariantPointAttention(cfg, 8, key=jax.random.key(0)), jax.random.key(1))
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
    module = randomize_tree(multi_folding.StructureModule(cfg, 16, 8, key=jax.random.key(0)), jax.random.key(3))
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
    f = load_fixture("functions", "folding_real_weights")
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
    real = np.asarray(x["seq_mask"]) > 0
    loose = {k for k in expected if k.startswith(("structure_module/", "predicted_lddt/"))}
    for keys, rows, tol in (
        (loose, real, REAL_WEIGHT_TOL),
        (loose, ~real, REAL_WEIGHT_PADDING),
        (set(expected) - loose, np.ones_like(real), TOL),
    ):
        compare(_by_residue({k: out[k] for k in keys}, rows), _by_residue({k: expected[k] for k in keys}, rows), **tol)
