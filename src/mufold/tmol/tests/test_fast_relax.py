from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import (
    DEFAULT_RELAX_SCHEDULE,
    FastRelaxOptions,
    KinematicMoveMap,
    MinimizationOptions,
    PackingOptions,
    blocks,
    fast_relax,
    packing,
    prepare,
    relax,
)
from mufold.tmol.packing import _scores
from mufold.tmol.tests.test_nonbonded import structure

from ._fixtures import load_fixture

pytestmark = pytest.mark.usefixtures("on_cpu")


def fixture():
    data = load_fixture("fast_relax", "native")
    data["atom_type"] = np.zeros(len(data["atom_name"]), np.int32)
    data["coordinates"] = data["coordinates"][None]
    return data


@pytest.mark.parity
def test_full_beta_score_on_every_native_pack_and_minimize_endpoint():
    data = fixture()
    system = prepare(structure(data), score_function="beta2016")
    energies = _scores(system.scorer, jnp.asarray(data["all_coordinates"]))
    np.testing.assert_allclose(energies, data["energies"], atol=0.003, rtol=3e-5)
    assert data["energies"][-1] < data["energies"][0]
    assert set(data["inactive_terms"]) == {
        "disulfide",
        "metal_coordination",
        "gen_torsions",
        "na_torsion",
        "na_torsion_well",
    }
    np.testing.assert_array_equal(data["inactive_catalog_values"], 0)
    np.testing.assert_allclose(
        data["pack_weights"].reshape(2, 4) / 0.55, np.tile(np.asarray(DEFAULT_RELAX_SCHEDULE)[:, 0], (2, 1)), rtol=1e-6
    )
    np.testing.assert_allclose(
        data["min_weights"].reshape(2, 4) / 0.55, np.tile(np.asarray(DEFAULT_RELAX_SCHEDULE)[:, 1], (2, 1)), rtol=1e-6
    )


@pytest.mark.parity
def test_native_minimization_stage_replay_separates_annealer_random_choices():
    data = fixture()
    system = prepare(structure(data), score_function="beta2016")
    for stage in (0, 7):
        scorer = eqx.tree_at(
            lambda s: s.weights, system.scorer, system.scorer.weights.at[1].set(data["min_weights"][stage])
        )
        result = relax(
            replace(system, scorer=scorer),
            coordinates=jnp.asarray(data["packed"][stage]),
            options=MinimizationOptions(max_iter=int(data["max_iter"]), fixed_iterations=True),
        )
        np.testing.assert_allclose(result.coordinates, data["minimized"][stage], atol=0.003, rtol=2e-5)
        expected = float(_scores(scorer, jnp.asarray(data["minimized"][stage : stage + 1]))[0])
        np.testing.assert_allclose(result.energy, expected, atol=0.002, rtol=3e-5)


def test_complete_eight_stage_protocol_preserves_inputs_and_retains_best_repeat():
    data = fixture()
    atoms = structure(data)
    system = prepare(atoms, score_function="beta2016")
    before, weights = atoms.coord.copy(), np.asarray(system.scorer.weights).copy()
    result = fast_relax(
        system,
        options=FastRelaxOptions(
            packing=PackingOptions(seed=88), minimization=MinimizationOptions(max_iter=8, fixed_iterations=True)
        ),
    )
    assert len(result.stages) == 8
    assert result.repeat_energies.shape == (3,)
    assert result.accepted_repeats.shape == (2,)
    assert result.energy < result.initial_energy
    assert np.all(np.diff(result.repeat_energies) <= 0)
    np.testing.assert_allclose(result.energy, _scores(system.scorer, result.coordinates[None])[0], atol=1e-5)
    term_values = jax.jit(lambda x: system.scorer.values(x))
    for i, stage in enumerate(result.stages):
        assert (stage.repeat, stage.stage) == divmod(i, 4)
        assert (stage.pack_fraction, stage.minimize_fraction) == DEFAULT_RELAX_SCHEDULE[i % 4]
        assert stage.packing.energy <= stage.packing.initial_energy
        assert np.isfinite(stage.minimization.gradient).all()
        assert np.isfinite(stage.full_energy)
        assert stage.minimization.score_terms is not None
        expected = np.asarray(term_values(stage.minimization.coordinates))
        np.testing.assert_allclose(stage.minimization.score_terms, expected, atol=0.003, rtol=3e-5)
        np.testing.assert_allclose(
            stage.full_energy, expected @ np.asarray(system.scorer.weights), atol=0.003, rtol=3e-5
        )
    np.testing.assert_array_equal(system.scorer.weights, weights)
    np.testing.assert_array_equal(system.coordinates, before)
    np.testing.assert_array_equal(atoms.coord, before)


def test_fixed_atoms_are_fixed_during_packing_and_minimization():
    data = fixture()
    atoms = structure(data)
    system = prepare(atoms, score_function="beta2016")
    movable = atoms.element == "H"
    result = fast_relax(
        system,
        movable=movable,
        options=FastRelaxOptions(repeats=1, schedule=((1.0, 1.0),), minimization=MinimizationOptions(max_iter=3)),
    )
    np.testing.assert_array_equal(result.coordinates[~movable], atoms.coord[~movable])
    np.testing.assert_array_equal(result.stages[0].packing.coordinates, system.coordinates)
    np.testing.assert_array_equal(result.stages[0].minimization.gradient[~movable], 0)
    assert result.energy <= result.initial_energy


def test_protein_target_remains_exactly_fixed_on_cpu_without_native_kernels(monkeypatch):
    for module in (blocks, packing):
        monkeypatch.setattr(module, "metal_available", lambda: pytest.fail("execution_device='cpu' reached Metal"))
    data = load_fixture("", "charged_complex")
    atoms = structure(data)
    system = prepare(atoms, score_function="beta2016")
    movable = atoms.chain_id == "B"
    result = fast_relax(
        system,
        movable=movable,
        execution_device="cpu",
        options=FastRelaxOptions(repeats=1, schedule=((1.0, 1.0),), minimization=MinimizationOptions(max_iter=3)),
    )
    stage = result.stages[0]
    np.testing.assert_array_equal(stage.packing.rotamer_counts[:3], 1)
    assert np.any(stage.packing.rotamer_counts[3:] > 1)
    np.testing.assert_array_equal(stage.packing.coordinates[~movable], atoms.coord[~movable])
    np.testing.assert_array_equal(stage.minimization.coordinates[~movable], atoms.coord[~movable])
    np.testing.assert_array_equal(result.coordinates[~movable], atoms.coord[~movable])
    assert result.energy <= result.initial_energy


def test_fast_relax_validates_score_masks_and_schedule():
    data = fixture()
    atoms = structure(data)
    with pytest.raises(ValueError, match="beta2016"):
        fast_relax(prepare(atoms, score_function="subset"))
    system = prepare(atoms)
    with pytest.raises(ValueError, match="movable"):
        fast_relax(system, movable=np.ones(len(atoms), int))
    with pytest.raises(ValueError, match="movable is a Cartesian mask"):
        fast_relax(system, movable=np.ones(len(atoms), bool), coordinate_space="torsion")
    with pytest.raises(ValueError, match="move_map needs"):
        fast_relax(system, move_map=KinematicMoveMap())
    with pytest.raises(ValueError, match="packable"):
        fast_relax(system, packable=np.ones(3, int))
    with pytest.raises(ValueError, match="final"):
        FastRelaxOptions(schedule=((0.04, 0.051),))
    with pytest.raises(ValueError, match="repeats"):
        FastRelaxOptions(repeats=0)
    with pytest.raises(ValueError, match="seed"):
        PackingOptions(seed=-1)
