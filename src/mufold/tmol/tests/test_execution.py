import os
from dataclasses import replace

import equinox as eqx
import jax
import numpy as np
import pytest

from mufold.tmol import FastRelaxOptions, MinimizationOptions, build_rotamers, fast_relax, relax
from mufold.tmol._execution import execution_device, system_on_device
from mufold.tmol.packing import _packing_plan, _scores, impose_rotamers, interaction_graph
from mufold.tmol.tests.test_minimization_neighbors import _check_projected_kernel
from mufold.tmol.tests.test_neighbors import _large_system
from mufold.tmol.tests.test_packing import fixture, small_system


@pytest.mark.usefixtures("on_cpu")
def test_execution_policy_and_cached_scorers_follow_weight_ramps_and_masks():
    system = small_system()
    cpu = system.coordinates.device
    assert execution_device(system.coordinates, "auto") == cpu
    assert execution_device(system.coordinates, "input") == cpu
    with pytest.raises(ValueError, match="execution_device"):
        execution_device(system.coordinates, "invalid")  # ty: ignore[invalid-argument-type]
    rots = build_rotamers(system)
    first = _packing_plan(system, rots)
    weights = system.scorer.weights.at[1].multiply(0.1).at[10].multiply(2)
    ramped = replace(system, scorer=eqx.tree_at(lambda s: s.weights, system.scorer, weights))
    assert _packing_plan(ramped, rots) is first
    copied = system_on_device(system, system.coordinates, cpu)
    copied_ramp = system_on_device(ramped, system.coordinates, cpu)
    assert copied.scorer.nonbonded.charges is copied_ramp.scorer.nonbonded.charges
    np.testing.assert_array_equal(copied_ramp.scorer.weights, weights)
    initial = relax(system, options=MinimizationOptions(max_iter=0))
    compiled = tuple(system._minimization_cache.values())
    weighted = relax(ramped, options=MinimizationOptions(max_iter=0))
    assert tuple(system._minimization_cache.values()) == compiled
    np.testing.assert_allclose(weighted.energy, _scores(ramped.scorer, system.coordinates[None])[0], atol=5e-4)
    assert weighted.energy != initial.energy
    movable = np.arange(len(system.coordinates)) % 2 == 0
    masked = relax(ramped, movable=movable, options=MinimizationOptions(max_iter=0))
    assert len(system._minimization_cache) == 2
    np.testing.assert_array_equal(masked.gradient[~movable], 0)
    graph = interaction_graph(ramped, rots)
    assignment = np.zeros(len(rots.counts), np.int32)
    xyz = impose_rotamers(system.coordinates, rots, assignment)
    np.testing.assert_allclose(graph.energy(assignment), _scores(ramped.scorer, xyz[None])[0], atol=0.002, rtol=2e-5)
    mask = np.asarray(ramped.scorer.nonbonded.region_a).copy()
    mask[0] = False
    changed = replace(ramped, scorer=eqx.tree_at(lambda s: s.nonbonded.region_a, ramped.scorer, mask))
    assert _packing_plan(changed, rots) is not first


@pytest.mark.skipif("mps" not in os.environ.get("JAX_PLATFORMS", ""), reason="requires explicit MPS execution")
@pytest.mark.parametrize("policy", ["auto", "hybrid"])
def test_hybrid_fast_relax_keeps_table_physics_on_metal_and_fixed_atoms_on_input(policy):
    mps, cpu = jax.devices("mps")[0], jax.devices("cpu")[0]
    with jax.default_device(cpu):
        source = _large_system()
    system = system_on_device(source, source.coordinates, mps)
    assert system.topology is not None
    movable = np.zeros(len(system.coordinates), bool)
    for r in (1, 2):
        movable[system.topology.atom_maps[r]] = True
    packable = np.zeros(len(system.residue_types), bool)
    packable[[1, 2]] = True
    options = FastRelaxOptions(
        repeats=1,
        schedule=((0.04, 0.05), (1.0, 1.0)),
        minimization=MinimizationOptions(max_iter=2, fixed_iterations=True),
    )
    result = fast_relax(system, movable=movable, packable=packable, options=options, execution_device=policy)
    assert result.coordinates.device == mps
    assert "packing=MPS" in result.execution_device
    assert "minimization=cpu" in result.execution_device
    assert result.energy <= result.initial_energy
    np.testing.assert_array_equal(result.coordinates[~movable], system.coordinates[~movable])
    for stage in result.stages:
        assert stage.packing.execution_device.startswith("MPS")
        assert stage.packing.rotamer_execution_device.startswith("cpu")
        assert stage.packing.residual_execution_device.startswith("cpu")
        assert stage.minimization.execution_device.startswith("cpu")
        assert stage.packing.coordinates.device == mps
        assert stage.minimization.gradient.device == mps
        np.testing.assert_array_equal(stage.minimization.gradient[~movable], 0)
        np.testing.assert_array_equal(stage.minimization.coordinates[~movable], system.coordinates[~movable])
        with jax.default_device(cpu):
            pack_weights = source.scorer.weights.at[1].multiply(stage.pack_fraction)
            pack_scorer = eqx.tree_at(lambda s: s.weights, source.scorer, pack_weights)
            pack_energy = float(_scores(pack_scorer, jax.device_put(stage.packing.coordinates[None], cpu))[0])
            weights = source.scorer.weights.at[1].multiply(stage.minimize_fraction)
            scorer = eqx.tree_at(lambda s: s.weights, source.scorer, weights)
            actual = float(_scores(scorer, jax.device_put(stage.minimization.coordinates[None], cpu))[0])
        np.testing.assert_allclose(stage.minimization.energy, actual, atol=0.003, rtol=5e-5)
        np.testing.assert_allclose(stage.packing.graph_energy, pack_energy, atol=0.005, rtol=5e-5)


@pytest.mark.skipif("mps" not in os.environ.get("JAX_PLATFORMS", ""), reason="requires explicit MPS execution")
def test_mps_projected_shell_kernel_preserves_live_weights_and_exact_fallback():
    with jax.default_device(jax.devices("mps")[0]):
        _check_projected_kernel()


@pytest.mark.skipif("mps" not in os.environ.get("JAX_PLATFORMS", ""), reason="requires explicit MPS execution")
def test_mps_native_gradients_and_cpu_policy_preserve_device_and_fixed_atoms():
    mps = jax.devices("mps")[0]
    with jax.default_device(mps):
        system = small_system()
        data = fixture("fast_relax", "beta2016")
        value, gradient = jax.jit(jax.value_and_grad(system.scorer))(system.coordinates)
        np.testing.assert_allclose(value, data["values"][0] @ np.asarray(system.scorer.weights), atol=5e-4, rtol=2e-5)
        np.testing.assert_allclose(gradient, data["weighted_gradients"][0], atol=0.005, rtol=5e-5)
        movable = data["element"] == "H"
        options = MinimizationOptions(max_iter=2, fixed_iterations=True, record_trajectory=True)
        automatic = fast_relax(
            system,
            movable=movable,
            options=FastRelaxOptions(repeats=1, schedule=((1.0, 1.0),), minimization=options),
        )
        assert automatic.execution_device.startswith("cpu")
        assert automatic.coordinates.device == mps
        for stage in automatic.stages:
            assert stage.packing.coordinates.device == mps
            assert stage.minimization.coordinates.device == mps
            assert stage.minimization.gradient.device == mps
            assert stage.minimization.coordinate_history is not None
            assert stage.minimization.coordinate_history.device == mps
            np.testing.assert_array_equal(stage.minimization.coordinates[~movable], system.coordinates[~movable])
            np.testing.assert_array_equal(stage.minimization.gradient[~movable], 0)
        direct = relax(system, movable=movable, options=options, execution_device="input")
        assert direct.execution_device.startswith("MPS")
        assert direct.coordinates.device == mps
        np.testing.assert_array_equal(direct.coordinates[~movable], system.coordinates[~movable])
        np.testing.assert_allclose(
            automatic.stages[0].minimization.coordinates, direct.coordinates, atol=0.003, rtol=2e-5
        )
        assert automatic.energy <= automatic.initial_energy
        cpu_system = system_on_device(system, system.coordinates, jax.devices("cpu")[0])
        transferred = relax(
            cpu_system,
            coordinates=system.coordinates,
            options=MinimizationOptions(max_iter=0),
            execution_device="input",
        )
        assert transferred.coordinates.device == mps
        np.testing.assert_allclose(transferred.energy, value, atol=5e-4, rtol=2e-5)
        assert build_rotamers(system).coordinates[-1].device == mps
