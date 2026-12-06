from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import PackingOptions, RotamerSet, ScoreFunction, build_rotamers, pack_rotamers, prepare
from mufold.tmol._neighbors import pair_capacity
from mufold.tmol.lkball import _fraction
from mufold.tmol.nonbonded import Nonbonded, database
from mufold.tmol.packing import _scores, impose_rotamers, interaction_graph

pytestmark = pytest.mark.usefixtures("on_cpu")


@pytest.mark.parametrize("interface", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_neighbors_follow_coordinates_and_never_truncate_overflow(interface, cached):
    rng = np.random.default_rng(81)
    n = 300
    paths = np.full((n, n), 5, np.int32)
    np.fill_diagonal(paths, 0)
    clustered = rng.normal(0, 1.5, (n, 3)).astype(np.float32)
    spread = clustered + np.column_stack((np.repeat(np.arange(10) * 25, 30), np.zeros((n, 2))))
    scorer = Nonbonded(
        np.arange(n) % len(database()["atom_types"]),
        rng.normal(0, 0.1, n),
        paths,
        paths,
        coordinates=spread if cached else None,
    )
    if interface:
        mask = np.arange(n) % 2 == 0
        scorer = scorer.interface(mask, ~mask)
    evaluate = jax.jit(lambda x: (scorer.values(x), jax.jacrev(scorer.values)(x)))
    reference = jax.jit(lambda x: (scorer.tiled_values(x), jax.jacrev(scorer.tiled_values)(x)))
    i, j = np.asarray(scorer.pair_i), np.asarray(scorer.pair_j)
    count = np.count_nonzero(np.sum((clustered[i] - clustered[j]) ** 2, -1) < 36)
    assert count > pair_capacity(n, len(i), 32)
    for coordinates in (spread.astype(np.float32), clustered, spread.astype(np.float32)):
        actual, expected = evaluate(coordinates), reference(coordinates)
        for a, b in zip(actual, expected, strict=True):
            assert np.isfinite(a).all()
            np.testing.assert_allclose(a, b, atol=0.005, rtol=5e-5)


def test_fraction_analytic_derivative_matches_full_expression_and_forward_mode():
    rng = np.random.default_rng(22)
    with jax.enable_x64():
        distance = jnp.asarray(rng.uniform(0, 10, (30, 4, 4)))
        valid = jnp.asarray(rng.random((30, 4, 4)) > 0.4).at[0].set(False)
        low = jnp.asarray(0.5)

        def reference(x, y):
            total = jnp.sum(jnp.where(valid, jnp.exp(jnp.minimum(y - x, 0)), 0), (-1, -2))
            q = -jnp.log(jnp.clip(total, jnp.exp(-2.6), 1)) / 2.6
            return (1 - q**2) ** 2

        def actual(x, y):
            return _fraction(x, valid, y, 2.6, (-1, -2))

        tangents = (jnp.asarray(rng.normal(size=distance.shape)), jnp.asarray(0.7))
        for a, b in zip(
            jax.jvp(actual, (distance, low), tangents), jax.jvp(reference, (distance, low), tangents), strict=True
        ):
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(
            jax.jacrev(actual)(distance, low), jax.jacrev(reference)(distance, low), atol=1e-12, rtol=1e-12
        )


def _large_system():
    from mufold.tmol.tests.test_fast_relax import fixture
    from mufold.tmol.tests.test_nonbonded import structure

    atoms = structure(fixture())
    combined = None
    for k in range(8):
        copy = atoms.copy()
        copy.chain_id[:] = chr(65 + k)
        copy.coord += [0, k * 40, 0]
        combined = copy if combined is None else combined + copy
    return prepare(combined, score_function="beta2016")


def test_large_protein_block_packing_reconstructs_full_score():
    system = _large_system()
    assert len(system.coordinates) > 256
    packable = np.zeros(len(system.residue_types), bool)
    packable[[1, 2]] = True
    sampled = build_rotamers(system, packable=packable)
    rots = RotamerSet(tuple(c[np.unique([0, len(c) - 1])] for c in sampled.coordinates), sampled.atom_maps)
    graph = interaction_graph(system, rots)
    for assignment in product(*(range(n) for n in rots.counts)):
        xyz = impose_rotamers(system.coordinates, rots, np.asarray(assignment))
        actual = float(_scores(system.scorer, xyz[None])[0])
        np.testing.assert_allclose(graph.energy(np.asarray(assignment)), actual, atol=0.005, rtol=3e-5)
    full_graph = interaction_graph(system, sampled)
    current = sampled.counts - 1
    np.testing.assert_allclose(
        full_graph.energy(current), float(system.scorer(system.coordinates)), atol=0.005, rtol=3e-5
    )


def test_ten_term_stage_tables_preserve_odd_tails_and_custom_batch_limit():
    from dataclasses import replace

    system = _large_system()
    scorer = system.scorer
    system = replace(system, scorer=ScoreFunction(scorer.nonbonded, scorer.hbond, scorer.cartbonded))
    mask = np.zeros(len(system.residue_types), bool)
    mask[[1, 2]] = True
    sampled = build_rotamers(system, packable=mask)
    rots = RotamerSet(tuple(c[np.unique([0, len(c) // 2, len(c) - 1])] for c in sampled.coordinates), sampled.atom_maps)
    graph = interaction_graph(system, rots, options=PackingOptions(score_batch_size=3))
    assert graph.pairs[0][2].size % 2 == 1
    for assignment in product(*(range(n) for n in rots.counts)):
        assignment_arr = np.asarray(assignment)
        xyz = impose_rotamers(system.coordinates, rots, assignment_arr)
        np.testing.assert_allclose(
            graph.energy(assignment_arr), float(_scores(system.scorer, xyz[None])[0]), atol=0.005, rtol=3e-5
        )


def test_large_frozen_environment_with_proline_and_histidine_reconstructs_full_score():
    from mufold.tmol.tests.test_nonbonded import structure
    from mufold.tmol.tests.test_packing import packing_system

    data, _ = packing_system()
    atoms = structure(data)
    combined = None
    for k in range(3):
        copy = atoms.copy()
        copy.set_annotation("chain_id", np.asarray([f"{k}{c}" for c in copy.chain_id], dtype="U8"))
        copy.coord += [0, k * 80, 0]
        combined = copy if combined is None else combined + copy
    combined.coord += np.random.default_rng(34).normal(0, 0.01, combined.coord.shape)
    system = prepare(combined, score_function="beta2016")
    assert len(system.coordinates) > 256
    mask = np.zeros(len(system.residue_types), bool)
    mask[[1, 2, 5]] = True
    sampled = build_rotamers(system, packable=mask)
    rots = RotamerSet(tuple(c[np.unique([0, len(c) - 1])] for c in sampled.coordinates), sampled.atom_maps)
    graph = interaction_graph(system, rots)
    for assignment in product(*(range(n) for n in rots.counts)):
        xyz = impose_rotamers(system.coordinates, rots, np.asarray(assignment))
        actual = float(_scores(system.scorer, xyz[None])[0])
        np.testing.assert_allclose(graph.energy(np.asarray(assignment)), actual, atol=0.005, rtol=3e-5)
    frozen = pack_rotamers(system, packable=np.zeros(len(system.residue_types), bool))
    np.testing.assert_array_equal(frozen.coordinates, system.coordinates)
    np.testing.assert_array_equal(frozen.assignment, 0)
    np.testing.assert_allclose(
        frozen.energy, float(_scores(system.scorer, system.coordinates[None])[0]), atol=0.005, rtol=3e-5
    )


@pytest.mark.parametrize("name", ["hbond", "lkball"])
def test_dense_hbond_and_virtual_water_neighbors_fall_back_without_losing_forces(name):
    system = _large_system()
    component = getattr(system.scorer, name)
    rng = np.random.default_rng(17)
    n = len(system.coordinates)
    dense = jnp.asarray(rng.normal(0, 0.8, (n, 3)), jnp.float32)
    if name == "hbond":
        i, j = component.donors[component.pair_donor, 0], component.acceptors[component.pair_acceptor, 0]
        cutoff, capacity = component.globals["max_ha_dis"], pair_capacity(n, len(i), 1)
        actual_fn, dense_fn = component, component.tiled_value
    else:
        i, j = component.pair_i, component.pair_j
        cutoff, capacity = component.nonbonded.lj_globals["max_dis"], pair_capacity(n, len(i), 8)
        actual_fn, dense_fn = component.values, component.tiled_values
    assert int(jnp.sum(jnp.sum((dense[i] - dense[j]) ** 2, -1) < cutoff**2)) > capacity
    actual = jax.jit(jax.value_and_grad(lambda x: jnp.sum(actual_fn(x))))
    reference = jax.jit(jax.value_and_grad(lambda x: jnp.sum(dense_fn(x))))
    for xyz in (system.coordinates, dense, system.coordinates):
        for a, b in zip(actual(xyz), reference(xyz), strict=True):
            assert np.isfinite(a).all()
            np.testing.assert_allclose(a, b, atol=0.005, rtol=5e-5)
