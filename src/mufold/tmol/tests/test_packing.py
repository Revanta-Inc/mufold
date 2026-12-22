from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import PackingOptions, RotamerSet, build_rotamers, pack_rotamers, prepare
from mufold.tmol.packing import (
    _DEFAULT_PACKING_OPTIONS,
    InteractionGraph,
    _metropolis,
    _scores,
    anneal,
    impose_rotamers,
    interaction_graph,
)
from mufold.tmol.rotamers import packing_database
from mufold.tmol.tests.test_nonbonded import structure

from ._fixtures import load_fixture

pytestmark = pytest.mark.usefixtures("on_cpu")


def fixture(group, name):
    return load_fixture(group, name)


def packing_system(name="mixed"):
    data = fixture("packing", name)
    data["atom_type"] = np.zeros(len(data["atom_name"]), np.int32)
    data["coordinates"] = data["coordinates"][None]
    return data, prepare(structure(data), score_function="beta2016")


@pytest.mark.parity
@pytest.mark.parametrize("name", ["mixed", "catalog"])
def test_all_native_rotamers_keep_counts_proton_grids_and_transferred_backbone(name):
    data, system = packing_system(name)
    rots = build_rotamers(system)
    np.testing.assert_array_equal(rots.counts, data["counts"])
    for r, (coords, mapping) in enumerate(zip(rots.coordinates, rots.atom_maps, strict=True)):
        selected = np.flatnonzero(data["rotamer_residues"] == r)
        reference = np.asarray(
            [data["rotamer_coordinates"][o : o + len(mapping)] for o in data["rotamer_offsets"][selected]]
        )
        np.testing.assert_allclose(coords, reference, atol=2e-4, rtol=1e-6)
        np.testing.assert_array_equal(coords[-1], system.coordinates[mapping])
    if name == "catalog":
        assert set(system.residue_types) == {n for n in packing_database()["residues"] if not n.startswith("CYD")}


def test_rotamer_freeze_mask_and_atom_order():
    _, system = packing_system()
    mask = np.zeros(len(system.residue_types), bool)
    mask[0] = True
    rots = build_rotamers(system, packable=mask)
    assert rots.counts[0] == 2
    np.testing.assert_array_equal(rots.counts[1:], 1)
    frozen = impose_rotamers(system.coordinates, rots, rots.counts - 1)
    np.testing.assert_array_equal(frozen, system.coordinates)
    with pytest.raises(ValueError, match="packable"):
        build_rotamers(system, packable=np.ones(len(mask), int))


def test_rotamers_follow_explicit_connections_after_reversing_all_input_atoms():
    data, system = packing_system()
    reversed_system = prepare(structure(data)[::-1], score_function="beta2016")
    original, reordered = build_rotamers(system), build_rotamers(reversed_system)
    for left, right in zip(original.coordinates, reversed(reordered.coordinates), strict=True):
        np.testing.assert_allclose(left, right, atol=1e-5, rtol=1e-6)


def small_system():
    data = fixture("fast_relax", "beta2016")
    return prepare(structure(data), score_function="beta2016")


def tiled(atoms, copies, spacing):
    combined = None
    for k in range(copies):
        copy = atoms.copy()
        copy.set_annotation("chain_id", np.asarray([f"{k}{c}" for c in copy.chain_id], dtype="U8"))
        copy.coord += [0, k * spacing, 0]
        combined = copy if combined is None else combined + copy
    return combined


def assert_graph_reconstructs_scores(system, residues, options=_DEFAULT_PACKING_OPTIONS):
    sampled = build_rotamers(system, packable=np.isin(np.arange(len(system.residue_types)), residues))
    rots = RotamerSet(tuple(c[np.unique([0, len(c) // 2, len(c) - 1])] for c in sampled.coordinates), sampled.atom_maps)
    graph = interaction_graph(system, rots, options=options)
    assignments = np.asarray(list(product(*(range(n) for n in rots.counts))), np.int32)
    xyz = [impose_rotamers(system.coordinates, rots, k) for k in assignments]
    expected = [float(_scores(system.scorer, x[None])[0]) for x in xyz]
    np.testing.assert_allclose([graph.energy(k) for k in assignments], expected, atol=0.002, rtol=2e-5)
    return sampled, graph


def test_interaction_graph_reconstructs_whole_score_for_every_small_assignment():
    system = small_system()
    sampled, graph = assert_graph_reconstructs_scores(system, [0, 1, 2])
    assert graph.pairs
    native = fixture("fast_relax", "native")["initial_block_scores"]
    for r, one in enumerate(graph.one_body):
        np.testing.assert_allclose(one[-1], native[r, r], atol=0.002, rtol=3e-5)
    for a, b, table in graph.pairs:
        np.testing.assert_allclose(table[-1, -1], native[a, b] + native[b, a], atol=0.002, rtol=3e-5)
    with pytest.raises(ValueError, match="max_pair_entries"):
        interaction_graph(system, sampled, options=PackingOptions(max_pair_entries=1))


@pytest.mark.parametrize("copies", [1, 3])
def test_graph_reconstructs_frozen_environment_with_proline_and_histidine(copies):
    data, _ = packing_system()
    atoms = tiled(structure(data), copies, 80)
    atoms.coord += np.random.default_rng(34).normal(0, 0.01, atoms.coord.shape)
    assert_graph_reconstructs_scores(prepare(atoms), [1, 2, 5])


@pytest.mark.parametrize(
    ("score_function", "options"),
    [("beta2016", _DEFAULT_PACKING_OPTIONS), ("subset", PackingOptions(score_batch_size=3))],
)
def test_graph_reconstructs_large_protein_with_odd_tables_and_custom_batch_limit(score_function, options):
    data = fixture("fast_relax", "beta2016")
    system = prepare(tiled(structure(data), 8, 40), score_function=score_function)
    assert len(system.coordinates) > 256
    sampled, graph = assert_graph_reconstructs_scores(system, [1, 2], options)
    assert graph.pairs[0][2].size % 2 == 1
    np.testing.assert_allclose(
        interaction_graph(system, sampled, options=options).energy(sampled.counts - 1),
        float(system.scorer(system.coordinates)),
        atol=0.005,
        rtol=3e-5,
    )


@pytest.mark.parity
def test_metropolis_matches_unmodified_native_float_api():
    data = fixture("fast_relax", "metropolis")
    actual = _metropolis(
        *(jnp.asarray(data[name]) for name in ("temperature", "uniform", "delta", "previous", "quench"))
    )
    np.testing.assert_array_equal(actual, data["accepted"])


@pytest.mark.parametrize("kernels", [True, False])
@pytest.mark.parametrize("options", [PackingOptions(seed=51), PackingOptions(seed=2**32 - 1, n_trajectories=8)])
def test_sparse_annealer_is_seeded_and_finds_known_coupled_minimum(kernels, options):
    graph = InteractionGraph(
        2.0,
        (np.array([0.0, 1.0, 4.0]), np.array([0.0, -1.0])),
        ((0, 1, np.array([[0.0, 4.0], [2.0, 1.0], [3.0, -10.0]])),),
    )
    for _ in range(2):
        assignment = anneal(graph, options=options, kernels=kernels)
        np.testing.assert_array_equal(assignment, [2, 1])
    assert graph.energy(assignment) == -5
    fixed = InteractionGraph(3.0, (np.zeros(1), np.zeros(1)), ())
    np.testing.assert_array_equal(anneal(fixed, options=options, kernels=kernels), [0, 0])


@pytest.mark.parametrize("kernels", [True, False])
def test_long_anneal_rebases_large_absolute_energies_without_losing_small_preferences(kernels):
    # High acceptance exercises the native rebase after 1001 accepted moves.
    graph = InteractionGraph(
        0.0,
        tuple(np.array([1e6, 1e6 + 0.125]) for _ in range(6)),
        tuple((r, r + 1, np.array([[0.0, -0.25], [-0.25, -0.5]])) for r in range(5)),
    )
    assignment = anneal(graph, options=PackingOptions(seed=93, inner_iterations_factor=50), kernels=kernels)
    np.testing.assert_array_equal(assignment, 1)
    assert graph.energy(assignment) == 6e6 - 1.75


def test_packing_disabled_preserves_atoms_and_scoring_exactly():
    system = small_system()
    result = pack_rotamers(system, packable=np.zeros(3, bool))
    np.testing.assert_array_equal(result.coordinates, system.coordinates)
    assert result.energy == result.initial_energy
    assert result.graph_energy == result.energy
    assert np.isfinite(result.energy)
