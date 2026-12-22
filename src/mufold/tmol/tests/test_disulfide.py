import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.atom_array import AtomArray, BondType, connect_via_residue_names
from mufold.tmol import (
    DisulfideScore,
    FastRelaxOptions,
    MinimizationOptions,
    complete_atoms,
    fast_relax,
    kinematic_relax,
    prepare,
)
from mufold.tmol.cartbonded import prepare_cartbonded
from mufold.tmol.disulfide import disulfide_energies, find_disulfides
from mufold.tmol.tests.test_packing import assert_graph_reconstructs_scores

pytestmark = pytest.mark.usefixtures("on_cpu")

# CA, CB, SG, SG, CB, CA of residues 3-22, 15-40, 44-55 and 56-61 in upstream's tests/data/pdb/3plc.pdb
CYSTINES = np.array(
    [
        [[-7.073, 1.180, -5.202], [-7.378, 1.058, -3.707], [-9.076, 1.323, -3.201]],
        [[-9.562, 3.207, -3.750], [-8.888, 4.232, -2.449], [-9.322, 3.849, -1.025]],
        [[-10.425, -4.852, -3.188], [-11.142, -3.595, -2.721], [-10.350, -2.095, -3.270]],
        [[-8.669, -2.019, -2.155], [-9.078, -1.961, -0.443], [-8.577, -0.633, 0.156]],
        [[-12.729, 6.012, 6.592], [-13.137, 7.313, 5.888], [-11.873, 8.624, 5.905]],
        [[-10.501, 8.054, 4.505], [-11.257, 8.341, 2.960], [-10.289, 8.768, 1.842]],
        [[-11.958, 8.784, -1.516], [-10.961, 9.300, -2.543], [-9.484, 8.276, -2.811]],
        [[-10.089, 7.217, -4.387], [-9.576, 8.266, -5.814], [-8.153, 7.992, -6.320]],
    ]
).reshape(-1, 3)
# N, C, O of residues 44, 55, 56 and 61
BACKBONES = np.array(
    [
        [[-13.834, 5.071, 6.595], [-12.228, 6.269, 8.020], [-12.916, 6.899, 8.824]],
        [[-9.350, 9.831, 2.244], [-11.115, 9.287, 0.715], [-11.628, 10.409, 0.785]],
        [[-11.258, 8.439, -0.304], [-12.681, 7.536, -1.973], [-12.401, 6.454, -1.468]],
        [[-8.048, 6.596, -6.803], [-7.173, 8.372, -5.202], [-6.971, 9.568, -4.928]],
    ]
)
CYSTINE_TYPES = ("CYD:cterm:nterm", "CYD:nterm", "CYD:cterm", "CYD:cterm:nterm")


def cystines() -> AtomArray:
    """Heavy atoms of residues 44, 55-56 and 61 as three chains joined by two disulfides."""
    side_chains = CYSTINES.reshape(-1, 3, 3)[4:].copy()
    side_chains[1::2] = side_chains[1::2, ::-1]
    atoms = AtomArray(24)
    atoms.coord = np.concatenate((BACKBONES, side_chains), axis=1).reshape(-1, 3)
    atoms.atom_name[:] = ["N", "C", "O", "CA", "CB", "SG"] * 4
    atoms.element[:] = ["N", "C", "O", "C", "C", "S"] * 4
    atoms.res_name[:] = "CYS"
    atoms.res_id[:] = np.repeat([44, 55, 56, 61], 6)
    atoms.chain_id[:] = np.repeat(["A", "B", "B", "C"], 6)
    return atoms


def assert_gradient_matches_finite_differences(fn, x, eps=1e-6, **tolerance):
    steps = eps * jnp.eye(x.size, dtype=x.dtype).reshape(-1, *x.shape)
    slope = jax.jit(jax.vmap(lambda step: (fn(x + step) - fn(x - step)) / (2 * eps)))(steps)
    np.testing.assert_allclose(jax.jit(jax.grad(fn))(x), slope.reshape(x.shape), **tolerance)


@pytest.mark.parity
def test_disulfide_score_matches_native_baselines_and_finite_differences():
    dslf = DisulfideScore(np.arange(24).reshape(4, 6))
    energies = disulfide_energies(jnp.asarray(CYSTINES, jnp.float32).reshape(4, 6, 3))
    # tests/data/term_baselines/DisulfideEnergyTerm: test_block_scoring, test_whole_pose_scoring_10
    np.testing.assert_allclose(energies[0], -1.1717649698, atol=1e-5)
    np.testing.assert_allclose(energies.sum(), -3.2571642399, atol=2e-5)
    with jax.enable_x64():
        assert_gradient_matches_finite_differences(dslf, jnp.asarray(CYSTINES, jnp.float64), atol=1e-5, rtol=1e-5)


@pytest.mark.parity
def test_bonded_cysteine_matches_native_cartesian_terms():
    # Residue 3 of upstream's tests/data/pdb/6DMZ_A.pdb in template atom order
    xyz = [
        [[-7.498, -7.449, -3.679], [-7.997, -6.694, -2.567], [-6.908, -5.776, -2.060], [-5.793, -6.205, -1.807]],
        [[-8.446, -7.644, -1.465], [-9.716, -8.836, -1.968], [-6.681, -8.029, -3.553], [-8.853, -6.108, -2.903]],
        [[-7.588, -8.207, -1.098], [-8.842, -7.069, -0.628], [np.nan] * 3, [np.nan] * 3],
    ]
    cart = prepare_cartbonded(10, ["CYD"], [np.arange(10)], [])
    # tests/data/term_baselines/CartBondedEnergyTerm/test_disulfide_scoring.yaml, block (2, 2)
    expected = [0.1590956599, 0.1399097741, 0, 0.0156529602, 0]
    np.testing.assert_allclose(cart.values(jnp.asarray(xyz, jnp.float32).reshape(-1, 3)[:10]), expected, atol=3e-5)


def test_detection_takes_the_closest_later_cysteine_within_range():
    x = np.array([0, 2.4, -2.0, 4.8, 10, 12.5])
    assert find_disulfides(range(6), np.column_stack((x, 0 * x, 0 * x))) == [(0, 2), (1, 3)]


def test_cysteines_bond_by_distance_or_declaration_and_lose_their_thiol_hydrogen():
    atoms = cystines()
    completed = complete_atoms(atoms)
    assert completed.residue_types == CYSTINE_TYPES
    assert "HG" not in completed.atoms.atom_name
    system = prepare(completed.atoms)
    pairs = system.scorer.disulfide.indices
    assert len(pairs) == 2
    region = completed.atoms.chain_id == "A"
    for scorer in (system.scorer, system.blocks):
        interface = scorer.interface(region, ~region).disulfide(system.coordinates)
        np.testing.assert_allclose(interface, disulfide_energies(CYSTINES[12:18]), rtol=1e-5)
    unannotated = completed.atoms.copy()
    unannotated.bonds = None
    unannotated.del_annotation("tmol_residue_type")
    np.testing.assert_array_equal(prepare(unannotated).scorer.disulfide.indices, pairs)

    apart = atoms.copy()
    apart.coord[18:] -= [0, 0, 1]
    assert complete_atoms(apart).residue_types == (*CYSTINE_TYPES[:2], "CYS:cterm", "CYS:cterm:nterm")
    apart.bonds = connect_via_residue_names(apart)
    apart.bonds.add_bond(17, 23, BondType.SINGLE)
    assert complete_atoms(apart).residue_types == CYSTINE_TYPES

    reduced = complete_atoms(atoms, residue_types=[name.replace("CYD", "CYS") for name in CYSTINE_TYPES]).atoms
    assert np.sum(reduced.atom_name == "HG") == 4
    assert not len(prepare(reduced).scorer.disulfide.indices)
    reduced.del_annotation("tmol_residue_type")
    for function in (complete_atoms, prepare):
        with pytest.raises(ValueError, match="HG"):
            function(reduced)


def test_bonded_system_gradient_matches_finite_differences():
    with jax.enable_x64():
        system = prepare(complete_atoms(cystines()).atoms)
        scorer = jax.tree.map(lambda x: x.astype(jnp.float64) if eqx.is_inexact_array(x) else x, system.scorer)
        x = jnp.asarray(system.coordinates, jnp.float64)
        assert_gradient_matches_finite_differences(scorer, x, atol=1e-4, rtol=1e-5)


def test_packing_and_minimization_keep_the_bond():
    system = prepare(complete_atoms(cystines()).atoms)
    assert_graph_reconstructs_scores(system, [0, 1, 2])
    minimization = MinimizationOptions(max_iter=15, fixed_iterations=True)
    relaxed = fast_relax(system, options=FastRelaxOptions(repeats=1, schedule=((1.0, 1.0),), minimization=minimization))
    torsion = kinematic_relax(system, options=minimization)
    for result, initial in ((relaxed, relaxed.initial_energy), (torsion, torsion.energies[0])):
        assert result.energy < initial
        sulfurs = result.coordinates[system.scorer.disulfide.indices[:, 2:4]]
        np.testing.assert_allclose(jnp.linalg.norm(sulfurs[:, 0] - sulfurs[:, 1], axis=-1), 2.03, atol=0.05)
