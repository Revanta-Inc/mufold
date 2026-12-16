import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.interface.rdkit import to_mol
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers

from mufold.models.bioemu2._geometry import uff_geometry
from mufold.models.bioemu2._structure import atom_stack
from mufold.models.bioemu2.data import Assembly, Protein, features_for_job
from mufold.models.bioemu2.physicality import (
    PhysicalityCutoffs,
    PhysicalityFilterMode,
    check_allatom_physicality,
    compute_physicality_stats,
    get_protein_atom_indices,
)
from mufold.models.bioemu2.potentials import BondAnglePotential, BondLengthPotential, get_default_potentials


def glycine():
    prepared = features_for_job(Assembly([Protein("GG", ids="A")], name="gly"))
    atoms = prepared.atom_array.copy()
    atoms.coord = np.asarray(
        [
            [0, 0, 0],
            [1.45, 0, 0],
            [2.1, 1.35, 0],
            [1.5, 2.4, 0],
            [3.43, 1.35, 0],
            [4.1, 2.65, 0],
            [5.6, 2.5, 0],
            [6.1, 1.35, 0],
        ],
        np.float32,
    )
    return atoms


def test_valid_zero_and_nonfinite_frames_have_reference_violation_counts():
    atoms = glycine()
    coords = np.stack([atoms.coord, np.zeros_like(atoms.coord), atoms.coord.copy()])
    coords[2, 0, 0] = np.nan
    frames = atom_stack(atoms, coords)
    passed, stats, reasons = check_allatom_physicality(frames, mode="no_violations")
    np.testing.assert_array_equal(passed, [True, False, False])
    assert reasons == [None, "bad_bonds_backbone", "non_finite_atoms"]
    assert stats["within_residue_clashes"][1] == 28
    assert stats["bad_bonds_backbone"][1] == 7
    assert stats["bad_bonds_sidechain"][1] == 2
    assert stats["valence_exceeded"][1] == 8
    assert not stats["bonds_mismatch"].any()
    assert stats["non_finite_atoms"][2] == 1
    np.testing.assert_array_equal(frames.coord, coords)
    passed, _, reasons = check_allatom_physicality(frames, mode="high_quality")
    np.testing.assert_array_equal(passed, [True, False, False])
    assert reasons[2] == "non_finite_atoms"


def test_physicality_is_batched_and_does_not_create_or_repair_declared_bonds():
    atoms = glycine()
    frames = atom_stack(atoms, np.repeat(atoms.coord[None], 130, axis=0))
    passed, stats, reasons = check_allatom_physicality(frames, mode="no_violations")
    assert passed.all()
    assert reasons == [None] * 130
    assert all(values.shape == (130,) and not values.any() for values in stats.values())
    atoms.bonds.remove_bond(0, 1)
    assert compute_physicality_stats(atoms)["bonds_mismatch"].item() == 1


def test_topology_duplicates_and_atom_mismatch_are_reported():
    atoms = glycine()
    atoms.atom_name[3] = "C"
    stats = compute_physicality_stats(atoms)
    assert stats["duplicate_atoms"].item() == 1
    assert stats["atoms_mismatch"].item() == 1
    assert stats["bonds_mismatch"].item() > 0


def test_chemically_invalid_topology_still_reports_physicality(caplog):
    atoms = glycine()
    atoms.bonds.add_bond(1, 3)
    declared_bonds = atoms.bonds.as_array().copy()
    stats = compute_physicality_stats(atoms)
    assert stats["bonds_mismatch"].item() == 1
    assert "bond checks use RDKit covalent radii" in caplog.text
    np.testing.assert_array_equal(atoms.bonds.as_array(), declared_bonds)


def test_declared_disulfides_are_checked_without_being_treated_as_extra_topology():
    prepared = features_for_job(Assembly([Protein("C", ids=("A", "B"))], name="disulfide"))
    atoms = prepared.atom_array.copy()
    atoms.coord = np.random.default_rng(2).normal(size=(len(atoms), 3)).astype(np.float32)
    sulfur = np.flatnonzero(atoms.atom_name == "SG")
    atoms.bonds.add_bond(*sulfur)
    declared_bonds = atoms.bonds.as_array().copy()
    atoms.coord[sulfur] = [[0, 0, 0], [2.0, 0, 0]]
    assert compute_physicality_stats(atoms)["bonds_mismatch"].item() == 1
    stats = compute_physicality_stats(atoms, expected_extra_bonds=[tuple(sulfur)])
    assert stats["bonds_mismatch"].item() == 0
    assert stats["bad_bonds_sulfur"].item() == 0
    atoms.coord[sulfur[1]] = [3.0, 0, 0]
    stats = compute_physicality_stats(atoms, expected_extra_bonds=[tuple(sulfur)])
    assert stats["bad_bonds_sulfur"].item() == 1
    np.testing.assert_array_equal(atoms.bonds.as_array(), declared_bonds)


def test_no_filter_skips_geometry_and_preserves_frames():
    atoms = glycine()
    atoms.coord[:] = np.nan
    passed, stats, reasons = check_allatom_physicality(atoms, mode=PhysicalityFilterMode.NO_FILTER)
    np.testing.assert_array_equal(passed, [True])
    assert stats == {}
    assert reasons == [None]


def test_bond_and_angle_bounds_use_rdkit_uff_and_explicit_margins():
    atoms = features_for_job(Assembly([Protein("A")], name="ala")).atom_array
    names = {name: index for index, name in enumerate(atoms.atom_name)}
    molecule = to_mol(atoms, kekulize=True)
    Chem.SanitizeMol(molecule)
    molecule = Chem.AddHs(molecule)
    _, bond_center = rdForceFieldHelpers.GetUFFBondStretchParams(molecule, names["N"], names["CA"])
    _, angle_center = rdForceFieldHelpers.GetUFFAngleBendParams(molecule, names["N"], names["CA"], names["C"])
    lengths = BondLengthPotential(atoms, tolerance_angstrom=0.1)
    selected = np.all([names["N"], names["CA"]] == np.asarray(lengths.index).T, axis=1)
    assert selected.sum() == 1
    np.testing.assert_allclose(lengths.lower[selected], [bond_center - 0.1], atol=1e-6)
    np.testing.assert_allclose(lengths.upper[selected], [bond_center + 0.1], atol=1e-6)
    angles = BondAnglePotential(atoms, tolerance_degrees=8)
    selected = np.all([names["N"], names["C"], names["CA"]] == np.asarray(angles.index).T, axis=1)
    assert selected.sum() == 1
    np.testing.assert_allclose(angles.lower[selected], [np.deg2rad(angle_center - 8)], atol=1e-6)
    np.testing.assert_allclose(angles.upper[selected], [np.deg2rad(angle_center + 8)], atol=1e-6)


def test_uff_covers_all_canonical_residues_and_depends_only_on_topology():
    atoms = features_for_job(Assembly([Protein("ARNDCQEGHILKMFPSTWYV")], name="canonical")).atom_array
    geometry = uff_geometry(atoms)
    assert geometry.bonds.shape[1] == atoms.bonds.get_bond_count()
    assert geometry.angles.shape[1] > geometry.bonds.shape[1]
    assert np.isfinite(geometry.bond_lengths).all()
    assert (geometry.bond_lengths > 0).all()
    assert np.isfinite(geometry.angle_degrees).all()
    assert (geometry.angle_degrees > 0).all()
    atoms.coord[:] = np.nan
    second = uff_geometry(atoms)
    np.testing.assert_array_equal(second.bond_lengths, geometry.bond_lengths)
    np.testing.assert_array_equal(second.angle_degrees, geometry.angle_degrees)
    assert np.isnan(atoms.coord).all()


@pytest.mark.parametrize("tolerance", [-1, np.nan, np.inf])
def test_geometry_margins_must_be_finite_and_nonnegative(tolerance):
    atoms = glycine()
    with pytest.raises(ValueError, match="finite and nonnegative"):
        BondLengthPotential(atoms, tolerance_angstrom=tolerance)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        BondAnglePotential(atoms, tolerance_degrees=tolerance)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        PhysicalityCutoffs(bond_length_tolerance=tolerance)


@pytest.mark.parametrize("cls", [BondLengthPotential, BondAnglePotential])
def test_bonded_energies_and_gradients_are_finite_for_coincident_atoms(cls):
    atoms = glycine()
    potential = cls(atoms)
    value, gradient = jax.value_and_grad(lambda x: potential(x[None], t=0.5).sum())(jnp.zeros_like(atoms.coord))
    assert np.isfinite(value)
    assert np.isfinite(gradient).all()


def test_default_protein_energies_are_rigid_invariant_and_differentiable():
    prepared = features_for_job(Assembly([Protein("GC", ids=("A", "B"))], name="dimer"))
    terms = get_default_potentials(prepared)
    coords = jnp.asarray(np.random.default_rng(9).normal(size=(prepared.n_atom, 3)), jnp.float32)
    direction = jax.random.normal(jax.random.key(1), coords.shape)

    def energy(x):
        return sum(term(x[None], t=0.2).sum() for term in terms)

    value, gradient = jax.value_and_grad(energy)(coords)
    assert np.isfinite(value)
    assert np.isfinite(gradient).all()
    rotation = jnp.asarray([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], jnp.float32)
    np.testing.assert_allclose(energy(coords @ rotation + 4), value, atol=1e-4, rtol=1e-6)
    epsilon = 3e-4
    finite_difference = (energy(coords + epsilon * direction) - energy(coords - epsilon * direction)) / (2 * epsilon)
    np.testing.assert_allclose(jnp.sum(gradient * direction), finite_difference, atol=0.04, rtol=0.01)


def test_all_unknown_protein_chain_is_recognized_as_protein_in_physicality():
    prepared = features_for_job(Assembly([Protein("XX", ids="A")], name="all_x"), window_size=4)
    atoms = prepared.atom_array.copy()
    atoms.coord = prepared.features["template_coords"][: prepared.n_atom]
    np.testing.assert_array_equal(get_protein_atom_indices(atoms), np.arange(prepared.n_atom))
    passed, metrics, reasons = check_allatom_physicality(atoms)
    assert passed.shape == (1,)
    assert len(reasons) == 1
    assert "bad_bonds_backbone" in metrics

    heteromer = features_for_job(
        Assembly([Protein("XX", ids="A"), Protein("GW", ids="B")], name="x_het"), window_size=4
    )
    np.testing.assert_array_equal(get_protein_atom_indices(heteromer.atom_array), np.arange(heteromer.n_atom))
