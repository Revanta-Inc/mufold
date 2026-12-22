import numpy as np
import pytest

from mufold.atom_array import AtomArray, BondList
from mufold.models.protenix2.postprocess import fix_cterminal_carboxyl_oxygens
from mufold.models.protenix2.tests._fixtures import FIXTURES

JOBS = ["complex", "termini"]


def _atom_array(fx: dict[str, np.ndarray]) -> AtomArray:
    n = len(fx["atoms.res_id"])
    atoms = AtomArray(n)
    for key in ("chain_id", "res_id", "ins_code", "res_name", "atom_name", "element", "hetero"):
        atoms.set_annotation(key, fx[f"atoms.{key}"])
    for key in ("label_entity_id", "label_asym_id", "mol_type", "chain_mol_type"):
        atoms.set_annotation(key, fx[f"atoms.{key}"])
    atoms.bonds = BondList(n, fx["atoms.bonds"])
    return atoms


@FIXTURES.needs("summary")
@pytest.mark.parametrize("case", JOBS)
def test_oxt_repair_matches_reference(case):
    fx = FIXTURES.load_fixture("summary", case)
    fixed = fix_cterminal_carboxyl_oxygens(fx["in.coords"], _atom_array(fx))
    assert fixed.dtype == fx["in.coords"].dtype
    np.testing.assert_allclose(fixed, fx["oxt.coords"], atol=1e-6)
    moved = np.abs(fx["oxt.coords"] - fx["in.coords"]).max(axis=(0, 2)) > 0
    assert set(fx["atoms.atom_name"][moved]) == {"O", "OXT"}
    np.testing.assert_array_equal(fixed[:, ~moved], fx["in.coords"][:, ~moved])


def _carboxyl(c, ca, o, oxt) -> tuple[np.ndarray, AtomArray]:
    atoms = AtomArray(5)
    atoms.chain_id = np.array(["A"] * 5)
    atoms.res_id = np.array([1, 2, 2, 2, 2])
    atoms.atom_name = np.array(["N", "CA", "C", "O", "OXT"])
    coords = np.array([[9.0, 9.0, 9.0], ca, c, o, oxt], np.float32)
    return coords, atoms


def test_oxt_repair_keeps_the_nearer_oxygen_and_mirrors_it():
    coords, atoms = _carboxyl(c=[0, 0, 0], ca=[1.5, 0, 0], o=[-0.5, 3.0, 0], oxt=[-0.5, 0, 1.2])
    fixed = fix_cterminal_carboxyl_oxygens(coords, atoms)
    np.testing.assert_allclose(fixed[3], [-0.5, 0, 1.2])
    np.testing.assert_allclose(fixed[4], [-0.5, 0, -1.2], atol=1e-7)
    np.testing.assert_array_equal(fixed[:3], coords[:3])


def test_oxt_repair_keeps_o_on_a_tie():
    coords, atoms = _carboxyl(c=[0, 0, 0], ca=[1.5, 0, 0], o=[-0.5, 1.0, 0], oxt=[-0.5, -1.0, 0])
    np.testing.assert_array_equal(fix_cterminal_carboxyl_oxygens(coords, atoms), coords)


def test_oxt_repair_on_a_zero_axis_reflects_through_c():
    coords, atoms = _carboxyl(c=[1, 1, 1], ca=[1, 1, 1], o=[1, 2.2, 1], oxt=[5, 5, 5])
    fixed = fix_cterminal_carboxyl_oxygens(coords, atoms)
    np.testing.assert_allclose(fixed[4], [1, -0.2, 1], atol=1e-6)


def test_oxt_repair_leaves_mismatched_or_incomplete_chains_alone():
    coords, atoms = _carboxyl(c=[0, 0, 0], ca=[1.5, 0, 0], o=[-0.5, 3.0, 0], oxt=[-0.5, 0, 1.2])
    assert fix_cterminal_carboxyl_oxygens(coords[:4], atoms) is not None
    np.testing.assert_array_equal(fix_cterminal_carboxyl_oxygens(coords[:4], atoms), coords[:4])
    no_oxt = atoms.copy()
    no_oxt.atom_name = np.array(["N", "CA", "C", "O", "OX"])
    np.testing.assert_array_equal(fix_cterminal_carboxyl_oxygens(coords, no_oxt), coords)
    stacked = np.stack([coords, coords])
    np.testing.assert_array_equal(
        fix_cterminal_carboxyl_oxygens(stacked, atoms)[1], fix_cterminal_carboxyl_oxygens(coords, atoms)
    )
