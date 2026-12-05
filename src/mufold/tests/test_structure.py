import io

import numpy as np
import pytest
from biotite.structure import AtomArray, BondList, get_residue_starts
from biotite.structure.io import pdbx

from mufold.cif import cif_file
from mufold.structure import add_terminal_oxygens, strip_terminal_oxygens


def peptide(chain_id="A", residues=2, *, bonded=True) -> AtomArray:
    atoms = AtomArray(5 * residues)
    atoms.chain_id[:] = chain_id
    atoms.res_id = np.repeat(np.arange(1, residues + 1), 5)
    atoms.res_name[:] = "ALA"
    atoms.atom_name = np.tile(["N", "CA", "C", "O", "CB"], residues)
    atoms.element = np.tile(["N", "C", "C", "O", "C"], residues)
    frame = np.array([[1.5, 1.4, 0], [1.5, 0, 0], [0, 0, 0], [-0.6, 1.05, 0], [1.5, -0.7, 1.2]])
    atoms.coord = np.concatenate([frame + np.array([3 * i, 0, 0]) for i in range(residues)]).astype(np.float32)
    atoms.set_annotation("mol_type", np.full(len(atoms), "protein"))
    atoms.set_annotation("entity_id", np.full(len(atoms), chain_id))
    atoms.set_annotation("b_factor", np.arange(len(atoms), dtype=float) + 50)
    atoms.set_annotation("occupancy", np.ones(len(atoms)))
    atoms.set_annotation("atom_id", np.arange(1, len(atoms) + 1))
    if bonded:
        bonds = [
            (5 * i + a, 5 * i + b, order)
            for i in range(residues)
            for a, b, order in ((0, 1, 1), (1, 2, 1), (2, 3, 2), (1, 4, 1))
        ]
        bonds += [(5 * i + 2, 5 * (i + 1), 1) for i in range(residues - 1)]
        atoms.bonds = BondList(len(atoms), np.array(bonds))
    return atoms


def test_adds_only_terminal_oxygen_with_symmetric_carboxyl_geometry():
    atoms = peptide()
    completed = add_terminal_oxygens(atoms)
    assert completed.atom_name.tolist() == [*atoms.atom_name, "OXT"]
    assert completed.res_id[-1] == 2
    np.testing.assert_allclose(completed.coord[-1], [2.4, -1.05, 0], atol=1e-6)
    c, ca, o, oxt = completed.coord[[7, 6, 8, 10]]
    assert np.linalg.norm(oxt - c) == pytest.approx(np.linalg.norm(o - c))
    assert np.dot(oxt - c, ca - c) == pytest.approx(np.dot(o - c, ca - c))
    assert [7, 10, 1] in completed.bonds.as_array().tolist()
    assert completed.bonds.get_bond_count() == atoms.bonds.get_bond_count() + 1
    assert add_terminal_oxygens(completed) == completed


def test_preserves_input_atoms_annotations_bonds_and_box_across_multiple_chains():
    atoms = peptide("A") + peptide("B", 1)
    atoms.set_annotation("atom_id", np.arange(1, len(atoms) + 1))
    atoms.box = np.eye(3, dtype=np.float32) * 30
    original = atoms.copy()
    completed = add_terminal_oxygens(atoms)
    assert atoms == original
    added = np.flatnonzero(completed.atom_name == "OXT")
    assert added.tolist() == [10, 16]
    assert completed.chain_id[added].tolist() == ["A", "B"]
    assert completed.element[added].tolist() == ["O", "O"]
    assert completed.b_factor[added].tolist() == [0, 0]
    assert completed.occupancy[added].tolist() == [1, 1]
    assert completed.atom_id[added].tolist() == [16, 17]
    assert get_residue_starts(completed).tolist() == [0, 5, 11]
    preserved = completed[completed.atom_name != "OXT"]
    assert preserved == original
    np.testing.assert_array_equal(completed.box, original.box)
    assert [13, 16, 1] in completed.bonds.as_array().tolist()
    completed.coord[0, 0] += 10
    completed.b_factor[0] = 0
    completed.box[0, 0] = 50
    assert atoms == original


def test_completion_rotates_and_translates_with_the_input():
    atoms = peptide()
    expected = add_terminal_oxygens(atoms)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    translation = np.array([12, -3, 7])
    atoms.coord = atoms.coord @ rotation + translation
    completed = add_terminal_oxygens(atoms)
    np.testing.assert_allclose(completed.coord, expected.coord @ rotation + translation, atol=1e-6)


def test_bondless_protein_adds_oxygen_and_records_its_new_bond():
    atoms = peptide(bonded=False)
    completed = add_terminal_oxygens(atoms)
    assert atoms.bonds is None
    assert completed.bonds.as_array().tolist() == [[7, 10, 1]]
    np.testing.assert_array_equal(completed.coord[:-1], atoms.coord)
    assert add_terminal_oxygens(completed) == completed


def test_existing_oxygen_is_preserved_even_if_its_position_is_implausible():
    atoms = add_terminal_oxygens(peptide())
    atoms.coord[-1] = [100, 200, 300]
    original = atoms.copy()
    completed = add_terminal_oxygens(atoms)
    assert completed == original
    assert completed is not atoms
    assert atoms == original


@pytest.mark.parametrize("label", ["ligand", "dna", "rna"])
def test_molecule_type_excludes_nonproteins_even_with_backbone_atom_names(label):
    atoms = peptide()
    atoms.set_annotation("mol_type", np.full(len(atoms), label))
    assert add_terminal_oxygens(atoms) == atoms


def test_unannotated_protein_uses_residue_identity_and_excludes_heterogens():
    atoms = peptide(bonded=False)
    atoms.del_annotation("mol_type")
    assert add_terminal_oxygens(atoms).atom_name[-1] == "OXT"
    atoms.hetero[:] = True
    assert add_terminal_oxygens(atoms) == atoms
    atoms.hetero[:] = False
    atoms.res_name[:] = "EDO"
    assert add_terminal_oxygens(atoms) == atoms


def test_insertion_codes_distinguish_the_terminal_residue():
    atoms = peptide()
    atoms.res_id[:] = 7
    atoms.ins_code[5:] = "A"
    completed = add_terminal_oxygens(atoms)
    assert completed.atom_name.tolist().count("OXT") == 1
    assert completed.res_id[-1] == 7
    assert completed.ins_code[-1] == "A"


def test_label_asym_ids_separate_components_with_the_same_author_chain():
    atoms = peptide(residues=1) + peptide(residues=1)
    atoms.res_id[5:] = 2
    atoms.set_annotation("label_asym_id", np.repeat(["A", "B"], 5))
    completed = add_terminal_oxygens(atoms)
    assert completed.atom_name.tolist().count("OXT") == 2
    assert completed.get_annotation("label_asym_id")[[5, 11]].tolist() == ["A", "B"]


@pytest.mark.parametrize("center", [7, 8])
def test_external_cap_or_ester_bond_blocks_completion(center):
    atoms = peptide() + peptide("cap", 1)
    atoms.set_annotation("mol_type", np.array(["protein"] * 10 + ["ligand"] * 5))
    atoms.bonds.add_bond(center, 10)
    assert add_terminal_oxygens(atoms) == atoms


def test_cyclization_blocks_completion_and_side_chain_links_allow_it():
    atoms = peptide()
    atoms.bonds.add_bond(7, 0)
    assert add_terminal_oxygens(atoms) == atoms
    side_chain_link = peptide()
    side_chain_link.bonds.add_bond(4, 9)
    assert add_terminal_oxygens(side_chain_link).atom_name[-1] == "OXT"


def test_trailing_cap_blocks_completion_even_without_bonds():
    atoms = peptide(bonded=False)
    cap = peptide(residues=1, bonded=False)[:2]
    cap.res_id[:] = 3
    cap.res_name[:] = "NME"
    cap.atom_name = np.array(["N", "CH3"])
    atoms = atoms + cap
    assert add_terminal_oxygens(atoms) == atoms


@pytest.mark.parametrize("missing", ["N", "CA", "C", "O"])
def test_incomplete_backbone_is_left_unchanged(missing):
    atoms = peptide()
    atoms = atoms[~((atoms.res_id == 2) & (atoms.atom_name == missing))]
    assert add_terminal_oxygens(atoms) == atoms


def test_ambiguous_backbone_is_left_unchanged():
    atoms = peptide()
    atoms.atom_name[-1] = "O"
    assert add_terminal_oxygens(atoms) == atoms


@pytest.mark.parametrize("oxygen", [[3, 0, 0], [2, 0, 0], [np.nan, 1, 0], [np.inf, 1, 0]])
def test_degenerate_or_nonfinite_carboxyl_frame_is_left_unchanged(oxygen):
    atoms = peptide()
    atoms.coord[8] = oxygen
    completed = add_terminal_oxygens(atoms)
    assert len(completed) == len(atoms)
    np.testing.assert_equal(completed.coord, atoms.coord)


def test_zero_c_ca_axis_is_left_unchanged():
    atoms = peptide()
    atoms.coord[6] = atoms.coord[7]
    assert add_terminal_oxygens(atoms) == atoms


def test_empty_input_is_copied():
    atoms = AtomArray(0)
    completed = add_terminal_oxygens(atoms)
    assert completed == atoms
    assert completed is not atoms


def test_completed_structure_round_trips_through_cif_with_new_oxygen_and_bond():
    atoms = peptide()
    atoms.set_annotation("entity_id", np.full(len(atoms), "1"))
    completed = add_terminal_oxygens(atoms)
    cif = cif_file(completed, name="prepared")
    read = pdbx.get_structure(
        pdbx.CIFFile.read(io.StringIO(cif.serialize())), model=1, include_bonds=True, extra_fields=["b_factor"]
    )
    np.testing.assert_array_equal(read.atom_name, completed.atom_name)
    np.testing.assert_allclose(read.coord, completed.coord, atol=1e-3)
    assert read.b_factor[-1] == 0
    assert [7, 10, 1] in read.bonds.as_array().tolist()


def test_stripping_completed_chains_restores_original_atoms_annotations_and_bonds():
    atoms = peptide("A") + peptide("B", 1)
    atoms.box = np.eye(3, dtype=np.float32) * 30
    completed = add_terminal_oxygens(atoms)
    original = completed.copy()
    stripped = strip_terminal_oxygens(completed)
    assert stripped == atoms
    assert strip_terminal_oxygens(stripped) == stripped
    stripped.coord[0, 0] += 10
    stripped.b_factor[0] = 0
    stripped.box[0, 0] = 50
    assert completed == original


def test_stripping_protects_ligand_oxygen_even_when_its_residue_name_is_an_amino_acid():
    protein = add_terminal_oxygens(peptide())
    ligand = add_terminal_oxygens(peptide("B", 1))
    ligand.set_annotation("mol_type", np.full(len(ligand), "ligand"))
    ligand.hetero[:] = True
    stripped = strip_terminal_oxygens(protein + ligand)
    assert stripped[stripped.chain_id == "B"] == ligand
    assert stripped[stripped.chain_id == "A"] == peptide()


def test_stripping_unannotated_protein_uses_residue_identity_and_hetero_flags():
    atoms = add_terminal_oxygens(peptide())
    atoms.del_annotation("mol_type")
    assert "OXT" not in strip_terminal_oxygens(atoms).atom_name
    atoms.hetero[:] = True
    assert strip_terminal_oxygens(atoms) == atoms
    atoms.hetero[:] = False
    atoms.res_name[:] = "EDO"
    assert strip_terminal_oxygens(atoms) == atoms


def test_stripping_without_bonds_preserves_missing_connectivity():
    atoms = add_terminal_oxygens(peptide())
    atoms.bonds = None
    original = atoms.copy()
    stripped = strip_terminal_oxygens(atoms)
    assert stripped.bonds is None
    assert "OXT" not in stripped.atom_name
    assert atoms == original


@pytest.mark.parametrize("empty", [False, True])
def test_stripping_without_terminal_oxygens_returns_a_copy(empty):
    atoms = AtomArray(0) if empty else peptide()
    stripped = strip_terminal_oxygens(atoms)
    assert stripped == atoms
    assert stripped is not atoms
    if not empty:
        stripped.coord[0, 0] += 10
        assert stripped.coord[0, 0] != atoms.coord[0, 0]
