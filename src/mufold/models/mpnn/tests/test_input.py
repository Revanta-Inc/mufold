import jax
import numpy as np
import pytest
from tensorferry import exists

from mufold import AtomArray
from mufold.alphabet import AMINO_ACIDS, AMINO_ACIDS_WITH_X
from mufold.atom_array import concatenate
from mufold.models.mpnn import MPNN
from mufold.models.mpnn.input import DesignSettings, from_atom_array
from mufold.models.mpnn.model import DEFAULT_WEIGHTS
from mufold.tests._helpers import synthetic_backbone_atoms
from mufold.weights import repo_path


def _ca_complex() -> AtomArray:
    atoms = AtomArray(7)
    atoms.coord = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [0.0, 8.0, 0.0],
            [3.8, 8.0, 0.0],
            [7.6, 8.0, 0.0],
            [4.0, 4.0, 0.0],
        ],
        np.float32,
    )
    atoms.chain_id[:] = ["A", "A", "A", "B", "B", "B", "L"]
    atoms.res_id[:] = [1, 2, 3, 1, 2, 3, 1]
    atoms.res_name[:] = ["GLY", "GLY", "GLY", "ALA", "SER", "TRP", "LIG"]
    atoms.atom_name[:] = ["CA", "CA", "CA", "CA", "CA", "CA", "C1"]
    atoms.element[:] = "C"
    atoms.set_annotation("occupancy", np.asarray([1, 1, 1, 1, 1, 0, 1], np.float32))
    atoms.set_annotation("atomic_number", np.asarray([6, 6, 6, 6, 6, 6, 7], np.int32))
    return atoms


def test_atom_array_chains_occupancy_and_nonprotein_ligand():
    inp = from_atom_array(_ca_complex(), DesignSettings(("A",)), ca_only=True)
    np.testing.assert_array_equal(inp.chain, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(inp.residue_idx, [0, 1, 2, 0, 1, 2])
    np.testing.assert_array_equal(inp.designed_mask, [True, True, True, False, False, False])
    np.testing.assert_array_equal(inp.atom_mask, [True, True, True, True, True, False])
    np.testing.assert_array_equal(inp.residue_mask, inp.atom_mask)
    np.testing.assert_array_equal(inp.ligand_type, [7])
    np.testing.assert_array_equal(inp.ligand_xyz, [[4, 4, 0]])
    with pytest.raises(ValueError, match=r"design chain.*absent"):
        from_atom_array(_ca_complex(), DesignSettings(("Z",)), ca_only=True)


@pytest.mark.parametrize("ca_only", [False, True])
def test_residue_index_keeps_gaps_and_separates_insertion_codes(ca_only):
    atoms = synthetic_backbone_atoms("GGGG", chain_id="A")
    row = atoms.res_id - 1
    atoms.res_id = np.asarray([5, 5, 6, 9])[row]
    atoms.ins_code = np.asarray(["", "A", "", ""])[row]
    inp = from_atom_array(atoms, DesignSettings(("A",)), ca_only=ca_only)
    np.testing.assert_array_equal(inp.residue_idx, [0, 1, 2, 5])
    np.testing.assert_array_equal(inp.xyz, atoms.coord[1::4] if ca_only else atoms.coord.reshape(4, 4, 3))
    assert inp.atom_mask.all()


def test_modified_and_incomplete_residues_waters_and_hydrogens():
    protein = synthetic_backbone_atoms("AMGGKA", chain_id="A")
    protein.res_name = np.asarray(["ALA", "MSE", "UNK", "SEP", "LYS", "ALA"])[protein.res_id - 1]
    other = AtomArray(5)
    other.chain_id[:] = "L"
    other.res_name[:] = ["LIG", "LIG", "LIG", "HOH", "UNK"]
    other.element[:] = ["C", "H", "", "O", "ZN"]
    other.hetero[:] = True
    atoms = concatenate([protein, other])
    atoms.set_annotation("occupancy", np.ones(len(atoms), np.float32))
    atoms.occupancy[(atoms.res_name == "LYS") & (atoms.atom_name == "O")] = 0
    atoms.occupancy[atoms.chain_id == "L"] = [1, 1, 1, 1, 0]
    inp = from_atom_array(atoms, DesignSettings(("A",)))
    assert "".join(AMINO_ACIDS_WITH_X[i] for i in inp.sequence) == "AMXKA"
    np.testing.assert_array_equal(inp.residue_idx, [0, 1, 2, 4, 5])
    np.testing.assert_array_equal(inp.residue_mask, [True, True, True, False, True])
    np.testing.assert_array_equal(inp.ligand_type, [7, 6, 6, 8, 6])


def test_sampling_redesigns_only_resolved_residues():
    if not exists(repo_path("mpnn", DEFAULT_WEIGHTS["ca_protein_mpnn"])):
        pytest.skip("converted CA-only checkpoint not present")
    inp = from_atom_array(_ca_complex(), DesignSettings(("A", "B")), ca_only=True)
    sequences = MPNN.from_checkpoint("ca_protein_mpnn").sample(inp, jax.random.PRNGKey(7), num_sequences=4).sequences
    assert {len(sequence) for sequence in sequences} == {6}
    assert {sequence[-1] for sequence in sequences} == {"W"}
    assert set("".join(sequences)) <= set(AMINO_ACIDS)
