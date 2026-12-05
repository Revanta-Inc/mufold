import numpy as np
import pytest
from biotite.structure import AtomArray
from tensorferry import exists

from mufold.models.genie3.evaluate import redesign_sequences
from mufold.models.mpnn.input import DesignSettings, from_atom_array
from mufold.models.mpnn.model import DEFAULT_WEIGHTS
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
    atoms.res_name[:] = ["GLY", "GLY", "GLY", "ALA", "SER", "TYR", "LIG"]
    atoms.atom_name[:] = ["CA", "CA", "CA", "CA", "CA", "CA", "C1"]
    atoms.element[:] = "C"
    atoms.set_annotation("atomize", np.zeros(7, bool))
    atoms.set_annotation("occupancy", np.asarray([1, 1, 1, 1, 1, 0, 0], np.float32))
    atoms.set_annotation("atomic_number", np.asarray([6, 6, 6, 6, 6, 6, 7], np.int32))
    return atoms


def test_atom_array_chains_occupancy_and_nonprotein_ligand():
    inp = from_atom_array(_ca_complex(), DesignSettings(("A",)), ca_only=True)
    np.testing.assert_array_equal(inp.chain, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(inp.residue_idx, [0, 1, 2, 0, 1, 2])
    np.testing.assert_array_equal(inp.designed_mask, [True, True, True, False, False, False])
    np.testing.assert_array_equal(inp.atom_mask, [True, True, True, True, True, False])
    assert inp.ligand_xyz is not None
    assert inp.ligand_xyz.shape == (1, 3)
    np.testing.assert_array_equal(inp.ligand_type, [7])
    np.testing.assert_array_equal(inp.ligand_mask, [True])
    with pytest.raises(ValueError, match=r"design chain.*absent"):
        from_atom_array(_ca_complex(), DesignSettings(("Z",)), ca_only=True)


@pytest.mark.parametrize("ca_only", [False, True])
def test_insertion_codes_keep_same_numbered_residues_separate(ca_only):
    atoms = AtomArray(8)
    atoms.chain_id[:] = "A"
    atoms.res_id[:] = 1
    atoms.ins_code[:] = [""] * 4 + ["A"] * 4
    atoms.res_name[:] = "ALA"
    atoms.atom_name[:] = ["N", "CA", "C", "O"] * 2
    atoms.element[:] = ["N", "C", "C", "O"] * 2
    atoms.coord = np.arange(24, dtype=np.float32).reshape(8, 3)

    inp = from_atom_array(atoms, DesignSettings(("A",)), ca_only=ca_only)

    assert inp.sequence.shape == (2,)
    np.testing.assert_array_equal(inp.residue_idx, [0, 1])
    np.testing.assert_array_equal(inp.designed_mask, [True, True])
    expected = atoms.coord[[1, 5]] if ca_only else atoms.coord.reshape(2, 4, 3)
    np.testing.assert_array_equal(inp.xyz, expected)
    assert inp.atom_mask.all()


def test_genie3_redesign_uses_atom_array_in_process():
    if not exists(repo_path("mpnn", DEFAULT_WEIGHTS["ca_protein_mpnn"])):
        pytest.skip("converted CA-only checkpoint not present")
    sequences = redesign_sequences(_ca_complex(), "A", num_sequences=2, seed=7)
    assert len(sequences) == 2
    assert all(len(sequence) == 3 for sequence in sequences)
    assert all(set(sequence) <= set("ACDEFGHIKLMNPQRSTVWY") for sequence in sequences)
