import numpy as np
import pytest

from mufold import AtomArray
from mufold.atom_array import concatenate
from mufold.cif import cif_file
from mufold.models.proton_potts import TOKENS, from_atom_array, from_cif
from mufold.models.proton_potts.tests.fixture_input import atoms
from mufold.models.proton_potts.tests.test_parity import DATA
from mufold.tests._helpers import synthetic_backbone_atoms


def test_feature_pipeline_matches_upstream_fields():
    inp = from_atom_array(atoms())
    f = np.load(DATA / "pipeline.npz")
    for actual, expected in (
        (inp.features.xyz, f["X"][:, :4]),
        (inp.features.atom_mask, f["X_m"][:, :4]),
        (inp.features.sequence, f["S"]),
        (inp.features.residue_idx, f["R_idx"]),
        (inp.features.chain, f["chain_labels"]),
    ):
        np.testing.assert_array_equal(actual, expected)
    assert inp.insertion_codes[:2] == ("", "A")
    assert inp.residue_ids[:2] == (10, 10)
    np.testing.assert_array_equal(inp.features.designed_mask, [True, True, True, False, False, False])
    np.testing.assert_array_equal(inp.features.residue_mask, [True, False, True, True, True, True])


def test_only_polymer_residues_are_rows_and_numbering_gaps_are_not_indexed():
    protein = synthetic_backbone_atoms("AMGGK", chain_id="A")
    protein.res_name = np.asarray(["ALA", "MSE", "UNK", "SEP", "LYS"])[protein.res_id - 1]
    protein.res_id[protein.res_name == "LYS"] = 9
    other = AtomArray(4)
    other.coord[:] = 0
    other.chain_id[:] = "A"
    other.res_id[:] = [10, 11, 12, 13]
    other.res_name[:] = ["HOH", "UNK", "CA", "GLU"]
    other.atom_name[:] = ["O", "CA", "CA", "CA"]
    other.hetero[:] = True
    inp = from_atom_array(concatenate([protein, other]))
    assert [TOKENS[i] for i in inp.features.sequence] == ["ALA", "MET", "UNK", "LYS"]
    assert inp.residue_ids == (1, 2, 3, 9)
    np.testing.assert_array_equal(inp.features.residue_idx, [0, 1, 2, 3])


def test_cif_input_preserves_residue_order_and_explicit_states(tmp_path):
    aa = atoms()
    aa.set_annotation("entity_id", np.where(aa.chain_id == "A", "1", "2"))
    aa.set_annotation("mol_type", np.repeat("protein", len(aa)))
    path = tmp_path / "complex.cif"
    cif_file(aa, name="proton", standard=set(aa.res_name)).write(path)
    tokens = ["HIS-S", "ASP-D", "GLU-P", "ALA", "HIS-P", "GLY"]
    actual = from_cif(path, tokens=tokens)
    expected = from_atom_array(aa)
    np.testing.assert_allclose(actual.features.xyz, expected.features.xyz, atol=6e-4)
    np.testing.assert_array_equal(actual.features.sequence, expected.features.sequence)
    assert actual.insertion_codes == expected.insertion_codes


def test_missing_labels_wrong_states_and_duplicate_atoms_raise():
    aa = atoms()
    aa.del_annotation("protonation_label")
    with pytest.raises(ValueError, match="Explicit protonation label"):
        from_atom_array(aa)
    with pytest.raises(ValueError, match="does not match"):
        from_atom_array(aa, tokens=["HIS-S"] * 6)
    with pytest.raises(ValueError, match="Duplicate"):
        from_atom_array(atoms()[np.r_[0, np.arange(24)]])
    with pytest.raises(ValueError, match="absent"):
        from_atom_array(atoms(), ("C",))
