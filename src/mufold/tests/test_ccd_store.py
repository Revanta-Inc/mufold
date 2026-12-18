import json

import numpy as np
import pytest

from mufold.atom_array import BondType
from mufold.ccd_store import SharedStore, build, shared_store

# Ethanol, benzene (aromatic + flipped C6-C1 bond), zinc ion (missing formula/weight), and a quadruple-bonded dimer.
CIF = """data_EOH
_chem_comp.id EOH
_chem_comp.name ETHANOL
_chem_comp.type NON-POLYMER
_chem_comp.pdbx_synonyms 'ETHYL ALCOHOL'
_chem_comp.formula 'C2 H6 O'
_chem_comp.formula_weight 46.068
_chem_comp.one_letter_code ?
_chem_comp.pdbx_release_status REL
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1  C 0 N 15.212 49.198 7.491 0.007  -0.569 0.000
C2  C 0 N 16.069 50.386 7.104 -1.285 0.250  -0.000
O   O 0 N 15.861 48.185 8.256 1.130  0.315  -0.000
H11 H 0 N 14.375 49.579 8.094 0.039  -1.197 0.890
H12 H 0 N 14.858 48.731 6.560 0.039  -1.197 -0.890
H21 H 0 N 15.467 51.098 6.520 -1.317 0.878  0.890
H22 H 0 N 16.442 50.880 8.013 -1.317 0.878  -0.890
H23 H 0 N 16.920 50.042 6.498 -2.142 -0.424 0.000
HO  H 0 N 15.244 47.488 8.447 1.986  -0.137 0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 C2  SING N
C1 O   SING N
C1 H11 SING N
C1 H12 SING N
C2 H21 SING N
C2 H22 SING N
C2 H23 SING N
O  HO  SING N
#
data_BNZ
_chem_comp.id BNZ
_chem_comp.name BENZENE
_chem_comp.type NON-POLYMER
_chem_comp.formula 'C6 H6'
_chem_comp.formula_weight 78.112
_chem_comp.pdbx_release_status REL
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N  1.395  0.000 0.000
C2 C 0 N  0.697  1.208 0.000
C3 C 0 N -0.697  1.208 0.000
C4 C 0 N -1.395  0.000 0.000
C5 C 0 N -0.697 -1.208 0.000
C6 C 0 N  0.697 -1.208 0.000
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
C1 C2 SING Y
C2 C3 DOUB Y
C3 C4 SING Y
C4 C5 DOUB Y
C5 C6 SING Y
C6 C1 DOUB Y
#
data_MO2
_chem_comp.id MO2
_chem_comp.name 'MOLYBDENUM DIMER'
_chem_comp.type NON-POLYMER
_chem_comp.pdbx_release_status REL
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
MO1 MO 0 N 0.0 0.0 0.0
MO2 MO 0 N 2.1 0.0 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
MO1 MO2 QUAD N
#
data_ZN
_chem_comp.id ZN
_chem_comp.name 'ZINC ION'
_chem_comp.type NON-POLYMER
_chem_comp.pdbx_release_status REL
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
ZN ZN 2 N 0.0 0.0 0.0
"""


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> SharedStore:
    root = tmp_path_factory.mktemp("ccd")
    (root / "components.cif").write_text(CIF)
    build(root / "components.cif", root / "ccd.npz", num_conformers=3, progress=None)
    return SharedStore.open(root / "ccd.npz")


def test_store_keeps_ccd_tables_metadata_and_seeded_conformers(store):
    assert store.codes == ["BNZ", "EOH", "MO2", "ZN"]
    assert store.atom_names("EOH").tolist() == ["C1", "C2", "O", "H11", "H12", "H21", "H22", "H23", "HO"]
    conformers = store.conformers("EOH")
    assert conformers.shape == (3, 9, 3)
    assert store.conformer_source("EOH") == "computed"
    assert store.release_status("EOH") == "REL"
    assert store.comp_type("EOH") == "NON-POLYMER"
    assert store.conformer_mask("EOH").all()
    for i in range(1, len(conformers)):
        assert np.abs(conformers[i] - conformers[0]).max() > 0.01
    c1, c2, o = conformers[:, 0], conformers[:, 1], conformers[:, 2]
    np.testing.assert_allclose(np.linalg.norm(c1 - c2, axis=-1), 1.51, atol=0.05)
    np.testing.assert_allclose(np.linalg.norm(c1 - o, axis=-1), 1.42, atol=0.05)
    ideal, mask = store.ccd_coordinates("EOH")
    assert mask.all()
    np.testing.assert_allclose(ideal[0], [0.007, -0.569, 0.0], atol=1e-6)

    assert store.chem_comp_meta("EOH") == {
        "type": "NON-POLYMER",
        "name": "ETHANOL",
        "pdbx_synonyms": "ETHYL ALCOHOL",
        "formula": "C2 H6 O",
        "formula_weight": "46.068",
    }
    # Missing CIF metadata stays '?' rather than synthesizing a formula.
    assert store.chem_comp_meta("ZN")["formula"] == "?"
    assert store.chem_comp_meta("ZN")["formula_weight"] == "?"
    assert store.chem_comp_meta("BNZ")["pdbx_synonyms"] == "?"
    assert store.chem_comp_meta("UNKNOWN") == dict.fromkeys(
        ("type", "name", "pdbx_synonyms", "formula", "formula_weight"), "?"
    )
    assert store.residue_chemistry("ZN") == {"ZN": (30, 2)}
    assert store.residue_chemistry("EOH")["O"] == (8, 0)
    assert store.residue_chemistry("UNKNOWN") == {}


def test_bonds_rdkit_and_component_views(store):
    bnz_bonds = store.residue_bonds("BNZ")
    assert bnz_bonds == {
        ("C1", "C2"): int(BondType.AROMATIC_SINGLE),
        ("C2", "C3"): int(BondType.AROMATIC_DOUBLE),
        ("C3", "C4"): int(BondType.AROMATIC_SINGLE),
        ("C4", "C5"): int(BondType.AROMATIC_DOUBLE),
        ("C5", "C6"): int(BondType.AROMATIC_SINGLE),
        ("C1", "C6"): int(BondType.AROMATIC_DOUBLE),
    }
    assert store.residue_bonds("EOH")["C1", "O"] == int(BondType.SINGLE)
    assert store.residue_bonds("MO2") == {("MO1", "MO2"): int(BondType.QUADRUPLE)}
    assert store.residue_bonds("UNKNOWN") == {}

    comp = store.component("EOH", 1)
    assert comp.name == "ETHANOL"
    assert comp.formula == "C2 H6 O"
    np.testing.assert_array_equal(comp.coord, store.conformers("EOH")[1])
    assert comp.bonds.shape == (8, 2)
    assert comp.bond_order is not None
    assert set(comp.bond_order.tolist()) == {1}

    mol = store.rdkit("EOH")
    assert mol.GetNumConformers() == 3
    assert [a.GetProp("name") for a in mol.GetAtoms()][:3] == ["C1", "C2", "O"]
    np.testing.assert_allclose(mol.GetConformer(2).GetPositions(), store.conformers("EOH")[2], atol=1e-5)
    assert store.rdkit("EOH", conformers=False).GetNumConformers() == 0


def test_single_atoms_ccd_fallback_and_empty_build(tmp_path, store):
    assert store.conformers("ZN").shape == (1, 1, 3)
    assert not store.conformers("ZN").any()
    assert store.component("ZN").charge.tolist() == [2]
    # MO2 has a quadruple metal-metal bond that RDKit ETKDGv3 cannot embed, so it falls back to CCD coords.
    assert store.conformer_source("MO2") in ("computed", "ccd")
    assert store.conformers("MO2").shape[1:] == (2, 3)

    (tmp_path / "components.cif").write_text(CIF)
    empty = build(tmp_path / "components.cif", tmp_path / "empty.npz", codes=[], progress=None)
    assert len(empty) == 0
    assert len(SharedStore.open(tmp_path / "empty.npz")) == 0


def test_multiprocessing_build_is_deterministic_and_shared_store_respects_env(tmp_path, monkeypatch, store):
    cif_path = tmp_path / "components.cif"
    cif_path.write_text(CIF)
    out = tmp_path / "ccd.npz"
    parallel = build(cif_path, out, workers=2, num_conformers=3, progress=None)
    np.testing.assert_array_equal(parallel.conformers("EOH"), store.conformers("EOH"))
    assert parallel.codes == store.codes

    monkeypatch.setenv("MUFOLD_CCD", str(out))
    s1 = shared_store()
    s2 = shared_store(str(out))
    s3 = shared_store(out)
    assert s1 is s2 is s3

    with pytest.raises(KeyError):
        store.component("XYZ")
    bad_npz = tmp_path / "bad_ver.npz"
    np.savez(bad_npz, meta=np.asarray(json.dumps({"format_version": 99})))
    with pytest.raises(ValueError, match="format"):
        SharedStore.open(bad_npz)
