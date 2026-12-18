import numpy as np
import pytest
from rdkit import Chem

from mufold.ccd import Component, ConformerStore, components_from_cif, ideal_conformer_store, parse_components
from mufold.requests import Modification, collect_components

CIF = """data_AAA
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
C1 C 0 N 1.0 2.0 3.0 4.0 5.0 6.0
O1 O -1 Y 7.0 8.0 9.0 ? ? ?
H1 H 0 N ? ? ? ? ? ?
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
C1 O1
C1 H1
C1 ZZ
#
data_BBB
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


def test_ideal_store_prefers_ideal_coordinates_and_masks_atoms_with_none():
    store = ideal_conformer_store(parse_components(CIF))
    aaa = store.get("AAA")
    assert aaa is not None
    assert aaa["atom_name"].tolist() == ["C1", "O1", "H1"]
    assert aaa["coord"].tolist() == [[4, 5, 6], [7, 8, 9], [0, 0, 0]]
    assert aaa["mask"].tolist() == [True, True, False]
    assert aaa["leaving"].tolist() == [False, True, False]
    assert aaa["charge"].tolist() == [0, -1, 0]
    assert aaa["bonds"].tolist() == [[0, 1], [0, 2]]
    zn = store.get("BBB")
    assert zn is not None
    assert zn["element"].tolist() == ["ZN"]
    assert zn["bonds"].shape == (0, 2)


def test_store_from_components_inverts_get_and_survives_a_save_load(tmp_path):
    components = {
        "TWO": {
            "atom_name": np.array(["A", "B"]),
            "element": np.array(["C", "N"]),
            "charge": np.array([0, 1]),
            "coord": np.array([[0, 0, 0], [1, 2, 3]], np.float32),
            "leaving": np.array([False, True]),
            "bonds": np.array([[0, 1]]),
        },
        "ONE": {
            "atom_name": np.array(["ZN"]),
            "element": np.array(["ZN"]),
            "charge": np.array([2]),
            "coord": np.array([[4, 5, 6]], np.float32),
            "mask": np.array([False]),
            "leaving": np.array([False]),
            "bonds": np.zeros((0, 2), int),
        },
    }
    store = ConformerStore.from_components(components)
    store.save(tmp_path / "store.npz")
    for loaded in (store, ConformerStore.load(tmp_path / "store.npz")):
        assert len(loaded) == 2
        assert "ONE" in loaded
        assert "THREE" not in loaded
        assert loaded.offsets.tolist() == [0, 2, 3]
        for code, part in components.items():
            got = loaded.get(code)
            assert got is not None
            for key, value in part.items():
                np.testing.assert_array_equal(got[key], value, err_msg=f"{code}.{key}")
            assert got["coord"].dtype == np.float32
        two = loaded.get("TWO")
        assert two is not None
        assert two["mask"].all()


CIF_WITH_META = """data_X99
_chem_comp.id X99
_chem_comp.name 'custom ethanol'
_chem_comp.type non-polymer
_chem_comp.formula 'C2 H6 O'
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N 0.0 0.0 0.0
C2 C 0 N 1.5 0.0 0.0
O1 O 0 Y 2.0 1.2 0.0
H1 H 0 N -0.4 0.9 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 C2 SING
C2 O1 SING
C1 H1 SING
"""


def test_component_from_smiles_is_seeded_immutable_and_keeps_hydrogens():
    smiles = "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"
    first = Component.from_smiles(smiles, code="IBU", seed=7)
    again = Component.from_smiles(smiles, code="IBU", seed=7)
    other = Component.from_smiles(smiles, code="IBU", seed=8)

    assert first == again
    assert hash(first) == hash(again)
    assert first != other
    assert first.code == "IBU"
    assert first.formula == "C13 H18 O2"
    assert first.formula_weight() == pytest.approx(206.285, abs=0.05)
    assert (first.element == "H").sum() == 18

    heavy = first.without_hydrogens()
    assert len(heavy) == 15
    assert not np.isin(heavy.element, ("H", "D")).any()
    assert heavy.formula == "C13 O2"
    assert heavy.formula_weight() == pytest.approx(188.141, abs=0.05)
    assert heavy.atom_name.tolist() == first.atom_name[first.heavy_mask()].tolist()
    assert heavy.atom_name.tolist()[:3] == ["C1", "C2", "C3"]

    with pytest.raises(ValueError, match="read-only"):
        first.coord[0, 0] = 99.0

    rdmol = first.to_rdkit(conformer=True)
    assert rdmol.GetNumAtoms() == len(first)
    assert rdmol.GetNumConformers() == 1
    assert all(atom.HasProp("_CIPRank") for atom in rdmol.GetAtoms())
    assert all(atom.HasProp("name") and atom.HasProp("leaving_atom") for atom in rdmol.GetAtoms())


def test_component_from_smiles_handles_single_atom_ion_and_rejects_bad_inputs():
    ion = Component.from_smiles("[Zn+2]", code="ZN", seed=0)
    assert len(ion) == 1
    assert ion.element.tolist() == ["ZN"]
    assert ion.charge.tolist() == [2]
    assert ion.bonds.shape == (0, 2)
    np.testing.assert_allclose(ion.coord, [[0.0, 0.0, 0.0]])

    for bad in ("", "   ", "not-a-smiles"):
        with pytest.raises(ValueError, match="SMILES"):
            Component.from_smiles(bad)


def test_component_from_mol_preserves_existing_conformer_and_atom_names():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    comp = Component.from_smiles("CCO", code="ETH", seed=3)
    src = comp.to_rdkit(conformer=True)
    src.GetAtomWithIdx(0).SetProp("name", "CA")
    src.GetAtomWithIdx(1).SetProp("name", "CB")
    src.GetAtomWithIdx(2).SetProp("name", "OG")
    src.GetAtomWithIdx(2).SetProp("leaving_atom", "1")
    for idx in range(3, src.GetNumAtoms()):
        src.GetAtomWithIdx(idx).SetProp("name", f"H{idx}")

    rebuilt = Component.from_mol(src, code="ETH", seed=None)
    assert rebuilt.atom_name[:3].tolist() == ["CA", "CB", "OG"]
    assert rebuilt.leaving[:3].tolist() == [False, False, True]
    np.testing.assert_allclose(rebuilt.coord, comp.coord)

    with pytest.raises(ValueError, match="no conformer"):
        Component.from_mol(mol, code="ETH", seed=None)


def test_component_from_cif_reads_metadata_leaving_atoms_and_generates_missing_coords(tmp_path):
    comp = Component.from_cif(CIF_WITH_META)
    assert comp.code == "X99"
    assert comp.name == "custom ethanol"
    assert comp.formula == "C2 H6 O"
    assert comp.comp_type == "non-polymer"
    assert comp.leaving.tolist() == [False, False, True, False]
    assert comp.to_rdkit(conformer=True).GetNumAtoms() == 4

    path = tmp_path / "custom.cif"
    path.write_text(CIF)
    loaded = components_from_cif(path)
    assert set(loaded) == {"AAA", "BBB"}
    with pytest.raises(ValueError, match="pass code="):
        Component.from_cif(path)
    assert Component.from_cif(path, code="BBB").element.tolist() == ["ZN"]

    no_coords = """data_NOC
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N ? ? ?
C2 C 0 N ? ? ?
O1 O 0 N ? ? ?
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 C2 SING
C2 O1 SING
"""
    generated = Component.from_cif(no_coords, generate_conformer=True, seed=0)
    assert generated.mask.all()
    assert np.linalg.norm(generated.coord[1] - generated.coord[0]) > 1.0


def test_modification_and_collect_components_reject_code_conflicts():
    c1 = Component.from_smiles("CCO", code="LIG", seed=0)
    c2 = Component.from_smiles("CCC", code="LIG", seed=0)
    mod = Modification(1, c1)
    assert mod.code == "LIG"
    assert mod.component is c1

    class _Dummy:
        def __init__(self, comps=(), mods=()):
            self.custom_components = comps
            self.modifications = mods

    assert collect_components([_Dummy(comps=(c1,)), _Dummy(mods=(mod,))]) == {"LIG": c1}
    with pytest.raises(ValueError, match="conflicting custom components"):
        collect_components([_Dummy(comps=(c1,)), _Dummy(comps=(c2,))])


def test_deuterium_partial_hydrogens_nonzero_conf_id_and_stripped_names():
    partial = Chem.MolFromSmiles("[2H]CCO")
    comp = Component.from_mol(partial, code="DET", seed=0)
    assert len(comp) == 9
    assert comp.formula == "C2 H6 O"

    src = comp.to_rdkit(conformer=True)
    src.GetConformer().SetId(7)
    for i, atom in enumerate(src.GetAtoms()):
        atom.SetProp("name", f" A{i} ")
    rebuilt = Component.from_mol(src, code="DET", seed=None)
    assert rebuilt.atom_name[0] == "A0"
    assert rebuilt.to_rdkit().GetAtomWithIdx(0).GetProp("name") == "A0"

    chiral_cif = """data_DCH
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N 0.000 0.000 0.000
N1 N +1 N 1.470 0.000 0.000
O1 O 0 N -0.490 1.380 0.000
F1 F 0 N -0.490 -0.690 1.195
D1 D 0 N ? ? ?
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 N1 SING
N1 C1 SING
C1 C1 SING
C1 O1 SING
C1 F1 SING
C1 D1 SING
"""
    dch = Component.from_cif(chiral_cif, generate_conformer=False)
    assert dch.charge.tolist() == [0, 1, 0, 0, 0]
    assert len(dch.bonds) == 4
    assert dch.formula_weight() == pytest.approx(12.011 + 14.007 + 15.999 + 18.998 + 2.014, abs=0.05)
    rdmol = dch.to_rdkit(conformer=True)
    deut = rdmol.GetAtomWithIdx(4)
    assert deut.GetAtomicNum() == 1
    assert deut.GetIsotope() == 2
    assert rdmol.GetAtomWithIdx(0).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED


def test_component_validation_rejects_bad_arrays_and_negative_seed():
    base = {
        "code": "BAD",
        "atom_name": np.array(["C1", "C2"]),
        "element": np.array(["C", "C"]),
        "charge": np.array([0, 0]),
        "coord": np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], np.float32),
        "mask": np.array([True, True]),
        "leaving": np.array([False, False]),
        "bonds": np.array([[0, 1]], np.int32),
    }
    with pytest.raises(ValueError, match="finite"):
        Component(**(base | {"coord": np.array([[np.nan, 0.0, 0.0], [1.5, 0.0, 0.0]], np.float32)}))
    with pytest.raises(ValueError, match="non-empty and unique"):
        Component(**(base | {"atom_name": np.array(["  ", "C2"])}))
    with pytest.raises(ValueError, match="element symbols"):
        Component(**(base | {"element": np.array(["", "C"])}))
    with pytest.raises(ValueError, match="self-loop"):
        Component(**(base | {"bonds": np.array([[0, 0]], np.int32)}))
    with pytest.raises(ValueError, match="shape"):
        Component(**(base | {"bonds": np.zeros((2, 3), np.int32)}))
    with pytest.raises(ValueError, match="non-negative"):
        Component.from_smiles("CCO", seed=-1)


def test_parse_components_handles_cif_quotes_multiline_and_gzip(tmp_path):
    import gzip

    from mufold.ccd import read_components

    tricky = (
        "# leading comment\r\n"
        "data_QT1\r\n"
        "_CHEM_COMP.ID QT1\r\n"
        "_chem_comp.name\r\n"
        ";2'-deoxy\r\n"
        ";still-in-text\r\n"
        "line two\r\n"
        "; # comment after closing semicolon\r\n"
        "_chem_comp.pdbx_synonyms 'loop_'\r\n"
        '_chem_comp.type "non-polymer #1" # inline comment\r\n'
        '_chem_comp_atom.atom_id "O3\'"\r\n'
        "_chem_comp_atom.type_symbol O\r\n"
        "_chem_comp_atom.charge -1\r\n"
        "_chem_comp_atom.pdbx_leaving_atom_flag Y\r\n"
        "_chem_comp_atom.pdbx_model_cartn_x_ideal 1.0\r\n"
        "_chem_comp_atom.pdbx_model_Cartn_y_ideal 2.0\r\n"
        "_chem_comp_atom.pdbx_model_Cartn_z_ideal 3.0\r\n"
        "loop_\r\n"
        "_pdbx_chem_comp_descriptor.type\r\n"
        "_pdbx_chem_comp_descriptor.descriptor\r\n"
        "SMILES C#N\r\n"
        "data_QT2\r\n"
        "loop_\r\n"
        "_chem_comp_atom.atom_id\r\n"
        "_chem_comp_atom.type_symbol\r\n"
        "'O3'' O\r\n"
        '"C1\'" C\r\n'
        "loop_\r\n"
        "_chem_comp_bond.atom_id_1\r\n"
        "_chem_comp_bond.atom_id_2\r\n"
        "_chem_comp_bond.value_order\r\n"
        "_chem_comp_bond.pdbx_aromatic_flag\r\n"
        "'O3'' \"C1'\" DOUB Y\r\n"
    )
    gz = tmp_path / "tricky.cif.GZ"
    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        fh.write(tricky)

    for records in (parse_components(tricky), read_components(gz)):
        assert set(records) == {"QT1", "QT2"}
        qt1 = records["QT1"]
        assert qt1.name == "2'-deoxy\n;still-in-text\nline two"
        assert qt1.synonyms == "loop_"
        assert qt1.comp_type == "non-polymer #1"
        assert qt1.atom_name.tolist() == ["O3'"]
        assert qt1.element.tolist() == ["O"]
        assert qt1.charge.tolist() == [-1]
        assert qt1.leaving.tolist() == [True]
        np.testing.assert_allclose(qt1.ideal, [[1.0, 2.0, 3.0]])

        qt2 = records["QT2"]
        assert qt2.atom_name.tolist() == ["O3'", "C1'"]
        assert qt2.bonds == (("O3'", "C1'"),)
        assert qt2.bond_orders == ("DOUB",)
        assert qt2.bond_aromatic == (True,)
