import io

import numpy as np
import pytest

from mufold.atom_array import (
    Atom,
    AtomArray,
    AtomArrayStack,
    BondList,
    BondType,
    array,
    connect_via_residue_names,
    filter_polymer,
    mse_to_met,
    to_rdkit_mol,
)
from mufold.cif import read_cif
from mufold.models.alphafold2.data.templates import _align_semiglobal
from mufold.pdb import read_pdb, write_pdb


def test_edge_cases():
    # filter_polymer breaks across non-polymers (HOH) and never marks HOH True.
    bridged = array(
        [
            Atom([0, 0, 0], chain_id="A", res_id=1, res_name="ALA", atom_name="CA", element="C"),
            Atom([3, 0, 0], chain_id="A", res_id=2, res_name="HOH", atom_name="O", element="O", hetero=True),
            Atom([6, 0, 0], chain_id="A", res_id=3, res_name="GLY", atom_name="CA", element="C"),
        ]
    )
    assert not filter_polymer(bridged, min_size=2, pol_type="peptide").any()

    # connect_via_residue_names ignores decreasing res_id.
    reset = array(
        [
            Atom([0, 0, 0], chain_id="A", res_id=100, res_name="ALA", atom_name="C", element="C"),
            Atom([1.3, 0, 0], chain_id="A", res_id=1, res_name="GLY", atom_name="N", element="N"),
        ]
    )
    assert connect_via_residue_names(reset).get_bond_count() == 0

    # 2D stack slice remaps bonds; scalar atom index raises instead of corrupting shape.
    stack = AtomArrayStack(2, 4)
    stack.coord = np.zeros((2, 4, 3), dtype=np.float32)
    stack.bonds = BondList(4, np.array([[0, 1, BondType.SINGLE], [1, 2, BondType.SINGLE]]))
    sub = stack[:, :2]
    assert isinstance(sub, AtomArrayStack)
    assert sub.bonds is not None
    assert sub.bonds.get_bond_count() == 1
    with pytest.raises(IndexError):
        _ = stack[:, 0]

    # to_rdkit_mol handles D and T isotopes cleanly.
    iso = array(
        [
            Atom([0, 0, 0], res_name="TST", atom_name="D1", element="D"),
            Atom([0.74, 0, 0], res_name="TST", atom_name="T1", element="T"),
        ]
    )
    iso.bonds = connect_via_residue_names(iso, custom_bond_dict={"TST": {("D1", "T1"): int(BondType.SINGLE)}})
    assert [a.GetIsotope() for a in to_rdkit_mol(iso).GetAtoms()] == [2, 3]

    # Semi-global alignment returns empty alignment (score 0) when all non-empty alignments score < 0.
    assert _align_semiglobal("WWWWW", "DDDDD") == []


def test_mse_to_met_changes_only_selenomethionine_and_not_the_input():
    atoms = array(
        [
            Atom([0, 0, 0], res_id=1, res_name="MSE", atom_name="SE", element="SE", hetero=True),
            Atom([3, 0, 0], res_id=2, res_name="SEP", atom_name="P", element="P", hetero=True),
        ]
    )
    met = mse_to_met(atoms)
    assert met.res_name.tolist() == ["MET", "SEP"]
    assert met.atom_name.tolist() == ["SD", "P"]
    assert met.element.tolist() == ["S", "P"]
    assert met.hetero.tolist() == [False, True]
    assert atoms.res_name[0] == "MSE"
    assert atoms.hetero[0]


def test_pdb_altloc_and_blank_element_inference():
    pdb_alt = (
        "ATOM      1  N  AALA A   1       1.000   0.000   0.000  0.30 10.00           N  \n"
        "ATOM      2  N  BALA A   1       2.000   0.000   0.000  0.70 10.00           N  \n"
        "ATOM      3  CA  ALA A   1       3.000   0.000   0.000  0.60 10.00           C  \n"
        "ATOM      4  CA BALA A   1       4.000   0.000   0.000  0.40 10.00           C  \n"
        "HETATM    5 FE   HEM B   1       5.000   0.000   0.000  1.00 10.00              \n"
        "END\n"
    )
    occ = read_pdb(io.StringIO(pdb_alt), altloc="occupancy")
    assert isinstance(occ, AtomArray)
    assert len(occ) == 3
    assert occ.coord[0, 0] == pytest.approx(2.0)
    assert occ.coord[1, 0] == pytest.approx(3.0)
    assert occ.element[2] == "FE"
    assert read_pdb(io.StringIO(pdb_alt), altloc="first").coord[0, 0] == pytest.approx(1.0)
    assert len(read_pdb(io.StringIO(pdb_alt), altloc="all")) == 5

    for field, value in (("chain_id", "AA"), ("res_name", "A1LU6")):
        wide = occ.copy()
        wide.set_annotation(field, np.array([value] * len(wide)))
        with pytest.raises(ValueError, match=value):
            write_pdb(wide, io.StringIO())


def test_cif_struct_conn_filters_noncovalent_symmetry_and_disordered_waters():
    cif_conn = (
        "data_T\nloop_\n"
        + "\n".join(
            f"_atom_site.{c}"
            for c in (
                "group_PDB",
                "id",
                "type_symbol",
                "label_atom_id",
                "label_alt_id",
                "label_comp_id",
                "label_asym_id",
                "label_seq_id",
                "pdbx_PDB_ins_code",
                "Cartn_x",
                "Cartn_y",
                "Cartn_z",
                "occupancy",
                "auth_seq_id",
                "auth_comp_id",
                "auth_asym_id",
                "auth_atom_id",
                "pdbx_PDB_model_num",
            )
        )
        + "\n"
        "ATOM 1 SG SG . CYS A 1 ? 0 0 0 1.0 1 CYS A SG 2\n"
        "ATOM 2 SG SG . CYS B 1 ? 2 0 0 1.0 1 CYS B SG 2\n"
        "HETATM 3 O O A HOH C . ? 5 0 0 0.4 101 HOH C O 2\n"
        "HETATM 4 O O B HOH C . ? 5.5 0 0 0.6 101 HOH C O 2\n"
        "HETATM 5 O O A HOH C . ? 8 0 0 0.7 102 HOH C O 2\n"
        "HETATM 6 O O B HOH C . ? 8.5 0 0 0.3 102 HOH C O 2\n"
        "loop_\n"
        + "\n".join(
            f"_struct_conn.{c}"
            for c in (
                "id",
                "conn_type_id",
                "ptnr1_label_asym_id",
                "ptnr1_label_comp_id",
                "ptnr1_label_seq_id",
                "ptnr1_label_atom_id",
                "ptnr1_symmetry",
                "ptnr2_label_asym_id",
                "ptnr2_label_comp_id",
                "ptnr2_label_seq_id",
                "ptnr2_label_atom_id",
                "ptnr2_symmetry",
                "pdbx_value_order",
            )
        )
        + "\n"
        "1 disulf A CYS 1 SG 1_555 B CYS 1 SG 1_555 ?\n"
        "2 hydrog A CYS 1 SG 1_555 C HOH . O 1_555 ?\n"
        "3 covale A CYS 1 SG 1_555 B CYS 1 SG 2_555 sing\n"
    )
    parsed = read_cif(io.StringIO(cif_conn), model=1, altloc="occupancy", use_author_fields=False, include_bonds=True)
    assert isinstance(parsed, AtomArray)
    assert len(parsed) == 4
    assert parsed.res_id[2:].tolist() == [1, 2]
    assert parsed.coord[2, 0] == pytest.approx(5.5)
    assert parsed.coord[3, 0] == pytest.approx(8.0)
    assert parsed.bonds is not None
    assert parsed.bonds.as_array().tolist() == [[0, 1, int(BondType.SINGLE)]]
