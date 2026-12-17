import io

import numpy as np
import pytest
from biotite.structure import AtomArray, BondList, BondType
from biotite.structure.io import pdbx

from mufold.ccd import Component
from mufold.cif import cif_file, write_bcif, write_cif


def atoms() -> AtomArray:
    array = AtomArray(5)
    array.coord = np.arange(15, dtype=np.float32).reshape(5, 3)
    array.chain_id = np.array(["A", "A", "A", "A", "B"])
    array.res_id = np.array([1, 1, 2, 2, 1])
    array.res_name = np.array(["ALA", "ALA", "GLY", "GLY", "EDO"])
    array.atom_name = np.array(["N", "CA", "N", "CA", "C1"])
    array.element = np.array(["N", "C", "N", "C", "C"])
    array.hetero = np.array([False] * 4 + [True])
    for name, values in {
        "entity_id": np.array(["1", "1", "1", "1", "2"]),
        "mol_type": np.array(["protein"] * 4 + ["ligand"]),
        "b_factor": np.array([10.0, 20.0, 30.0, 40.0, 50.0]),
        "occupancy": np.ones(5),
    }.items():
        array.add_annotation(name, dtype=values.dtype)
        array.set_annotation(name, values)
    return array


def test_the_file_holds_the_shared_categories_and_the_atom_site():
    cif = cif_file(atoms(), name="x", standard={"ALA", "GLY"}, block_name="x_predicted")
    assert list(cif) == ["x_predicted"]
    block = cif["x_predicted"]
    assert block["entry"]["id"].as_item() == "x"
    chem_comp = block["chem_comp"]
    assert dict(zip(chem_comp["id"].as_array(), chem_comp["mon_nstd_flag"].as_array(), strict=True)) == {
        "ALA": "y",
        "EDO": "n",
        "GLY": "y",
    }
    assert block["entity"]["type"].as_array().tolist() == ["polymer", "non-polymer"]
    assert block["entity_poly_seq"]["mon_id"].as_array().tolist() == ["ALA", "GLY"]

    read = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(cif.serialize())), model=1, extra_fields=["b_factor"])
    np.testing.assert_allclose(read.coord, atoms().coord, atol=1e-3)
    np.testing.assert_allclose(read.b_factor, [10, 20, 30, 40, 50])
    assert read.res_name.tolist() == ["ALA", "ALA", "GLY", "GLY", "EDO"]


@pytest.mark.parametrize(
    ("write", "buffer_type", "file_type"),
    [(write_cif, io.StringIO, pdbx.CIFFile), (write_bcif, io.BytesIO, pdbx.BinaryCIFFile)],
    ids=["cif", "bcif"],
)
def test_write_to_an_open_stream(write, buffer_type, file_type):
    array = atoms()
    with buffer_type() as buffer:
        write(array, path=buffer)
        buffer.seek(0)
        file = file_type.read(buffer)

    assert file["structure"]["entry"]["id"].as_item() == "structure"
    np.testing.assert_array_equal(pdbx.get_structure(file, model=1).coord, array.coord)


def test_write_bcif_round_trips_coordinates_labels_and_bonds(tmp_path):
    array = atoms()
    array.coord += np.float32(0.1234567)
    array.set_annotation("label_asym_id", np.array(["X"] * 4 + ["Y"]))
    array.set_annotation("label_seq_id", np.array([3, 3, 4, 4, 0]))
    array.bonds = BondList(len(array), np.array([[3, 4, BondType.SINGLE]]))
    path = tmp_path / "prediction.bcif"

    write_bcif(array, path)

    bcif = pdbx.BinaryCIFFile.read(path)
    block = bcif["prediction"]
    assert block["entry"]["id"].as_item() == "prediction"
    mask = block["entity"]["pdbx_description"].mask
    assert mask is not None
    assert mask.array.tolist() == [pdbx.MaskValue.INAPPLICABLE] * 2
    assert block["entity_poly_seq"]["num"].as_array(int).tolist() == [3, 4]
    assert block["struct_asym"]["id"].as_array().tolist() == ["X", "Y"]
    assert block["atom_site"]["label_seq_id"].as_array(str).tolist() == ["3", "3", "4", "4", "."]
    assert block["struct_conn"]["ptnr2_label_asym_id"].as_item() == "Y"

    read = pdbx.get_structure(
        bcif, model=1, include_bonds=True, extra_fields=["b_factor", "occupancy"], use_author_fields=True
    )
    np.testing.assert_array_equal(read.coord, array.coord)
    np.testing.assert_array_equal(read.b_factor, array.b_factor)
    np.testing.assert_array_equal(read.occupancy, array.occupancy)
    np.testing.assert_array_equal(read.chain_id, array.chain_id)
    np.testing.assert_array_equal(read.res_id, array.res_id)
    assert read.bonds is not None
    assert [3, 4, BondType.SINGLE] in read.bonds.as_array().tolist()


@pytest.mark.parametrize("binary", [False, True])
def test_glycan_entity_distinguishes_monomers_from_chain_copies(binary):
    array = AtomArray(8)
    array.chain_id[:] = "A"
    array.set_annotation("label_asym_id", np.array(["G", "G", "H", "H", "I", "J", "K", "K"]))
    array.set_annotation("entity_id", np.array(["1", "1", "1", "1", "2", "2", "3", "3"]))
    array.set_annotation("mol_type", np.full(len(array), "ligand"))
    array.res_id = np.array([1, 2, 1, 2, 1, 1, 1, 2])
    array.res_name = np.array(["NAG", "NAG", "NAG", "NAG", "NAG", "NAG", "NAG", "EDO"])
    array.atom_name[:] = "C1"
    array.element[:] = "C"
    if binary:
        buffer = io.BytesIO()
        write_bcif(array, buffer)
        buffer.seek(0)
        block = pdbx.BinaryCIFFile.read(buffer).block
    else:
        block = cif_file(array, name="glycan").block
    assert block["entity"]["type"].as_array(str).tolist() == ["branched", "non-polymer", "non-polymer"]
    monomers = block["pdbx_entity_branch_list"]
    assert list(
        zip(
            monomers["entity_id"].as_array(str),
            monomers["num"].as_array(int),
            monomers["comp_id"].as_array(str),
            strict=True,
        )
    ) == [("1", 1, "NAG"), ("1", 2, "NAG")]


def test_polymer_export_preserves_d_peptide_and_hybrid_nucleotide_chemistry():
    array = atoms()
    array.chain_id = np.array(["A", "A", "A", "B", "B"])
    array.res_id = np.array([1, 2, 3, 1, 2])
    array.res_name = np.array(["DAL", "GLY", "DLE", "DA", "U"])
    array.set_annotation("entity_id", np.array(["1", "1", "1", "2", "2"]))
    array.set_annotation("mol_type", np.array(["protein"] * 3 + ["dna"] * 2))
    poly = cif_file(array, name="mixed").block["entity_poly"]
    assert dict(zip(poly["pdbx_strand_id"].as_array(str), poly["type"].as_array(str), strict=True)) == {
        "A": "polypeptide(D)",
        "B": "polydeoxyribonucleotide/polyribonucleotide hybrid",
    }


def test_custom_components_populate_chem_comp_metadata():
    comp = Component.from_smiles("CCO", code="LIG", seed=0)
    array = atoms()
    array.res_name = np.array(["ALA", "ALA", "GLY", "GLY", "LIG"])
    cif = cif_file(array, name="custom", components={"LIG": comp})
    chem_comp = cif["custom"]["chem_comp"]
    rows = {
        str(cid): {
            "type": str(t),
            "name": str(n),
            "formula": str(f),
            "weight": str(w),
            "nstd": str(s),
        }
        for cid, t, s, n, f, w in zip(
            chem_comp["id"].as_array(),
            chem_comp["type"].as_array(),
            chem_comp["mon_nstd_flag"].as_array(),
            chem_comp["name"].as_array(),
            chem_comp["formula"].as_array(),
            chem_comp["formula_weight"].as_array(),
            strict=True,
        )
    }
    assert rows["LIG"]["type"] == "non-polymer"
    assert rows["LIG"]["name"] == "CCO"
    assert rows["LIG"]["formula"] == "C2 H6 O"
    assert rows["LIG"]["nstd"] == "n"
    np.testing.assert_allclose(float(rows["LIG"]["weight"]), 46.069, atol=0.05)
