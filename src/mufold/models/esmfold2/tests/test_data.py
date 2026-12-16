import numpy as np
import pytest

from mufold import DNA, RNA, Assembly, Bond, Ligand, Modification, Protein
from mufold.ccd import ConformerStore
from mufold.models.esmfold2.data import chains_for_job, features_for_job
from mufold.models.esmfold2.data.ccd import Ccd

LIG = [
    ("C1", "C", 0, (0.0, 0.0, 0.0), False),
    ("C2", "C", 0, (1.5, 0.0, 0.0), False),
    ("O1", "O", -1, (2.0, 1.2, 0.0), True),
    ("N1", "N", 0, (-1.4, 0.3, 0.2), False),
]
COMPONENTS = {
    "LIG": (LIG, [(0, 1), (1, 2)]),
    "MOD": (
        [
            ("N", "N", 0, (0.0, 0.0, 0.0), False),
            ("CA", "C", 0, (1.4, 0.0, 0.0), False),
            ("C", "C", 0, (2.0, 1.3, 0.0), False),
            ("O", "O", 0, (1.4, 2.3, 0.0), False),
            ("OXT", "O", 0, (3.3, 1.4, 0.0), True),
        ],
        [(0, 1), (1, 2), (2, 3), (2, 4)],
    ),
}


def make_store(components: dict) -> ConformerStore:
    parts = {}
    for code, (atoms, bonds) in sorted(components.items()):
        names, elements, charges, coords, leaving = zip(*atoms, strict=True)
        parts[code] = {
            "atom_name": np.array(names),
            "element": np.array(elements),
            "charge": np.array(charges),
            "coord": np.array(coords, np.float32),
            "leaving": np.array(leaving),
            "bonds": np.array(bonds),
        }
    return ConformerStore.from_components(parts)


@pytest.fixture(scope="module")
def ccd() -> Ccd:
    return Ccd(make_store(COMPONENTS))


def test_entity_ids_are_chemical_identity_and_sym_ids_count_copies():
    job = Assembly(
        [
            Protein("AAA", ids="A"),
            Protein("AAA", ids=["B", "C"]),
            Protein("AAA", modifications=[Modification(2, "SEP")], ids="D"),
            DNA("AAA", ids="E"),
            Ligand(ccd="ATP", ids="F"),
            Ligand(ccd=["ATP"], ids="G"),
            Ligand(ccd=["ATP", "ATP"], ids="H"),
            Protein("AAA", ids="I"),
            Protein("AAA", ids="J", unpaired_msa=">q\nAAA"),
        ],
        name="x",
    )
    chains = chains_for_job(job)
    assert [c.chain_id for c in chains] == list("ABCDEFGHIJ")
    assert [c.entity_id for c in chains] == [0, 0, 0, 1, 2, 3, 3, 4, 0, 0]
    assert [c.copy_index for c in chains] == [0, 1, 2, 0, 0, 0, 1, 0, 3, 4]
    assert [c.entry_index for c in chains] == [0, 1, 1, 2, 3, 4, 5, 6, 7, 8]


def test_chain_breaks_use_only_the_first_id_of_a_multi_id_entry():
    chains = chains_for_job(Assembly([Protein("AA:GG", ids=["P", "Q"])], name="x"))
    assert [c.chain_id for c in chains] == ["P_0", "P_1"]


def test_chain_breaks_without_ids_get_automatic_ones():
    chains = chains_for_job(Assembly([Protein("AA:GG:AA")], name="x"))
    assert [c.chain_id for c in chains] == ["A", "B", "C"]
    assert [c.residues[0] for c in chains] == ["ALA", "ALA", "GLY"]


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda: chains_for_job(Assembly([Protein("AA:GG", ids="A"), Protein("CC:TT", ids="B")], name="x")),
            "at most one",
        ),
        (lambda: chains_for_job(Assembly([Protein("AA::GG", ids="A")], name="x")), "empty chain"),
        (lambda: chains_for_job(Assembly([Protein("AA:GG", copies=2)], name="x")), "copies"),
    ],
)
def test_chain_break_input_the_reference_mishandles_is_refused(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_unknown_ligand_code_is_an_error(ccd):
    with pytest.raises(ValueError, match="CCD component 'NOPE' not found"):
        features_for_job(Assembly([Ligand(ccd="NOPE", ids="A")], name="x"), ccd=ccd)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda ccd: features_for_job(
                Assembly(
                    [Protein("AA", ids="A"), Ligand(ccd="LIG", ids="B")],
                    [Bond(("A", 9, "N"), ("B", 1, "C1"))],
                    name="x",
                ),
                ccd=ccd,
            ),
            "residue 9 does not exist in chain 'A'. Chain 'A' has 2 residues",
        ),
        (
            lambda ccd: features_for_job(
                Assembly(
                    [Protein("AA", ids="A"), Ligand(ccd="LIG", ids="B")],
                    [Bond(("A", 1, "N"), ("B", 1, "O1"))],
                    name="x",
                ),
                ccd=ccd,
            ),
            "no atom 'O1'",
        ),
    ],
)
def test_bad_covalent_bonds_raise_rather_than_fold_unbonded(ccd, build, message):
    with pytest.raises(ValueError, match=message):
        build(ccd)


def test_standard_residues_without_ccd_conformers_get_zero_positions(ccd):
    got = features_for_job(Assembly([Protein("A", ids="A")], name="x"), ccd=ccd)
    assert got.n_atom == 5
    assert not got.features["ref_pos"].any()


def test_peptide_bonds_to_a_modified_residue_without_the_backbone_atom_attach_to_its_first_token(ccd):
    job = Assembly([Protein("AAA", ids="A", modifications=[Modification(2, "LIG")])], name="x")
    bonds = features_for_job(job, ccd=ccd).features["token_bonds"][..., 0]
    edges = {(i, j) for i, j in np.argwhere(bonds).tolist() if i < j}
    assert edges == {(0, 1), (1, 2), (1, 4)}


def test_atom_array_carries_what_the_cif_writer_needs(ccd):
    job = Assembly(
        [Protein("AG", ids="A"), DNA("AC", ids="B"), Ligand(ccd="LIG", ids="L")],
        name="x",
    )
    got = features_for_job(job, ccd=ccd)
    atoms = got.atom_array
    assert len(atoms) == got.n_atom
    assert atoms.chain_id[0] == "A"
    assert set(atoms.get_annotation("mol_type")) == {"protein", "dna", "ligand"}
    assert atoms.res_id[atoms.chain_id == "A"].tolist() == [1] * 5 + [2] * 4
    assert set(atoms.entity_id) == {"1", "2", "3"}
    assert atoms.hetero.tolist() == [m == "ligand" for m in atoms.get_annotation("mol_type")]
    assert not atoms.coord.any()


def test_atom_array_bonds_are_ccd_bonds_backbone_links_and_covalent_bonds(ccd):
    job = Assembly(
        [
            Protein("AM", ids="A", modifications=[Modification(2, "MOD")]),
            Ligand(ccd="LIG", ids="B"),
            DNA("AC", ids="C"),
            RNA("GU", ids="D"),
        ],
        [Bond(("A", 2, "O"), ("B", 1, "C1"))],
        name="x",
    )
    got = features_for_job(job, ccd=ccd)
    atoms = got.atom_array
    assert atoms.bonds is not None
    pairs = {tuple(sorted(p)) for p in atoms.bonds.as_array()[:, :2].tolist()}

    def index(chain, residue, name):
        return int(np.flatnonzero((atoms.chain_id == chain) & (atoms.res_id == residue) & (atoms.atom_name == name))[0])

    assert tuple(sorted((index("A", 1, "C"), index("A", 2, "N")))) in pairs
    assert tuple(sorted((index("A", 2, "CA"), index("A", 2, "C")))) in pairs
    assert tuple(sorted((index("A", 2, "O"), index("B", 1, "C1")))) in pairs
    assert tuple(sorted((index("B", 1, "C1"), index("B", 1, "C2")))) in pairs
    assert tuple(sorted((index("A", 1, "N"), index("A", 1, "C")))) not in pairs
    for chain in "CD":
        assert tuple(sorted((index(chain, 1, "O3'"), index(chain, 2, "P")))) in pairs


def test_unknown_nucleotides_are_named_by_their_ccd_component_in_the_atom_array(ccd):
    got = features_for_job(Assembly([DNA("X", ids="A"), RNA("N", ids="B")], name="x"), ccd=ccd)
    assert set(got.atom_array.res_name[got.atom_array.chain_id == "A"]) == {"DN"}
    assert set(got.atom_array.res_name[got.atom_array.chain_id == "B"]) == {"N"}
    assert got.features["res_type"].tolist() == [32, 27]


def _molecule(conformer_names: tuple[str, ...], *, name_for: dict[int, str] | None = None):
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Cl"))
    names = {0: "C2", 1: "C1", 2: "O", 3: "CL", **(name_for or {})}
    for atom in mol.GetAtoms():
        atom.SetProp("name", names.get(atom.GetIdx(), f"H{atom.GetIdx()}"))
        atom.SetBoolProp("leaving_atom", atom.GetIdx() == 3)
    for k, label in enumerate(conformer_names):
        conformer = Chem.Conformer(mol.GetNumAtoms())
        conformer.SetProp("name", label)
        for i in range(mol.GetNumAtoms()):
            conformer.SetAtomPosition(i, (float(i), float(k), 0.5))
        mol.AddConformer(conformer, assignId=True)
    return mol


@pytest.mark.parametrize(
    ("labels", "row"),
    [
        (("Ideal", "Model", "Computed"), 2),
        (("Model", "Ideal"), 1),
        (("Model", "Other"), 0),
    ],
)
def test_converter_picks_the_computed_conformer_then_ideal_then_first(labels, row):
    pytest.importorskip("rdkit")
    from mufold.models.esmfold2.convert.conformers import component_arrays

    arrays = component_arrays(_molecule(labels))
    assert arrays is not None
    assert arrays["atom_name"].tolist() == ["C2", "C1", "O", "CL"]
    np.testing.assert_array_equal(arrays["coord"][:, 1], [row] * 4)
    np.testing.assert_array_equal(arrays["coord"][:, 0], [0, 1, 2, 3])
    assert arrays["coord"].dtype == np.float32


def test_converter_reads_leaving_flags_bonds_elements_and_skips_nameless_atoms():
    pytest.importorskip("rdkit")
    from mufold.models.esmfold2.convert.conformers import component_arrays

    arrays = component_arrays(_molecule(("Ideal",)))
    assert arrays is not None
    assert arrays["leaving"].tolist() == [False, False, False, True]
    assert arrays["element"].tolist() == ["C", "C", "O", "CL"]
    assert arrays["charge"].tolist() == [0, 0, 0, 0]
    assert sorted(map(sorted, arrays["bonds"].tolist())) == [[0, 1], [1, 2], [1, 3]]

    nameless = component_arrays(_molecule(("Ideal",), name_for={2: ""}))
    assert nameless is not None
    assert nameless["atom_name"].tolist() == ["C2", "C1", "CL"]
    assert sorted(map(sorted, nameless["bonds"].tolist())) == [[0, 1], [1, 2]]

    from rdkit import Chem

    assert component_arrays(Chem.AddHs(Chem.MolFromSmiles("CC"))) is None


def test_all_gap_paired_rows_are_skipped_without_shifting_pairing_keys():
    from mufold.models.esmfold2.data import constants as const
    from mufold.models.esmfold2.data.msa import entry_alignment

    protein_a = Protein(
        sequence="ACDE",
        ids="A",
        paired_msa=">q\nACDE\n>p1\nAAAA\n>p2\n----\n>p3\nCCCC\n",
        unpaired_msa=">q\nACDE\n>u1\nDDDD\n",
    )
    protein_b = Protein(
        sequence="KLMN",
        ids="B",
        paired_msa=">q\nKLMN\n>p1\nKKKK\n>p2\nLLLL\n>p3\nMMMM\n",
        unpaired_msa=">q\nKLMN\n",
    )
    a_align = entry_alignment(protein_a)
    assert a_align is not None
    assert a_align.taxonomy.tolist() == [-1, 1, 3, -1]
    f = features_for_job(Assembly([protein_a, protein_b], name="x")).features
    msa = f["msa"]
    a_cols, b_cols = f["asym_id"] == 0, f["asym_id"] == 1
    assert msa.shape[0] == 4
    # Row 1 (key=1): AAAA/KKKK; Row 2 (key=3): CCCC/MMMM; Row 3: unpaired A (DDDD) backfilled with unmatched B (LLLL).
    ala, cys, asp = (const.PROTEIN_RESIDUE_TO_RES_TYPE[r] for r in ("ALA", "CYS", "ASP"))
    lys, leu, met = (const.PROTEIN_RESIDUE_TO_RES_TYPE[r] for r in ("LYS", "LEU", "MET"))
    assert (msa[1, a_cols] == ala).all()
    assert (msa[1, b_cols] == lys).all()
    assert (msa[2, a_cols] == cys).all()
    assert (msa[2, b_cols] == met).all()
    assert (msa[3, a_cols] == asp).all()
    assert (msa[3, b_cols] == leu).all()
    assert f["msa_attention_mask"].all()
