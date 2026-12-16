import gzip
from pathlib import Path

import numpy as np
import pytest
from biotite.structure import Atom, AtomArray
from biotite.structure.io import pdb as pdb_io
from biotite.structure.io import pdbx

from mufold import (
    DNA,
    RNA,
    Assembly,
    Bond,
    Component,
    Ligand,
    Modification,
    Protein,
    Template,
    fetch_msas,
)
from mufold.job import has_chain_break, resolved_chain_ids
from mufold.models.alphafold2.data.multimer import build_features as af2_build_features
from mufold.models.alphafold2.data.multimer import chains_from_job as af2_chains_from_job
from mufold.models.boltz2.data.features import features_for_job as boltz2_features
from mufold.models.esmfold2.data import features_for_job as esmfold2_features
from mufold.models.mol1.data import features_for_job as mol1_features
from mufold.models.opendde.data import features_for_job as opendde_features
from mufold.models.promera.data import features_for_job as promera_features
from mufold.models.protenix2.data import features_for_job as protenix_features
from mufold.msa import has_pairing_keys, pairing_key
from mufold.msa_server import ChainAlignments

_PROT_A = "ACDEFGH"
_PROT_B = "IKLMNPQ"
_AA_THREE = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
    "M": "MET",
    "N": "ASN",
    "P": "PRO",
    "Q": "GLN",
}


def _backbone_template_atoms(sequence: str, chain_id: str = "T") -> AtomArray:
    atoms: list[Atom] = []
    for idx, letter in enumerate(sequence, start=1):
        res_name = _AA_THREE[letter]
        x = float(idx) * 3.8
        for aname, el, dx, dy in (
            ("N", "N", -1.2, 0.4),
            ("CA", "C", 0.0, 0.0),
            ("C", "C", 1.3, 0.5),
            ("O", "O", 1.8, 1.6),
        ):
            atoms.append(
                Atom([x + dx, dy, 0.0], chain_id=chain_id, res_id=idx, res_name=res_name, atom_name=aname, element=el)
            )
        if letter != "G":
            atoms.append(
                Atom([x, -1.2, 0.8], chain_id=chain_id, res_id=idx, res_name=res_name, atom_name="CB", element="C")
            )
    arr = AtomArray(len(atoms))
    for i, atom in enumerate(atoms):
        arr[i] = atom
    return arr


def test_job_chain_ids_normalization_and_validation():
    job = Assembly(
        [
            Protein(_PROT_A, ids="P"),
            Protein(_PROT_B, copies=2),
            DNA("ACGT"),
            RNA("ACGU"),
            Ligand("CCD_NAG_BMA"),
            Ligand(smiles="CCO", seed=3),
        ],
        name="mix",
        bonds=[Bond(("P", 2, "SG"), ("A", 1, "CB"))],
    )
    assert resolved_chain_ids(job) == [("P",), ("A", "B"), ("C",), ("D",), ("E",), ("F",)]
    assert job.components[4].ccd_codes == ("NAG", "BMA")
    assert job.components[4].residues == ("NAG", "BMA")
    assert Ligand(("CCD_NAG_BMA",)).ccd_codes == ("NAG", "BMA")
    assert job.components[5].ccd_codes == ()
    assert not has_chain_break(job.components[0])
    assert has_chain_break(Protein("ACDE:FGHI"))

    with pytest.raises(ValueError, match="at least one component"):
        Assembly([], name="empty")
    with pytest.raises(TypeError, match="Protein, DNA, RNA, or Ligand"):
        Assembly(["not_an_entry"], name="bad")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="A3M text"):
        Protein(_PROT_A, unpaired_msa=Path("a.a3m"))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="A3M text"):
        RNA("ACGU", unpaired_msa=Path("r.a3m"))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="Modification objects"):
        Protein(_PROT_A, modifications=[(1, "SEP")])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="duplicate modification"):
        Protein(_PROT_A, modifications=[Modification(1, "SEP"), Modification(1, "TPO")])
    with pytest.raises(ValueError, match="unknown chain"):
        Assembly([Protein(_PROT_A, ids="A")], name="bad_bond", bonds=[Bond(("A", 1, "CA"), ("Z", 1, "CA"))])
    with pytest.raises(ValueError, match="chainbreaks"):
        Assembly([Protein("ACD:EFG", ids="A")], name="cb_bond", bonds=[Bond(("A", 1, "CA"), ("A", 2, "CA"))])
    assert Ligand(smiles="c1cc[nH:1]c1").smiles == "c1cc[nH]c1"
    with pytest.raises(ValueError, match="more than one atom"):
        Ligand(smiles="[CH3:1][CH2:1]O")
    cys = Protein("GCG", ids="A")
    with pytest.raises(ValueError, match="not a SMILES ligand"):
        Assembly([cys, Ligand("ATP", ids="L")], name="map_ccd", bonds=[Bond(("A", 2, "SG"), ("L", 1, 1))])
    with pytest.raises(ValueError, match="has atom map 2"):
        Assembly(
            [cys, Ligand(smiles="[CH3:1]CO", ids="L")], name="map_missing", bonds=[Bond(("A", 2, "SG"), ("L", 1, 2))]
        )
    with pytest.raises(ValueError, match="exactly one"):
        Ligand()
    with pytest.raises(ValueError, match="exactly one"):
        Ligand("ATP", smiles="CCO")
    with pytest.raises(ValueError, match="invalid ligand CCD"):
        Ligand("C1=CC=CC=C1")


def test_template_from_file_supports_pdb_cif_bcif_and_gzip(tmp_path: Path):
    atoms = _backbone_template_atoms(_PROT_A, chain_id="T")

    pdb_path = tmp_path / "tmpl.pdb"
    pdb_file = pdb_io.PDBFile()
    pdb_file.set_structure(atoms)
    pdb_file.write(pdb_path)

    cif_path = tmp_path / "tmpl.cif"
    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, atoms)
    cif_file.write(cif_path)

    cif_gz_path = tmp_path / "tmpl.cif.gz"
    with gzip.open(cif_gz_path, "wt") as handle:
        handle.write(str(cif_file))

    mmcif_gz_path = tmp_path / "tmpl.mmcif.gz"
    with gzip.open(mmcif_gz_path, "wt") as handle:
        handle.write(str(cif_file))

    bcif_path = tmp_path / "tmpl.bcif"
    bcif_file = pdbx.BinaryCIFFile()
    pdbx.set_structure(bcif_file, atoms)
    bcif_file.write(bcif_path)

    bcif_gz_path = tmp_path / "tmpl.bcif.gz"
    with gzip.open(bcif_gz_path, "wb") as handle:
        handle.write(bcif_path.read_bytes())

    for path in (pdb_path, cif_path, cif_gz_path, mmcif_gz_path, bcif_path, bcif_gz_path):
        tmpl = Template.from_file(path, "T")
        assert tmpl.chain_id == "T"
        assert tmpl.name == "tmpl"
        assert len(tmpl.atoms) == len(atoms)
        np.testing.assert_allclose(tmpl.atoms.coord, atoms.coord, atol=1e-3)

    for path, fmt in (
        (pdb_path, "pdb"),
        (cif_path, "cif"),
        (cif_path, "mmcif"),
        (cif_gz_path, "cif.gz"),
        (cif_gz_path, "cif"),
        (mmcif_gz_path, "mmcif.gz"),
        (bcif_path, "bcif"),
        (bcif_gz_path, "bcif.gz"),
        (bcif_gz_path, "bcif"),
    ):
        tmpl = Template.from_bytes(path.read_bytes(), "T", fmt, name="mem")
        assert tmpl.chain_id == "T"
        assert tmpl.name == "mem"
        assert len(tmpl.atoms) == len(atoms)
        np.testing.assert_allclose(tmpl.atoms.coord, atoms.coord, atol=1e-3)

    with pytest.raises(ValueError, match="unsupported template format"):
        Template.from_bytes(b"hello", "T", "xyz")  # ty: ignore[invalid-argument-type]

    mapped = Template(atoms, "T", residue_map={1: 0, 2: 1})
    assert mapped.residue_map is not None
    with pytest.raises(TypeError):
        mapped.residue_map[3] = 2  # ty: ignore[invalid-assignment]

    with pytest.raises(ValueError, match="threshold"):
        Template(atoms, "T", force=True)
    for bad in (0.0, -1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="positive finite"):
            Template(atoms, "T", threshold=bad)
    with pytest.raises(ValueError, match="outside the query"):
        Protein("ACD", templates=[Template(atoms, "T")])


def test_fetch_msas_fills_missing_proteins_preserves_explicit_empty_and_refuses_breaks(monkeypatch):
    calls: list[list[str]] = []

    def fake_fetch(seqs, *, pairing=True, **_kwargs):
        calls.append(list(seqs))
        return {
            seq: ChainAlignments(
                unpaired=f">query\n{seq}\n>hit\n{seq}\n",
                paired=f">query\n{seq}\n>UniRef100_X_1/\n{seq}\n" if pairing and len(set(seqs)) > 1 else None,
            )
            for seq in set(seqs)
        }

    monkeypatch.setattr("mufold.msa_server.fetch_alignments", fake_fetch)

    job = Assembly(
        [
            Protein(_PROT_A, ids="A"),
            Protein(_PROT_B, ids="B", unpaired_msa=""),
            Protein("MKTAYIA", ids="C"),
            Ligand("ATP", ids="L"),
        ],
        name="fetch",
    )
    filled = fetch_msas(job)
    assert calls == [[_PROT_A, "MKTAYIA"]]
    assert filled.components[0].unpaired_msa is not None
    assert filled.components[0].paired_msa is not None
    assert filled.components[1].unpaired_msa == ""
    assert filled.components[1].paired_msa is None
    assert filled.components[2].unpaired_msa is not None

    assert fetch_msas(filled) is filled
    assert len(calls) == 1

    with pytest.raises(ValueError, match="chain breaks"):
        fetch_msas(Assembly([Protein("ACDE:FGHI")], name="broken"))


def test_pairing_key_recognizes_all_standard_header_formats():
    assert pairing_key("UniRef100_A0A1_42/\tdesc") == "42"
    assert pairing_key("UniRef100_A0A1_HUMAN/1-10") == "HUMAN"
    assert pairing_key("UniRef100_P12345_9606 description text") == "9606"
    assert pairing_key("UniRef100_P12345\t100\t0.9\tfoo_bar") is None
    assert pairing_key("hit1 key=17") == "17"
    assert pairing_key("hit1 key=0") == "0"
    assert pairing_key("hit1 key=-1") is None
    assert pairing_key("UniRef100_A_1/ key=-1") is None
    assert pairing_key("tr|Q9XYZ1|Q9XYZ1_ECOLI OS=E. coli") == "ECOLI"
    assert pairing_key("sp|P12345|PROT_HUMAN") == "HUMAN"
    assert pairing_key("tr|P12345|FOO_ABCDEFGH") is None
    assert pairing_key("plain_hit") is None
    assert has_pairing_keys(["query", "UniRef100_A_1/"])
    assert has_pairing_keys(["query", "tr|P00001|P1_HUMAN"])
    assert not has_pairing_keys(["query", "UniRef100_P12345\t100\tfoo_bar"])
    assert not has_pairing_keys(["query", "hit_1", "hit_2"])


_CUSTOM_LIG = Component.from_smiles("CCO", code="XET", seed=0)
_CUSTOM_AA = Component.from_cif(
    """data_XAA
_chem_comp.id XAA
_chem_comp.type 'L-peptide linking'
_chem_comp.one_letter_code A
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
N N 0 N -1.4 0.0 0.0
CA C 0 N 0.0 0.0 0.0
C C 0 N 0.5 1.4 0.0
O O 0 N 0.0 2.5 0.0
CB C 0 N 0.5 -0.7 1.2
OXT O 0 Y 1.8 1.5 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
N CA SING
CA C SING
CA CB SING
C O DOUB
C OXT SING
"""
)


def test_single_mixed_job_featurizes_across_all_six_all_atom_ports():
    msa_a = f">query\n{_PROT_A}\n>UniRef100_A1_1/\nACDEFGK\n>unpaired_a\nACDEFGR\n"
    msa_b = f">query\n{_PROT_B}\n>UniRef100_B1_1/\nIKLMNPE\n>unpaired_b\nIKLMNPR\n"
    paired_a = f">query\n{_PROT_A}\n>UniRef100_A1_1/\nACDEFGK\n"
    paired_b = f">query\n{_PROT_B}\n>UniRef100_B1_1/\nIKLMNPE\n"
    job = Assembly(
        [
            Protein(
                _PROT_A,
                ids="A",
                modifications=[Modification(3, _CUSTOM_AA)],
                unpaired_msa=msa_a,
                paired_msa=paired_a,
            ),
            Protein(_PROT_B, ids="B", unpaired_msa=msa_b, paired_msa=paired_b),
            DNA("ACGT", ids="C"),
            RNA("ACGU", ids="D"),
            Ligand("ATP", ids="E"),
            Ligand(_CUSTOM_LIG, ids="F"),
            Ligand(smiles="CC(=O)O", ids="G", seed=0),
        ],
        name="mixed",
        bonds=[Bond(("A", 2, "SG"), ("F", 1, "C1"))],
    )

    boltz = boltz2_features(job, seed=0, augment=False)
    protenix = protenix_features(job, ref_pos_augment=False)
    mol1 = mol1_features(job, ref_pos_augment=False)
    opendde = opendde_features(job, rng=np.random.default_rng(0))
    promera = promera_features(job, rng=np.random.RandomState(0))
    esmfold2 = esmfold2_features(job)

    for name, prepared in (
        ("boltz2", boltz),
        ("protenix2", protenix),
        ("mol1", mol1),
        ("opendde", opendde),
        ("promera", promera),
        ("esmfold2", esmfold2),
    ):
        assert prepared.n_atom > 0, name
        assert prepared.n_token > 0, name
        assert set(prepared.atom_array.chain_id.tolist()) == {"A", "B", "C", "D", "E", "F", "G"}, name
        assert "XAA" in set(prepared.atom_array.res_name.tolist()), name
        assert "XET" in set(prepared.atom_array.res_name.tolist()), name


@pytest.mark.parametrize(
    ("header_a", "header_b"),
    [
        ("UniRef100_A1_1/", "UniRef100_B1_1/"),
        ("hitA key=7", "hitB key=7"),
        ("hitA key=0", "hitB key=0"),
        ("tr|P00001|P1_HUMAN", "tr|P00002|P2_HUMAN"),
        ("raw_hit_a", "raw_hit_b"),
    ],
)
def test_paired_msa_formats_pair_across_all_seven_ports(header_a: str, header_b: str):
    hit_a = "ACDEFGK"
    hit_b = "IKLMNPE"
    paired_a = f">query\n{_PROT_A}\n>{header_a}\n{hit_a}\n"
    paired_b = f">query\n{_PROT_B}\n>{header_b}\n{hit_b}\n"
    job = Assembly(
        [
            Protein(_PROT_A, ids="A", paired_msa=paired_a),
            Protein(_PROT_B, ids="B", paired_msa=paired_b),
        ],
        name="pair",
    )

    boltz = boltz2_features(job, seed=0, augment=False)
    assert boltz.features["msa_paired"].shape[0] >= 2
    assert bool(boltz.features["msa_paired"][1, 0])
    assert bool(boltz.features["msa_paired"][1, len(_PROT_A)])

    protenix = protenix_features(job, ref_pos_augment=False, msa_pair_as_unpair=False)
    assert protenix.features["msa"].shape[0] == 2
    assert int(protenix.features["msa"][1, len(_PROT_A) - 1]) != 31
    assert int(protenix.features["msa"][1, len(_PROT_A) + len(_PROT_B) - 1]) != 31

    mol1 = mol1_features(job, ref_pos_augment=False, msa_pair_as_unpair=False)
    assert mol1.features["msa"].shape[0] == 2
    assert int(mol1.features["msa"][1, len(_PROT_A) - 1]) != 31
    assert int(mol1.features["msa"][1, len(_PROT_A) + len(_PROT_B) - 1]) != 31

    opendde = opendde_features(job, rng=np.random.default_rng(0), msa_pair_as_unpair=False)
    assert opendde.features["msa"].shape[0] == 2
    assert int(np.argmax(opendde.features["msa"][1, len(_PROT_A) - 1])) != 31
    assert int(np.argmax(opendde.features["msa"][1, len(_PROT_A) + len(_PROT_B) - 1])) != 31

    promera = promera_features(job, rng=np.random.RandomState(0))
    assert promera.features["msa_paired"].shape[0] >= 2
    assert bool(promera.features["msa_paired"][1, 0])
    assert bool(promera.features["msa_paired"][1, len(_PROT_A)])

    esmfold2 = esmfold2_features(job)
    assert esmfold2.features["msa"].shape[0] == 2
    assert int(esmfold2.features["msa"][1, 0]) != 1
    assert int(esmfold2.features["msa"][1, len(_PROT_A)]) != 1

    af2_chains, af2_pairing = af2_chains_from_job(job)
    af2_feats = af2_build_features(af2_chains, pairing=af2_pairing)
    assert int(af2_feats["msa"][1, len(_PROT_A) - 1]) != 21
    assert int(af2_feats["msa"][1, len(_PROT_A) + len(_PROT_B) - 1]) != 21


def test_three_chain_gap_rows_query_species_large_keys_and_empty_a3ms():
    seq_c = "RSTVWYA"
    paired_a = f">sp|P00001|QA_HUMAN\n{_PROT_A}\n>UniRef100_A1_99999999999/\nACDEFGK\n>tr|P00001|P1_HUMAN\nACDEFGR\n"
    paired_b = f">sp|P00002|QB_HUMAN\n{_PROT_B}\n>UniRef100_B1_99999999999/\nIKLMNPE\n>tr|P00002|P2_HUMAN\nIKLMNPR\n"
    paired_c = f">query\n{seq_c}\n>UniRef100_C1_99999999999/\n-------\n>UniRef100_C2_2/\n-------\n"
    job = Assembly(
        [
            Protein(_PROT_A, ids="A", paired_msa=paired_a),
            Protein(_PROT_B, ids="B", paired_msa=paired_b),
            Protein(seq_c, ids="C", paired_msa=paired_c),
        ],
        name="tri",
    )
    boltz = boltz2_features(job, seed=0, augment=False)
    assert boltz.features["msa_paired"].shape[0] >= 3
    protenix = protenix_features(job, ref_pos_augment=False, msa_pair_as_unpair=False)
    assert protenix.features["msa"].shape[0] == 3
    opendde = opendde_features(job, rng=np.random.default_rng(0), msa_pair_as_unpair=False)
    assert opendde.features["msa"].shape[0] == 3
    promera = promera_features(job, rng=np.random.RandomState(0))
    c_start = len(_PROT_A) + len(_PROT_B)
    assert bool(promera.features["msa_paired"][1, 0])
    assert bool(promera.features["msa_paired"][1, len(_PROT_A)])
    assert not bool(promera.features["msa_paired"][1, c_start])
    esm = esmfold2_features(job)
    assert esm.features["msa"].shape[0] >= 3

    af2_gap_job = Assembly(
        [
            Protein(_PROT_A, ids="A", paired_msa=f">query\n{_PROT_A}\n>UniRef100_A1_1/\nACDEFGK\n"),
            Protein(_PROT_B, ids="B", paired_msa=f">query\n{_PROT_B}\n>UniRef100_B1_1/\nIKLMNPE\n"),
            Protein(seq_c, ids="C", paired_msa=f">query\n{seq_c}\n>UniRef100_C1_1/\n-------\n"),
        ],
        name="af2_gap",
    )
    chains, mode = af2_chains_from_job(af2_gap_job)
    af2_out = af2_build_features(chains, pairing=mode)
    assert int(af2_out["msa"][1, 0]) != 21
    assert int(af2_out["msa"][1, len(_PROT_A)]) != 21

    af2_query_species = Assembly(
        [
            Protein(_PROT_A, ids="A", paired_msa=f">sp|P00001|QA_HUMAN\n{_PROT_A}\n>tr|P00011|H1_ECOLI\nACDEFGK\n"),
            Protein(_PROT_B, ids="B", paired_msa=f">sp|P00002|QB_HUMAN\n{_PROT_B}\n>tr|P00012|H2_ECOLI\nIKLMNPE\n"),
        ],
        name="af2_qsp",
    )
    chains_sp, mode_sp = af2_chains_from_job(af2_query_species)
    assert mode_sp == "species"
    af2_sp_out = af2_build_features(chains_sp, pairing=mode_sp)
    assert int(af2_sp_out["msa"][1, 0]) != 21
    assert int(af2_sp_out["msa"][1, len(_PROT_A)]) != 21

    empty_a3m_job = Assembly(
        [
            Protein(_PROT_A, ids="A", paired_msa=""),
            Protein(_PROT_B, ids="B", unpaired_msa="   \n"),
            RNA("ACGU", ids="R", unpaired_msa="  \n"),
        ],
        name="empty_a3m",
    )
    assert promera_features(empty_a3m_job, rng=np.random.RandomState(0)).n_token == len(_PROT_A) + len(_PROT_B) + 4
    assert boltz2_features(empty_a3m_job, seed=0, augment=False).n_token == len(_PROT_A) + len(_PROT_B) + 4


def test_boltz2_templates_and_identical_sequence_polymers_and_promera_np_epitopes():
    from mufold.models.boltz2.data import BoltzTemplate
    from mufold.models.boltz2.data.msa import chain_msa_from_a3m
    from mufold.models.boltz2.data.structure import build_target

    atoms = _backbone_template_atoms(_PROT_A, chain_id="T")
    job_t = Assembly([Protein(_PROT_A, ids="A", templates=[Template(atoms, "T", name="template_1")])], name="tcol")
    target_t = build_target(job_t, templates=[BoltzTemplate(atoms, chain_id="A", template_id="T")])
    assert len(target_t.templates) == 2

    with pytest.raises(TypeError, match=r"Protein\(\.\.\., templates="):
        build_target(
            Assembly([Protein(_PROT_A, ids="A")], name="bad_t"),
            templates=[Template(atoms, "T")],  # ty: ignore[invalid-argument-type]
        )

    job_dup = Assembly(
        [
            Protein(_PROT_A, ids="A"),
            Protein(_PROT_A, ids="B", modifications=[Modification(1, _CUSTOM_AA)], cyclic=True),
        ],
        name="dup",
    )
    built_dup = boltz2_features(job_dup, seed=0, augment=False)
    assert "XAA" in set(built_dup.atom_array.res_name.tolist())
    assert float(built_dup.features["cyclic_period"][len(_PROT_A) :].max()) == len(_PROT_A)

    msa = chain_msa_from_a3m(f">q\n{_PROT_A}\n>u1\nACDEFGK\n", ">q\n-------\n>UniRef100_A_1/\nACDEFGR\n")
    assert msa is not None
    assert msa.num_rows == 3

    pm = promera_features(
        Assembly([Protein(_PROT_A, ids="A")], name="np_ep"),
        epitopes={"A": np.array([1, 3], dtype=np.int64)},
        rng=np.random.RandomState(0),
    )
    assert pm.features["is_epitope"].sum() == 2


def test_single_template_job_featurizes_across_all_five_template_ports():
    atoms = _backbone_template_atoms(_PROT_A, chain_id="T")
    tmpl = Template(atoms, "T", name="synth")
    job = Assembly([Protein(_PROT_A, ids="A", templates=[tmpl])], name="templated")

    boltz = boltz2_features(job, seed=0, augment=False)
    assert bool(boltz.features["template_mask"].any())
    assert bool(boltz.features["template_mask_frame"].any())

    protenix = protenix_features(job, ref_pos_augment=False)
    assert bool(protenix.features["template_pseudo_beta_mask"].any())
    assert bool(protenix.features["template_backbone_frame_mask"].any())

    mol1 = mol1_features(job, ref_pos_augment=False)
    assert bool(mol1.features["template_pseudo_beta_mask"].any())

    opendde = opendde_features(job, rng=np.random.default_rng(0))
    assert bool(opendde.features["template_pseudo_beta_mask"].any())
    assert bool(opendde.features["template_backbone_frame_mask"].any())

    af2_chains, af2_pairing = af2_chains_from_job(job)
    af2_feats = af2_build_features(af2_chains, pairing=af2_pairing)
    assert bool(af2_feats["template_all_atom_mask"].any())


def test_capability_rejections_across_ports():
    tmpl_job = Assembly(
        [Protein(_PROT_A, ids="A", templates=[Template(_backbone_template_atoms(_PROT_A), "T")])], name="t"
    )
    for fn in (
        lambda: promera_features(tmpl_job, rng=np.random.RandomState(0)),
        lambda: esmfold2_features(tmpl_job),
    ):
        with pytest.raises(ValueError, match="template"):
            fn()

    rna_msa_job = Assembly([RNA("ACGU", ids="R", unpaired_msa=">q\nACGU\n>h1\nACGA\n")], name="rmsa")
    for fn in (
        lambda: boltz2_features(rna_msa_job, seed=0, augment=False),
        lambda: esmfold2_features(rna_msa_job),
    ):
        with pytest.raises(ValueError, match="RNA MSA"):
            fn()

    cb_job = Assembly([Protein("ACDE:FGHI", ids="A")], name="cb")
    assert esmfold2_features(cb_job).n_token == 8
    for fn in (
        lambda: boltz2_features(cb_job, seed=0, augment=False),
        lambda: protenix_features(cb_job, ref_pos_augment=False),
        lambda: mol1_features(cb_job, ref_pos_augment=False),
        lambda: opendde_features(cb_job, rng=np.random.default_rng(0)),
        lambda: promera_features(cb_job, rng=np.random.RandomState(0)),
        lambda: af2_chains_from_job(cb_job),
    ):
        with pytest.raises(ValueError, match="chain breaks"):
            fn()

    with pytest.raises(ValueError, match="ligand"):
        af2_chains_from_job(Assembly([Protein(_PROT_A, ids="A"), Ligand("ATP", ids="B")], name="lig"))
    with pytest.raises(ValueError, match="dna"):
        af2_chains_from_job(Assembly([DNA("ACGT", ids="A")], name="dna"))
    with pytest.raises(ValueError, match="modifications"):
        af2_chains_from_job(Assembly([Protein(_PROT_A, ids="A", modifications=[Modification(1, "MSE")])], name="mod"))
    with pytest.raises(ValueError, match="covalent bonds"):
        af2_chains_from_job(
            Assembly(
                [Protein(_PROT_A, ids="A"), Protein(_PROT_B, ids="B")],
                name="bond",
                bonds=[Bond(("A", 1, "CA"), ("B", 1, "CA"))],
            )
        )


def test_cyclic_polymers_across_all_ports():
    import jax
    import jax.numpy as jnp

    from mufold.models.alphafold2.colabfold.config import model_config as cf_model_config
    from mufold.models.alphafold2.colabfold.features import ColabFoldChain
    from mufold.models.alphafold2.colabfold.features import monomer_features as cf_monomer_features
    from mufold.models.alphafold2.colabfold.features import process_multimer_features as cf_multimer_features
    from mufold.models.alphafold2.config import model_config as af2_model_config
    from mufold.models.alphafold2.inference import features_for_job as af2_features_for_job
    from mufold.models.alphafold2.model.embeddings import RelativeEncoding as AF2RelativeEncoding
    from mufold.models.opendde.data.features import pad_features as opendde_pad
    from mufold.models.promera.data.features import pad_features as promera_pad
    from mufold.models.promera.model.encoders import RelativePositionEncoder as PromeraRelPE
    from mufold.models.protenix2.data.features import pad_features as protenix_pad
    from mufold.nn.alphafold3.embedders import RelativePositionEncoding as AF3RelPE

    with pytest.raises(ValueError, match="at least 3 residues"):
        Protein("AC", cyclic=True)
    with pytest.raises(ValueError, match="chain breaks"):
        Protein("ACDE:FGHI", cyclic=True)

    seq = "ACDEFGH"
    n = len(seq)
    mixed = Assembly([Protein(seq, ids="A", cyclic=True), Protein(seq, ids="B", cyclic=False)], name="mixed_cyc")
    single_cyc = Assembly([Protein(seq, ids="A", cyclic=True)], name="single_cyc")
    single_lin = Assembly([Protein(seq, ids="A", cyclic=False)], name="single_lin")

    # Boltz-2 (native reference)
    boltz = boltz2_features(mixed, seed=0, augment=False)
    assert np.all(boltz.features["cyclic_period"][:n] == n)
    assert np.all(boltz.features["cyclic_period"][n:] == 0)

    # Protenix-2 & Mol-1 (bond + relpos)
    for featurize_fn in (protenix_features, mol1_features):
        built = featurize_fn(mixed, ref_pos_augment=False)
        f = built.features
        assert f["token_bonds"][0, n - 1] == 1.0
        assert f["token_bonds"][n - 1, 0] == 1.0
        assert f["token_bonds"][n, 2 * n - 1] == 0.0
        assert np.all(f["cyclic_period"][:n] == n)
        assert np.all(f["cyclic_period"][n:] == 0)
        assert f["entity_id"][0] != f["entity_id"][n]
        chain_a = built.atom_array[built.atom_array.chain_id == "A"]
        chain_b = built.atom_array[built.atom_array.chain_id == "B"]
        assert "OXT" not in chain_a.atom_name
        assert "OXT" in chain_b.atom_name
        padded = protenix_pad(f, tokens=2 * n + 2, atoms=built.n_atom + 4)
        assert np.all(padded["cyclic_period"][2 * n :] == 0)

    # OpenDDE (bond + relpos)
    odd = opendde_features(mixed, rng=np.random.default_rng(0))
    f = odd.features
    assert f["token_bonds"][0, n - 1] == 1.0
    assert f["token_bonds"][n - 1, 0] == 1.0
    assert f["token_bonds"][n, 2 * n - 1] == 0.0
    assert np.all(f["cyclic_period"][:n] == n)
    assert np.all(f["cyclic_period"][n:] == 0)
    assert "OXT" not in odd.atom_array[odd.atom_array.chain_id == "A"].atom_name
    assert "OXT" in odd.atom_array[odd.atom_array.chain_id == "B"].atom_name
    odd_pad = opendde_pad(f, tokens=2 * n + 2, atoms=odd.n_atom + 4, structural_tokens=odd.n_structural_token + 2)
    assert np.all(odd_pad["cyclic_period"][2 * n :] == 0)
    # Cyclic backbone neighbors wrap across the head-to-tail junction (residue 1 <-> residue n).
    a_res1 = np.flatnonzero(f["parent_residue_idx"] == 0)
    a_resn = np.flatnonzero(f["parent_residue_idx"] == n - 1)
    assert np.all(f["prev_parent_residue_idx"][a_res1] == n - 1)
    assert np.all(f["next_parent_residue_idx"][a_resn] == 0)
    b_res1 = np.flatnonzero(f["parent_residue_idx"] == n)
    assert np.all(f["prev_parent_residue_idx"][b_res1] == -1)

    # Promera (bond + relpos)
    pm = promera_features(mixed, rng=np.random.RandomState(0))
    f = pm.features
    assert f["token_bonds"][0, n - 1] == 1
    assert f["token_bonds"][n - 1, 0] == 1
    assert f["token_bonds"][n, 2 * n - 1] == 0
    assert np.all(f["cyclic_period"][:n] == n)
    assert np.all(f["cyclic_period"][n:] == 0)
    pm_pad = promera_pad(f, tokens=2 * n + 2, atoms=((len(f["ref_pos"]) + 31) // 32) * 32)
    assert np.all(pm_pad["cyclic_period"][2 * n :] == 0)

    # ESMFold2 (bond-only, distinct entities for cyclic vs linear)
    esm = esmfold2_features(mixed)
    f = esm.features
    assert f["token_bonds"][0, n - 1, 0] == 1.0
    assert f["token_bonds"][n - 1, 0, 0] == 1.0
    assert f["token_bonds"][n, 2 * n - 1, 0] == 0.0
    assert f["entity_id"][0] != f["entity_id"][n]
    assert "cyclic_period" not in f

    # AlphaFold2 (relpos-only, DeepMind + ColabFold, monomer + multimer)
    af2_chains, af2_pairing = af2_chains_from_job(mixed)
    af2_multi = af2_build_features(af2_chains, pairing=af2_pairing)
    assert np.all(af2_multi["cyclic_period"][:n] == n)
    assert np.all(af2_multi["cyclic_period"][n:] == 0)
    assert af2_multi["entity_id"][0] != af2_multi["entity_id"][n]

    lin_chains, lin_pairing = af2_chains_from_job(single_lin)
    assert "cyclic_period" not in af2_build_features(lin_chains, pairing=lin_pairing)

    af2_mono_cyc = af2_features_for_job(single_cyc, multimer=False, recycling_steps=0)
    assert af2_mono_cyc.features["cyclic_period"].shape == (1, n)
    assert np.all(af2_mono_cyc.features["cyclic_period"] == n)
    af2_mono_lin = af2_features_for_job(single_lin, multimer=False, recycling_steps=0)
    assert "cyclic_period" not in af2_mono_lin.features

    cf_cfg = cf_model_config("model_1_ptm", max_seq=1, max_extra_seq=1, recycling_steps=0)
    _, cf_mono_cyc = cf_monomer_features(seq, None, cf_cfg, random_seed=0, cyclic=True)
    assert cf_mono_cyc["cyclic_period"].shape == (1, n)
    assert np.all(cf_mono_cyc["cyclic_period"] == n)
    _, cf_mono_lin = cf_monomer_features(seq, None, cf_cfg, random_seed=0, cyclic=False)
    assert "cyclic_period" not in cf_mono_lin

    cf_multi = cf_multimer_features(
        [
            ColabFoldChain(seq, unpaired=f">q\n{seq}\n>h1\nACDEFGK\n", cyclic=True),
            ColabFoldChain(seq, unpaired=f">q\n{seq}\n>h2\nACDEFGR\n", cyclic=False),
        ],
        min_num_seq=4,
    )
    assert np.all(cf_multi["cyclic_period"][:n] == n)
    assert np.all(cf_multi["cyclic_period"][n:] == 0)
    assert cf_multi["entity_id"][0] != cf_multi["entity_id"][n]
    # Distinct MSAs are preserved for identical-sequence cyclic vs linear chains (K on A, R on B).
    from mufold.models.alphafold2.common.residue_constants import restype_order

    assert restype_order["K"] in cf_multi["msa"][:, n - 1]
    assert restype_order["R"] not in cf_multi["msa"][:, n - 1]
    assert restype_order["R"] in cf_multi["msa"][:, 2 * n - 1]
    assert restype_order["K"] not in cf_multi["msa"][:, 2 * n - 1]

    # Cyclic DNA/RNA + explicit redundant head-to-tail bond idempotence.
    cyc_dna = Assembly(
        [DNA("ACGT", ids="A", cyclic=True)], name="cyc_dna", bonds=[Bond(("A", 4, "O3'"), ("A", 1, "P"))]
    )
    for featurize_fn in (protenix_features, mol1_features):
        dna_f = featurize_fn(cyc_dna, ref_pos_augment=False)
        assert dna_f.features["token_bonds"][0, 3] == 1.0
        assert "OP3" not in dna_f.atom_array.atom_name
    dna_odd = opendde_features(cyc_dna, rng=np.random.default_rng(0))
    assert dna_odd.features["token_bonds"][0, 3] == 1.0
    assert "OP3" not in dna_odd.atom_array.atom_name
    assert promera_features(cyc_dna, rng=np.random.RandomState(0)).features["token_bonds"][0, 3] == 1
    assert esmfold2_features(cyc_dna).features["token_bonds"][0, 3, 0] == 1.0

    # Model-level circular rel_pos wrapping: chain A (cyclic) wraps (1, n) -> +1, chain B (linear) stays unwrapped.
    key = jax.random.key(0)
    asym = jnp.array([0] * n + [1] * n)
    res_idx = jnp.array(list(range(1, n + 1)) + list(range(1, n + 1)))
    ent = jnp.array([0] * n + [1] * n)
    tok = jnp.arange(2 * n)
    sym = jnp.zeros(2 * n, dtype=jnp.int32)
    cyc = jnp.array([n] * n + [0] * n, dtype=jnp.int32)
    zeros = jnp.zeros(2 * n, dtype=jnp.int32)
    base_batch = {"asym_id": asym, "residue_index": res_idx, "entity_id": ent, "token_index": tok, "sym_id": sym}

    af3_relpe = AF3RelPE(key=key, c_z=8)
    out_cyc = af3_relpe.from_batch(base_batch | {"cyclic_period": cyc})
    out_feat = af3_relpe(af3_relpe.features(base_batch | {"cyclic_period": cyc}))
    np.testing.assert_allclose(out_cyc, out_feat, atol=1e-5)
    # Row-slabbed from_ids matches full from_batch slice.
    slab = af3_relpe.from_ids(
        asym,
        res_idx,
        ent,
        tok,
        sym,
        cyclic_period=cyc,
        row_asym_id=asym[:4],
        row_residue_index=res_idx[:4],
        row_entity_id=ent[:4],
        row_token_index=tok[:4],
        row_sym_id=sym[:4],
        row_cyclic_period=cyc[:4],
    )
    np.testing.assert_allclose(slab, out_cyc[:4], atol=1e-5)
    np.testing.assert_allclose(out_cyc[0, n - 1], out_cyc[1, 0], atol=1e-5)  # cyclic wrap: 1 - n == +1
    assert not np.allclose(out_cyc[n, 2 * n - 1], out_cyc[n + 1, n], atol=1e-5)  # linear chain unwrapped
    np.testing.assert_array_equal(
        af3_relpe.from_batch(base_batch | {"cyclic_period": zeros}), af3_relpe.from_batch(base_batch)
    )

    pm_relpe = PromeraRelPE(8, key=key)
    pm_out = pm_relpe(base_batch | {"cyclic_period": cyc})
    np.testing.assert_allclose(pm_out[0, n - 1], pm_out[1, 0], atol=1e-5)
    assert not np.allclose(pm_out[n, 2 * n - 1], pm_out[n + 1, n], atol=1e-5)
    np.testing.assert_array_equal(pm_relpe(base_batch | {"cyclic_period": zeros}), pm_relpe(base_batch))

    af2_relpe = AF2RelativeEncoding(af2_model_config("model_1_multimer_v3").model.embeddings_and_evoformer, key=key)
    af2_out = af2_relpe(base_batch | {"cyclic_period": cyc}, jnp.float32)
    np.testing.assert_allclose(af2_out[0, n - 1], af2_out[1, 0], atol=1e-5)
    assert not np.allclose(af2_out[n, 2 * n - 1], af2_out[n + 1, n], atol=1e-5)
    np.testing.assert_array_equal(
        af2_relpe(base_batch | {"cyclic_period": zeros}, jnp.float32), af2_relpe(base_batch, jnp.float32)
    )
