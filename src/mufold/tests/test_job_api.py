import gzip
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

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
from mufold import cif as pdbx
from mufold.job import has_chain_break, resolved_chain_ids
from mufold.models.alphafold2.data.multimer import build_features as af2_build_features
from mufold.models.alphafold2.data.multimer import chains_from_job as af2_chains_from_job
from mufold.models.boltz2.data.features import features_for_job as boltz2_features
from mufold.models.esmfold2.data import features_for_job as esmfold2_features
from mufold.models.mol1.data import features_for_job as mol1_features
from mufold.models.opendde.data import features_for_job as opendde_features
from mufold.models.promera.data import features_for_job as promera_features
from mufold.msa import has_pairing_keys, integer_key, paired_row_keys, pairing_key
from mufold.msa_server import ChainAlignments
from mufold.pdb import write_pdb
from mufold.requests import InputCapabilities
from mufold.tests._helpers import (
    ALL_ATOM_FEATURIZERS,
    CUSTOM_AA_CIF,
    featurize_all_atom_ports,
    synthetic_backbone_atoms,
    synthetic_backbone_template,
)

_PROT_A = "ACDEFGH"
_PROT_B = "IKLMNPQ"
# Mol1 stands in for Protenix2: they share a featurizer, and only Mol1's conformers are hosted.
_HOSTED_PORTS = ("boltz2", "mol1", "opendde", "promera", "promera2", "esmfold2")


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
        Assembly([])
    with pytest.raises(TypeError, match="Protein, DNA, RNA, or Ligand"):
        Assembly(["not_an_entry"])  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="A3M text"):
        Protein(_PROT_A, unpaired_msa=Path("a.a3m"))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="A3M text"):
        RNA("ACGU", unpaired_msa=Path("r.a3m"))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="Modification objects"):
        Protein(_PROT_A, modifications=[(1, "SEP")])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="duplicate modification"):
        Protein(_PROT_A, modifications=[Modification(1, "SEP"), Modification(1, "TPO")])
    with pytest.raises(ValueError, match="unknown chain"):
        Assembly([Protein(_PROT_A, ids="A")], bonds=[Bond(("A", 1, "CA"), ("Z", 1, "CA"))])
    with pytest.raises(ValueError, match="chainbreaks"):
        Assembly([Protein("ACD:EFG", ids="A")], bonds=[Bond(("A", 1, "CA"), ("A", 2, "CA"))])
    assert Ligand(smiles="c1cc[nH:1]c1").smiles == "c1cc[nH]c1"
    with pytest.raises(ValueError, match="more than one atom"):
        Ligand(smiles="[CH3:1][CH2:1]O")
    cys = Protein("GCG", ids="A")
    with pytest.raises(ValueError, match="not a SMILES ligand"):
        Assembly([cys, Ligand("ATP", ids="L")], bonds=[Bond(("A", 2, "SG"), ("L", 1, 1))])
    with pytest.raises(ValueError, match="has atom map 2"):
        Assembly([cys, Ligand(smiles="[CH3:1]CO", ids="L")], bonds=[Bond(("A", 2, "SG"), ("L", 1, 2))])
    with pytest.raises(ValueError, match="exactly one"):
        Ligand()
    with pytest.raises(ValueError, match="exactly one"):
        Ligand("ATP", smiles="CCO")
    with pytest.raises(ValueError, match="invalid ligand CCD"):
        Ligand("C1=CC=CC=C1")


def test_template_from_file_supports_pdb_cif_bcif_and_gzip(tmp_path: Path):
    atoms = synthetic_backbone_atoms(_PROT_A, chain_id="T")

    pdb_path = tmp_path / "tmpl.pdb"
    write_pdb(atoms, pdb_path)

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

    mapped = Template(atoms, "T", residue_map={1: 1, 2: 2})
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
        fetch_msas(Assembly([Protein("ACDE:FGHI")]))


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


def test_rows_without_keys_pair_by_position_and_never_with_a_taxonomy_id():
    names: dict[str, int] = {}
    unkeyed = paired_row_keys(["AC", "AA", "--", "CC"], ["q", "h1", "h2", "h3"])
    keyed = paired_row_keys(["GH", "GG", "HH", "GI"], ["q", "UniRef100_X_3", "UniRef100_Y_HUMAN", "h"])
    assert [k is None for k in unkeyed] == [True, False, True, False]
    assert keyed == [None, "3", "HUMAN", None]
    assert integer_key("3", names) == 3
    ids = [integer_key(k, names) for k in (*unkeyed, *keyed) if k is not None]
    assert len(set(ids)) == 4
    assert ids == [integer_key(k, names) for k in (*unkeyed, *keyed) if k is not None]


_CUSTOM_LIG = Component.from_smiles("CCO", code="XET", seed=0)
_CUSTOM_AA = Component.from_cif(CUSTOM_AA_CIF)


def test_single_mixed_job_featurizes_across_all_atom_ports():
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
        bonds=[Bond(("A", 2, "SG"), ("F", 1, "C1"))],
    )

    for name, prepared in featurize_all_atom_ports(job, ports=_HOSTED_PORTS).items():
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
def test_paired_msa_formats_pair_across_ports(header_a: str, header_b: str):
    hit_a = "ACDEFGK"
    hit_b = "IKLMNPE"
    paired_a = f">query\n{_PROT_A}\n>{header_a}\n{hit_a}\n"
    paired_b = f">query\n{_PROT_B}\n>{header_b}\n{hit_b}\n"
    job = Assembly(
        [
            Protein(_PROT_A, ids="A", paired_msa=paired_a),
            Protein(_PROT_B, ids="B", paired_msa=paired_b),
        ],
    )

    boltz = boltz2_features(job, seed=0, augment=False)
    assert boltz.features["msa_paired"].shape[0] >= 2
    assert bool(boltz.features["msa_paired"][1, 0])
    assert bool(boltz.features["msa_paired"][1, len(_PROT_A)])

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
    )
    boltz = boltz2_features(job, seed=0, augment=False)
    assert boltz.features["msa_paired"].shape[0] >= 3
    mol1 = mol1_features(job, ref_pos_augment=False, msa_pair_as_unpair=False)
    assert mol1.features["msa"].shape[0] == 3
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
    )
    assert promera_features(empty_a3m_job, rng=np.random.RandomState(0)).n_token == len(_PROT_A) + len(_PROT_B) + 4
    assert boltz2_features(empty_a3m_job, seed=0, augment=False).n_token == len(_PROT_A) + len(_PROT_B) + 4


def test_boltz2_templates_and_identical_sequence_polymers_and_promera_np_epitopes():
    from mufold.models.boltz2.data import BoltzTemplate
    from mufold.models.boltz2.data.msa import chain_msa_from_a3m
    from mufold.models.boltz2.data.structure import build_target

    atoms = synthetic_backbone_atoms(_PROT_A, chain_id="T")
    job_t = Assembly([Protein(_PROT_A, ids="A", templates=[Template(atoms, "T", name="template_1")])])
    target_t = build_target(job_t, templates=[BoltzTemplate(atoms, chain_id="A", template_id="T")])
    assert len(target_t.templates) == 2

    with pytest.raises(TypeError, match=r"Protein\(\.\.\., templates="):
        build_target(
            Assembly([Protein(_PROT_A, ids="A")]),
            templates=[Template(atoms, "T")],  # ty: ignore[invalid-argument-type]
        )

    job_dup = Assembly(
        [
            Protein(_PROT_A, ids="A"),
            Protein(_PROT_A, ids="B", modifications=[Modification(1, _CUSTOM_AA)], cyclic=True),
        ],
    )
    built_dup = boltz2_features(job_dup, seed=0, augment=False)
    assert "XAA" in set(built_dup.atom_array.res_name.tolist())
    assert float(built_dup.features["cyclic_period"][len(_PROT_A) :].max()) == len(_PROT_A)

    msa = chain_msa_from_a3m(f">q\n{_PROT_A}\n>u1\nACDEFGK\n", ">q\n-------\n>UniRef100_A_1/\nACDEFGR\n")
    assert msa is not None
    assert msa.num_rows == 3

    pm = promera_features(
        Assembly([Protein(_PROT_A, ids="A")]),
        epitopes={"A": np.array([1, 3], dtype=np.int64)},
        rng=np.random.RandomState(0),
    )
    assert pm.features["is_epitope"].sum() == 2


def test_single_template_job_featurizes_across_template_ports():
    job = Assembly([Protein(_PROT_A, ids="A", templates=[synthetic_backbone_template(_PROT_A, name="synth")])])

    prepared = featurize_all_atom_ports(job, ports=("boltz2", "mol1", "opendde"))
    assert bool(prepared["boltz2"].features["template_mask"].any())
    assert bool(prepared["boltz2"].features["template_mask_frame"].any())
    for name in ("mol1", "opendde"):
        assert bool(prepared[name].features["template_pseudo_beta_mask"].any()), name
        assert bool(prepared[name].features["template_backbone_frame_mask"].any()), name

    af2_chains, af2_pairing = af2_chains_from_job(job)
    af2_feats = af2_build_features(af2_chains, pairing=af2_pairing)
    assert bool(af2_feats["template_all_atom_mask"].any())


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (Protein("mkt"), "unsupported letters 'kmt'"),
        (Protein("MKUB"), "unsupported letters 'BU'"),
        (DNA("ACGU"), "unsupported letters 'U'"),
        (RNA("ACGT"), "unsupported letters 'T'"),
        (Protein("MKT", unpaired_msa="query.a3m"), "not its path"),
        (Protein("MKT", unpaired_msa=">q\nMKT\n>h\nMK\n"), "MSA row 2 has 2 columns but the sequence has 3"),
        (Protein("MKT", paired_msa=">q\nMWT\n"), "1 of 3 positions differ .position 2: 'W' in the MSA, 'K' in"),
        (Protein("MKT", unpaired_msa=">q\nM-T\n"), "position 2: '-'"),
        (RNA("ACGU", unpaired_msa=">q\nACGA\n"), "position 4"),
    ],
)
def test_unreadable_sequences_and_foreign_msas_are_refused(entry, message):
    with pytest.raises(ValueError, match=message):
        InputCapabilities(rna_msa=True).validate([entry])


def test_msa_query_may_use_unknown_letters_insertions_and_t_for_u():
    InputCapabilities(rna_msa=True, chain_breaks=True).validate(
        [
            Protein("MXTC", unpaired_msa=">q\nMKTU\n>h\nMaaK.T-\n", paired_msa=" \n"),
            Protein("MK:T", unpaired_msa=">q\nMK-T\n"),
            RNA("ACGU", unpaired_msa=">q\nACGT\n"),
        ]
    )


@pytest.mark.parametrize("port", [*ALL_ATOM_FEATURIZERS, "alphafold2", "simplefold2", "bioemu2", "nesso1"])
def test_every_port_checks_its_msa(port):
    featurize = ALL_ATOM_FEATURIZERS.get(port) or import_module(f"mufold.models.{port}").features_for_job
    job = Assembly([Protein(_PROT_A, unpaired_msa=f">q\n{_PROT_B}\n"), *([Ligand("ATP")] * (port == "nesso1"))])
    with pytest.raises(ValueError, match="MSA inputs are not supported" if port == "nesso1" else "MSA's first row"):
        featurize(job)


def test_capability_rejections_across_ports():
    tmpl_job = Assembly([Protein(_PROT_A, ids="A", templates=[synthetic_backbone_template(_PROT_A)])])
    for port in ("promera", "esmfold2"):
        with pytest.raises(ValueError, match="template"):
            ALL_ATOM_FEATURIZERS[port](tmpl_job)

    rna_msa_job = Assembly([RNA("ACGU", ids="R", unpaired_msa=">q\nACGU\n>h1\nACGA\n")])
    for port in ("boltz2", "esmfold2"):
        with pytest.raises(ValueError, match="RNA MSA"):
            ALL_ATOM_FEATURIZERS[port](rna_msa_job)

    cb_job = Assembly([Protein("ACDE:FGHI", ids="A")])
    assert ALL_ATOM_FEATURIZERS["esmfold2"](cb_job).n_token == 8
    for fn in (
        *(ALL_ATOM_FEATURIZERS[p] for p in ("boltz2", "protenix2", "mol1", "opendde", "promera")),
        af2_chains_from_job,
    ):
        with pytest.raises(ValueError, match="chain breaks"):
            fn(cb_job)

    with pytest.raises(ValueError, match="ligand"):
        af2_chains_from_job(Assembly([Protein(_PROT_A, ids="A"), Ligand("ATP", ids="B")]))
    with pytest.raises(ValueError, match="dna"):
        af2_chains_from_job(Assembly([DNA("ACGT", ids="A")]))
    with pytest.raises(ValueError, match="modifications"):
        af2_chains_from_job(Assembly([Protein(_PROT_A, ids="A", modifications=[Modification(1, "MSE")])]))
    with pytest.raises(ValueError, match="covalent bonds"):
        af2_chains_from_job(
            Assembly(
                [Protein(_PROT_A, ids="A"), Protein(_PROT_B, ids="B")],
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
    mixed = Assembly([Protein(seq, ids="A", cyclic=True), Protein(seq, ids="B", cyclic=False)])
    single_cyc = Assembly([Protein(seq, ids="A", cyclic=True)])
    single_lin = Assembly([Protein(seq, ids="A", cyclic=False)])

    all_atom = featurize_all_atom_ports(mixed, ports=_HOSTED_PORTS)

    for name in ("boltz2", "mol1", "opendde", "promera", "promera2"):
        f = all_atom[name].features
        assert np.all(f["cyclic_period"][:n] == n), name
        assert np.all(f["cyclic_period"][n:] == 0), name
    for name in ("mol1", "opendde", "promera", "promera2"):
        f = all_atom[name].features
        assert f["token_bonds"][0, n - 1] == 1, name
        assert f["token_bonds"][n - 1, 0] == 1, name
        assert f["token_bonds"][n, 2 * n - 1] == 0, name
    for name in ("mol1", "opendde"):
        built = all_atom[name]
        assert "OXT" not in built.atom_array[built.atom_array.chain_id == "A"].atom_name, name
        assert "OXT" in built.atom_array[built.atom_array.chain_id == "B"].atom_name, name
    mol1 = all_atom["mol1"]
    assert mol1.features["entity_id"][0] != mol1.features["entity_id"][n]
    padded = protenix_pad(mol1.features, tokens=2 * n + 2, atoms=mol1.n_atom + 4)
    assert np.all(padded["cyclic_period"][2 * n :] == 0)

    # OpenDDE padding + cyclic backbone neighbors wrapping across the head-to-tail junction
    odd = all_atom["opendde"]
    f = odd.features
    odd_pad = opendde_pad(f, tokens=2 * n + 2, atoms=odd.n_atom + 4, structural_tokens=odd.n_structural_token + 2)
    assert np.all(odd_pad["cyclic_period"][2 * n :] == 0)
    a_res1 = np.flatnonzero(f["parent_residue_idx"] == 0)
    a_resn = np.flatnonzero(f["parent_residue_idx"] == n - 1)
    assert np.all(f["prev_parent_residue_idx"][a_res1] == n - 1)
    assert np.all(f["next_parent_residue_idx"][a_resn] == 0)
    b_res1 = np.flatnonzero(f["parent_residue_idx"] == n)
    assert np.all(f["prev_parent_residue_idx"][b_res1] == -1)

    # Promera padding
    pm_f = all_atom["promera"].features
    pm_pad = promera_pad(pm_f, tokens=2 * n + 2, atoms=((len(pm_f["ref_pos"]) + 31) // 32) * 32)
    assert np.all(pm_pad["cyclic_period"][2 * n :] == 0)

    # ESMFold2 (bond-only, distinct entities for cyclic vs linear)
    esm_f = all_atom["esmfold2"].features
    assert esm_f["token_bonds"][0, n - 1, 0] == 1.0
    assert esm_f["token_bonds"][n - 1, 0, 0] == 1.0
    assert esm_f["token_bonds"][n, 2 * n - 1, 0] == 0.0
    assert esm_f["entity_id"][0] != esm_f["entity_id"][n]
    assert "cyclic_period" not in esm_f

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
    cyc_dna = Assembly([DNA("ACGT", ids="A", cyclic=True)], bonds=[Bond(("A", 4, "O3'"), ("A", 1, "P"))])
    dna_by_port = featurize_all_atom_ports(cyc_dna, ports=("mol1", "opendde", "promera", "esmfold2"))
    for name in ("mol1", "opendde"):
        assert dna_by_port[name].features["token_bonds"][0, 3] == 1.0, name
        assert "OP3" not in dna_by_port[name].atom_array.atom_name, name
    assert dna_by_port["promera"].features["token_bonds"][0, 3] == 1
    assert dna_by_port["esmfold2"].features["token_bonds"][0, 3, 0] == 1.0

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
