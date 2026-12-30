import gzip
from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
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
from mufold.models.alphafold2.config import model_config as af2_model_config
from mufold.models.alphafold2.data.multimer import build_features as af2_build_features
from mufold.models.alphafold2.data.multimer import chains_from_job as af2_chains_from_job
from mufold.models.alphafold2.model.embeddings import RelativeEncoding as AF2RelativeEncoding
from mufold.models.boltz2.data.features import features_for_job as boltz2_features
from mufold.models.esmfold2.data import features_for_job as esmfold2_features
from mufold.models.mol1.data import features_for_job as mol1_features
from mufold.models.opendde.data import features_for_job as opendde_features
from mufold.models.promera.data import features_for_job as promera_features
from mufold.models.promera.model.encoders import RelativePositionEncoder as PromeraRelPE
from mufold.msa import has_pairing_keys, integer_key, paired_row_keys, pairing_key
from mufold.msa_server import ChainAlignments
from mufold.nn.alphafold3.embedders import RelativePositionEncoding as AF3RelPE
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
_PORTS = ALL_ATOM_FEATURIZERS | {
    name: import_module(f"mufold.models.{name}").features_for_job
    for name in ("alphafold2", "bioemu2", "nesso1", "simplefold2")
}
_TEMPLATE_ATOMS = synthetic_backbone_atoms(_PROT_A, chain_id="T")


def test_job_chain_ids_and_ligand_codes():
    job = Assembly(
        [
            Protein(_PROT_A, ids="P"),
            Protein(_PROT_B, copies=2),
            DNA("ACGT"),
            RNA("ACGU"),
            Ligand("CCD_NAG_BMA"),
            Ligand(smiles="c1cc[nH:1]c1", seed=3),
        ],
        bonds=[Bond(("P", 2, "SG"), ("A", 1, "CB"))],
    )
    assert resolved_chain_ids(job) == [("P",), ("A", "B"), ("C",), ("D",), ("E",), ("F",)]
    assert job.components[4].ccd_codes == job.components[4].residues == ("NAG", "BMA")
    assert Ligand(("CCD_NAG_BMA",)).ccd_codes == ("NAG", "BMA")
    assert job.components[5].ccd_codes == ()
    assert job.components[5].smiles == "c1cc[nH]c1"
    assert not has_chain_break(job.components[0])
    assert has_chain_break(Protein("ACDE:FGHI"))


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: Assembly([]), "at least one component"),
        (lambda: Assembly(["not_an_entry"]), "Protein, DNA, RNA, or Ligand"),
        (lambda: Protein(_PROT_A, unpaired_msa=Path("a.a3m")), "A3M text"),
        (lambda: RNA("ACGU", unpaired_msa=Path("r.a3m")), "A3M text"),
        (lambda: Protein(_PROT_A, modifications=[(1, "SEP")]), "Modification objects"),
        (lambda: Protein("ACD", modifications=[Modification(1, "SEP"), Modification(1, "TPO")]), "duplicate modif"),
        (lambda: Protein("AC", cyclic=True), "at least 3 residues"),
        (lambda: Protein("ACDE:FGHI", cyclic=True), "chain breaks"),
        (lambda: Protein("ACD", templates=[Template(_TEMPLATE_ATOMS, "T")]), "outside the query"),
        (lambda: Template(_TEMPLATE_ATOMS, "T", force=True), "threshold"),
        *(
            (lambda t=t: Template(_TEMPLATE_ATOMS, "T", threshold=t), "positive finite")
            for t in (0.0, -1.5, float("nan"), float("inf"), True)
        ),
        (lambda: Template.from_bytes(b"hello", "T", "xyz"), "unsupported template format"),
        (lambda: Ligand(), "exactly one"),
        (lambda: Ligand("ATP", smiles="CCO"), "exactly one"),
        (lambda: Ligand("C1=CC=CC=C1"), "invalid ligand CCD"),
        (lambda: Ligand(smiles="[CH3:1][CH2:1]O"), "more than one atom"),
        (lambda: _bonded(Ligand("ATP", ids="L"), ("L", 1, 1)), "not a SMILES ligand"),
        (lambda: _bonded(Ligand(smiles="[CH3:1]CO", ids="L"), ("L", 1, 2)), "has atom map 2"),
        (lambda: _bonded(Ligand("ATP", ids="L"), ("Z", 1, "CA")), "unknown chain"),
        (lambda: Assembly([Protein("ACD:EFG", ids="A")], [Bond(("A", 1, "CA"), ("A", 2, "CA"))]), "chainbreaks"),
    ],
)
def test_malformed_jobs_are_refused(build, message):
    with pytest.raises((TypeError, ValueError), match=message):
        build()


def _bonded(ligand: Ligand, atom: tuple[str, int, str | int]) -> Assembly:
    return Assembly([Protein("GCG", ids="A"), ligand], bonds=[Bond(("A", 2, "SG"), atom)])


def test_template_files_and_bytes_in_every_format(tmp_path: Path):
    write_pdb(_TEMPLATE_ATOMS, tmp_path / "tmpl.pdb")
    formats = {"pdb": ("pdb",)}
    for suffix, file, aliases in (("cif", pdbx.CIFFile(), ("mmcif",)), ("bcif", pdbx.BinaryCIFFile(), ())):
        pdbx.set_structure(file, _TEMPLATE_ATOMS)
        file.write(tmp_path / f"tmpl.{suffix}")
        packed = gzip.compress((tmp_path / f"tmpl.{suffix}").read_bytes())
        for name in (suffix, *aliases):
            (tmp_path / f"tmpl.{name}.gz").write_bytes(packed)
            formats[f"{name}.gz"] = (f"{name}.gz", name)
        formats[suffix] = (suffix, *aliases)

    for suffix, names in formats.items():
        path = tmp_path / f"tmpl.{suffix}"
        loaded = [Template.from_bytes(path.read_bytes(), "T", fmt, name="tmpl") for fmt in names]
        for template in (Template.from_file(path, "T"), *loaded):
            assert (template.chain_id, template.name, len(template.atoms)) == ("T", "tmpl", len(_TEMPLATE_ATOMS))
            np.testing.assert_allclose(template.atoms.coord, _TEMPLATE_ATOMS.coord, atol=1e-3)


def test_template_residue_map_is_read_only():
    template = Template(_TEMPLATE_ATOMS, "T", residue_map={1: 1, 2: 2})
    with pytest.raises(TypeError):
        template.residue_map[3] = 2  # ty: ignore[invalid-assignment]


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


def _residue_rows(job: Assembly) -> dict[str, np.ndarray]:
    """[row, token] per port: whether the paired alignment has a residue there, not a gap."""
    chains, mode = af2_chains_from_job(job)
    split = {"msa_pair_as_unpair": False}
    return {
        "boltz2": boltz2_features(job, seed=0, augment=False).features["msa_paired"] != 0,
        "promera": promera_features(job, rng=np.random.RandomState(0)).features["msa_paired"] != 0,
        "mol1": mol1_features(job, ref_pos_augment=False, **split).features["msa"] != 31,
        "opendde": opendde_features(job, rng=np.random.default_rng(0), **split).features["msa"].argmax(-1) != 31,
        "esmfold2": esmfold2_features(job).features["msa"] != 1,
        "alphafold2": af2_build_features(chains, pairing=mode)["msa"] != 21,
    }


@pytest.mark.parametrize(
    ("queries", "hits"),
    [
        (("q", "q"), ("UniRef100_A1_1/", "UniRef100_B1_1/")),
        (("q", "q"), ("hitA key=7", "hitB key=7")),
        (("q", "q"), ("hitA key=0", "hitB key=0")),
        (("q", "q"), ("tr|P00001|P1_HUMAN", "tr|P00002|P2_HUMAN")),
        (("q", "q"), ("raw_hit_a", "raw_hit_b")),
        (("sp|P00001|QA_HUMAN", "sp|P00002|QB_HUMAN"), ("tr|P00011|H1_ECOLI", "tr|P00012|H2_ECOLI")),
        (("q", "q", "q"), ("UniRef100_A1_1/", "UniRef100_B1_1/", "UniRef100_C1_1/")),
        (("sp|P1|A_HUMAN", "sp|P2|B_HUMAN", "q"), [f"UniRef100_{c}_99999999999/" for c in "ABC"]),
    ],
)
def test_paired_hits_share_a_row_in_every_port(queries, hits):
    chains = [(_PROT_A, "ACDEFGK"), (_PROT_B, "IKLMNPE"), ("RSTVWYA", "-------")]
    job = Assembly(
        [
            Protein(own, paired_msa=f">{query}\n{own}\n>{hit}\n{row}\n")
            for (own, row), query, hit in zip(chains, queries, hits, strict=False)
        ]
    )
    for port, rows in _residue_rows(job).items():
        assert rows[1, ::7].tolist() == [True, True, False][: len(hits)], port
        assert port not in ("mol1", "opendde", "esmfold2") or len(rows) == 2, port


def test_blank_msas_count_as_none():
    job = Assembly(
        [Protein(_PROT_A, paired_msa=""), Protein(_PROT_B, unpaired_msa="  \n"), RNA("ACGU", unpaired_msa=" \n")]
    )
    for name, prepared in featurize_all_atom_ports(job, ports=_HOSTED_PORTS).items():
        assert prepared.n_token == 18, name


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


_FOREIGN_MSA = Protein(_PROT_A, unpaired_msa=f">q\n{_PROT_B}\n")


@pytest.mark.parametrize(
    ("entry", "ports", "message"),
    [
        (_FOREIGN_MSA, _PORTS.keys() - {"nesso1"}, "MSA's first row .* residue 1 is 'I', not 'A'"),
        (_FOREIGN_MSA, ("nesso1",), "MSA inputs are not supported"),
        (Protein("MKT", paired_msa=">q\nM-T\n"), ("mol1",), "residue 2 is '-', not 'K'"),
        (Protein("MKT", unpaired_msa=">q\nMKT\n>h\nMK\n"), ("mol1",), r"rows of \[2\] columns"),
        (Protein("MKT", unpaired_msa="query.a3m"), ("mol1",), "not its path"),
        (RNA("ACGU", unpaired_msa=">q\nACGU\n"), ("boltz2", "esmfold2"), "RNA MSA"),
        (Protein("mkU"), _PORTS, "unsupported letters 'Ukm'"),
        (RNA("ACGT"), ("boltz2", "mol1"), "unsupported letters 'T'"),
        (Protein("ACDE:FGHI"), _PORTS.keys() - {"esmfold2"}, "chain breaks"),
        (Protein(_PROT_A, templates=[synthetic_backbone_template(_PROT_A)]), ("promera", "esmfold2"), "template"),
        (Protein(_PROT_A, modifications=[Modification(1, "MSE")]), ("alphafold2",), "modifications"),
        (Ligand("ATP"), ("alphafold2",), "ligand"),
        (DNA("ACGT"), ("alphafold2",), "dna"),
    ],
)
def test_unsupported_input_is_refused(entry, ports, message):
    for port in ports:
        with pytest.raises(ValueError, match=message):
            _PORTS[port](Assembly([entry]))


def test_alphafold2_refuses_bonds():
    chains = [Protein(_PROT_A, ids="A"), Protein(_PROT_B, ids="B")]
    with pytest.raises(ValueError, match="covalent bonds"):
        af2_chains_from_job(Assembly(chains, bonds=[Bond(("A", 1, "CA"), ("B", 1, "CA"))]))


def test_msa_query_may_differ_at_unknown_letters():
    InputCapabilities(rna_msa=True, chain_breaks=True).validate(
        [Protein("MX:C", unpaired_msa=">q\nMK-U\n>h\nMaaK.-T\n"), RNA("ACGU", unpaired_msa=">q\nACGT\n")]
    )


def test_cyclic_polymers_across_all_ports():
    from mufold.models.alphafold2.colabfold.config import model_config as cf_model_config
    from mufold.models.alphafold2.colabfold.features import ColabFoldChain
    from mufold.models.alphafold2.colabfold.features import monomer_features as cf_monomer_features
    from mufold.models.alphafold2.colabfold.features import process_multimer_features as cf_multimer_features
    from mufold.models.alphafold2.inference import features_for_job as af2_features_for_job
    from mufold.models.opendde.data.features import pad_features as opendde_pad
    from mufold.models.promera.data.features import pad_features as promera_pad
    from mufold.models.protenix2.data.features import pad_features as protenix_pad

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


def test_relative_positions_wrap_around_cyclic_chains():
    n = 7
    pair = np.repeat([0, 1], n)
    linear = {
        "asym_id": pair,
        "entity_id": pair,
        "residue_index": np.tile(np.arange(1, n + 1), 2),
        "token_index": np.arange(2 * n),
        "sym_id": np.zeros(2 * n, np.int32),
    }
    linear = {k: jnp.asarray(v) for k, v in linear.items()}
    cyclic = linear | {"cyclic_period": jnp.asarray(np.repeat([n, 0], n))}
    key = jax.random.key(0)
    af2_config = af2_model_config("model_1_multimer_v3").model.embeddings_and_evoformer
    af3, af2 = AF3RelPE(key=key, c_z=8), AF2RelativeEncoding(af2_config, key=key)
    encoders = {"af3": af3.from_batch, "promera": PromeraRelPE(8, key=key), "af2": lambda b: af2(b, jnp.float32)}
    for name, encode in encoders.items():
        out = encode(cyclic)
        np.testing.assert_allclose(out[0, n - 1], out[1, 0], atol=1e-5, err_msg=name)  # 1 - n wraps to +1
        assert not np.allclose(out[n, 2 * n - 1], out[n + 1, n], atol=1e-5), name
        zero_period = linear | {"cyclic_period": jnp.zeros(2 * n, jnp.int32)}
        np.testing.assert_array_equal(encode(zero_period), encode(linear), err_msg=name)

    full = af3.from_batch(cyclic)
    np.testing.assert_allclose(af3(af3.features(cyclic)), full, atol=1e-5)
    ids = ("asym_id", "residue_index", "entity_id", "token_index", "sym_id", "cyclic_period")
    rows = af3.from_ids(**{k: cyclic[k] for k in ids}, **{f"row_{k}": cyclic[k][:4] for k in ids})
    np.testing.assert_allclose(rows, full[:4], atol=1e-5)
