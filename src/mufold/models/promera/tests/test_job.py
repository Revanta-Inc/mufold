import numpy as np
import pytest

from mufold import DNA, RNA, Assembly, Ligand, Modification, Polymer, Protein
from mufold.models.promera.data.features import load_msas
from mufold.models.promera.data.structure import build_structure


def test_copies_share_an_entity_and_chains_follow_entry_order():
    job = Assembly((Protein("MK", ids=("A", "B")), Ligand("ZN", ids="L"), Protein("MK", ids="C")), name="j")
    chains = build_structure(job).chains
    assert [(c.asym_id, c.entity_id) for c in chains] == [("A", 1), ("B", 1), ("L", 2), ("C", 3)]
    assert chains[0].residues is chains[1].residues


def test_modifications_replace_unknown_and_canonical_residues(monkeypatch):
    monkeypatch.setattr("mufold.models.promera.data.structure.residue_template", lambda *args: None)
    for seq in ("XK", "MK"):
        structure = build_structure(
            Assembly((Protein(seq, ids="A", modifications=[Modification(1, "SEP")]),), name="j")
        )
        assert [r.name for r in structure.chains[0].residues] == ["SEP", "LYS"]


def test_modified_dna_bases_override_canonical_lookup(monkeypatch):
    monkeypatch.setattr("mufold.models.promera.data.structure.residue_template", lambda *args: None)
    job = Assembly(
        (
            DNA("AUT", ids="A", modifications=[Modification(2, "DU")]),
            DNA("CIG", ids="B", modifications=[Modification(2, "DI")]),
        ),
        name="dna_mods",
    )
    structure = build_structure(job)
    assert [r.name for r in structure.chains[0].residues] == ["DA", "DU", "DT"]
    assert [r.name for r in structure.chains[1].residues] == ["DC", "DI", "DG"]


def test_alignments_become_each_chains_rows_and_empty_means_query_only(monkeypatch):
    monkeypatch.setattr("mufold.models.promera.data.structure.residue_template", lambda *args: None)
    a3m = ">q\nMKV\n>h1\nMKI\n>h2\nM-V\n"
    job = Assembly(
        (
            Protein("MKV", ids="A", unpaired_msa=a3m),
            Protein("MKV", ids="B", unpaired_msa="", paired_msa=a3m),
            Protein("MKV", ids="C", unpaired_msa=""),
            Protein("MKV", ids="D", paired_msa=""),
            Protein("MKV", ids="E"),
            DNA("ACG", ids="F"),
        ),
        name="j",
    )
    msas = load_msas(job, build_structure(job))
    assert len(msas["A"].letters) == 3
    assert len(msas["B"].letters) == 3
    assert [len(msas[c].letters) for c in "CDEF"] == [1, 1, 1, 1]
    assert Protein("MK", ids="A").has_msa() is False
    assert Protein("MK", ids="A", unpaired_msa="").has_msa() is True
    assert isinstance(Protein("MK", ids="A"), Polymer)
    np.testing.assert_array_equal(msas["A"].deletions, 0)


def test_unsupported_polymer_letter_raises_value_error(monkeypatch):
    monkeypatch.setattr("mufold.models.promera.data.structure.residue_template", lambda *args: None)
    with pytest.raises(ValueError, match="outside"):
        build_structure(Assembly((Protein("MBK", ids="A"),), name="bad"))


def test_rna_msa_auto_enabled_and_can_be_disabled(monkeypatch):
    monkeypatch.setattr("mufold.models.promera.data.structure.residue_template", lambda *args: None)
    job = Assembly((RNA("ACGU", ids="R", unpaired_msa=">q\nACGU\n>h1\nACGA\n"),), name="rna_msa")
    structure = build_structure(job)
    assert len(load_msas(job, structure)["R"].letters) == 2
    assert len(load_msas(job, structure, use_rna_msa=False)["R"].letters) == 1
