import jax
import numpy as np
import pytest

from mufold import DNA, RNA, Assembly, Component, Ligand, Modification, Polymer, Protein
from mufold.models.promera.data.features import features_for_job, load_msas
from mufold.models.promera.data.msa import pair_msas
from mufold.models.promera.data.structure import build_structure
from mufold.models.promera.inference import _prepare_job
from mufold.models.promera.tests._tiny import small_templates as small_templates
from mufold.soft import SoftInputs, SoftSequence
from mufold.tests._helpers import CUSTOM_AA_CIF

pytestmark = pytest.mark.usefixtures("small_templates")


def features(*entries, epitopes=None):
    return features_for_job(Assembly(entries), epitopes=epitopes, rng=np.random.RandomState(7))


def paired(chain_id, *headers):
    return Protein("ACDE", ids=chain_id, paired_msa=">q\nACDE\n" + "".join(f">{h}\nACD-\n" for h in headers))


def test_copies_share_an_entity_and_chains_follow_entry_order():
    job = Assembly((Protein("MK", ids=("A", "B")), Ligand("ZN", ids="L"), Protein("MK", ids="C")))
    chains = build_structure(job).chains
    assert [(c.asym_id, c.entity_id) for c in chains] == [("A", 1), ("B", 1), ("L", 2), ("C", 3)]
    assert chains[0].residues is chains[1].residues


def test_modifications_replace_unknown_and_canonical_residues():
    for seq in ("XK", "MK"):
        structure = build_structure(Assembly((Protein(seq, ids="A", modifications=[Modification(1, "SEP")]),)))
        assert [r.name for r in structure.chains[0].residues] == ["SEP", "LYS"]


def test_modified_dna_bases_override_canonical_lookup():
    job = Assembly(
        (
            DNA("AUT", ids="A", modifications=[Modification(2, "DU")]),
            DNA("CIG", ids="B", modifications=[Modification(2, "DI")]),
        ),
    )
    structure = build_structure(job)
    assert [r.name for r in structure.chains[0].residues] == ["DA", "DU", "DT"]
    assert [r.name for r in structure.chains[1].residues] == ["DC", "DI", "DG"]


def test_alignments_become_each_chains_rows_and_empty_means_query_only():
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
    )
    msas = load_msas(job, build_structure(job))
    assert len(msas["A"].letters) == 3
    assert len(msas["B"].letters) == 3
    assert [len(msas[c].letters) for c in "CDEF"] == [1, 1, 1, 1]
    assert Protein("MK", ids="A").has_msa() is False
    assert Protein("MK", ids="A", unpaired_msa="").has_msa() is True
    assert isinstance(Protein("MK", ids="A"), Polymer)
    np.testing.assert_array_equal(msas["A"].deletions, 0)


@pytest.mark.parametrize(
    ("entry", "epitopes", "message"),
    [
        (Protein("MBK", ids="T"), None, "outside"),
        (
            Ligand(Component.from_cif(CUSTOM_AA_CIF.replace("CB", "CBETA")), ids="T"),
            None,
            "atom name 'CBETA' is longer than 4 characters",
        ),
        *((Protein("AG", ids="T"), {"T": epitope}, "epitope") for epitope in ([0], [3], [1.5], [True])),
        (Protein("AG", ids="T"), {"Z": [1]}, "unknown chain"),
    ],
)
def test_input_the_features_cannot_hold_is_refused(entry, epitopes, message):
    with pytest.raises(ValueError, match=message):
        features(entry, epitopes=epitopes)


def test_unkeyed_paired_rows_pair_by_row_number_and_never_with_a_taxonomy_id():
    job = Assembly((paired("A", "r", "r"), paired("B", "r", "r"), paired("C", "UniRef100_X_2", "UniRef100_Y_1")))
    rows, flags = pair_msas(load_msas(job, build_structure(job)))
    assert rows.tolist() == [[0, 0, 0], [1, 1, -1], [2, 2, -1], [-1, -1, 1], [-1, -1, 2]]
    assert flags.tolist() == [[1, 1, 1], [1, 1, 0], [1, 1, 0], [0, 0, 0], [0, 0, 0]]


def test_rna_msa_auto_enabled_and_can_be_disabled():
    job = Assembly((RNA("ACGU", ids="R", unpaired_msa=">q\nACGU\n>h1\nACGA\n"),))
    structure = build_structure(job)
    assert len(load_msas(job, structure)["R"].letters) == 2
    assert len(load_msas(job, structure, use_rna_msa=False)["R"].letters) == 1


def test_a_soft_query_weighs_one_row_of_its_chains_whole_alignment():
    job = Assembly((paired("A", *["UniRef100_X_9"] * 5), paired("B", "UniRef100_X_9")))
    soft = SoftSequence("A", [{"W": 1.0}], positions=[1])
    built, soft_features, _ = _prepare_job(
        job,
        k_feat=jax.random.key(0),
        taxonomy=None,
        epitopes=None,
        conditioning=None,
        pad_to=None,
        soft_inputs=SoftInputs(soft, straight_through=(), atom_topology="base_sequence"),
    )
    assert len(built.features["msa"]) == 2
    moved = np.asarray(soft_features["profile"]) - built.features["profile"]
    np.testing.assert_allclose((moved[0].max(), moved[0].min()), (1 / 6, -1 / 6), rtol=1e-6)
    assert not moved[1:].any()


def test_epitopes_use_chain_local_one_based_positions():
    baseline = features(Protein("XX", ids="B"), Protein("AGEL", ids="T")).features
    built = features(Protein("XX", ids="B"), Protein("AGEL", ids="T"), epitopes={"T": [1, 3, 3]})
    actual = built.features
    np.testing.assert_array_equal(np.flatnonzero(actual["is_epitope"]), [2, 4])
    np.testing.assert_array_equal(actual["is_epitope"], built.host["is_epitope"])
    for key in baseline.keys() - {"is_epitope"}:
        np.testing.assert_array_equal(actual[key], baseline[key], err_msg=key)
    assert not baseline["is_epitope"].any()
    assert (
        not features(Protein("XX", ids="B"), Protein("AGEL", ids="T"), epitopes={"T": []}).features["is_epitope"].any()
    )


def test_atomized_residue_flags_all_its_tokens_without_changing_other_chains():
    built = features(
        Protein("XG", ids="M", modifications=[Modification(1, "SEP")]),
        Protein("AE", ids="T"),
        epitopes={"M": [1], "T": [2]},
    )
    host = built.host
    first_residue = (host["asym_id_"] == "M") & (host["residue_index"] == 1)
    assert first_residue.sum() > 1
    expected = first_residue | ((host["asym_id_"] == "T") & (host["residue_index"] == 2))
    np.testing.assert_array_equal(built.features["is_epitope"].astype(bool), expected)


def test_per_chain_epitopes_select_target_copies():
    built = features(Protein("AG", ids=["T1", "T2"]), epitopes={"T1": [2], "T2": [2]})
    flagged = built.host["is_epitope"].astype(bool)
    np.testing.assert_array_equal(flagged, built.host["residue_index"] == 2)
    assert flagged.sum() == 2
