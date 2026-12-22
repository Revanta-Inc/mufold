import numpy as np
import pytest

from mufold.job import DNA, RNA, Assembly, Bond, Ligand, Protein
from mufold.models.simplefold2.data.constants import AF3_TOKEN_TO_IDX
from mufold.models.simplefold2.data.featurize import features_for_job, pad_features
from mufold.models.simplefold2.data.msa import parse_a3m_text, sample_msa_inputs
from mufold.padding import PadTo


def test_glycoprotein_covalent_bond_displaces_leaving_atoms():
    job = Assembly(
        [
            Protein("MGNA", ids="A"),
            Ligand(["NAG", "NAG"], ids="G", branched=True),
        ],
        bonds=[
            Bond(("A", 3, "ND2"), ("G", 1, "C1")),
            Bond(("G", 1, "O4"), ("G", 2, "C1")),
        ],
    )
    prepared = features_for_job(job)
    aa = prepared.atom_array
    g_atoms = aa[aa.chain_id == "G"]
    # Both NAG residues drop their leaving O1 oxygen when C1 forms a covalent bond.
    assert "O1" not in g_atoms.atom_name.tolist()
    assert len(g_atoms) == 28
    # ASN-3 covalently bonded to NAG is atomized and shares G's asym_id.
    f = prepared.features
    asn_tokens = np.flatnonzero((f["entity_id"] == 0) & (f["residue_index"] == 2))
    assert len(asn_tokens) == 8
    assert bool(f["is_atomized"][asn_tokens].all())
    assert np.all(f["asym_id"][asn_tokens] == f["asym_id"][-1])
    # Non-trivial GraphLaplacian eigenvectors for the bonded glycan entity.
    assert np.abs(f["token_bonds_laplacian"][-28:]).max() > 0.1


def test_identical_chains_share_an_entity():
    split = features_for_job(
        Assembly([Protein("ACD", ids="A"), Ligand("GOL", ids="C"), Protein("ACD", ids="B"), Ligand("GOL", ids="D")])
    )
    assert split.prot_seq.count(":") == 3
    for name, expected in (("entity_id", [0, 1, 0, 1]), ("sym_id", [0, 0, 1, 1]), ("asym_id", [0, 1, 2, 3])):
        np.testing.assert_array_equal(split.features[name], np.repeat(expected, [3, 6, 3, 6]), err_msg=name)

    crosslinked = features_for_job(
        Assembly(
            [Protein("ACDC", ids="A"), Ligand("BME", ids="B")],
            bonds=[Bond(("A", 2, "SG"), ("B", 1, "C1")), Bond(("A", 4, "SG"), ("B", 1, "C2"))],
        )
    ).features
    np.testing.assert_array_equal(crosslinked["sym_id"][:14], crosslinked["asym_id"][:14])


@pytest.mark.parametrize(
    ("code", "flag", "restype", "seq"),
    [("GLU", "is_protein", "GLU", "E"), ("GDP", "is_rna", "UNK", "G"), ("ATP", "is_ligand", "UNK", None)],
)
def test_free_ligand_tokens_follow_their_component_type(code, flag, restype, seq):
    prepared = features_for_job(Assembly([Protein("ACD", ids="A"), Ligand(code, ids="B")]))
    f = prepared.features
    for name in ("is_protein", "is_rna", "is_dna", "is_ligand"):
        assert bool((f[name][3:] == (name == flag)).all()), name
    assert set(f["restype"][3:].argmax(-1).tolist()) == {AF3_TOKEN_TO_IDX[restype]}
    assert prepared.full_seqs.get("B") == seq
    if seq:
        np.testing.assert_array_equal(prepared.seq_scatter_idxs["B"], np.arange(3, prepared.n_token))
        np.testing.assert_array_equal(prepared.seq_gather_idxs["B"], 0)


def test_msa_parsing_sampling_and_e1_tokenization():
    a3m = ">q\nMKTAY\n>h1\nM-TaaAY\n>h2\nMKSAY\n>h3\nMKTA-\n>h4\n-----\n"
    arr = parse_a3m_text(a3m)
    assert arr.shape == (5, 5)
    job = Assembly([Protein("MKTAY", ids="A", unpaired_msa=a3m)])
    prepared = features_for_job(job)
    assert "A" in prepared.chain_msas
    for n_msa, kept in ((2, 2), (4, 3)):
        msa_in = sample_msa_inputs(
            full_seqs=prepared.full_seqs,
            seq_scatter_idxs=prepared.seq_scatter_idxs,
            chain_msas=prepared.chain_msas,
            rng=np.random.default_rng(7),
            n_msa=n_msa,
        )
        assert msa_in["e1_chains"] == ["A"]
        assert msa_in["msa_contexts"]["A"].count(",") == kept
        assert int(msa_in["e1_query_mask"][0].sum()) == 5


def test_pad_features_preserves_real_count_and_masks():
    job = Assembly([Protein("MGAC", ids="A"), DNA("AC", ids="B"), RNA("GU", ids="C")])
    prepared = features_for_job(job)
    pad = PadTo(tokens=prepared.n_token + 4, atoms=prepared.n_atom + 16)
    padded = pad_features(prepared.features, pad)
    assert len(padded["residue_index"]) == pad.tokens
    assert len(padded["ref_pos"]) == pad.atoms
    assert int(padded["max_num_tokens"]) == prepared.n_token
    assert int(padded["token_pad_mask"].sum()) == prepared.n_token
    assert int(padded["atom_pad_mask"].sum()) == prepared.n_atom
    assert np.all(padded["ref_space_uid"][prepared.n_atom :] < 0)


def test_input_capabilities_reject_unsupported_inputs_and_allow_fetched_paired_msa(monkeypatch):
    from mufold import Template
    from mufold.models.simplefold2.data import structure as sf_structure
    from mufold.tests.test_templates import chain as template_chain

    for job, msg in (
        (
            Assembly([Protein("GA", ids="A", templates=[Template(template_chain([1, 2], ["GLY", "ALA"]), "A")])]),
            "templates",
        ),
        (Assembly([RNA("GU", ids="A", unpaired_msa=">q\nGU\n")]), "RNA MSA"),
        (Assembly([Protein("GA:AC", ids="A")]), "chain breaks"),
        (Assembly([Protein("GA", ids="A", paired_msa=">q\nGA\n>h1\nGG\n")]), "paired_msa"),
    ):
        with pytest.raises(ValueError, match=msg):
            features_for_job(job)

    monkeypatch.setattr(sf_structure, "ccd_entry", lambda _: (_ for _ in ()).throw(RuntimeError("reached_ccd")))
    with pytest.raises(RuntimeError, match="reached_ccd"):
        sf_structure.build_structure(
            Assembly([Protein("GA", ids="A", unpaired_msa=">q\nGA\n>h1\nGG\n", paired_msa=">q\nGA\n>p1\nGA\n")])
        )
