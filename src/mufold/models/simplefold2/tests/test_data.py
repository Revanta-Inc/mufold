import numpy as np

from mufold.job import DNA, RNA, Assembly, Bond, Ligand, Protein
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


def test_msa_parsing_sampling_and_e1_tokenization():
    a3m = ">q\nMKTAY\n>h1\nM-TaaAY\n>h2\nMKSAY\n>h3\nMKTA-\n"
    arr = parse_a3m_text(a3m)
    assert arr.shape == (4, 5)
    job = Assembly([Protein("MKTAY", ids="A", unpaired_msa=a3m)])
    prepared = features_for_job(job)
    assert "A" in prepared.chain_msas
    msa_in = sample_msa_inputs(
        full_seqs=prepared.full_seqs,
        seq_scatter_idxs=prepared.seq_scatter_idxs,
        chain_msas=prepared.chain_msas,
        rng=np.random.default_rng(7),
        n_msa=2,
    )
    assert msa_in["e1_chains"] == ["A"]
    assert msa_in["msa_contexts"]["A"].count(",") == 2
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
