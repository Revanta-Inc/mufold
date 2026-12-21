import json
from pathlib import Path

import numpy as np
import pytest

from mufold import Assembly, Protein, fetch_msas
from mufold.models.bioemu2.data import features_for_job

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parity
@pytest.mark.parametrize("name", ["monomer", "complex", "msa_unpaired", "msa_paired", "homomer"])
def test_pipeline(name):
    expected = dict(np.load(FIXTURES / f"pipeline_{name}.npz"))
    chains = json.loads(str(expected.pop("chains")))
    unpaired, paired = json.loads(str(expected.pop("unpaired"))), json.loads(str(expected.pop("paired")))
    job = Assembly(
        [
            Protein(seq, ids=chain, unpaired_msa=unpaired[chain], paired_msa=None if paired is None else paired[chain])
            for chain, seq in chains
        ],
    )
    prepared = features_for_job(job, window_size=4)
    assert set(prepared.features) == set(expected)
    for key, value in expected.items():
        np.testing.assert_allclose(prepared.features[key], value, atol=1e-7, rtol=1e-6, err_msg=key)
    assert prepared.n_token == len(expected["res_type"])
    assert prepared.n_atom == int(expected["num_nodes"][0])
    assert prepared.token_chain_id.tolist() == [chain for p, chain, _, _ in prepared.chains for _ in p.sequence]


@pytest.mark.parametrize("max_rows", [3, 6])
def test_duplicate_paired_rows_keep_cross_chain_partners_and_row_budget(max_rows):
    from mufold.models.bioemu2.data.pipeline import TOKEN_IDS

    a = Protein(
        "ACD",
        ids="A",
        unpaired_msa=">q\nACD\n>u\nTTT\n",
        paired_msa=">q\nACD\n>p1\nACD\n>p2\nACD\n>p3\nWCD\n",
    )
    b = Protein(
        "GW",
        ids="B",
        unpaired_msa=">q\nGW\n>u1\nG-\n>u2\nGG\n",
        paired_msa=">q\nGW\n>p1\nAW\n>p2\nFW\n>p3\nGW\n",
    )
    features = features_for_job(Assembly([a, b]), msa_max_rows=max_rows).features
    expected_rows = ["ACDGW", "ACDAW", "ACDFW", "WCDGW", "TTTG-", "---GG"][:max_rows]
    expected = np.asarray([[1 if letter == "-" else TOKEN_IDS[letter] for letter in row] for row in expected_rows])
    np.testing.assert_array_equal(features["msa"].argmax(-1), expected)
    np.testing.assert_array_equal(
        features["msa_paired"], np.broadcast_to((np.arange(max_rows) < 4)[:, None], expected.shape)
    )
    np.testing.assert_allclose(features["profile"], np.eye(33)[expected].mean(0), rtol=1e-6)


@pytest.mark.parametrize(
    ("unpaired", "paired"),
    [(">manual\nACD\n", None), (None, ">manual-pair\nACD\n"), ("", None), (None, "")],
)
def test_fetch_msas_preserves_explicit_alignments_for_repeated_sequences(monkeypatch, unpaired, paired):
    from mufold import msa_server
    from mufold.msa_server import ChainAlignments

    supplied = Protein("ACD", ids="A", unpaired_msa=unpaired, paired_msa=paired)
    missing = Protein("ACD", ids="B")
    other = Protein("GW", ids="C")
    calls = []

    def fetch(sequences, **kwargs):
        calls.append((sequences, kwargs))
        return {seq: ChainAlignments(f">fetched\n{seq}\n", f">fetched-pair\n{seq}\n") for seq in sequences}

    monkeypatch.setattr(msa_server, "fetch_alignments", fetch)
    job = Assembly([supplied, missing, other])
    result = fetch_msas(job, pairing=False, host_url="https://example.test/msa")
    assert len(calls) == 1
    assert calls[0][0] == ["ACD", "GW"]
    assert calls[0][1]["pairing"] is False
    assert calls[0][1]["host_url"] == "https://example.test/msa"
    assert result.components[0] is supplied
    assert result.components[0].unpaired_msa == unpaired
    assert result.components[0].paired_msa == paired
    assert result.components[1].unpaired_msa == ">fetched\nACD\n"
    assert result.components[2].paired_msa == ">fetched-pair\nGW\n"
    assert job.components[1] is missing
    assert missing.unpaired_msa is None
    explicit = Assembly([supplied])
    assert fetch_msas(explicit) is explicit
    assert len(calls) == 1


def test_unknown_residue_x_uses_unk_template_and_rejects_other_noncanonical_letters():
    from mufold.models.bioemu2.data.pipeline import TOKEN_IDS

    prep = features_for_job(Assembly([Protein("GXW", ids="A")]), window_size=4)
    assert prep.features["res_type"].tolist() == [TOKEN_IDS["G"], 22, TOKEN_IDS["W"]]
    assert prep.features["msa"][0].argmax(-1).tolist() == [TOKEN_IDS["G"], 22, TOKEN_IDS["W"]]
    x_atoms = prep.atom_array[prep.atom_array.res_id == 2]
    assert x_atoms.res_name.tolist() == ["UNK"] * 5
    assert x_atoms.atom_name.tolist() == ["N", "CA", "C", "O", "CB"]
    assert prep.atom_array.atom_name[prep.features["token_center_atom_index"][1]] == "CA"
    assert prep.atom_array.atom_name[prep.features["distogram_index"][1]] == "CB"
    assert prep.atom_array.bonds is not None
    x_indices = set(np.flatnonzero(prep.atom_array.res_id == 2).tolist())
    x_bonds = {
        (int(i), int(j)) for i, j, _ in prep.atom_array.bonds.as_array() if int(i) in x_indices or int(j) in x_indices
    }
    # 4 intra-residue UNK bonds (N-CA, CA-C, CA-CB, C=O) + 2 peptide bonds to G and W.
    assert len(x_bonds) == 6

    for bad in ("GBW", "gxw"):
        with pytest.raises(ValueError, match="canonical uppercase amino acids or 'X'"):
            features_for_job(Assembly([Protein(bad, ids="A")]))
