import json
from pathlib import Path

import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein, fetch_msas, msa_server
from mufold.models.bioemu2.data import features_for_job
from mufold.models.bioemu2.data.pipeline import TOKEN_IDS
from mufold.msa_server import ChainAlignments

FIXTURES = Path(__file__).parent / "fixtures"
LETTERS = {1: "-"} | {token: letter for letter, token in TOKEN_IDS.items()}


def a3m(*rows):
    return "".join(f">{index}\n{row}\n" for index, row in enumerate(rows))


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


DUPLICATE_PARTNERS = [
    Protein("ACD", unpaired_msa=a3m("ACD", "TTT"), paired_msa=a3m("ACD", "ACD", "ACD", "WCD")),
    Protein("GW", unpaired_msa=a3m("GW", "G-", "GG"), paired_msa=a3m("GW", "AW", "FW", "GW")),
]
SPECIES_MISSING_IN_ONE_CHAIN = [
    Protein("AC", paired_msa=a3m("AC", "AA", "--", "DD")),
    Protein("GW", paired_msa=a3m("GW", "--", "--", "LL")),
    Protein("HH", paired_msa=a3m("HH", "MM", "--", "PP")),
]
ONE_CHAIN_WITHOUT_HOMOLOGS = [Protein("ACD", unpaired_msa=a3m("ACD", "ACE", "ACF")), Protein("GW")]


@pytest.mark.parametrize(
    ("chains", "max_rows", "expected", "n_paired"),
    [
        (DUPLICATE_PARTNERS, 3, ["ACDGW", "ACDAW", "ACDFW"], 3),
        (DUPLICATE_PARTNERS, 6, ["ACDGW", "ACDAW", "ACDFW", "WCDGW", "TTTG-", "---GG"], 4),
        (SPECIES_MISSING_IN_ONE_CHAIN, 6, ["ACGWHH", "AA--MM", "DDLLPP"], 3),
        (ONE_CHAIN_WITHOUT_HOMOLOGS, 6, ["ACDGW", "ACE--", "ACF--"], 1),
    ],
)
def test_msa_rows_keep_cross_chain_partners_and_row_budget(chains, max_rows, expected, n_paired):
    features = features_for_job(Assembly(chains), msa_max_rows=max_rows).features
    assert ["".join(LETTERS[token] for token in row) for row in features["msa"].argmax(-1).tolist()] == expected
    flags = np.arange(len(expected)) < n_paired
    np.testing.assert_array_equal(features["msa_paired"], np.repeat(flags[:, None], len(expected[0]), axis=1))
    np.testing.assert_allclose(features["profile"], features["msa"].mean(0), rtol=1e-6)


def test_fetch_msas_keeps_the_supplied_alignment_of_a_repeated_sequence(monkeypatch):
    def fetch(sequences, *, pairing, host_url, **_):
        assert (sequences, pairing, host_url) == (["ACD", "GW"], False, "https://example.test/msa")
        return {seq: ChainAlignments(a3m(seq, seq), None) for seq in sequences}

    monkeypatch.setattr(msa_server, "fetch_alignments", fetch)
    supplied = Protein("ACD", ids="A", paired_msa=a3m("ACD"))
    job = Assembly([supplied, Protein("ACD", ids="B"), Protein("GW", ids="C")])
    result = fetch_msas(job, pairing=False, host_url="https://example.test/msa")
    assert result.components[0] is supplied
    assert result.components[1].unpaired_msa == a3m("ACD", "ACD")


def test_unknown_residue_x_uses_unk_template_and_unsupported_input_is_rejected():
    prep = features_for_job(Assembly([Protein("GXW", ids="A")]), window_size=4)
    tokens = [TOKEN_IDS[letter] for letter in "GXW"]
    assert prep.features["res_type"].tolist() == tokens
    assert prep.features["msa"][0].argmax(-1).tolist() == tokens
    is_x = prep.atom_array.res_id == 2
    assert prep.atom_array.res_name[is_x].tolist() == ["UNK"] * 5
    assert prep.atom_array.atom_name[is_x].tolist() == ["N", "CA", "C", "O", "CB"]
    assert prep.atom_array.atom_name[prep.features["token_center_atom_index"][1]] == "CA"
    assert prep.atom_array.atom_name[prep.features["distogram_index"][1]] == "CB"
    # N-CA, CA-C, CA-CB and C=O, plus the peptide bonds to G and W.
    assert is_x[prep.atom_array.bonds.as_array()[:, :2]].any(axis=1).sum() == 6

    for bad in ("GBW", "gxw"):
        with pytest.raises(ValueError, match="canonical uppercase amino acids or 'X'"):
            features_for_job(Assembly([Protein(bad)]))
    with pytest.raises(ValueError, match="ligand"):
        features_for_job(Assembly([Protein("GW"), Ligand("ATP")]))
