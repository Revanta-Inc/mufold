import warnings
from pathlib import Path

import numpy as np
import pytest

from mufold.models.boltz2.data import msa as msa_mod
from mufold.models.boltz2.data.msa import (
    MAX_PAIRED_SEQS,
    MAX_TOTAL_SEQS,
    ChainMSA,
    affinity_msa_features,
    chain_msa_from_a3m,
    fetch_server_msas,
    msa_features,
    server_msa_rows,
)
from mufold.models.boltz2.tests._fixtures import features, load_fixture

FIXTURES = Path(__file__).parent / "fixtures" / "msa"
CASES = sorted(p.stem for p in FIXTURES.glob("*.npz"))
FLOAT_ATOL = 1e-6


def chain_msas(f: dict[str, np.ndarray]) -> dict[int, ChainMSA]:
    out: dict[int, ChainMSA] = {}
    if "in.server.entities" in f:
        per_entity = [
            ChainMSA.from_rows(server_msa_rows(str(p) or None, str(u)))
            for p, u in zip(f["in.server.paired"], f["in.server.unpaired"], strict=True)
        ]
        for c, e in enumerate(f["in.server.chain_entity"]):
            if e >= 0:
                out[c] = per_entity[e]
    for key in f:
        if key.startswith("in.a3m."):
            out[int(key.split(".")[2])] = ChainMSA.from_a3m(str(f[key]))
        elif key.startswith("in.csv.") and key.endswith(".keys"):
            c = int(key.split(".")[2])
            keys = [None if k == "" else int(k) for k in f[key]]
            out[c] = ChainMSA.from_rows(zip(keys, map(str, f[f"in.csv.{c}.seqs"]), strict=True))
    return out


def inputs(
    f: dict[str, np.ndarray], crop: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    idx = f["in.crop"] if crop else slice(None)
    asym, res_idx = f["in.token_asym_id"][idx], f["in.token_res_idx"][idx]
    mol_type = f["in.token_mol_type"][idx]
    res_types = {int(k.split(".")[2]): v for k, v in f.items() if k.startswith("in.res_type.")}
    return asym, res_idx, mol_type, res_types


def assert_features(got: dict[str, np.ndarray], want: dict[str, np.ndarray]) -> None:
    assert set(got) == set(want)
    for k, w in want.items():
        g = got[k]
        assert g.shape == w.shape, (k, g.shape, w.shape)
        if k == "msa":
            assert g.dtype == np.int64
            np.testing.assert_array_equal(g, w.astype(np.int64), err_msg=k)
        elif w.dtype.kind in "biu" or k == "msa_paired":
            assert g.dtype == w.dtype, (k, g.dtype, w.dtype)
            np.testing.assert_array_equal(g, w, err_msg=k)
        else:
            assert g.dtype == w.dtype, (k, g.dtype, w.dtype)
            np.testing.assert_allclose(g, w, rtol=0, atol=FLOAT_ATOL, err_msg=k)


@pytest.mark.parametrize("case", CASES)
def test_parsed_msa_matches_reference(case):
    f = load_fixture("msa", case)
    for c, m in chain_msas(f).items():
        prefix = f"ref.msa.{c}."
        if f"{prefix}residues" not in f:
            continue
        res_start, res_end = f[f"{prefix}seq_res_start"], f[f"{prefix}seq_res_end"]
        residues = np.stack([f[f"{prefix}residues"][s:e] for s, e in zip(res_start, res_end, strict=True)])
        deletions = np.zeros_like(residues, dtype=np.int16)
        spans = zip(f[f"{prefix}seq_del_start"], f[f"{prefix}seq_del_end"], strict=True)
        for row, (s, e) in enumerate(spans):
            deletions[row, f[f"{prefix}del_res_idx"][s:e]] = f[f"{prefix}del_count"][s:e]
        np.testing.assert_array_equal(f[f"{prefix}seq_seq_idx"], np.arange(len(res_start)))
        np.testing.assert_array_equal(m.residues, residues)
        np.testing.assert_array_equal(m.deletions, deletions)
        np.testing.assert_array_equal(m.keys, f[f"{prefix}seq_taxonomy"])
        assert m.residues.dtype == np.int8
        assert m.keys.dtype == np.int32


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("zero_deletions", [False, True], ids=["v20", "stock"])
def test_msa_features_match_reference(case, zero_deletions):
    f = load_fixture("msa", case)
    variant = "stock" if zero_deletions else "v20"
    msas = chain_msas(f)
    runs = [False, True] if "in.crop" in f else [False]
    for crop in runs:
        args = (*inputs(f, crop), msas)
        prefix = "crop_" if crop else ""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = msa_features(*args, zero_deletions=zero_deletions)
            got_aff = affinity_msa_features(*args, zero_deletions=zero_deletions)
        assert bool(caught) == (case == "mixed" and not crop)
        assert_features(got, features(f, f"out.{prefix}{variant}."))
        assert_features(got_aff, features(f, f"out.{prefix}affinity_{variant}."))


def test_paired_rows_repeat_in_unpaired_block():
    keys = {0: np.array([0, 5, 6, -1]), 1: np.array([0, 5, 6])}
    pairing, is_paired = msa_mod._pair_rows([0, 1], keys, max_seqs=100)
    np.testing.assert_array_equal(pairing, [[0, 0], [0, 0], [1, 1], [2, 2], [1, 1], [2, 2], [3, -1]])
    np.testing.assert_array_equal(is_paired[:, 0], [1, 1, 1, 1, 0, 0, 0])


def test_pairing_fills_missing_chains_from_available_rows():
    keys = {0: np.array([0, 7, 9, 9]), 1: np.array([0, 7, -1]), 2: np.array([0, 9, -1])}
    pairing, is_paired = msa_mod._pair_rows([0, 1, 2], keys, max_seqs=100)
    np.testing.assert_array_equal(
        pairing,
        [
            [0, 0, 0],
            [0, 0, 0],
            [1, 1, 1],
            [2, 1, 1],
            [3, 2, 1],
            [1, -1, 2],
            [2, -1, -1],
            [3, -1, -1],
        ],
    )
    np.testing.assert_array_equal(is_paired[:5], [[1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 0, 1], [1, 0, 1]])
    assert not is_paired[5:].any()


def test_unkeyed_rows_pair_across_chains_but_not_with_taxonomy_ids():
    names: dict[str, int] = {}
    texts = (">q\nACDE\n>r\nAAAA\n>r\nCCCC\n", ">q\nKLMN\n>r\nKKKK\n>r\nLLLL\n", ">q\nGGGG\n>UniRef100_X_2\nSSSS\n")
    a, b, c = (chain_msa_from_a3m(None, text, species_ids=names).keys.tolist() for text in texts)
    assert a == b
    assert c == [-1, 2]
    assert 2 not in a


def test_deletion_value_formula():
    m = ChainMSA.from_rows([(None, "ACD"), (None, "AaaaCD")])
    got = msa_features(np.zeros(3), np.arange(3), np.zeros(3), {0: np.array([2, 6, 5])}, {0: m})
    d = np.array([0, 3, 0], np.float32)
    np.testing.assert_allclose(got["deletion_value"][1], np.pi / 2 * np.arctan(d / 3), rtol=1e-7)


def test_from_rows_dedupes_by_ungapped_upper_sequence_and_caps():
    rows = [(0, "ACDE"), (3, "A-DE"), (4, "ACDE"), (5, "AC-E"), (6, "-CDE"), (7, "a-cDE")]
    m = ChainMSA.from_rows(rows)
    np.testing.assert_array_equal(m.keys, [0, 3, 5, 6])
    assert ChainMSA.from_rows([(None, "ACDE"), (None, "AC-E"), (None, "A--E")], max_seqs=2).num_rows == 2


def test_from_rows_rejects_ragged_rows():
    with pytest.raises(ValueError, match="columns"):
        ChainMSA.from_rows([(None, "ACDE"), (None, "ACD")])
    with pytest.raises(ValueError, match="unexpected"):
        ChainMSA.from_rows([(None, "AC.E")])


def test_a3m_joins_wrapped_lines_and_skips_comments():
    m = ChainMSA.from_a3m("#comment\n>q\nACD\nEF\n>h1 desc\nAC-EF\n>empty\n")
    assert m.num_rows == 2
    assert m.length == 5
    np.testing.assert_array_equal(m.keys, [-1, -1])


def test_server_rows_caps_and_drops_gap_rows():
    q = "ACDE"
    paired = "".join(f">{k}\n{'----' if k % 3 == 1 else q}\n" for k in range(MAX_PAIRED_SEQS + 5))
    unpaired = "".join(f">{k}\nAC{k:02d}\n" for k in range(MAX_TOTAL_SEQS))
    rows = server_msa_rows(paired, unpaired)
    n_paired = sum(1 for k in range(MAX_PAIRED_SEQS) if k % 3 != 1)
    assert [k for k, _ in rows[:n_paired]] == [k for k in range(MAX_PAIRED_SEQS) if k % 3 != 1]
    assert len(rows) == n_paired + (MAX_TOTAL_SEQS - n_paired) - 1
    assert rows[n_paired] == (-1, "AC01")
    assert server_msa_rows(None, ">q\nACDE\n>h\nAC-E\n") == [(-1, "ACDE"), (-1, "AC-E")]


def test_fetch_server_msas_searches_like_boltz(monkeypatch):
    calls = []

    def fake(seqs, *, pairing=False, use_env=True, pairing_strategy="greedy", **_):
        calls.append((tuple(seqs), pairing, use_env, pairing_strategy))
        return [f">101\n{s}\n>h\n{s[:-1]}-\n" for s in seqs]

    monkeypatch.setattr(msa_mod, "run_mmseqs2", fake)
    out = fetch_server_msas(["ACDE", "FGHIK"], pairing_strategy="complete")
    assert calls == [
        (("ACDE", "FGHIK"), True, True, "complete"),
        (("ACDE", "FGHIK"), False, True, "greedy"),
    ]
    np.testing.assert_array_equal(out[0].keys, [0, 1])
    calls.clear()
    (single,) = fetch_server_msas(["ACDE"])
    assert calls == [(("ACDE",), False, True, "greedy")]
    np.testing.assert_array_equal(single.keys, [-1, -1])
    with pytest.raises(ValueError, match="distinct"):
        fetch_server_msas(["ACDE", "ACDE"])


def test_non_protein_chain_takes_no_msa():
    m = ChainMSA.from_rows([(None, "AC")])
    with pytest.raises(ValueError, match="not a protein"):
        msa_features(np.zeros(2), np.arange(2), np.full(2, 2), {0: np.array([23, 25])}, {0: m})


def test_mismatched_msa_falls_back_to_single_sequence():
    m = ChainMSA.from_rows([(None, "ACD"), (None, "AC-")])
    with pytest.warns(UserWarning, match="single-sequence"):
        got = msa_features(np.zeros(3), np.arange(3), np.zeros(3), {0: np.array([2, 6, 6])}, {0: m})
    assert got["msa"].shape == (1, 3)
    np.testing.assert_array_equal(got["msa"][0], [2, 6, 6])
