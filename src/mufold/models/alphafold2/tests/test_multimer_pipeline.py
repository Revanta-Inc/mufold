import builtins
import json
import re
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from mufold.models.alphafold2.data import msa_pairing
from mufold.models.alphafold2.data.features import make_msa_features, parse_a3m
from mufold.models.alphafold2.data.multimer import (
    ChainInput,
    Pairing,
    build_features,
    chains_from_alignments,
    int_id_to_str_id,
)

FIXTURES = Path(__file__).parent / "fixtures" / "pipeline"
CASES = ("multimer_heterodimer", "multimer_homodimer", "multimer_heterotrimer", "multimer_a2b")
EXPECTED_KEYS = {
    "aatype",
    "all_atom_mask",
    "all_atom_positions",
    "assembly_num_chains",
    "asym_id",
    "bert_mask",
    "cluster_bias_mask",
    "deletion_matrix",
    "deletion_mean",
    "entity_id",
    "entity_mask",
    "msa",
    "msa_mask",
    "num_alignments",
    "num_templates",
    "residue_index",
    "seq_length",
    "seq_mask",
    "sym_id",
    "template_aatype",
    "template_all_atom_mask",
    "template_all_atom_positions",
}


def load_case(name: str) -> tuple[list[ChainInput], Pairing, dict[str, np.ndarray]]:
    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        case = json.loads(str(data["case"]))
        expected = {k.removeprefix("output:"): data[k] for k in data.files if k.startswith("output:")}
        arrays = {k: data[k] for k in data.files if k.startswith("template:")}
    chains = []
    for i, c in enumerate(case["chains"]):
        templates = None
        if c.get("templates"):
            templates = {k.split(":", 2)[2]: v for k, v in arrays.items() if k.startswith(f"template:{i}:")}
            for k, strings in c["template_strings"].items():
                templates[k] = np.array([s.encode() for s in strings], dtype=object)
        chains.append(
            ChainInput(
                c["sequence"],
                unpaired_msas=tuple(c["unpaired"]),
                paired_msa=c["paired"],
                templates=templates,
            )
        )
    return chains, cast(Pairing, case["pairing"]), expected


def assert_features_equal(actual: dict, expected: dict) -> None:
    assert set(actual) == set(expected), sorted(set(actual) ^ set(expected))
    for k, v in expected.items():
        a = np.asarray(actual[k])
        assert a.dtype == v.dtype, f"{k}: dtype {a.dtype} != {v.dtype}"
        assert a.shape == v.shape, f"{k}: shape {a.shape} != {v.shape}"
        assert np.array_equal(a, v), f"{k}: {np.sum(a != v)} values differ"


@pytest.mark.parametrize("name", [*CASES, "multimer_rows"])
def test_matches_deepmind(name: str):
    chains, pairing, expected = load_case(name)
    assert set(expected) == EXPECTED_KEYS
    assert_features_equal(build_features(chains, pairing=pairing), expected)


def test_blank_template_is_alanine():
    seq = "MKTAYIAKQR"
    out = build_features([ChainInput(seq), ChainInput("GSHMLE")])
    assert int(out["num_templates"]) == 1
    np.testing.assert_array_equal(out["template_aatype"], 0)
    assert not out["template_all_atom_mask"].any()


def test_unpaired_query_row_is_removed_by_deduplication():
    a, b = "MKTAYIAKQR", "GSHMLE"
    out = build_features([ChainInput(a), ChainInput(b)])
    assert out["num_alignments"] == 1
    np.testing.assert_array_equal(out["cluster_bias_mask"][:2], [1.0, 0.0])


def _species_chain(seq: str, species_counts: list[tuple[str, int]]) -> dict:
    rows = [(f"chain_{seq[:3]}", seq)]
    for species, count in species_counts:
        for i in range(count):
            mutant = seq[: i % len(seq)] + "-" + seq[i % len(seq) + 1 :]
            rows.append((f"tr|A0A{i:06d}|A0A{i:06d}_{species}", mutant + ""))
    text = "".join(f">{h}\n{s}\n" for h, s in rows)
    feats = make_msa_features([parse_a3m(text)], deduplicate=False)
    return {f"{k}_all_seq": v for k, v in feats.items() if k != "num_alignments"}


def test_species_with_more_than_600_hits_is_not_paired():
    a = _species_chain("MKTAYIAKQRQISFVKSHFSRQ", [("HUMAN", 601), ("MOUSE", 2)])
    b = _species_chain("GSHMLEDPVNAAIVTG", [("HUMAN", 1), ("MOUSE", 3)])
    rows = msa_pairing.reorder_paired_rows(msa_pairing.pair_sequences([a, b]))
    species_a = a["msa_species_identifiers_all_seq"][rows[:, 0]]
    assert b"HUMAN" not in set(species_a)
    assert list(species_a).count(b"MOUSE") == 2


def test_paired_rows_ordered_by_wrapping_int64_product():
    pairs = {5: np.array([[0] * 5, [1, 1, 1, 1, 2], [8192] * 5])}
    rows = msa_pairing.reorder_paired_rows(pairs)
    np.testing.assert_array_equal(rows[:, 0], [0, 8192, 1])


def test_block_diag_keeps_32_bit_dtypes():
    out = msa_pairing.block_diag(np.ones((2, 2), np.int32), np.ones((1, 3), np.int32), pad_value=21)
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, [[1, 1, 21, 21, 21], [1, 1, 21, 21, 21], [21, 21, 1, 1, 1]])
    assert msa_pairing.block_diag(np.ones((1, 1))).dtype == np.float32


def test_int_id_to_str_id():
    assert [int_id_to_str_id(i) for i in (1, 26, 27, 28, 53)] == ["A", "Z", "AA", "BA", "AB"]


def _raw_server_texts(chains: list[ChainInput]) -> list[str]:
    raw = []
    for i, chain in enumerate(chains):
        assert isinstance(chain.paired_msa, str)
        text = re.sub(r"^>query$", f">{101 + i}", chain.paired_msa, flags=re.M)
        raw.append(re.sub(r"^>(UniRef100_[^_\t/]+)_\d+/", r">\1", text, flags=re.M))
    return raw


def test_rows_from_fetched_alignments():
    from mufold.msa_server import ChainAlignments, key_paired_rows

    chains, _, expected = load_case("multimer_rows")
    raw = _raw_server_texts(chains)
    assert raw[0] != chains[0].paired_msa
    alignments = {
        c.sequence: ChainAlignments(str(c.unpaired_msas[0]), key_paired_rows(r))
        for c, r in zip(chains, raw, strict=True)
    }
    for c in chains:
        assert alignments[c.sequence].paired == c.paired_msa
    inputs = chains_from_alignments([c.sequence for c in chains], alignments)
    assert_features_equal(build_features(inputs, pairing="rows"), expected)


def test_rows_pairing_touches_no_files(monkeypatch: pytest.MonkeyPatch):
    import mufold.msa_server  # noqa: F401

    chains, _, expected = load_case("multimer_rows")

    def no_open(*args, **kwargs):
        raise AssertionError(f"build_features opened a file: {args}")

    monkeypatch.setattr(builtins, "open", no_open)
    monkeypatch.setattr(Path, "open", no_open)
    assert_features_equal(build_features(chains, pairing="rows"), expected)


def test_rows_pairing_needs_keyed_headers():
    chains, _, _ = load_case("multimer_rows")
    raw = _raw_server_texts(chains)
    unkeyed = [ChainInput(c.sequence, c.unpaired_msas, r) for c, r in zip(chains, raw, strict=True)]
    with pytest.raises(ValueError, match="row keys"):
        build_features(unkeyed, pairing="rows")


def test_species_pairing_of_server_headers_pairs_only_the_queries():
    chains, _, rows_out = load_case("multimer_rows")
    out = build_features(chains, pairing="species")
    n_paired_rows = int((out["bert_mask"].sum(-1) == out["msa"].shape[1]).sum())
    assert n_paired_rows == 1
    assert int((rows_out["bert_mask"].sum(-1) == rows_out["msa"].shape[1]).sum()) > 30


def test_unknown_pairing_is_rejected():
    with pytest.raises(ValueError, match="unknown pairing"):
        build_features([ChainInput("MKTAYIAKQR"), ChainInput("GSHMLE")], pairing="taxa")  # ty: ignore[invalid-argument-type]
