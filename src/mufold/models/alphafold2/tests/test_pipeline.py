import json
import re
from functools import cache
from typing import cast

import numpy as np
import pytest

from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.data import msa_pairing, tf_math
from mufold.models.alphafold2.data.features import make_msa_features, parse_a3m
from mufold.models.alphafold2.data.monomer import process_features
from mufold.models.alphafold2.data.multimer import (
    ChainInput,
    Pairing,
    build_features,
    chains_from_alignments,
    take_residues,
)
from mufold.models.alphafold2.data.tf_random import (
    StatefulRandom,
    categorical,
    op_seeds,
    random_shuffle,
    shard_starts,
    uniform,
    uniform_int32,
)
from mufold.models.alphafold2.tests.parity import FIXTURES, load_fixture, read_npz

_NOT_CASES = {"monomer_features", "monomer_tf_random", "monomer_tf_math"}
MONOMER_CASES = sorted(p.stem for p in (FIXTURES / "pipeline").glob("monomer_*.npz") if p.stem not in _NOT_CASES)
MULTIMER_CASES = (
    "multimer_heterodimer",
    "multimer_homodimer",
    "multimer_heterotrimer",
    "multimer_a2b",
    "multimer_rows",
)
_ROW_AXES = {
    "bert_mask": "msa",
    "msa_feat": "msa",
    "msa_mask": "msa",
    "msa_row_mask": "msa",
    "true_msa": "msa",
    "extra_deletion_value": "extra",
    "extra_has_deletion": "extra",
    "extra_msa": "extra",
    "extra_msa_mask": "extra",
    "extra_msa_row_mask": "extra",
}


def load_multimer_case(name: str) -> tuple[list[ChainInput], Pairing, dict[str, np.ndarray]]:
    groups, _ = read_npz("pipeline", name)
    case, arrays = json.loads(str(groups["case"][""])), groups.get("template", {})
    chains = []
    for i, c in enumerate(case["chains"]):
        templates = None
        if c.get("templates"):
            templates = {k.partition(":")[2]: v for k, v in arrays.items() if k.startswith(f"{i}:")}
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
    return chains, cast(Pairing, case["pairing"]), groups["output"]


@cache
def _monomer_case(name: str) -> tuple[dict, dict, dict]:
    f = load_fixture("pipeline", name)
    raw = {k: v.astype(object) if v.dtype.kind == "S" else v for k, v in f.inputs.items()}
    return raw, f.outputs, f.meta


def _monomer_config(meta: dict):
    return model_config(meta["preset"]).replace(meta["config_overrides"])


def _run_monomer(name: str, **kwargs) -> dict:
    raw, _, meta = _monomer_case(name)
    kwargs.setdefault("tf_threads", meta["tf_threads"])
    return process_features(raw, _monomer_config(meta), random_seed=meta["random_seed"], **kwargs)


def assert_identical(actual: dict, expected: dict) -> None:
    assert set(actual) == set(expected), sorted(set(actual) ^ set(expected))
    for k, want in expected.items():
        got = np.asarray(actual[k])
        assert got.dtype == want.dtype, f"{k}: dtype {got.dtype} != {want.dtype}"
        assert got.shape == want.shape, f"{k}: shape {got.shape} != {want.shape}"
        if not np.array_equal(got, want):
            diff = got != want
            raise AssertionError(f"{k}: {diff.sum()} of {diff.size} elements differ")


@pytest.mark.parametrize(
    ("mode", "name"),
    [("monomer", n) for n in MONOMER_CASES] + [("multimer", n) for n in MULTIMER_CASES],
)
def test_matches_reference(mode: str, name: str):
    if mode == "monomer":
        assert_identical(_run_monomer(name), _monomer_case(name)[1])
        return
    chains, pairing, expected = load_multimer_case(name)
    out = build_features(chains, pairing=pairing)
    # The reference returns the copies of a chain next to each other and numbers the chains in that order.
    grouped = take_residues(out, np.argsort(out["entity_id"], kind="stable"))
    grouped["asym_id"] = 1 + np.cumsum(np.diff(grouped["asym_id"], prepend=grouped["asym_id"][0]) != 0)
    assert_identical({k: grouped[k].astype(out[k].dtype) for k in out}, expected)


@pytest.mark.parametrize(
    "name",
    ["monomer_single_seq_m1ptm_s0", "monomer_small_msa_m1ptm_s7_t5", "monomer_deep_msa_m1ptm_s0"],
)
def test_unpadded_is_padded_without_the_padding(name):
    padded = _monomer_case(name)[1]
    unpadded = _run_monomer(name, pad=False)
    assert sorted(unpadded) == sorted(padded)
    for k, full in padded.items():
        short = unpadded[k]
        if k not in _ROW_AXES:
            np.testing.assert_array_equal(short, full, err_msg=k)
            continue
        n = short.shape[1]
        assert n <= full.shape[1], k
        np.testing.assert_array_equal(short, full[:, :n], err_msg=k)
        assert not full[:, n:].any(), f"{k}: dropped rows are not padding"


def test_unpadded_single_sequence_keeps_one_masked_extra_row():
    out = _run_monomer("monomer_single_seq_m1ptm_s0", pad=False)
    assert out["msa_feat"].shape[:2] == (4, 1)
    assert out["extra_msa"].shape[:2] == (4, 1)
    assert not out["extra_msa_mask"].any()
    assert not out["extra_msa_row_mask"].any()
    assert out["template_mask"].shape == (4, 4)


def test_unusable_monomer_features_are_refused():
    raw, _, meta = _monomer_case("monomer_small_msa_m1ptm_s7_t5")
    cfg = _monomer_config(meta)
    with pytest.raises(KeyError, match="msa"):
        process_features({k: v for k, v in raw.items() if k != "msa"}, cfg, random_seed=0)
    with pytest.raises(ValueError, match="num_alignments"):
        process_features({**raw, "num_alignments": raw["num_alignments"] + 1}, cfg, random_seed=0)
    with pytest.raises(ValueError, match="monomer"):
        process_features(raw, model_config("model_1_multimer_v3"), random_seed=0)


def test_deletion_matrix_float_input_is_accepted():
    raw, expected, meta = _monomer_case("monomer_small_msa_m3ptm_s0")
    raw = dict(raw)
    raw["deletion_matrix"] = raw.pop("deletion_matrix_int").astype(np.float32)
    out = process_features(raw, _monomer_config(meta), random_seed=meta["random_seed"], tf_threads=meta["tf_threads"])
    assert_identical(out, expected)


def test_tf_random_kernels():
    raw, expected, meta = _monomer_case("monomer_tf_random")
    seed = meta["graph_seed"]
    assert op_seeds(0, 0) == (0, 2**31 - 1)
    assert op_seeds(2**31 + 5, 3) == (6, 3)
    np.testing.assert_array_equal(uniform(StatefulRandom(seed, 0), (3, 5)), expected["uniform"])
    np.testing.assert_array_equal(random_shuffle(StatefulRandom(seed, 1), 37), expected["shuffle_37"])
    np.testing.assert_array_equal(random_shuffle(StatefulRandom(seed, 2), 1), expected["shuffle_1"])
    np.testing.assert_array_equal(
        uniform_int32(StatefulRandom(seed, 0), (2,), -(2**31), 2**31 - 1), expected["uniform_int"]
    )
    gens = [StatefulRandom(*op_seeds(seed, i)) for i in range(4)]
    for it in range(3):
        np.testing.assert_array_equal(uniform(gens[0], (4, 3)), expected["map/uniform"][it])
        np.testing.assert_array_equal(random_shuffle(gens[1], 10), expected["map/shuffle"][it])
        for gen, size in ((gens[2], "small"), (gens[3], "large")):
            got = categorical(gen, raw[f"logits_{size}"], threads=meta["tf_threads"])
            np.testing.assert_array_equal(got, expected[f"map/cat_{size}"][it], err_msg=size)


def test_categorical_rows_subset_matches_full():
    rng = np.random.default_rng(0)
    logits = np.log(rng.dirichlet(np.ones(23), 3000)).astype(np.float32)
    full = categorical(StatefulRandom(3, 4), logits, threads=6)
    rows = np.sort(rng.choice(3000, 400, replace=False))
    part = categorical(StatefulRandom(3, 4), logits[rows], threads=6, rows=rows, num_rows=3000)
    np.testing.assert_array_equal(part, full[rows])


def test_shard_partition():
    cost = 1376
    assert not shard_starts(100, cost, 10).any()
    assert not shard_starts(15240, cost, 1).any()
    starts = shard_starts(15240, cost, 10)
    assert (starts[380], starts[381]) == (0, 381)
    assert len(np.unique(starts)) == 40


def test_tf_math_kernels():
    inputs, expected, _ = _monomer_case("monomer_tf_math")
    for name, fn in (("atan", tf_math.atan), ("log", tf_math.log)):
        got = fn(inputs[name])
        np.testing.assert_array_equal(got, expected[name], err_msg=name)
        assert (np.signbit(got) == np.signbit(expected[name])).all(), name


def test_chains_without_alignments_get_a_blank_template_and_one_row():
    out = build_features([ChainInput("MKTAYIAKQR"), ChainInput("GSHMLE")])
    assert int(out["num_templates"]) == 1
    np.testing.assert_array_equal(out["template_aatype"], 0)
    assert not out["template_all_atom_mask"].any()
    assert out["num_alignments"] == 1
    np.testing.assert_array_equal(out["cluster_bias_mask"][:2], [1.0, 0.0])


def _species_chain(seq: str, species_counts: list[tuple[str, int]]) -> dict:
    rows = [(f"chain_{seq[:3]}", seq)]
    for species, count in species_counts:
        for i in range(count):
            mutant = seq[: i % len(seq)] + "-" + seq[i % len(seq) + 1 :]
            rows.append((f"tr|A0A{i:06d}|A0A{i:06d}_{species}", mutant))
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


def _raw_server_texts(chains: list[ChainInput]) -> list[str]:
    raw = []
    for i, chain in enumerate(chains):
        assert isinstance(chain.paired_msa, str)
        text = re.sub(r"^>query$", f">{101 + i}", chain.paired_msa, flags=re.M)
        raw.append(re.sub(r"^>(UniRef100_[^_\t/]+)_\d+/", r">\1", text, flags=re.M))
    return raw


def test_rows_from_fetched_alignments():
    from mufold.msa_server import ChainAlignments, key_paired_rows

    chains, _, expected = load_multimer_case("multimer_rows")
    raw = _raw_server_texts(chains)
    assert raw[0] != chains[0].paired_msa
    alignments = {
        c.sequence: ChainAlignments(str(c.unpaired_msas[0]), key_paired_rows(r))
        for c, r in zip(chains, raw, strict=True)
    }
    for c in chains:
        assert alignments[c.sequence].paired == c.paired_msa
    inputs = chains_from_alignments([c.sequence for c in chains], alignments)
    assert_identical(build_features(inputs, pairing="rows"), expected)


def test_rows_pairing_needs_keyed_headers():
    chains, _, _ = load_multimer_case("multimer_rows")
    raw = _raw_server_texts(chains)
    unkeyed = [ChainInput(c.sequence, c.unpaired_msas, r) for c, r in zip(chains, raw, strict=True)]
    with pytest.raises(ValueError, match="row keys"):
        build_features(unkeyed, pairing="rows")


def test_species_pairing_of_server_headers_pairs_only_the_queries():
    chains, _, rows_out = load_multimer_case("multimer_rows")
    out = build_features(chains, pairing="species")
    assert int((out["bert_mask"].sum(-1) == out["msa"].shape[1]).sum()) == 1
    assert int((rows_out["bert_mask"].sum(-1) == rows_out["msa"].shape[1]).sum()) > 30


def test_unknown_pairing_is_rejected():
    with pytest.raises(ValueError, match="unknown pairing"):
        build_features([ChainInput("MKTAYIAKQR"), ChainInput("GSHMLE")], pairing="taxa")  # ty: ignore[invalid-argument-type]
