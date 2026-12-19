import builtins
import json
import re
from functools import cache
from pathlib import Path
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
    int_id_to_str_id,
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

FIXTURES = Path(__file__).parent / "fixtures" / "pipeline"
_NOT_CASES = {"monomer_features", "monomer_tf_random", "monomer_tf_math"}
MONOMER_CASES = sorted(p.stem for p in FIXTURES.glob("monomer_*.npz") if p.stem not in _NOT_CASES)
MULTIMER_CASES = (
    "multimer_heterodimer",
    "multimer_homodimer",
    "multimer_heterotrimer",
    "multimer_a2b",
    "multimer_rows",
)
EXPECTED_MULTIMER_KEYS = {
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


def load_pipeline_fixture(name: str) -> tuple[dict, dict, dict]:
    inputs, outputs = {}, {}
    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        for key in data.files:
            kind, _, rest = key.partition(":")
            value = data[key]
            if value.dtype.kind == "S":
                value = value.astype(object)
            if kind == "input":
                inputs[rest] = value
            elif kind == "output":
                outputs[rest] = value
        meta = json.loads(str(data["meta"]))
    return inputs, outputs, meta


def load_multimer_case(name: str) -> tuple[list[ChainInput], Pairing, dict[str, np.ndarray]]:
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


@cache
def _monomer_case(name: str) -> tuple[dict, dict, dict]:
    return load_pipeline_fixture(name)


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
    assert set(expected) == EXPECTED_MULTIMER_KEYS
    assert_identical(build_features(chains, pairing=pairing), expected)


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


def test_bert_replacements_depend_on_tf_thread_count():
    one = _monomer_case("monomer_deep_msa_m1ptm_s0_threads1")[1]
    four = _monomer_case("monomer_deep_msa_m1ptm_s0")[1]
    differs = {k for k in one if not np.array_equal(one[k], four[k])}
    assert differs == {"msa_feat"}
    diff = one["msa_feat"] != four["msa_feat"]
    assert diff[..., :23].any()
    assert not diff[..., 23:25].any()
    assert not np.array_equal(_run_monomer("monomer_deep_msa_m1ptm_s0", tf_threads=1)["msa_feat"], four["msa_feat"])


def test_random_crop_to_size_seed_is_the_first_call_in_a_process():
    for name in ("monomer_small_msa_m3ptm_s0", "monomer_small_msa_m3ptm_s1"):
        _, expected, meta = _monomer_case(name)
        gen = StatefulRandom(*op_seeds(meta["random_seed"], 0))
        want = uniform_int32(gen, (2,), -(2**31), 2**31 - 1)
        assert (expected["random_crop_to_size_seed"] == want).all()


def test_missing_features_are_reported():
    raw, _, meta = _monomer_case("monomer_small_msa_m1ptm_s7_t5")
    partial = {k: v for k, v in raw.items() if k not in ("msa", "template_aatype")}
    with pytest.raises(KeyError, match="msa"):
        process_features(partial, _monomer_config(meta), random_seed=0)


def test_num_alignments_must_match_the_msa():
    raw, _, meta = _monomer_case("monomer_small_msa_m3ptm_s0")
    bad = dict(raw, num_alignments=raw["num_alignments"] + 1)
    with pytest.raises(ValueError, match="num_alignments"):
        process_features(bad, _monomer_config(meta), random_seed=0)


def test_rejects_multimer_configs():
    raw, _, _ = _monomer_case("monomer_small_msa_m3ptm_s0")
    with pytest.raises(ValueError, match="monomer"):
        process_features(raw, model_config("model_1_multimer_v3"), random_seed=0)


def test_deletion_matrix_float_input_is_accepted():
    raw, expected, meta = _monomer_case("monomer_small_msa_m3ptm_s0")
    raw = dict(raw)
    raw["deletion_matrix"] = raw.pop("deletion_matrix_int").astype(np.float32)
    out = process_features(raw, _monomer_config(meta), random_seed=meta["random_seed"], tf_threads=meta["tf_threads"])
    assert_identical(out, expected)


def test_tf_random_kernels():
    raw, expected, meta = load_pipeline_fixture("monomer_tf_random")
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
    inputs, expected, _ = load_pipeline_fixture("monomer_tf_math")
    for name, fn in (("atan", tf_math.atan), ("log", tf_math.log)):
        got = fn(inputs[name])
        np.testing.assert_array_equal(got, expected[name], err_msg=name)
        assert (np.signbit(got) == np.signbit(expected[name])).all(), name


def test_blank_template_is_alanine():
    out = build_features([ChainInput("MKTAYIAKQR"), ChainInput("GSHMLE")])
    assert int(out["num_templates"]) == 1
    np.testing.assert_array_equal(out["template_aatype"], 0)
    assert not out["template_all_atom_mask"].any()


def test_unpaired_query_row_is_removed_by_deduplication():
    out = build_features([ChainInput("MKTAYIAKQR"), ChainInput("GSHMLE")])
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


def test_rows_pairing_touches_no_files(monkeypatch: pytest.MonkeyPatch):
    import mufold.msa_server  # noqa: F401

    chains, _, expected = load_multimer_case("multimer_rows")

    def no_open(*args, **kwargs):
        raise AssertionError(f"build_features opened a file: {args}")

    monkeypatch.setattr(builtins, "open", no_open)
    monkeypatch.setattr(Path, "open", no_open)
    assert_identical(build_features(chains, pairing="rows"), expected)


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
