import json
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.data import tf_math
from mufold.models.alphafold2.data.monomer import process_features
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
CASES = sorted(p.stem for p in FIXTURES.glob("monomer_*.npz") if p.stem not in _NOT_CASES)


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


@cache
def _case(name: str) -> tuple[dict, dict, dict]:
    return load_pipeline_fixture(name)


def _config(meta: dict):
    return model_config(meta["preset"]).replace(meta["config_overrides"])


def _run(name: str, **kwargs) -> dict:
    raw, _, meta = _case(name)
    kwargs.setdefault("tf_threads", meta["tf_threads"])
    return process_features(raw, _config(meta), random_seed=meta["random_seed"], **kwargs)


def assert_identical(actual: dict, expected: dict) -> None:
    assert sorted(actual) == sorted(expected)
    for k, want in expected.items():
        got = actual[k]
        assert got.dtype == want.dtype, f"{k}: dtype {got.dtype} != {want.dtype}"
        assert got.shape == want.shape, f"{k}: shape {got.shape} != {want.shape}"
        if not np.array_equal(got, want):
            diff = got != want
            raise AssertionError(f"{k}: {diff.sum()} of {diff.size} elements differ")


@pytest.mark.parametrize("name", CASES)
def test_matches_reference(name):
    assert_identical(_run(name), _case(name)[1])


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


@pytest.mark.parametrize(
    "name",
    ["monomer_single_seq_m1ptm_s0", "monomer_small_msa_m1ptm_s7_t5", "monomer_deep_msa_m1ptm_s0"],
)
def test_unpadded_is_padded_without_the_padding(name):
    padded = _case(name)[1]
    unpadded = _run(name, pad=False)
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
    out = _run("monomer_single_seq_m1ptm_s0", pad=False)
    assert out["msa_feat"].shape[:2] == (4, 1)
    assert out["extra_msa"].shape[:2] == (4, 1)
    assert not out["extra_msa_mask"].any()
    assert not out["extra_msa_row_mask"].any()
    assert out["template_mask"].shape == (4, 4)


def test_bert_replacements_depend_on_tf_thread_count():
    one = _case("monomer_deep_msa_m1ptm_s0_threads1")[1]
    four = _case("monomer_deep_msa_m1ptm_s0")[1]
    differs = {k for k in one if not np.array_equal(one[k], four[k])}
    assert differs == {"msa_feat"}
    diff = one["msa_feat"] != four["msa_feat"]
    assert diff[..., :23].any()
    assert not diff[..., 23:25].any()
    assert not np.array_equal(_run("monomer_deep_msa_m1ptm_s0", tf_threads=1)["msa_feat"], four["msa_feat"])


def test_random_crop_to_size_seed_is_the_first_call_in_a_process():
    for name in ("monomer_small_msa_m3ptm_s0", "monomer_small_msa_m3ptm_s1"):
        _, expected, meta = _case(name)
        gen = StatefulRandom(*op_seeds(meta["random_seed"], 0))
        want = uniform_int32(gen, (2,), -(2**31), 2**31 - 1)
        assert (expected["random_crop_to_size_seed"] == want).all()


def test_missing_features_are_reported():
    raw, _, meta = _case("monomer_small_msa_m1ptm_s7_t5")
    partial = {k: v for k, v in raw.items() if k not in ("msa", "template_aatype")}
    with pytest.raises(KeyError, match="msa"):
        process_features(partial, _config(meta), random_seed=0)


def test_num_alignments_must_match_the_msa():
    raw, _, meta = _case("monomer_small_msa_m3ptm_s0")
    bad = dict(raw, num_alignments=raw["num_alignments"] + 1)
    with pytest.raises(ValueError, match="num_alignments"):
        process_features(bad, _config(meta), random_seed=0)


def test_rejects_multimer_configs():
    raw, _, _ = _case("monomer_small_msa_m3ptm_s0")
    with pytest.raises(ValueError, match="monomer"):
        process_features(raw, model_config("model_1_multimer_v3"), random_seed=0)


def test_deletion_matrix_float_input_is_accepted():
    raw, expected, meta = _case("monomer_small_msa_m3ptm_s0")
    raw = dict(raw)
    raw["deletion_matrix"] = raw.pop("deletion_matrix_int").astype(np.float32)
    out = process_features(raw, _config(meta), random_seed=meta["random_seed"], tf_threads=meta["tf_threads"])
    assert_identical(out, expected)


def test_tf_random_kernels():
    raw, expected, meta = load_pipeline_fixture("monomer_tf_random")
    seed = meta["graph_seed"]
    assert op_seeds(0, 0) == (0, 2**31 - 1)
    assert op_seeds(2**31 + 5, 3) == (6, 3)
    # Outer-graph op seeds follow creation order.
    np.testing.assert_array_equal(uniform(StatefulRandom(seed, 0), (3, 5)), expected["uniform"])
    np.testing.assert_array_equal(random_shuffle(StatefulRandom(seed, 1), 37), expected["shuffle_37"])
    np.testing.assert_array_equal(random_shuffle(StatefulRandom(seed, 2), 1), expected["shuffle_1"])
    np.testing.assert_array_equal(
        uniform_int32(StatefulRandom(seed, 0), (2,), -(2**31), 2**31 - 1), expected["uniform_int"]
    )
    # The map body tracks its own seed reservations.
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
    cost = 1376  # TensorFlow's multinomial cost per row for 23 classes.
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
