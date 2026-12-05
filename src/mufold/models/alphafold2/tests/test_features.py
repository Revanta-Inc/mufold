import numpy as np
import pytest

from mufold.models.alphafold2.data.features import (
    make_msa_features,
    make_sequence_features,
    parse_a3m,
    species_id,
)
from mufold.models.alphafold2.tests.test_monomer_pipeline import load_pipeline_fixture


@pytest.fixture(scope="module")
def fixture():
    return load_pipeline_fixture("monomer_features")


def _assert_same(actual: dict, expected: dict) -> None:
    assert sorted(actual) == sorted(expected)
    for k, want in expected.items():
        got = np.asarray(actual[k])
        assert got.shape == want.shape, k
        if want.dtype == object:
            assert got.dtype == object, k
            assert [bytes(v) for v in got.reshape(-1)] == list(want.reshape(-1)), k
        else:
            assert got.dtype == want.dtype, k
            np.testing.assert_array_equal(got, want, err_msg=k)


@pytest.mark.parametrize("name", ["uniref", "bfd", "single"])
def test_parse_a3m(fixture, name):
    inputs, expected, _ = fixture
    msa = parse_a3m(str(inputs[f"a3m/{name}"]))
    prefix = f"parse_a3m/{name}"
    assert list(msa.sequences) == expected[f"{prefix}/sequences"].tolist()
    assert list(msa.descriptions) == expected[f"{prefix}/descriptions"].tolist()
    np.testing.assert_array_equal(
        np.asarray(msa.deletion_matrix, dtype=np.int64), expected[f"{prefix}/deletion_matrix"]
    )


def test_make_sequence_features(fixture):
    inputs, expected, _ = fixture
    query = str(inputs["query"])
    want = {k.removeprefix("sequence/"): v for k, v in expected.items() if k.startswith("sequence/")}
    _assert_same(make_sequence_features(query, "query desc", len(query)), want)


def test_make_msa_features(fixture):
    inputs, expected, _ = fixture
    msas = [parse_a3m(str(inputs[f"a3m/{name}"])) for name in ("uniref", "bfd")]
    want = {k.removeprefix("msa/"): v for k, v in expected.items() if k.startswith("msa/")}
    got = make_msa_features(msas)
    _assert_same(got, want)
    assert got["msa"].shape[0] < sum(len(m) for m in msas)
    assert {b"HUMAN", b"YEAST", b"FUNHE", b"SARS2", b""} <= set(got["msa_species_identifiers"])


def test_make_msa_features_without_deduplication(fixture):
    inputs, _, _ = fixture
    msas = [parse_a3m(str(inputs[f"a3m/{name}"])) for name in ("uniref", "bfd")]
    got = make_msa_features(msas, deduplicate=False)
    assert got["msa"].shape[0] == sum(len(m) for m in msas)
    np.testing.assert_array_equal(got["msa"][0], got["msa"][len(msas[0])])


def test_species_id():
    assert species_id("tr|A0A146SKV9|A0A146SKV9_FUNHE/12-40 x") == "FUNHE"
    assert species_id("sp|P0DTC2_2|SPIKE_SARS2") == "SARS2"
    assert species_id("tr|Q00001|Q00001_HUMAN_123") == "HUMAN"
    assert species_id("UniRef100_A0001 n=1") == ""
    assert species_id("") == ""


def test_colabfold_comment_lines_are_skipped():
    msa = parse_a3m("#39\t1\n>101\nMKaV-\n>102\nMK-V\n")
    assert list(msa.sequences) == ["MKV-", "MK-V"]
    assert msa.deletion_matrix[0] == [0, 0, 1, 0]
    assert list(msa.descriptions) == ["101", "102"]
