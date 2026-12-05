import numpy as np
import pytest
import zstandard

from mufold.tmol import _parameters


@pytest.fixture
def parameter_archive(tmp_path, monkeypatch):
    target = tmp_path / "tmol" / "reference" / "tables.npz"
    target.parent.mkdir(parents=True)
    monkeypatch.setenv("MUFOLD_WEIGHTS", str(tmp_path))
    monkeypatch.setenv("TENSORFERRY_CACHE", "0")
    monkeypatch.setattr(_parameters, "REFERENCE_REVISION", "reference")
    _parameters.parameter_bytes.cache_clear()
    yield target
    _parameters.parameter_bytes.cache_clear()


@pytest.mark.parametrize("compressed", [False, True])
def test_archives_preserve_values_shapes_and_host_dtypes(parameter_archive, compressed):
    target = parameter_archive
    expected = {
        "coefficients": np.array([1 + 2**-40, np.pi], np.float64),
        "indices": np.arange(12, dtype=np.int32).reshape(3, 4),
        "frames": np.asfortranarray(np.arange(24, dtype=np.float32).reshape(2, 3, 4)),
        "valid": np.array([True, False]),
    }
    writer = np.savez_compressed if compressed else np.savez
    writer(target, allow_pickle=False, **expected)
    actual = _parameters.parameter_arrays(target.name)
    assert actual.keys() == expected.keys()
    for name, array in actual.items():
        assert array.dtype == expected[name].dtype
        np.testing.assert_array_equal(array, expected[name])


def test_zstd_json_preserves_original_bytes(parameter_archive):
    target = parameter_archive
    target = target.with_name("parameters.json.zst")
    content = '{"coefficient": 1.0000000000000002, "residue": "\u03b1", "atoms": [1, 2, 3]}\n'.encode()
    stored = zstandard.ZstdCompressor(level=19, write_checksum=True).compress(content)
    target.write_bytes(stored)
    actual = _parameters.parameter_bytes(target.name)
    assert actual == content


def test_invalid_zstd_frames_fail(parameter_archive):
    target = parameter_archive
    target = target.with_name("parameters.json.zst")
    content = b"invalid zstd frame"
    target.write_bytes(content)
    with pytest.raises(zstandard.ZstdError):
        _parameters.parameter_bytes(target.name)
