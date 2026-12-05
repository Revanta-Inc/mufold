import numpy as np
import pytest

from mufold.models.proton_potts.convert import convert
from mufold.models.proton_potts.weights import expected_shapes, validate_weights


def test_loader_reports_all_checkpoint_mismatches():
    params = {k: np.empty(shape, np.float32) for k, shape in expected_shapes().items()}
    del params["W_s.weight"]
    params["unexpected.weight"] = np.zeros(1, np.float32)
    params["W_out.weight"] = np.zeros((21, 128), np.float32)
    with pytest.raises(ValueError, match="Checkpoint mismatch") as error:
        validate_weights(params)
    for name in ("W_s.weight", "unexpected.weight", "W_out.weight"):
        assert name in str(error.value)


def test_conversion_rejects_wrong_digest_before_reading_checkpoint(tmp_path):
    source = tmp_path / "bad.ckpt"
    source.write_bytes(b"not the released model")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        convert(source, tmp_path / "model.safetensors")
