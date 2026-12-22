import numpy as np
import pytest

from mufold.models.proton_potts import convert, convert_labeler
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


@pytest.mark.parametrize(("module", "source"), [(convert, "his/fold1.pkl"), (convert_labeler, "")])
def test_conversion_checks_digests_before_unpickling(tmp_path, module, source):
    (tmp_path / "his").mkdir()
    (tmp_path / "his/fold1.pkl").write_bytes(b"cos\nsystem\n(S'echo unsafe'\ntR.")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        module.convert(tmp_path / source, tmp_path / "converted.safetensors")
