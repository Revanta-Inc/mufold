from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from mufold.convert.torchzip import read_torch_zip
from mufold.models.mpnn.convert import legacy_to_foundry

ROOT = Path(__file__).resolve().parents[5]


@pytest.mark.parametrize(
    ("kind", "source"),
    [
        ("protein_mpnn_v_48_020", "vendor/ProteinMPNN/vanilla_model_weights/v_48_020.pt"),
        ("soluble_mpnn_v_48_020", "vendor/ProteinMPNN/soluble_model_weights/v_48_020.pt"),
        ("ligand_mpnn_v_32_010_25", "weights/mpnn/ligandmpnn_v_32_010_25.pt"),
    ],
)
def test_legacy_conversion_matches_foundry(kind, source):
    if not (ROOT / source).exists() or not (ROOT / "weights/mpnn" / f"{kind}.safetensors").exists():
        pytest.skip("vendored source or converted checkpoint not present")
    old = read_torch_zip(ROOT / source, lambda checkpoint: checkpoint["model_state_dict"])
    converted = legacy_to_foundry(old)
    expected = load_file(str(ROOT / "weights/mpnn" / f"{kind}.safetensors"))
    assert set(converted) == set(expected)
    for name in expected:
        np.testing.assert_array_equal(converted[name], expected[name], err_msg=name)
