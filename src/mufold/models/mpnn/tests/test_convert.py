from pathlib import Path

import numpy as np
import pytest
from tensorferry import exists

from mufold.convert.torchzip import read_torch_zip
from mufold.models.mpnn.convert import legacy_to_foundry
from mufold.models.mpnn.model import DEFAULT_WEIGHTS, MPNN
from mufold.weights import repo_path

ROOT = Path(__file__).resolve().parents[5]


@pytest.mark.parametrize(
    ("kind", "source"),
    [
        ("protein_mpnn", "vendor/ProteinMPNN/vanilla_model_weights/v_48_020.pt"),
        ("soluble_mpnn", "vendor/ProteinMPNN/soluble_model_weights/v_48_020.pt"),
        ("ligand_mpnn", "weights/mpnn/ligandmpnn_v_32_010_25.pt"),
    ],
)
def test_legacy_conversion_matches_released_checkpoint(kind, source):
    if not (ROOT / source).exists() or not exists(repo_path("mpnn", DEFAULT_WEIGHTS[kind])):
        pytest.skip("upstream or converted checkpoint not present")
    converted = legacy_to_foundry(read_torch_zip(ROOT / source, lambda checkpoint: checkpoint["model_state_dict"]))
    expected = MPNN.from_checkpoint(kind).params
    assert set(converted) == set(expected)
    for name, value in expected.items():
        np.testing.assert_array_equal(converted[name], np.asarray(value), err_msg=name)
