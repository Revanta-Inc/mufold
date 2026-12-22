from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.model import BioEmu2


@pytest.fixture(scope="session")
def tiny_weights():
    with np.load(Path(__file__).parent / "fixtures/model.npz") as arrays:
        return {name.removeprefix("weight."): arrays[name] for name in arrays.files if name.startswith("weight.")}


@pytest.fixture(scope="module")
def model(tiny_weights):
    return load_weights(eqx.filter_eval_shape(BioEmu2, tiny_config(), key=jax.random.key(0)), tiny_weights)
