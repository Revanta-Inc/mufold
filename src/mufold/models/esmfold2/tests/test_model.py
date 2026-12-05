import json
from typing import Any

import equinox as eqx
import jax
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.esmfold2.config import ModelConfig
from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
from mufold.models.esmfold2.model.release import ESMFold2
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._forward import compare_forward, forward
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "model"
KEY = jax.random.key(0)
# Unused confidence-head parameters are omitted from converted weights.
UNREAD = ("confidence_head.s_norm.", "confidence_head.s_inputs_to_single.", "confidence_head.s_input_to_s.")

pytestmark = fx_.needs(AREA)

REL = 5e-4


def build(fx: dict[str, np.ndarray]) -> eqx.Module:
    config = ModelConfig.from_json(json.loads(str(fx["in.config"])))
    cls = ESMFold2 if config.type == "release" else ESMFold2Experimental
    model = eqx.filter_eval_shape(lambda: cls(config, key=KEY))
    return load_weights(model, fx_.weights(fx), ignore=lambda key: key.startswith(UNREAD))


def run(model: Any, fx: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    return forward(
        model,
        fx,
        n_loops=model.config.num_loops,
        n_steps=model.config.structure_head.inference_num_steps,
        lm_dropout=None,
    )


NAMES = ["release_monomer", "release_ligands_modified_dna", "experimental_monomer", "experimental_ligands_modified_dna"]


@pytest.mark.parametrize("name", NAMES)
def test_matches_torch_reference(name, on_cpu):
    fx = fx_.load_fixture(AREA, name)
    compare_forward(name, run(build(fx), fx), fx, rel=REL)
