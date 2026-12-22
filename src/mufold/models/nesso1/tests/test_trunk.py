from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pytest

from mufold.models.nesso1.config import Dims, EmbedderConfig, EsmConfig
from mufold.models.nesso1.model.encoders import relative_position_encoder
from mufold.models.nesso1.model.esm_module import ESMModule
from mufold.models.nesso1.model.trunk import InputEmbedder
from mufold.models.nesso1.tests._fixtures import feats, load_fixture, needs
from mufold.tests._fixtures import compare, inputs, load
from mufold.tests._fixtures import highest_precision as highest_precision

pytestmark = needs("trunk")

KEY = jax.random.key(0)
DIMS = Dims(atom_s=16, atom_z=8, token_s=16, token_z=8, atoms_per_window_queries=8, atoms_per_window_keys=32)


def _esm(module: ESMModule, fixture: dict[str, np.ndarray]) -> Any:
    inp = inputs(fixture)
    return load(module, fixture)(inp["z"], inp["s_inputs"], inp["s_esm"], inp["pair_mask"])


RUNNERS: dict[str, Callable[[dict[str, np.ndarray]], Any]] = {
    "input_embedder": lambda fx: load(
        InputEmbedder(DIMS, EmbedderConfig(atom_encoder_depth=2, atom_encoder_heads=2), key=KEY), fx
    )(feats(fx)),
    "rel_pos": lambda fx: load(relative_position_encoder(DIMS.token_z, key=KEY), fx)(feats(fx)),
    "esm_module": lambda fx: _esm(ESMModule(16, 8, EsmConfig(esm_embed_dim=32), key=KEY), fx),
    "esm_module_all_layers": lambda fx: _esm(
        ESMModule(16, 8, EsmConfig(esm_embed_dim=32, esm_num_layers=5, use_esm_all_layers=True), key=KEY), fx
    ),
}


@pytest.mark.parametrize("name", RUNNERS)
def test_module_matches_the_reference(name: str) -> None:
    fixture = load_fixture("trunk", f"trunk_{name}")
    compare(RUNNERS[name](fixture), fixture, atol=2e-5, rtol=1e-5)
