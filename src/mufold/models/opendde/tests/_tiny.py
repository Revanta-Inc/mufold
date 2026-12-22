import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.ccd_store import default_store_path
from mufold.models.opendde.config import ModelConfig, StageConfig
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.model.opendde import OpenDDE


def store_available() -> bool:
    try:
        return get_component("ALA") is not None
    except Exception:
        return False


needs_store = pytest.mark.skipif(not store_available(), reason="no converted conformer store")
needs_ccd = pytest.mark.skipif(not exists(default_store_path()), reason="no shared CCD store")


def tiny_config(**overrides: Any) -> ModelConfig:
    defaults: dict[str, Any] = {
        "c_s": 32,
        "c_z": 32,
        "c_s_inputs": 73,
        "c_atom": 8,
        "c_atompair": 4,
        "c_token": 8,
        "n_blocks": 2,
        "n_heads": 4,
        "c_m": 8,
        "msa_n_blocks": 1,
        "template_c": 32,
        "template_n_blocks": 1,
        "refiner_n_blocks": 1,
        "confidence_n_blocks": 1,
        "diffusion_c_token": 32,
        "c_z_pair_diffusion": 8,
        "atom_encoder": StageConfig(2, 2),
        "atom_decoder": StageConfig(1, 2),
        "diffusion_transformer": StageConfig(1, 4),
    }
    return ModelConfig(**(defaults | overrides))


@functools.cache
def _build(config: ModelConfig, seed: int, scale: float) -> OpenDDE:
    shape = eqx.filter_eval_shape(OpenDDE, config, key=jax.random.key(0))
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, scale, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )


def tiny_model(seed: int = 10, *, scale: float = 0.1, **overrides: Any) -> OpenDDE:
    return _build(tiny_config(**overrides), seed, scale)
