import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.opendde.config import ModelConfig, StageConfig
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.model.opendde import OpenDDE


def store_available() -> bool:
    try:
        return get_component("ALA") is not None
    except Exception:
        return False


needs_store = pytest.mark.skipif(not store_available(), reason="no converted conformer store")


def tiny_config(*, constraint_embedder: bool = False, **overrides: Any) -> ModelConfig:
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
        "constraint_embedder": constraint_embedder,
    }
    return ModelConfig(**(defaults | overrides))


def tiny_v2_config(*, constraint_embedder: bool = True, **overrides: Any) -> ModelConfig:
    defaults: dict[str, Any] = {
        "name": "tiny_v2" if constraint_embedder else "tiny_v1",
        "c_s": 32,
        "c_z": 32,
        "constraint_embedder": constraint_embedder,
        "c_s_inputs": 73,
        "c_atom": 8,
        "c_atompair": 4,
        "c_token": 8,
        "n_blocks": 2,
        "n_heads": 4,
        "n_cycle": 2,
        "c_m": 8,
        "msa_n_blocks": 1,
        "template_c": 32,
        "template_n_blocks": 1,
        "refiner_n_blocks": 1,
        "refiner_n_heads": 4,
        "confidence_n_blocks": 1,
        "diffusion_c_token": 32,
        "c_z_pair_diffusion": 16,
        "atom_encoder": StageConfig(1, 2),
        "diffusion_transformer": StageConfig(1, 4),
        "atom_decoder": StageConfig(1, 2),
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


def tiny_model(
    seed: int = 10,
    *,
    config: ModelConfig | None = None,
    scale: float = 0.1,
    **overrides: Any,
) -> OpenDDE:
    if config is not None and overrides:
        raise ValueError("pass either config or overrides, not both")
    return _build(config if config is not None else tiny_config(**overrides), seed, scale)


def tiny_v2_model(
    seed: int = 11,
    *,
    constraint_embedder: bool = True,
    scale: float = 0.1,
    **overrides: Any,
) -> OpenDDE:
    return _build(tiny_v2_config(constraint_embedder=constraint_embedder, **overrides), seed, scale)
