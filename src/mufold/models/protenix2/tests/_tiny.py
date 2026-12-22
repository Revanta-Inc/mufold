import functools
from typing import Any

import equinox as eqx
import jax
import pytest
from tensorferry import exists

from mufold.models.protenix2.config import ModelConfig, StageConfig
from mufold.models.protenix2.data.ccd import CONFORMER_STORE
from mufold.models.protenix2.model.protenix import Protenix
from mufold.weights import path as weights_path

TINY = ModelConfig(
    name="tiny",
    c_s=64,
    c_z=64,
    c_s_inputs=48 + 65,
    c_atom=32,
    c_atompair=8,
    c_token=48,
    n_blocks=2,
    n_heads=4,
    n_cycle=2,
    c_m=16,
    msa_n_blocks=2,
    template_c=64,
    template_n_blocks=1,
    diffusion_c_token=64,
    atom_encoder=StageConfig(1, 2),
    diffusion_transformer=StageConfig(2, 4),
    atom_decoder=StageConfig(1, 2),
    confidence_n_blocks=1,
)


def store_exists(family: str) -> bool:
    try:
        return exists(weights_path(family, CONFORMER_STORE[1]))
    except Exception:
        return False


OWN_CONFORMERS = store_exists("protenix2")


def store_available() -> bool:
    return OWN_CONFORMERS or store_exists("mol1")


needs_store = pytest.mark.skipif(not store_available(), reason="no conformer store")


@functools.cache
def tiny_model(seed: int = 0) -> Protenix:
    model = Protenix(TINY, key=jax.random.key(seed))
    keep = {id(model.confidence_head.lower_bins), id(model.confidence_head.upper_bins)}
    leaves, treedef = jax.tree.flatten(model)
    keys = jax.random.split(jax.random.key(seed + 1), len(leaves))

    def spread(leaf: Any, key: jax.Array) -> Any:
        if not eqx.is_inexact_array(leaf) or id(leaf) in keep:
            return leaf
        scale = 1.0 / max(1, leaf.shape[-1]) ** 0.5 + 0.3 * (leaf.ndim == 1)
        return (jax.random.normal(key, leaf.shape) * scale).astype(leaf.dtype)

    return jax.tree.unflatten(treedef, [spread(leaf, k) for leaf, k in zip(leaves, keys, strict=True)])
