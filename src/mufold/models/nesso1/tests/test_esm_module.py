from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights, tree_keys
from mufold.models.nesso1.config import EsmConfig, nesso1
from mufold.models.nesso1.model.esm_module import ESMModule
from mufold.models.nesso1.tests import _fixtures as fx_
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

AREA = "trunk"
TOL = {"atol": 2e-5, "rtol": 1e-5}
KEY = jax.random.key(0)

WEIGHTS = repo_path("nesso", "nesso1.safetensors")
NUM_ESM_MODULE_TENSORS = 10

TOKEN_S, TOKEN_Z, ESM_DIM, ESM_LAYERS = 16, 8, 32, 5


def run_esm_module(fx: dict[str, np.ndarray], inp: dict[str, Any]) -> Any:
    cfg = EsmConfig(esm_embed_dim=ESM_DIM, use_esm_all_layers=False)
    module = fx_.load(ESMModule(TOKEN_S, TOKEN_Z, cfg, key=KEY), fx)
    return module(inp["z"], inp["s_inputs"], inp["s_esm"], inp["pair_mask"])


def run_esm_module_all_layers(fx: dict[str, np.ndarray], inp: dict[str, Any]) -> Any:
    cfg = EsmConfig(esm_embed_dim=ESM_DIM, esm_num_layers=ESM_LAYERS, use_esm_all_layers=True)
    module = fx_.load(ESMModule(TOKEN_S, TOKEN_Z, cfg, key=KEY), fx)
    return module(inp["z"], inp["s_inputs"], inp["s_esm"], inp["pair_mask"])


RUNNERS: dict[str, fx_.Runner] = {
    "trunk_esm_module": run_esm_module,
    "trunk_esm_module_all_layers": run_esm_module_all_layers,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_parity(name: str) -> None:
    fx = fx_.load_fixture(AREA, name)
    worst = fx_.compare(RUNNERS[name](fx, fx_.inputs(fx)), fx, **TOL)
    assert worst < TOL["atol"], f"{name}: {worst:.2e}"


def released_esm_module() -> ESMModule:
    if not exists(WEIGHTS):
        pytest.skip(f"no released weights: run `uv run python -m mufold.models.nesso1.weights` ({WEIGHTS})")
    cfg = nesso1()
    module = eqx.filter_eval_shape(ESMModule, cfg.dims.token_s, cfg.dims.token_z, cfg.esm, key=KEY)
    return load_weights(module, WEIGHTS, prefix="esm_module")


def test_released_esm_module_loads_strictly() -> None:
    module = released_esm_module()
    keys = {k for k, _ in tree_keys(module)}
    assert len(keys) == NUM_ESM_MODULE_TENSORS
    assert module.esm_mlp[1].weight.shape == (384, 1280)
    assert module.esm_mlp[4].weight.shape == (384, 384)


def test_released_esm_module_runs_and_carries_a_gradient() -> None:
    module = released_esm_module()
    dims = nesso1().dims
    n = 6
    rng = np.random.default_rng(0)
    z = jnp.asarray(rng.standard_normal((n, n, dims.token_z)), jnp.float32)
    s_inputs = jnp.asarray(rng.standard_normal((n, dims.token_s)), jnp.float32)
    s_esm = jnp.asarray(rng.standard_normal((n, nesso1().esm.esm_embed_dim)), jnp.float32)
    pair_mask = jnp.ones((n, n), jnp.float32)

    out = module(z, s_inputs, s_esm, pair_mask)
    assert out.shape == z.shape
    assert np.all(np.isfinite(np.asarray(out)))

    grads = jax.grad(lambda a, b: jnp.sum(module(z, a, b, pair_mask) ** 2), argnums=(0, 1))(s_inputs, s_esm)
    for g in grads:
        g = np.asarray(g)
        assert np.all(np.isfinite(g))
        assert np.abs(g).max() > 0


def test_pair_mask_zeroes_the_update() -> None:
    cfg = EsmConfig(esm_embed_dim=ESM_DIM)
    module = ESMModule(TOKEN_S, TOKEN_Z, cfg, key=jax.random.key(7))
    module = eqx.tree_at(
        lambda m: (m.esm_z_1.weight, m.esm_z_2.weight),
        module,
        (
            jax.random.normal(jax.random.key(8), module.esm_z_1.weight.shape),
            jax.random.normal(jax.random.key(9), module.esm_z_2.weight.shape),
        ),
    )
    n = 4
    z = jnp.asarray(np.random.default_rng(1).standard_normal((n, n, TOKEN_Z)), jnp.float32)
    s_inputs = jnp.ones((n, TOKEN_S), jnp.float32)
    s_esm = jnp.ones((n, ESM_DIM), jnp.float32)
    out = module(z, s_inputs, s_esm, jnp.zeros((n, n), jnp.float32))
    np.testing.assert_array_equal(np.asarray(out), np.asarray(z))
