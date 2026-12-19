import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.esmfold2.model.diffusion import (
    AttentionPairBias,
    DiffusionConditioning,
    DiffusionTransformer,
)
from mufold.nn.scan import prestack
from mufold.tests._fixtures import highest_precision as highest_precision

KEY = jax.random.key(0)
D_MODEL, D_COND, D_PAIR, HEADS = 32, 24, 16, 4
C_S_INPUTS, FOURIER, SIGMA_DATA = 16, 16, 16.0


def _randomize(module, seed: int):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.25, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        module,
    )


def _transformer_inputs(n: int = 8, seed: int = 1):
    rng = np.random.default_rng(seed)
    a = jnp.asarray(rng.normal(size=(n, D_MODEL)), jnp.float32)
    s = jnp.asarray(rng.normal(size=(n, D_COND)), jnp.float32)
    z = jnp.asarray(rng.normal(size=(n, n, D_PAIR)), jnp.float32)
    mask = jnp.ones((n,), jnp.bool_).at[-2:].set(False)
    return a, s, z, mask


def test_fully_masked_keys_attend_uniformly():
    block = _randomize(AttentionPairBias(D_MODEL, D_PAIR, HEADS, D_COND, key=KEY), seed=0)
    a, s, z, _ = _transformer_inputs(seed=2)
    all_masked = jnp.zeros((a.shape[0],), jnp.bool_)
    got = block(a, s, z, all_masked)

    n = a.shape[0]
    x = block.adaln(a, s)
    v = jnp.split(block.kv_proj(x), 2, axis=-1)[1]
    g = jax.nn.sigmoid(block.g_proj(x))
    ctx = g * jnp.broadcast_to(v.mean(axis=0), (n, D_MODEL))
    want = jax.nn.sigmoid(block.out_gate(s)) * block.out_proj(ctx)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=1e-5)

    unmasked = block(a, s, z)
    assert float(jnp.abs(got - unmasked).max()) > 1e-2


def test_hoisted_pair_biases_match_the_inline_bias():
    model = _randomize(DiffusionTransformer(D_MODEL, D_PAIR, HEADS, 3, D_COND, key=KEY), seed=3)
    a, s, z, mask = _transformer_inputs(seed=4)
    biases = model.pair_biases(z)
    assert biases.shape == (3, HEADS, a.shape[0], a.shape[0])
    inline = model(a, s, z, mask)
    hoisted = model(a, s, None, mask, pair_biases=biases)
    np.testing.assert_allclose(np.asarray(hoisted), np.asarray(inline), atol=1e-6, rtol=1e-6)
    assert float(jnp.abs(hoisted).max()) > 1e-2


def test_prestacked_transformer_matches_the_list_form():
    model = _randomize(DiffusionTransformer(D_MODEL, D_PAIR, HEADS, 3, D_COND, key=KEY), seed=5)
    a, s, z, mask = _transformer_inputs(seed=6)
    stacked = prestack(model, lambda t: (t.attn_blocks, t.transition_blocks))
    want = model(a, s, z, mask)
    got = stacked(a, s, z, mask)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=0, rtol=0)
    hoisted = stacked(a, s, None, mask, pair_biases=stacked.pair_biases(z))
    np.testing.assert_allclose(np.asarray(hoisted), np.asarray(want), atol=1e-6, rtol=1e-6)


def test_zero_noise_level_is_clamped_before_the_log():
    cond = _randomize(DiffusionConditioning(D_PAIR, D_COND, C_S_INPUTS, SIGMA_DATA, FOURIER, key=KEY), seed=7)
    s_inputs = jnp.asarray(np.random.default_rng(8).normal(size=(6, C_S_INPUTS)), jnp.float32)
    at_zero = cond.single(s_inputs, jnp.float32(0.0))
    at_floor = cond.single(s_inputs, jnp.float32(1e-20 * SIGMA_DATA))
    np.testing.assert_allclose(np.asarray(at_zero), np.asarray(at_floor), atol=1e-6, rtol=1e-6)
