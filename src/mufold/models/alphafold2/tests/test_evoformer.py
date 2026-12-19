import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.evoformer import OuterProductMean, Transition, TriangleMultiplication
from mufold.nn.triangle import triangle_multiplicative_update
from mufold.tests._fixtures import highest_precision as highest_precision


def _randomize(module, seed: int):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.3, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        module,
    )


def test_transition_ignores_mask():
    cfg = model_config("model_1_ptm").model.embeddings_and_evoformer.evoformer.msa_transition
    module = _randomize(Transition(cfg, 16, key=jax.random.key(0)), seed=1)
    rng = np.random.default_rng(2)
    act = jnp.asarray(rng.normal(size=(4, 6, 16)), jnp.float32)
    mask = jnp.ones((4, 6), jnp.float32).at[2:, 4:].set(0.0)
    out = module(act, mask)
    assert (np.abs(np.asarray(out)[np.asarray(mask) == 0]).max(axis=-1) > 1e-3).all()
    np.testing.assert_array_equal(out, module(act, None))


def test_outer_product_mean_uncovered_pair_is_bias_over_epsilon():
    cfg = model_config("model_1_ptm").model.embeddings_and_evoformer.evoformer.outer_product_mean
    module = _randomize(OuterProductMean(cfg, 16, 12, key=jax.random.key(0)), seed=3)
    rng = np.random.default_rng(4)
    act = jnp.asarray(rng.normal(size=(4, 6, 16)), jnp.float32)
    mask = jnp.ones((4, 6), jnp.float32).at[:, 4:].set(0.0)
    uncovered = np.einsum("si,sj->ij", np.asarray(mask), np.asarray(mask)) == 0
    assert uncovered.any()
    expected = np.broadcast_to(np.asarray(module.output_b) / np.float32(1e-3), (6, 6, 12))
    out = np.asarray(module(act, mask))
    np.testing.assert_allclose(out[uncovered], expected[uncovered], atol=0.0, rtol=1e-6)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("outgoing", [True, False])
def test_shared_triangle_update_matches_module(fused: bool, outgoing: bool, on_cpu):
    preset = "model_1_multimer_v3" if fused else "model_1_ptm"
    direction = "outgoing" if outgoing else "incoming"
    cfg = model_config(preset).model.embeddings_and_evoformer.evoformer[f"triangle_multiplication_{direction}"]
    cfg = cfg.replace({"num_intermediate_channel": 8})
    seed = 10 + int(fused) * 2 + int(outgoing)
    module = _randomize(TriangleMultiplication(cfg, 16, key=jax.random.key(0)), seed=seed)
    assert module.fused == fused
    assert module.outgoing == outgoing
    rng = np.random.default_rng(20)
    act = jnp.asarray(rng.normal(size=(6, 6, 16)), jnp.float32)
    mask = jnp.ones((6, 6), jnp.float32).at[4:, :].set(0.0).at[:, 4:].set(0.0)
    expected = module(act, mask, kernel="xla")
    shared = module.shared_update(act, mask, kernel="xla")
    np.testing.assert_allclose(np.asarray(shared), np.asarray(expected), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("fused", [False, True])
def test_shared_triangle_update_incoming_needs_swapped_halves(fused: bool):
    preset = "model_1_multimer_v3" if fused else "model_1_ptm"
    cfg = model_config(preset).model.embeddings_and_evoformer.evoformer.triangle_multiplication_incoming
    cfg = cfg.replace({"num_intermediate_channel": 8})
    module = _randomize(TriangleMultiplication(cfg, 16, key=jax.random.key(0)), seed=30 + int(fused))
    rng = np.random.default_rng(31)
    act = jnp.asarray(rng.normal(size=(6, 6, 16)), jnp.float32)
    mask = jnp.ones((6, 6), jnp.float32).at[4:, :].set(0.0).at[:, 4:].set(0.0)
    ref = np.asarray(module(act, mask, kernel="xla"))
    weights = module.shared_weights()
    h = weights["p_in_bias"].shape[0] // 2
    for k in ("p_in_weight", "p_in_bias", "g_in_weight", "g_in_bias"):
        weights[k] = jnp.concatenate([weights[k][h:], weights[k][:h]], axis=0)
    unswapped = triangle_multiplicative_update(act, mask, outgoing=False, kernel="xla", **weights)
    assert np.abs(np.asarray(unswapped) - ref).max() > 1e-2
