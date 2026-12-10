import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.alphafold3 import transition as transition_module
from mufold.nn.alphafold3.pairformer import PairformerBlock
from mufold.nn.alphafold3.transition import Transition


def nonzero_transition(dtype=jnp.float32):
    module = Transition(8, 4, key=jax.random.key(0))
    module = eqx.tree_at(
        lambda m: m.linear_no_bias.weight,
        module,
        jax.random.normal(jax.random.key(1), (8, 32)) * 0.2,
    )
    return jax.tree.map(lambda x: x.astype(dtype), module)


@pytest.mark.parametrize("shape", [(8,), (3, 8), (12, 8), (2, 7, 8), (0, 8)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_chunked_transition_matches_unchunked(shape, dtype):
    module = nonzero_transition(dtype)
    x = jax.random.normal(jax.random.key(2), shape).astype(dtype)
    call = jax.jit(lambda m, x, chunk: m(x, chunk_size=chunk), static_argnums=2)
    got = call(module, x, 4)
    expected = call(module, x, 0)
    assert got.dtype == expected.dtype
    np.testing.assert_allclose(
        np.asarray(got, dtype=np.float32),
        np.asarray(expected, dtype=np.float32),
        rtol=2e-5 if dtype == jnp.float32 else 2e-2,
        atol=2e-6 if dtype == jnp.float32 else 2e-2,
    )


def test_chunked_transition_input_and_parameter_gradients():
    module = nonzero_transition()
    x = jax.random.normal(jax.random.key(2), (2, 7, 8))
    cotangent = jax.random.normal(jax.random.key(3), x.shape)

    def loss(m, inputs, chunk):
        return jnp.sum(m(inputs, chunk_size=chunk) * cotangent)

    grad = jax.jit(jax.grad(loss, argnums=(0, 1)), static_argnums=2)
    got = grad(module, x, 4)
    expected = grad(module, x, 0)
    for actual, reference in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-6)


def test_automatic_budget_uses_projection_dtype(monkeypatch):
    monkeypatch.setattr(transition_module, "INTERMEDIATE_BUDGET", 2 * 32 * 4 * 4)
    module = nonzero_transition()
    x = jax.random.normal(jax.random.key(2), (7, 8)).astype(jnp.bfloat16)
    traced = jax.make_jaxpr(lambda m, x: m(x))(module, x)
    scans = [eqn for eqn in traced.jaxpr.eqns if eqn.primitive.name == "scan"]
    assert len(scans) == 1
    got = jax.jit(lambda m, x: m(x))(module, x)
    expected = jax.jit(lambda m, x: m(x, chunk_size=0))(module, x)
    np.testing.assert_allclose(got, expected, rtol=2e-5, atol=2e-6)


def test_negative_chunk_size_is_rejected():
    with pytest.raises(ValueError, match="chunk_size"):
        nonzero_transition()(jnp.ones((5, 8)), chunk_size=-1)


def test_pairformer_with_chunked_transitions(monkeypatch):
    block = PairformerBlock(
        key=jax.random.key(0),
        c_z=8,
        c_s=8,
        n_heads=2,
        c_hidden_mul=8,
        c_hidden_pair_att=4,
        no_heads_pair=2,
    )
    leaves, structure = jax.tree.flatten(block)
    block = jax.tree.unflatten(
        structure,
        [
            jax.random.normal(key, leaf.shape) * 0.2
            for key, leaf in zip(jax.random.split(jax.random.key(1), len(leaves)), leaves, strict=True)
        ],
    )
    s = jax.random.normal(jax.random.key(2), (5, 8))
    z = jax.random.normal(jax.random.key(3), (5, 5, 8))
    mask = jnp.ones((5, 5)).at[-1].set(0)

    def evaluate():
        return jax.jit(lambda m, s, z, mask: m(s, z, mask, trimul_kernel="xla", triattn_kernel="xla"))(
            block, s, z, mask
        )

    expected = evaluate()
    monkeypatch.setattr(transition_module, "INTERMEDIATE_BUDGET", 2 * 32 * 4 * 4)
    actual = evaluate()
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-6)
