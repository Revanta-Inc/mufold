import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.triangle import TriangleAttention, row_chunk_size


def randomize(module, key):
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            jax.random.normal(k, leaf.shape, leaf.dtype) * 0.3 if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf
            for k, leaf in zip(keys, leaves, strict=True)
        ],
    )


def test_row_chunk_size_only_kicks_in_above_the_budget():
    budget = 1 << 20
    assert row_chunk_size(16, 4, 16, 4, budget) is None
    chunk = row_chunk_size(4096, 4, 256, 4, budget)
    assert chunk is not None
    assert chunk * 4 * 256 * 256 * 4 <= budget
    assert row_chunk_size(8, 8, 4096, 4, budget) == 1


@pytest.mark.parametrize("chunk", [1, 5, 8, 37])
def test_chunked_triangle_attention_is_bit_identical(chunk):
    n, c, heads = 37, 32, 4
    attention = TriangleAttention(c, 8, heads, starting=True, key=jax.random.key(0))
    x = jax.random.normal(jax.random.key(1), (n, n, c))
    expected = attention(x, kernel="xla")

    normed = attention.layer_norm(x)
    mask = jnp.ones(x.shape[:-1], x.dtype)
    mask_bias = (attention.inf * (mask - 1))[..., :, None, None, :]
    triangle_bias = jnp.expand_dims(jnp.moveaxis(attention.linear(normed), -1, -3), axis=-4)

    got = attention._chunked(normed, mask_bias, triangle_bias, chunk)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.parametrize("chunk", [1, 4, 7])
def test_checkpointed_chunks_match_dense_input_and_parameter_gradients(chunk):
    n, c, heads = 7, 8, 2
    attention = randomize(TriangleAttention(c, 4, heads, key=jax.random.key(0)), jax.random.key(1))
    x = jax.random.normal(jax.random.key(2), (n, n, c))
    cotangent = jax.random.normal(jax.random.key(3), x.shape)
    mask = jnp.ones((n, n)).at[:, -1].set(0)

    def score(args, chunk_size):
        module, inputs = args
        if chunk_size is None:
            output = module(inputs, mask, kernel="xla")
        else:
            normed = module.layer_norm(inputs)
            mask_bias = (module.inf * (mask - 1))[:, None, None, :]
            triangle_bias = jnp.expand_dims(jnp.moveaxis(module.linear(normed), -1, -3), axis=-4)
            output = module._chunked(normed, mask_bias, triangle_bias, chunk_size)
        return jnp.sum(output * cotangent)

    evaluate = eqx.filter_jit(eqx.filter_value_and_grad(score))
    actual = evaluate((attention, x), chunk)
    expected = evaluate((attention, x), None)
    assert float(jnp.linalg.norm(actual[1][1])) > 0
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=3e-5)
