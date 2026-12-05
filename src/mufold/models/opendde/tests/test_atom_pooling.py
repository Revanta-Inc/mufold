import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.alphafold3.utils import aggregate_atom_to_token


@pytest.mark.parametrize("reduce", ["mean", "sum"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_pooling_ragged_owners_batch_padding_and_gradient(reduce, dtype):
    owner = jnp.asarray([2, 0, 2, 3, 0])
    x = jnp.asarray(np.arange(2 * 5 * 4).reshape(2, 5, 4) / 7, dtype)
    x = x.at[:, 3].set(jnp.nan)
    fn = jax.jit(lambda x: aggregate_atom_to_token(x, owner, 3, reduce))
    value = fn(x)
    source = np.asarray(x, np.float64)
    expected = np.zeros((2, 3, 4))
    for token in (0, 2):
        selected = source[:, np.asarray(owner) == token]
        expected[:, token] = selected.mean(1) if reduce == "mean" else selected.sum(1)
    np.testing.assert_allclose(value, np.asarray(jnp.asarray(expected, dtype)), atol=2e-6)
    grad = jax.grad(lambda x: fn(x).astype(jnp.float32).sum())(x)
    expected_grad = np.ones((2, 5, 4)) * (0.5 if reduce == "mean" else 1)
    expected_grad[:, 3] = 0
    np.testing.assert_array_equal(grad, expected_grad)
    assert value.dtype == dtype


def test_bfloat16_pool_accumulates_small_contributions_before_rounding():
    x = jnp.asarray([1] + [0.001] * 20, jnp.bfloat16)[:, None]
    value = aggregate_atom_to_token(x, jnp.zeros(21, jnp.int32), 1)
    expected = jnp.asarray(np.asarray(x, np.float64).mean(0, keepdims=True), jnp.bfloat16)
    np.testing.assert_array_equal(value, expected)


def test_pooling_rejects_unknown_reduction():
    with pytest.raises(ValueError, match="unknown reduction"):
        aggregate_atom_to_token(jnp.ones((2, 1)), jnp.zeros(2, jnp.int32), 1, "unknown")  # ty: ignore[invalid-argument-type]
