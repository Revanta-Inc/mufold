import jax
import jax.numpy as jnp
import numpy as np

from mufold.design import BatchLoss, StraightThrough, batched_simplex_APGM
from mufold.design.losses import rounded, straight_through


class Quadratic(BatchLoss):
    target: jax.Array
    weight: jax.Array

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
        values = (self.weight[:, None] * jnp.square(x - self.target)).sum((-1, -2))
        return values, {"value": values}

    def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
        (values, aux), grad = super().value_and_grad(x, key=key)
        return (values, aux | {"own_backward": jnp.ones_like(values)}), grad


def test_the_value_is_the_roundings_and_the_gradient_is_taken_there():
    x = jax.nn.softmax(jax.random.normal(jax.random.key(0), (3, 6, 20)), -1)
    keys = jax.random.split(jax.random.key(1), 3)
    inner = Quadratic(jax.nn.softmax(jax.random.normal(jax.random.key(2), (6, 20)), -1), jnp.arange(1.0, 7.0))
    (values, aux), grad = StraightThrough(inner).value_and_grad(x, key=keys)
    (expected, _), expected_grad = inner.value_and_grad(rounded(x), key=keys)
    np.testing.assert_allclose(values, expected, rtol=1e-6)
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-6)
    np.testing.assert_array_equal(aux["own_backward"], 1)
    np.testing.assert_allclose(StraightThrough(inner)(x, key=keys)[0], expected, rtol=1e-6)
    np.testing.assert_array_equal(rounded(x).sum(-1), 1)
    np.testing.assert_array_equal(rounded(x).argmax(-1), x.argmax(-1))


def test_differentiating_the_call_gives_the_straight_through_gradient_of_an_exact_rounding():
    x = jax.nn.softmax(jax.random.normal(jax.random.key(3), (3, 6, 20)), -1)
    keys = jax.random.split(jax.random.key(4), 3)
    inner = Quadratic(jax.nn.softmax(jax.random.normal(jax.random.key(5), (6, 20)), -1), jnp.arange(1.0, 7.0))
    loss = StraightThrough(inner)
    grad = jax.grad(lambda v: loss(v, key=keys)[0].sum())(x)
    _, expected = loss.value_and_grad(x, key=keys)
    assert float(jnp.abs(grad).sum()) > 0
    np.testing.assert_allclose(grad, expected, rtol=1e-6)
    for dtype in (jnp.float32, jnp.bfloat16):
        np.testing.assert_array_equal(straight_through(x.astype(dtype)), rounded(x.astype(dtype)))


def test_straight_through_descent_finds_the_best_sequence_of_a_linear_loss():
    costs = jax.random.normal(jax.random.key(3), (8, 20))

    class Linear(BatchLoss):
        def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
            values = (x * costs).sum((-1, -2))
            return values, {}

    start = jnp.full((2, 8, 20), 1 / 20)
    _, best, *_ = batched_simplex_APGM(
        loss_function=StraightThrough(Linear()), x=start, n_steps=60, stepsize=0.1, key=jax.random.key(4)
    )
    np.testing.assert_array_equal(np.asarray(best).argmax(-1), np.broadcast_to(np.asarray(costs).argmin(-1), (2, 8)))
