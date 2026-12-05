import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import DTypeLike

from mufold.nn.swiglu import swiglu_transition, swiglu_transition_reference


def operands(rows: int, channels: int = 32, hidden: int = 64) -> tuple[jax.Array, ...]:
    keys = jax.random.split(jax.random.key(0), 5)
    x = jax.random.normal(keys[0], (rows, channels))
    norm_weight = 1.0 + 0.1 * jax.random.normal(keys[1], (channels,))
    norm_bias = 0.1 * jax.random.normal(keys[2], (channels,))
    w12 = jax.random.normal(keys[3], (2 * hidden, channels)) / channels**0.5
    w3 = jax.random.normal(keys[4], (channels, hidden)) / hidden**0.5
    return x, norm_weight, norm_bias, w12, w3


@pytest.mark.parametrize("residual", [True, False])
def test_values_match_xla_with_padded_rows(residual: bool) -> None:
    x, *weights = operands(45)
    got = swiglu_transition(x.reshape(5, 9, -1), *weights, eps=1e-5, residual=residual)
    want = swiglu_transition_reference(x, *weights, 1e-5, residual)
    np.testing.assert_allclose(got.reshape(want.shape), want, rtol=1e-5, atol=1e-5)


def test_input_cotangent_is_the_fused_kernel_and_matches_xla() -> None:
    x, *weights = operands(64)
    dy = jax.random.normal(jax.random.key(1), x.shape)

    def fused(x: jax.Array) -> jax.Array:
        return jnp.sum(swiglu_transition(x, *weights, eps=1e-5) * dy)

    def reference(x: jax.Array) -> jax.Array:
        return jnp.sum(swiglu_transition_reference(x, *weights, 1e-5, True) * dy)

    np.testing.assert_allclose(jax.grad(fused)(x), jax.grad(reference)(x), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(jax.grad(jax.checkpoint(fused))(x), jax.grad(reference)(x), rtol=1e-4, atol=1e-5)


def test_weight_gradients_fall_back_to_xla() -> None:
    x, *weights = operands(32)

    def fused(x: jax.Array, *weights: jax.Array) -> jax.Array:
        return jnp.sum(swiglu_transition(x, *weights, eps=1e-5) ** 2)

    def reference(x: jax.Array, *weights: jax.Array) -> jax.Array:
        return jnp.sum(swiglu_transition_reference(x, *weights, 1e-5, True) ** 2)

    got = jax.grad(fused, argnums=(0, 1, 2, 3, 4))(x, *weights)
    want = jax.grad(reference, argnums=(0, 1, 2, 3, 4))(x, *weights)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("residual", "matmul_dtype", "tol"),
    [(True, None, 1e-4), (True, jnp.bfloat16, 3e-2), (False, jnp.bfloat16, 3e-2)],
)
def test_a_preceding_residual_add_is_fused(residual: bool, matmul_dtype: DTypeLike | None, tol: float) -> None:
    x, *weights = operands(45)
    update = jax.random.normal(jax.random.key(2), x.shape)
    dy = jax.random.normal(jax.random.key(1), x.shape)
    got = swiglu_transition(x, *weights, eps=1e-5, residual=residual, update=update, matmul_dtype=matmul_dtype)
    want = swiglu_transition_reference(x + update, *weights, 1e-5, residual, matmul_dtype=matmul_dtype)
    assert got.dtype == want.dtype == (jnp.float32 if residual or matmul_dtype is None else jnp.dtype(matmul_dtype))
    np.testing.assert_allclose(got, want, rtol=tol, atol=tol)

    def fused(x: jax.Array, u: jax.Array) -> jax.Array:
        return jnp.sum(
            swiglu_transition(x, *weights, eps=1e-5, residual=residual, update=u, matmul_dtype=matmul_dtype) * dy
        )

    def reference(x: jax.Array, u: jax.Array) -> jax.Array:
        return jnp.sum(swiglu_transition_reference(x + u, *weights, 1e-5, residual, matmul_dtype=matmul_dtype) * dy)

    for g, w in zip(jax.grad(fused, (0, 1))(x, update), jax.grad(reference, (0, 1))(x, update), strict=True):
        assert g.dtype == jnp.float32
        np.testing.assert_allclose(g, w, rtol=tol, atol=tol)
