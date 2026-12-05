import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol._minimization_neighbors import CartesianNeighborBuilder
from mufold.tmol.minimization import _cartesian_kernel
from mufold.tmol.tests.test_neighbors import _large_system

pytestmark = pytest.mark.usefixtures("on_cpu")


def test_fresh_shell_terms_gradients_live_weights_and_large_motion_fallback():
    system = _large_system()
    builder = CartesianNeighborBuilder(system.scorer)
    shell = builder(system.coordinates)
    assert len(shell.nonbonded[0]) < len(system.scorer.nonbonded.pair_i)
    assert shell.isotropic is not None
    assert len(shell.isotropic[0]) < len(shell.nonbonded[0])
    assert len(shell.bridges[0]) < len(shell.lkball[0])
    full = jax.jit(jax.value_and_grad(lambda w, x: jnp.dot(w, system.scorer.values(x)), argnums=1))
    sparse = jax.jit(jax.value_and_grad(lambda w, x: jnp.dot(w, shell.values(system.scorer, x)), argnums=1))
    rng = np.random.default_rng(88)
    near = system.coordinates + jnp.asarray(rng.normal(0, 0.01, system.coordinates.shape), jnp.float32)
    assert bool(shell.safe(near))
    moved = near.at[system.topology.atom_maps[3]].add(jnp.asarray([0, -36.2, 0]))
    for xyz in (near, near + 1.8, moved):
        for weights in (system.scorer.weights, system.scorer.weights * 0.7):
            expected, actual = full(weights, xyz), sparse(weights, xyz)
            np.testing.assert_allclose(actual[0], expected[0], atol=0.005, rtol=3e-5)
            np.testing.assert_allclose(actual[1], expected[1], atol=0.003, rtol=3e-5)
    refreshed = builder(moved)
    actual = jax.jit(lambda x: refreshed.values(system.scorer, x))(moved)
    expected = jax.jit(lambda x: system.scorer.values(x))(moved)
    np.testing.assert_allclose(actual, expected, atol=0.005, rtol=3e-5)


def _check_projected_kernel(selection="partial"):
    system = _large_system()
    indices = jnp.arange(0, len(system.coordinates), 2 if selection == "partial" else 1)
    if selection == "permuted":
        indices = indices[::-1]
    kernel = _cartesian_kernel(system, indices, system.coordinates)
    origin = system.coordinates[indices].reshape(-1)
    direction = jnp.asarray(np.random.default_rng(18).normal(0, 0.1, origin.shape), origin.dtype)
    reference = jax.jit(
        jax.value_and_grad(
            lambda w, x: jnp.dot(w, system.scorer.values(system.coordinates.at[indices].set(x.reshape(-1, 3)))),
            argnums=1,
        )
    )
    term_values = jax.jit(lambda point: system.scorer.values(system.coordinates.at[indices].set(point.reshape(-1, 3))))
    for alpha in (0.0, 0.2, 40.0):
        for weights in (system.scorer.weights, system.scorer.weights * 0.7):
            value, gradient, finite, point, maximum, terms = kernel(
                weights, system.coordinates, origin, direction, np.float32(alpha)
            )
            expected, expected_gradient = reference(weights, point)
            assert bool(finite)
            np.testing.assert_allclose(value, expected, atol=0.005, rtol=3e-5)
            np.testing.assert_allclose(gradient, expected_gradient, atol=0.005, rtol=5e-5)
            np.testing.assert_allclose(maximum, jnp.max(jnp.abs(gradient)), atol=0.001, rtol=3e-5)
            expected_terms = term_values(point)
            np.testing.assert_allclose(terms, expected_terms, atol=0.005, rtol=3e-5)
            np.testing.assert_array_equal(point, origin + np.float32(alpha) * direction)


@pytest.mark.parametrize("selection", ["partial", "all", "permuted"])
def test_projected_kernel_handles_current_trials_and_invalidated_shell(selection):
    _check_projected_kernel(selection)


def test_trial_queries_preserve_accepted_reference_and_refresh_moving_origins(monkeypatch):
    system = _large_system()
    indices = jnp.arange(0, len(system.coordinates), 2)
    queries = []
    original_builder = CartesianNeighborBuilder.__call__

    def observed(builder, xyz):
        queries.append(np.asarray(xyz).copy())
        return original_builder(builder, xyz)

    monkeypatch.setattr(CartesianNeighborBuilder, "__call__", observed)
    kernel = _cartesian_kernel(system, indices, system.coordinates)
    origin = system.coordinates[indices].reshape(-1)
    direction = jnp.asarray(np.random.default_rng(71).normal(0, 0.1, origin.shape), origin.dtype)
    reference = jax.jit(
        jax.value_and_grad(
            lambda w, point: jnp.dot(w, system.scorer.values(system.coordinates.at[indices].set(point.reshape(-1, 3)))),
            argnums=1,
        )
    )

    def check(current, alpha):
        value, gradient, finite, point, _, terms = kernel(
            system.scorer.weights, system.coordinates, current, direction, np.float32(alpha)
        )
        expected = reference(system.scorer.weights, point)
        assert bool(finite)
        np.testing.assert_allclose(value, expected[0], atol=0.005, rtol=3e-5)
        np.testing.assert_allclose(gradient, expected[1], atol=0.005, rtol=5e-5)
        np.testing.assert_allclose(value, np.dot(np.asarray(system.scorer.weights), terms), atol=0.005, rtol=3e-5)
        return point

    assert len(queries) == 1
    trial = check(origin, 40)
    assert len(queries) == 2
    expected_xyz = np.asarray(system.coordinates).copy()
    expected_xyz[np.asarray(indices)] = np.asarray(trial).reshape(-1, 3)
    np.testing.assert_array_equal(queries[-1], expected_xyz)
    check(origin, 0)
    assert len(queries) == 2
    accepted = origin + np.float32(0.6)
    check(accepted, 0)
    assert len(queries) == 3
    expected_xyz[np.asarray(indices)] = np.asarray(accepted).reshape(-1, 3)
    np.testing.assert_array_equal(queries[-1], expected_xyz)
    check(accepted, 40)
    assert len(queries) == 4
    check(accepted, 0)
    assert len(queries) == 4
    invalid = kernel(system.scorer.weights, system.coordinates, accepted, direction, np.float32(np.nan))
    assert not bool(invalid[2])
    assert len(queries) == 4
    check(accepted, 0)
    assert len(queries) == 4


def test_cpu_trial_point_preserves_float64_step_precision():
    system = _large_system()
    with jax.enable_x64():
        coordinates = system.coordinates.astype(jnp.float64)
        indices = jnp.arange(len(coordinates))
        kernel = _cartesian_kernel(system, indices, coordinates)
        origin = coordinates.reshape(-1)
        direction = jnp.full(origin.shape, 0.125, jnp.float64)
        alpha = np.float64(1 + 2**-30)
        result = kernel(system.scorer.weights, coordinates, origin, direction, alpha)
        assert bool(result[2])
        expected = np.asarray(origin) + alpha * np.asarray(direction)
        np.testing.assert_array_equal(result[3], expected)


def test_minimization_buckets_are_independent_of_previous_request_geometry():
    system = _large_system()
    indices = jnp.arange(len(system.coordinates))
    origin = system.coordinates.reshape(-1)
    direction = jnp.full(origin.shape, 0.01, origin.dtype)

    def evaluate():
        kernel = _cartesian_kernel(system, indices, system.coordinates)
        result = kernel(system.scorer.weights, system.coordinates, origin, direction, np.float32(0.1))
        return jax.device_get(result)

    first = evaluate()
    ((_, builder, _),) = system._minimization_cache.values()
    initial = builder.capacities.copy()
    clustered = system.coordinates.at[:, 1].set(system.coordinates[:, 1] % 40)
    builder(clustered)
    assert builder.capacities != initial
    second = evaluate()
    assert builder.capacities == initial
    for actual, expected in zip(second, first, strict=True):
        np.testing.assert_array_equal(actual, expected)
