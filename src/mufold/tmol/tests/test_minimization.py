import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import MinimizationOptions, minimize, prepare, relax
from mufold.tmol.minimization import _armijo_linesearch, _history_direction, lbfgs_two_loop
from mufold.tmol.nonbonded import REFERENCE_REVISION
from mufold.tmol.tests.test_nonbonded import structure

from ._fixtures import fixture_path, load_fixture

pytestmark = pytest.mark.usefixtures("on_cpu")


def fixture(name):
    return load_fixture("minimization", name)


def options(data, **overrides):
    return MinimizationOptions(**(json.loads(str(data["options"])) | overrides))


@pytest.mark.parametrize("capacity", [1, 4, 7])
def test_history_products_follow_insertions_wraps_rejected_curvature_and_resets(capacity):
    n = 19
    base = jnp.linspace(0.2, 1.3, n)
    axis = jnp.linspace(-0.8, 0.9, n)
    diagonal = jnp.linspace(0.7, 2.1, n)
    previous_gradient, reference = base * diagonal, base
    directions = jnp.zeros((capacity, n))
    steps = jnp.zeros_like(directions)
    count = start = jnp.int32(0)
    before = jax.config.x64_enabled
    with jax.enable_x64():
        gram = jnp.zeros((capacity, capacity), jnp.float64)
    for iteration in range(40):
        t = iteration - 1 if iteration and iteration % 5 == 0 else iteration
        point = base + 0.025 * t * axis
        gradient = diagonal * point
        with jax.enable_x64():
            direction, _, directions, steps, count, start, reference, finite, gram = _history_direction(
                gradient,
                previous_gradient,
                point,
                reference,
                directions,
                steps,
                count,
                start,
                np.bool_(iteration > 0),
                np.bool_(iteration in (13, 31)),
                np.bool_(False),
                gram,
            )
        assert bool(finite)
        assert np.asarray(gram).dtype == np.float64
        expected = np.asarray(steps, np.float64) @ np.asarray(directions, np.float64).T
        np.testing.assert_allclose(gram, expected, atol=1e-11, rtol=2e-12)
        np.testing.assert_allclose(
            direction, lbfgs_two_loop(gradient, directions, steps, int(start)), atol=2e-6, rtol=2e-6
        )
        previous_gradient = gradient
    assert jax.config.x64_enabled == before


def test_nonfinite_slope_clears_cached_history_products_before_recovery():
    steps = jnp.eye(4, 19)
    directions = 2 * steps
    gradient = jnp.full(19, 1e30)
    point = jnp.zeros(19)
    with jax.enable_x64():
        gram = steps.astype(jnp.float64) @ directions.astype(jnp.float64).T
        result = _history_direction(
            gradient,
            gradient,
            point,
            point,
            directions,
            steps,
            jnp.int32(4),
            jnp.int32(2),
            np.bool_(False),
            np.bool_(False),
            np.bool_(False),
            gram,
        )
    assert not bool(result[7])
    assert int(result[4]) == int(result[5]) == 0
    for value in (result[2], result[3], result[8]):
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parity
def test_compact_direction_matches_native_circular_and_absent_history():
    data = fixture("history")
    assert str(data["revision"]) == REFERENCE_REVISION
    before = jax.config.x64_enabled
    for start in range(len(data["steps"])):
        direction = lbfgs_two_loop(
            jnp.asarray(data["gradient"]), jnp.asarray(data["directions"]), jnp.asarray(data["steps"]), start
        )
        np.testing.assert_allclose(direction, data["expected"][start], atol=2e-6, rtol=1e-6)
    assert jax.config.x64_enabled == before
    zero = jnp.zeros_like(jnp.asarray(data["steps"]))
    np.testing.assert_array_equal(lbfgs_two_loop(jnp.asarray(data["gradient"]), zero, zero), -data["gradient"])


@pytest.mark.parity
def test_armijo_states_match_native_including_nonfinite_trials_and_failure():
    data = json.loads(fixture_path("minimization", "linesearch.json").read_text())
    assert data["revision"] == REFERENCE_REVISION
    for case in data["cases"]:
        trials = []

        def phi(alpha, case=case, trials=trials):
            trials.append(alpha)
            a = np.float32(alpha)
            if case["tag"] == "failed":
                return 2.0 if a > 0 else 1.0
            if case["nonfinite"] and a > 0.1:
                return float("inf")
            return float(1 + case["derivative"] * a + 0.5 * case["curvature"] * a**2)

        accepted, _, failed = _armijo_linesearch(
            phi, 1.0, case["derivative"], case["start"], minstep=1e-8, dtype=np.dtype("float32")
        )
        assert accepted == case["accepted"]
        assert failed == (case["status"] == 3)
        expected_trials = case["trials"] + ([] if case["trial_is_accepted"] else [case["accepted"]])
        np.testing.assert_array_equal(trials, expected_trials)


@pytest.mark.parity
def test_quadratic_accepted_trajectory_matches_native_through_history_wrap():
    data = fixture("quadratic")
    diagonal, center = jnp.asarray(data["diagonal"]), jnp.asarray(data["center"])
    result = minimize(
        lambda x: (0.5 * diagonal * (x - center) ** 2).sum(),
        jnp.asarray(data["initial"]),
        options=options(data, record_trajectory=True),
    )
    assert result.coordinate_history is not None
    np.testing.assert_allclose(result.coordinate_history, data["coordinates"], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(result.energies, data["energies"], atol=2e-6, rtol=1e-6)
    np.testing.assert_array_equal(result.step_sizes, data["steps"])
    assert result.status == "max_iter"
    assert result.iterations == 18


@pytest.mark.parity
@pytest.mark.parametrize("name", ["peptide", "hydrogens", "fixed_target"])
def test_ten_term_cartesian_trajectory_and_exact_fixed_atoms(name):
    data = fixture(name)
    assert str(data["revision"]) == REFERENCE_REVISION
    atoms = structure(data)
    before = atoms.coord.copy()
    system = prepare(atoms)
    result = relax(system, movable=data["movable"], options=options(data, record_trajectory=True))
    assert result.coordinate_history is not None
    np.testing.assert_allclose(result.coordinate_history, data["coordinates"], atol=4e-4, rtol=2e-5)
    np.testing.assert_allclose(result.energies, data["energies"], atol=3e-3, rtol=2e-5)
    np.testing.assert_array_equal(result.step_sizes, data["steps"])
    np.testing.assert_array_equal(result.coordinates[~data["movable"]], before[~data["movable"]])
    np.testing.assert_array_equal(result.gradient[~data["movable"]], 0)
    np.testing.assert_array_equal(atoms.coord, before)
    np.testing.assert_array_equal(system.coordinates, before)
    assert np.isfinite(result.coordinates).all()
    assert np.isfinite(result.gradient).all()
    assert np.all(np.diff(result.energies) <= 0)
    assert result.energy < result.energies[0]
    assert result.iterations == 12
    assert result.status == "max_iter"
    assert not result.converged
    terms = jax.jit(lambda x: system.scorer.values(x))(jnp.asarray(data["coordinates"][-1]))
    np.testing.assert_allclose(terms, data["endpoint_terms"], atol=5e-4, rtol=2e-5)


def test_convergence_patience_gradient_tolerance_and_fixed_iterations():
    stationary = jnp.zeros(3)

    def objective(x):
        return jnp.sum(x**2)

    result = minimize(objective, stationary, options=MinimizationOptions(patience=3))
    assert result.status == "converged"
    assert result.converged
    assert result.iterations == 3
    assert result.evaluations == 4
    np.testing.assert_array_equal(result.energies, 0)
    result = minimize(objective, stationary, options=MinimizationOptions(gradtol=0))
    assert result.iterations == 1
    result = minimize(objective, stationary, options=MinimizationOptions(max_iter=7, fixed_iterations=True))
    assert result.iterations == 7
    assert result.status == "max_iter"
    assert result.coordinate_history is None


@pytest.mark.parity
def test_protein_convergence_matches_native_stopping_and_retains_fixed_heavy_atoms():
    data = fixture("hydrogens_converged")
    system = prepare(structure(data))
    result = relax(system, movable=data["movable"], options=options(data, record_trajectory=True))
    assert result.status == str(data["status"]) == "converged"
    assert result.iterations == len(data["steps"]) == 37
    np.testing.assert_allclose(result.coordinates, data["coordinates"][-1], atol=3e-3, rtol=2e-5)
    # Nonbonded reduction-order differences accumulate over the trajectory.
    np.testing.assert_allclose(result.energies, data["energies"], atol=3e-3, rtol=2e-5)
    same_points = jax.jit(jax.vmap(system.scorer))(jnp.asarray(data["coordinates"]))
    np.testing.assert_allclose(same_points, data["energies"], atol=5e-4, rtol=2e-5)
    np.testing.assert_array_equal(result.coordinates[~data["movable"]], data["initial"][~data["movable"]])
    assert result.energy < result.energies[0]
    assert np.all(np.diff(result.energies) <= 0)


def test_nonfinite_trials_are_rejected_without_contaminating_result():
    def objective(x):
        return jnp.where(x[0] >= 0.5, jnp.inf, 0.5 * (x[0] - 1) ** 2)

    result = minimize(objective, jnp.zeros(1), options=MinimizationOptions(max_iter=1))
    np.testing.assert_array_equal(result.coordinates, [0.25])
    assert result.energy < result.energies[0]
    assert np.isfinite(result.gradient).all()


def test_failed_search_restarts_once_then_reports_stalled_without_false_convergence():
    @jax.custom_jvp
    def inconsistent(x):
        return x[0]

    @inconsistent.defjvp
    def inconsistent_jvp(primals, tangents):
        return inconsistent(primals[0]), -tangents[0][0]

    result = minimize(inconsistent, jnp.zeros(1), options=MinimizationOptions(max_iter=9, minstep=1e-8))
    assert result.status == "stalled"
    assert not result.converged
    assert result.iterations == 2
    np.testing.assert_array_equal(result.coordinates, 0)
    np.testing.assert_array_equal(result.step_sizes, 0)
    np.testing.assert_array_equal(result.energies, 0)


def test_all_fixed_and_zero_iteration_requests_preserve_inputs():
    data = fixture("hydrogens")
    system = prepare(structure(data))
    fixed = relax(system, movable=np.zeros(len(system.coordinates), bool))
    assert fixed.status == "no_movable_atoms"
    assert fixed.converged
    assert fixed.iterations == 0
    assert fixed.evaluations == 1
    np.testing.assert_array_equal(fixed.coordinates, system.coordinates)
    np.testing.assert_array_equal(fixed.gradient, 0)
    zero = relax(system, options=MinimizationOptions(max_iter=0))
    assert zero.iterations == 0
    assert zero.status == "max_iter"
    np.testing.assert_array_equal(zero.coordinates, system.coordinates)


def test_prepared_scorer_reuse_and_explicit_starting_coordinates():
    data = fixture("hydrogens")
    system = prepare(structure(data))
    config = MinimizationOptions(max_iter=2, fixed_iterations=True)
    first = relax(system, movable=data["movable"], options=config)
    repeated = relax(system, movable=data["movable"], options=config)
    np.testing.assert_array_equal(first.coordinates, repeated.coordinates)
    np.testing.assert_array_equal(first.energies, repeated.energies)
    continued = relax(system, coordinates=first.coordinates, movable=data["movable"], options=config)
    assert continued.energy <= first.energy
    np.testing.assert_array_equal(system.coordinates, data["initial"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_iter": -1},
        {"max_iter": True},
        {"history_size": 0},
        {"patience": 0},
        {"atol": -1},
        {"rtol": float("nan")},
        {"gradtol": float("inf")},
        {"lr": 0},
        {"minstep": 0},
    ],
)
def test_invalid_minimization_options_raise(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        MinimizationOptions(**kwargs)


def test_invalid_layout_mask_and_initial_derivatives_raise():
    data = fixture("peptide")
    system = prepare(structure(data))
    with pytest.raises(ValueError, match="shape"):
        relax(system, coordinates=jnp.zeros((1, 3)))
    with pytest.raises(ValueError, match="boolean mask"):
        relax(system, movable=np.ones(len(system.coordinates), np.int32))
    with pytest.raises(ValueError, match="finite"):
        minimize(jnp.sum, jnp.array([jnp.nan]))
    with pytest.raises(FloatingPointError, match="initial"):
        minimize(lambda x: jnp.sqrt(x[0]), jnp.zeros(1))
    with pytest.raises(FloatingPointError, match="directional derivative"):
        minimize(lambda x: 1e30 * x[0], jnp.zeros(1))
