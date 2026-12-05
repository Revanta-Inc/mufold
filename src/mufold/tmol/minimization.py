from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from math import isfinite
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array

from ._execution import ExecutionDevice, model_key, system_on_device
from ._execution import execution_device as select_execution_device
from ._minimization_neighbors import CartesianNeighborBuilder, CartesianNeighbors
from .prepare import PreparedSystem
from .scoring import ScoreFunction


@dataclass(frozen=True)
class MinimizationOptions:
    """Native single-pose defaults; tolerances use weighted score units."""

    max_iter: int = 200
    history_size: int = 128
    lr: float = 1.0
    atol: float | None = 1e-2
    rtol: float | None = None
    gradtol: float | None = None
    patience: int = 5
    minstep: float = 1e-12
    fixed_iterations: bool = False
    record_trajectory: bool = False

    def __post_init__(self) -> None:
        for name, minimum in (("max_iter", 0), ("history_size", 1), ("patience", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("lr", "minstep"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("atol", "rtol", "gradtol"):
            value = getattr(self, name)
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be None or finite and nonnegative")
        for name in ("fixed_iterations", "record_trajectory"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")


@dataclass(frozen=True)
class MinimizationResult:
    coordinates: Array
    energy: float
    gradient: Array
    status: Literal["converged", "stalled", "max_iter", "no_movable_atoms"]
    iterations: int
    evaluations: int
    energies: np.ndarray
    step_sizes: np.ndarray
    max_gradients: np.ndarray
    coordinate_history: Array | None = None
    execution_device: str = "unknown"
    score_terms: np.ndarray | None = None

    @property
    def converged(self) -> bool:
        return self.status in ("converged", "no_movable_atoms")


@jax.jit
def _compact_direction(
    gradient: Array, directions: Array, steps: Array, start: Array, gram: Array | None = None
) -> Array:
    s, y, q = steps.astype(jnp.float64), directions.astype(jnp.float64), -gradient.astype(jnp.float64)
    order = (jnp.arange(len(steps)) + start) % len(steps)
    inverse = (jnp.arange(len(steps)) - start) % len(steps)
    a = (s @ q)[order]
    sy = (s @ y.T if gram is None else gram)[order][:, order]
    diagonal = jnp.diag(sy)
    r = jnp.triu(sy).at[jnp.diag_indices(len(steps))].set(jnp.where(diagonal == 0, 1, diagonal))
    u = solve_triangular(r, a, lower=False)
    q = q - y.T @ u[inverse]
    v = diagonal * u - (y @ q)[order]
    p = solve_triangular(r.T, v, lower=True)
    return (q + s.T @ p[inverse]).astype(gradient.dtype)


def lbfgs_two_loop(gradient: Array, directions: Array, steps: Array, history_start: int = 0) -> Array:
    with jax.enable_x64():
        arguments = jax.device_put((gradient, directions, steps, np.int32(history_start)), jax.devices("cpu")[0])
        direction = _compact_direction(*arguments)
    return jax.device_put(direction, gradient.device)


@eqx.filter_jit
def _value_and_grad(objective: Callable[[Array], Array], coordinates: Array) -> tuple[Array, Array, Array]:
    value, gradient = jax.value_and_grad(objective)(coordinates)
    finite = jnp.isfinite(value) & jnp.all(jnp.isfinite(gradient)) & jnp.all(jnp.isfinite(coordinates))
    return value, gradient, finite


@jax.jit
def _dot(a: Array, b: Array) -> Array:
    return jnp.sum(a * b)


@jax.jit
def _max_gradient(gradient: Array) -> Array:
    return jnp.max(jnp.abs(gradient), initial=0)


@partial(jax.jit, donate_argnums=(4, 5, 11))
def _history_direction(
    gradient: Array,
    previous_gradient: Array,
    x: Array,
    reference: Array,
    directions: Array,
    steps: Array,
    count: Array,
    start: Array,
    update: Array,
    reset: Array,
    stalled: Array,
    gram: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    y, s = gradient - previous_gradient, x - reference
    insert = update & (_dot(y, s) > 1e-6)
    index = jnp.where(count < len(steps), count, start)

    def inserted() -> tuple[Array, Array, Array]:
        new_directions, new_steps = directions.at[index].set(y), steps.at[index].set(s)
        s64, y64 = new_steps.astype(jnp.float64), new_directions.astype(jnp.float64)
        # Replacing one circular slot changes only this row and column of S Y^T.
        row, column = s64[index] @ y64.T, s64 @ y64[index]
        new_gram = gram.at[index].set(row).at[:, index].set(column)
        return new_directions, new_steps, new_gram

    directions, steps, gram = jax.lax.cond(insert, inserted, lambda: (directions, steps, gram))
    reference = jnp.where(insert, x, reference)
    start = jnp.where(insert & (count == len(steps)), (start + 1) % len(steps), start)
    count = jnp.where(insert, jnp.minimum(count + 1, len(steps)), count)
    direction = jax.lax.cond(
        count > 0, lambda: _compact_direction(gradient, directions, steps, start, gram), lambda: -gradient
    )
    directions, steps = jnp.where(reset, 0, directions), jnp.where(reset, 0, steps)
    gram = jnp.where(reset, 0, gram)
    direction, reference = jnp.where(reset, -gradient, direction), jnp.where(reset, x, reference)
    direction = jnp.where(stalled, 0, direction)
    slope = _dot(gradient, direction)
    invalid = ~jnp.isfinite(slope)
    directions, steps = jnp.where(invalid, 0, directions), jnp.where(invalid, 0, steps)
    gram = jnp.where(invalid, 0, gram)
    count, start = jnp.where(invalid, 0, count), jnp.where(invalid, 0, start)
    reference, direction = jnp.where(invalid, x, reference), jnp.where(invalid, -gradient, direction)
    slope = _dot(gradient, direction)
    direction = jnp.where(~stalled & (slope > -1e-5), direction * -jnp.sign(gradient * direction), direction)
    slope = _dot(gradient, direction)
    direction = jnp.where(~stalled & (slope > -1e-5), -gradient, direction)
    slope = _dot(gradient, direction)
    return direction, slope, directions, steps, count, start, reference, jnp.isfinite(slope), gram


def _armijo_linesearch(
    function: Callable[[float], float],
    phi0: float,
    slope: float,
    alpha0: float,
    *,
    minstep: float,
    dtype: np.dtype,
    searching: bool = True,
) -> tuple[float, float, bool]:
    scalar = dtype.type
    alpha = scalar(alpha0 if searching else 0)
    phi = function(float(alpha))

    def bound(step: np.floating, sigma: float) -> np.floating:
        return scalar(phi0) + step * scalar(sigma) * scalar(slope)

    linear = phi <= bound(alpha, 0.8)
    sufficient = phi <= bound(alpha, 0.1)
    accepted = alpha if searching and (linear or sufficient) else scalar(0)
    failed = False
    if searching and linear:
        # Tmol tries exactly one doubled step, accepting any further decrease.
        trial = scalar(alpha / scalar(0.5))
        phi_trial = function(float(trial))
        if phi_trial < phi:
            accepted = trial
        alpha = trial
    elif searching and not sufficient:
        while True:
            alpha = scalar(alpha * scalar(0.5) * scalar(0.5))
            phi = function(float(alpha))
            if phi <= bound(alpha, 0.1):
                accepted = alpha
                break
            if alpha < minstep:
                if phi < phi0:
                    accepted = alpha
                else:
                    accepted = scalar(0)
                    failed = True
                break
    # The caller restores and reevaluates the accepted point when necessary.
    if float(alpha) != float(accepted):
        function(float(accepted))
    if failed:
        retry = scalar(1) / np.sqrt(scalar(max(-slope, minstep)))
        next_step = float(min(scalar(1), retry))
    else:
        next_step = float(accepted) if searching else alpha0
    return float(accepted), next_step, failed


def minimize(
    objective: Callable[[Array], Array],
    coordinates: Array,
    *,
    options: MinimizationOptions | None = None,
) -> MinimizationResult:
    """Minimize one finite scalar JAX objective over a fixed array layout."""
    options = MinimizationOptions() if options is None else options
    x = jnp.asarray(coordinates)
    if x.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise ValueError("minimization coordinates must use float32 or float64")
    if not bool(jnp.all(jnp.isfinite(x))):
        raise ValueError("minimization coordinates must be finite")
    shape, dtype = x.shape, np.dtype(x.dtype)
    evaluations = 0
    cartesian = isinstance(objective, _CartesianObjective)
    maximum = 0.0
    score_terms = None

    def evaluate(point: Array, direction: Array | None = None, alpha: float = 0) -> tuple[float, Array, bool, Array]:
        nonlocal evaluations, maximum, score_terms
        if isinstance(objective, _CartesianObjective):
            if objective.kernel is None:
                v, g, finite, point, max_g, terms = _cartesian_evaluate(
                    objective, point, point if direction is None else direction, dtype.type(alpha)
                )
            else:
                v, g, finite, point, max_g, terms = objective.kernel(
                    objective.scorer.weights,
                    objective.original,
                    point,
                    point if direction is None else direction,
                    dtype.type(alpha),
                )
        else:
            v, g, finite = _value_and_grad(objective, point.reshape(shape))
            max_g = _max_gradient(g)
            terms = None
        evaluations += 1
        value, valid, max_gradient, score_terms = jax.device_get((v, finite, max_g, terms))
        maximum = float(max_gradient)
        return float(value), g.reshape(-1), bool(valid), point

    x = x.reshape(-1)
    energy, gradient, finite, x = evaluate(x)
    if not finite:
        raise FloatingPointError("initial minimization energy or gradient is nonfinite")
    energies, step_sizes, max_gradients = [energy], [], [maximum]
    trajectory = [x.reshape(shape)] if options.record_trajectory else None
    status: Literal["converged", "stalled", "max_iter", "no_movable_atoms"] = "max_iter"
    if x.size == 0:
        status = "no_movable_atoms"
    else:
        capacity = min(options.history_size, max(1, options.max_iter - 1))
        cpu = jax.devices("cpu")[0]
        with jax.default_device(cpu):
            directions = jnp.zeros((capacity, x.size), x.dtype)
            steps = jnp.zeros_like(directions)
            with jax.enable_x64():
                gram = jnp.zeros((capacity, capacity), jnp.float64)
        history_count, history_start = np.int32(0), np.int32(0)
        reference = x
        previous_gradient = gradient
        step = options.lr
        needs_reset, stalled, small_steps = False, False, 0
        for iteration in range(options.max_iter):
            was_reset = needs_reset
            arguments = (
                gradient,
                previous_gradient,
                x,
                reference,
                directions,
                steps,
                history_count,
                history_start,
                np.bool_(iteration > 0),
                np.bool_(needs_reset),
                np.bool_(stalled),
                gram,
            )
            if x.device != cpu:
                arguments = jax.device_put(arguments, cpu)
            with jax.enable_x64():
                (
                    direction,
                    slope_array,
                    directions,
                    steps,
                    history_count,
                    history_start,
                    reference,
                    finite_slope,
                    gram,
                ) = _history_direction(*arguments)
            if not bool(finite_slope):
                raise FloatingPointError("nonfinite minimization directional derivative")
            direction = jax.device_put(direction, x.device)
            slope = float(slope_array)
            needs_reset = False
            previous_gradient, previous_energy = arguments[0], energy
            origin = x

            def line_function(alpha: float, origin: Array = origin, direction: Array = direction) -> float:
                nonlocal x, energy, gradient
                if cartesian:
                    energy, gradient, valid, x = evaluate(origin, direction, alpha)
                else:
                    x = origin if alpha == 0 else origin + alpha * direction
                    energy, gradient, valid, x = evaluate(x)
                return energy if valid else float("inf")

            accepted, step, failed = _armijo_linesearch(
                line_function,
                energy,
                slope,
                min(step / 0.5, 1.0),
                minstep=options.minstep,
                dtype=dtype,
                searching=not stalled and slope < 0,
            )
            if failed:
                stalled |= was_reset
                needs_reset = not was_reset
            energies.append(energy)
            step_sizes.append(accepted)
            max_gradient = maximum
            max_gradients.append(max_gradient)
            if trajectory is not None:
                trajectory.append(x.reshape(shape))
            if not options.fixed_iterations:
                change = abs(energy - previous_energy)
                small = options.atol is not None and change <= options.atol
                if options.rtol is not None:
                    small |= 2 * change / (abs(energy) + abs(previous_energy) + 1e-10) <= options.rtol
                if not needs_reset:
                    small_steps = small_steps + 1 if small else 0
                if (options.gradtol is not None and max_gradient <= options.gradtol) or small_steps >= options.patience:
                    status = "converged"
                    break
                if stalled:
                    status = "stalled"
                    break
        if stalled:
            status = "stalled"
    return MinimizationResult(
        x.reshape(shape),
        energy,
        gradient.reshape(shape),
        status,
        len(step_sizes),
        evaluations,
        np.asarray(energies),
        np.asarray(step_sizes),
        np.asarray(max_gradients),
        None if trajectory is None else jnp.stack(trajectory),
        str(x.device),
        score_terms,
    )


class _CartesianObjective(eqx.Module):
    scorer: ScoreFunction
    original: Array
    indices: Array
    kernel: Callable | None = eqx.field(static=True, default=None)

    def expand(self, coordinates: Array) -> Array:
        return self.original.at[self.indices].set(coordinates)

    def __call__(self, coordinates: Array) -> Array:
        return self.scorer(self.expand(coordinates))


@jax.jit
def _cartesian_evaluate(
    objective: _CartesianObjective, origin: Array, direction: Array, alpha: Array
) -> tuple[Array, Array, Array, Array, Array, Array]:
    # Preserve the separate float32 multiply/add rounding of the host driver.
    displacement = jax.lax.optimization_barrier(alpha * direction)
    point = jnp.where(alpha == 0, origin, origin + displacement)

    def value_and_terms(x: Array) -> tuple[Array, Array]:
        terms = objective.scorer.values(objective.expand(x))
        return jnp.dot(objective.scorer.weights, terms), terms

    (value, terms), gradient = jax.value_and_grad(value_and_terms, has_aux=True)(point.reshape(-1, 3))
    finite = jnp.isfinite(value) & jnp.all(jnp.isfinite(gradient)) & jnp.all(jnp.isfinite(point))
    return value, gradient.reshape(-1), finite, point, jnp.max(jnp.abs(gradient), initial=0), terms


def _cpu_cartesian_kernel(
    sparse: Callable, fallback: Callable, builder: CartesianNeighborBuilder, indices: Array, coordinates: Array
) -> Callable:
    shell = builder(coordinates)
    reference = np.asarray(shell.reference)
    index = np.asarray(indices)
    all_atoms = np.array_equal(index, np.arange(len(coordinates)))
    last_origin = None

    def evaluate(weights: Array, original: Array, origin: Array, direction: Array, alpha: Array) -> tuple:
        nonlocal shell, reference, last_origin
        if origin is not last_origin:
            current = np.asarray(origin).reshape(-1, 3)
            displacement2 = np.max(np.sum((current - reference[index]) ** 2, -1), initial=0)
            if displacement2 > (0.4 * shell.skin) ** 2:
                if all_atoms:
                    accepted = current
                else:
                    accepted = np.asarray(original).copy()
                    accepted[index] = current
                shell = builder(jax.device_put(accepted, coordinates.device))
                reference = np.asarray(shell.reference)
            last_origin = origin
        # Separate NumPy operations preserve the driver's multiply/add rounding.
        current = np.asarray(origin)
        point = current if alpha == 0 else current + current.dtype.type(alpha) * np.asarray(direction)
        if all_atoms:
            xyz = point.reshape(-1, 3)
        else:
            xyz = np.asarray(original).copy()
            xyz[index] = point.reshape(-1, 3)
        displacement2 = np.max(np.sum((xyz.astype(np.float64) - reference) ** 2, -1), initial=0)
        trial_shell = shell
        if not np.isfinite(displacement2):
            return fallback(weights, original, origin, direction, alpha)
        if 4 * displacement2 >= (shell.skin - 1e-3) ** 2:
            # Rejected trials must not displace the accepted-state reference.
            trial_shell = builder(jax.device_put(xyz, coordinates.device))
        return sparse(weights, original, jax.device_put(point, coordinates.device), shell=trial_shell)

    return evaluate


def _cartesian_kernel(system: PreparedSystem, indices: Array, coordinates: Array) -> Callable:
    neighbors = len(coordinates) > 256
    cpu = isinstance(coordinates.device, jax.Device) and coordinates.device.platform == "cpu"
    all_atoms = np.array_equal(np.asarray(indices), np.arange(len(coordinates)))
    key = model_key(system.scorer), tuple(map(int, np.asarray(indices))), neighbors
    cache = system._minimization_cache
    if key not in cache:
        if len(cache) >= 4:
            cache.clear()
        scorer = system.scorer

        @jax.jit
        def evaluate(
            weights: Array, original: Array, origin: Array, direction: Array, alpha: Array
        ) -> tuple[Array, Array, Array, Array, Array, Array]:
            weighted = eqx.tree_at(lambda s: s.weights, scorer, weights)
            return _cartesian_evaluate(_CartesianObjective(weighted, original, indices), origin, direction, alpha)

        if neighbors:
            builder = CartesianNeighborBuilder(scorer)

            @jax.jit
            def evaluate_neighbors(
                weights: Array,
                original: Array,
                point: Array,
                *,
                shell: CartesianNeighbors,
            ) -> tuple[Array, Array, Array, Array, Array, Array]:
                def objective(x: Array) -> tuple[Array, Array]:
                    xyz = x.reshape(-1, 3) if all_atoms else original.at[indices].set(x.reshape(-1, 3))
                    terms = shell.sparse_values(scorer, xyz, builder.radial)
                    return jnp.dot(weights, terms), terms

                (value, terms), gradient = jax.value_and_grad(objective, has_aux=True)(point)
                finite = jnp.isfinite(value) & jnp.all(jnp.isfinite(gradient)) & jnp.all(jnp.isfinite(point))
                return value, gradient, finite, point, jnp.max(jnp.abs(gradient), initial=0), terms

            if isinstance(coordinates.device, jax.Device) and coordinates.device.platform == "mps":

                @jax.jit
                def trial(
                    original: Array, origin: Array, direction: Array, alpha: Array, shell: CartesianNeighbors
                ) -> tuple[Array, Array, Array]:
                    displacement = jax.lax.optimization_barrier(alpha * direction)
                    point = jnp.where(alpha == 0, origin, origin + displacement)
                    xyz = original.at[indices].set(point.reshape(-1, 3))
                    return point, xyz, shell.safe(xyz)

                @jax.jit
                def sparse(
                    weights: Array, xyz: Array, shell: CartesianNeighbors
                ) -> tuple[Array, Array, Array, Array, Array]:
                    def objective(x: Array) -> tuple[Array, Array]:
                        terms = shell.sparse_values(scorer, x, builder.radial)
                        return jnp.dot(weights, terms), terms

                    (value, terms), gradient = jax.value_and_grad(objective, has_aux=True)(xyz)
                    gradient = gradient[indices].reshape(-1)
                    finite = jnp.isfinite(value) & jnp.all(jnp.isfinite(gradient)) & jnp.all(jnp.isfinite(xyz))
                    return value, gradient, finite, jnp.max(jnp.abs(gradient), initial=0), terms

                def on_metal(
                    weights: Array,
                    original: Array,
                    origin: Array,
                    direction: Array,
                    alpha: Array,
                    *,
                    shell: CartesianNeighbors,
                ) -> tuple[Array, Array, Array, Array, Array, Array]:
                    point, xyz, safe = trial(original, origin, direction, alpha, shell)
                    if bool(safe):
                        value, gradient, finite, maximum, terms = sparse(weights, xyz, shell)
                        return value, gradient, finite, point, maximum, terms
                    return evaluate(weights, original, origin, direction, alpha)

                cache[key] = on_metal, builder, evaluate
            else:

                @jax.jit
                def evaluate_trial(
                    weights: Array,
                    original: Array,
                    origin: Array,
                    direction: Array,
                    alpha: Array,
                    *,
                    shell: CartesianNeighbors,
                ) -> tuple:
                    displacement = jax.lax.optimization_barrier(alpha * direction)
                    point = jnp.where(alpha == 0, origin, origin + displacement)
                    xyz = original.at[indices].set(point.reshape(-1, 3))
                    return jax.lax.cond(
                        shell.safe(xyz),
                        lambda: evaluate_neighbors(weights, original, point, shell=shell),
                        lambda: evaluate(weights, original, origin, direction, alpha),
                    )

                kernel = evaluate_neighbors if cpu else evaluate_trial
                cache[key] = kernel, builder, evaluate
        else:
            cache[key] = evaluate
    if neighbors:
        evaluate_neighbors, builder, fallback = cache[key]
        # A previous request must not change this minimization's reduction shapes.
        builder.capacities.clear()
        if cpu:
            return _cpu_cartesian_kernel(evaluate_neighbors, fallback, builder, indices, coordinates)
        return partial(evaluate_neighbors, shell=builder(coordinates))
    return cache[key]


def _result_on_device(result: MinimizationResult, device: jax.Device) -> MinimizationResult:
    xyz, gradient, history = jax.device_put((result.coordinates, result.gradient, result.coordinate_history), device)
    return replace(result, coordinates=xyz, gradient=gradient, coordinate_history=history)


def relax(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    movable: np.ndarray | None = None,
    options: MinimizationOptions | None = None,
    execution_device: ExecutionDevice = "auto",
) -> MinimizationResult:
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    device = select_execution_device(xyz, "cpu" if execution_device == "hybrid" else execution_device)
    with jax.default_device(device):
        local = (
            system
            if system.scorer.nonbonded.charges.device == device and system.scorer.weights.device == device
            else system_on_device(system, xyz, device)
        )
        result = _relax(local, coordinates=jax.device_put(xyz, device), movable=movable, options=options)
    return result if device == xyz.device else _result_on_device(result, xyz.device)


def _relax(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    movable: np.ndarray | None = None,
    options: MinimizationOptions | None = None,
) -> MinimizationResult:
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    n_atoms = system.scorer.nonbonded.n_atoms
    if xyz.shape != (n_atoms, 3):
        raise ValueError("relaxation coordinates must have shape (n_atoms, 3)")
    mask = np.ones(n_atoms, bool) if movable is None else np.asarray(movable)
    if mask.shape != (n_atoms,) or mask.dtype != np.bool_:
        raise ValueError("movable must be a boolean mask with one entry per atom")
    indices = jnp.asarray(np.flatnonzero(mask), jnp.int32)
    objective = _CartesianObjective(system.scorer, xyz, indices, _cartesian_kernel(system, indices, xyz))
    result = minimize(objective, xyz[indices], options=options)
    return replace(
        result,
        coordinates=objective.expand(result.coordinates),
        gradient=jnp.zeros_like(xyz).at[indices].set(result.gradient),
        coordinate_history=None
        if result.coordinate_history is None
        else jax.vmap(objective.expand)(result.coordinate_history),
    )
