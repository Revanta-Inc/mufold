"""On-device compiled L-BFGS + Armijo minimization (single-pose and batched PoseStack)."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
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

from ._metal import mlx_stage_available, run_mlx_stage
from .blocks import BlockScorer, PoseStack
from .prepare import PreparedSystem
from .restraints import RestraintSet, _ensure_restraint_fn
from .scoring import Beta2016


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


@dataclass(frozen=True)
class BatchMinimizationResult:
    coordinates: Array  # [B, max_atoms, 3]
    energies: Array  # [B]
    gradients: Array  # [B, max_atoms, 3]
    converged: Array  # [B] bool
    stalled: Array  # [B] bool
    iterations: Array  # [B] int32
    evaluations: Array  # [B] int32
    score_terms: Array | None = None  # [B, n_terms]


class _OptState(eqx.Module):
    """Flat pytree state for the single-eval L-BFGS + Armijo while_loop."""

    phase: Array  # -1 = init, 0 = init_trial, 1 = try_double, 2 = backtrack
    fin0: Array
    x: Array
    energy: Array
    gradient: Array
    terms: Array
    prev_grad: Array
    reference: Array
    directions: Array
    steps: Array
    gram: Array
    count: Array
    start: Array
    direction: Array
    slope: Array
    step: Array
    trial_alpha: Array
    saved_alpha: Array
    saved_x: Array
    saved_e: Array
    saved_g: Array
    saved_t: Array
    saved_phi: Array
    needs_reset: Array
    stalled: Array
    converged: Array
    done: Array
    invalid_slope: Array
    small_steps: Array
    iteration: Array
    evaluations: Array
    e_hist: Array
    s_hist: Array
    mg_hist: Array
    t_hist: Array


@contextmanager
def _maybe_x64(enabled: bool) -> Generator[None]:
    if enabled:
        with jax.enable_x64():
            yield
    else:
        yield


@jax.jit
def _compact_direction(
    gradient: Array, directions: Array, steps: Array, start: Array, gram: Array | None = None
) -> Array:
    hdtype = jnp.float64 if (gram is not None and gram.dtype == jnp.float64) or jax.config.x64_enabled else jnp.float32
    s, y, q = steps.astype(hdtype), directions.astype(hdtype), -gradient.astype(hdtype)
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


def _dot(a: Array, b: Array) -> Array:
    return jnp.sum(a * b)


_block_values = jax.jit(lambda blocks, xyz: blocks.values(xyz))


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
    return _history_direction_impl(
        gradient, previous_gradient, x, reference, directions, steps, count, start, update, reset, stalled, gram
    )


def _history_direction_impl(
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
    hdtype = gram.dtype
    y, s = gradient - previous_gradient, x - reference
    insert = update & (_dot(y, s) > 1e-6)
    index = jnp.where(count < len(steps), count, start)

    def inserted() -> tuple[Array, Array, Array]:
        new_directions, new_steps = directions.at[index].set(y), steps.at[index].set(s)
        s_h, y_h = new_steps.astype(hdtype), new_directions.astype(hdtype)
        row, column = s_h[index] @ y_h.T, s_h @ y_h[index]
        return new_directions, new_steps, gram.at[index].set(row).at[:, index].set(column)

    directions, steps, gram = jax.lax.cond(insert, inserted, lambda: (directions, steps, gram))
    reference = jnp.where(insert, x, reference)
    start = jnp.where(insert & (count == len(steps)), (start + 1) % len(steps), start)
    count = jnp.where(insert, jnp.minimum(count + 1, len(steps)), count)
    direction = jax.lax.cond(
        count > 0, lambda: _compact_direction(gradient, directions, steps, start, gram), lambda: -gradient
    )
    directions, steps, gram = (jnp.where(reset, 0, arr) for arr in (directions, steps, gram))
    direction, reference = jnp.where(reset, -gradient, direction), jnp.where(reset, x, reference)
    direction = jnp.where(stalled, 0, direction)
    slope = _dot(gradient, direction)
    invalid = ~jnp.isfinite(slope)
    directions, steps, gram = (jnp.where(invalid, 0, arr) for arr in (directions, steps, gram))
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
    """Reference host Armijo line search (used by unit tests)."""
    scalar = dtype.type
    alpha = scalar(alpha0 if searching else 0)
    phi = function(float(alpha))

    def bound(step: np.floating, sigma: float) -> np.floating:
        return scalar(phi0) + step * scalar(sigma) * scalar(slope)

    linear, sufficient = phi <= bound(alpha, 0.8), phi <= bound(alpha, 0.1)
    accepted = alpha if searching and (linear or sufficient) else scalar(0)
    failed = False
    if searching and linear:
        trial = scalar(alpha / scalar(0.5))
        if function(float(trial)) < phi:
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
                accepted, failed = (alpha, False) if phi < phi0 else (scalar(0), True)
                break
    if float(alpha) != float(accepted):
        function(float(accepted))
    if failed:
        next_step = float(min(scalar(1), scalar(1) / np.sqrt(scalar(max(-slope, minstep)))))
    else:
        next_step = float(accepted) if searching else alpha0
    return float(accepted), next_step, failed


def _run_lbfgs_armijo(
    eval_fn: Callable[[Array], tuple[Array, Array, Array, Array]],
    x0: Array,
    *,
    max_iter: int,
    history_size: int,
    lr: float,
    atol: float | None,
    rtol: float | None,
    gradtol: float | None,
    patience: int,
    minstep: float,
    fixed_iterations: bool,
    record_trajectory: bool,
    use_x64_gram: bool,
) -> _OptState:
    """Single-eval state-machine L-BFGS + Armijo loop inside one jax.lax.while_loop."""
    dtype = x0.dtype
    hdtype = jnp.float64 if use_x64_gram else jnp.float32
    half, one, zero = jnp.asarray(0.5, dtype), jnp.asarray(1.0, dtype), jnp.asarray(0.0, dtype)
    c_lin, c_suf, minstep_arr = jnp.asarray(0.8, dtype), jnp.asarray(0.1, dtype), jnp.asarray(minstep, dtype)

    _, _, _, terms_spec = jax.eval_shape(eval_fn, x0)
    zero_terms = jnp.zeros(terms_spec.shape, terms_spec.dtype)
    zero_x = jnp.zeros_like(x0)
    capacity = min(history_size, max(1, max_iter - 1))

    init = _OptState(
        phase=jnp.int32(-1),
        fin0=jnp.bool_(True),
        x=x0,
        energy=zero,
        gradient=zero_x,
        terms=zero_terms,
        prev_grad=zero_x,
        reference=x0,
        directions=jnp.zeros((capacity, len(x0)), dtype),
        steps=jnp.zeros((capacity, len(x0)), dtype),
        gram=jnp.zeros((capacity, capacity), hdtype),
        count=jnp.int32(0),
        start=jnp.int32(0),
        direction=zero_x,
        slope=zero,
        step=jnp.asarray(lr, dtype),
        trial_alpha=zero,
        saved_alpha=zero,
        saved_x=zero_x,
        saved_e=zero,
        saved_g=zero_x,
        saved_t=zero_terms,
        saved_phi=zero,
        needs_reset=jnp.bool_(False),
        stalled=jnp.bool_(False),
        converged=jnp.bool_(False),
        done=jnp.bool_(False),
        invalid_slope=jnp.bool_(False),
        small_steps=jnp.int32(0),
        iteration=jnp.int32(0),
        evaluations=jnp.int32(0),
        e_hist=jnp.zeros(max_iter + 1, dtype),
        s_hist=jnp.zeros(max(1, max_iter), dtype),
        mg_hist=jnp.zeros(max_iter + 1, dtype),
        t_hist=jnp.zeros((max_iter + 1, len(x0)), dtype) if record_trajectory else jnp.zeros((1, 1), dtype),
    )

    def body_fn(st: _OptState) -> _OptState:
        disp = jax.lax.optimization_barrier(st.trial_alpha * st.direction)
        eval_pt = jnp.where((st.phase == -1) | (st.trial_alpha == zero), st.x, st.x + disp)
        ev_e, ev_g, ev_fin, ev_t = eval_fn(eval_pt)
        ev_phi = jnp.where(ev_fin, ev_e, jnp.asarray(jnp.inf, dtype))
        st = replace(st, evaluations=st.evaluations + jnp.int32(1))

        def finish_iter(
            accepted: Array, new_x: Array, new_e: Array, new_g: Array, new_t: Array, next_step: Array, failed: Array
        ) -> _OptState:
            new_stalled = st.stalled | (failed & st.needs_reset)
            new_needs_reset = failed & ~st.needs_reset
            new_max_g = jnp.max(jnp.abs(new_g), initial=zero)
            next_iter = st.iteration + jnp.int32(1)
            new_st = replace(
                st,
                phase=jnp.int32(0),
                x=new_x,
                energy=new_e,
                gradient=new_g,
                terms=new_t,
                step=next_step,
                needs_reset=new_needs_reset,
                stalled=new_stalled,
                iteration=next_iter,
                e_hist=st.e_hist.at[next_iter].set(new_e),
                s_hist=st.s_hist.at[st.iteration].set(accepted),
                mg_hist=st.mg_hist.at[next_iter].set(new_max_g),
                t_hist=st.t_hist.at[next_iter].set(new_x) if record_trajectory else st.t_hist,
            )
            if fixed_iterations:
                iter_done = next_iter >= max_iter
            else:
                change = jnp.abs(new_e - st.energy)
                small = jnp.bool_(False) if atol is None else (change <= jnp.asarray(atol, dtype))
                if rtol is not None:
                    small = small | (
                        2 * change / (jnp.abs(new_e) + jnp.abs(st.energy) + jnp.asarray(1e-10, dtype))
                        <= jnp.asarray(rtol, dtype)
                    )
                new_small = jnp.where(
                    new_needs_reset, st.small_steps, jnp.where(small, st.small_steps + jnp.int32(1), jnp.int32(0))
                )
                grad_ok = jnp.bool_(False) if gradtol is None else (new_max_g <= jnp.asarray(gradtol, dtype))
                new_conv = grad_ok | (new_small >= patience)
                new_st = replace(new_st, small_steps=new_small, converged=new_conv)
                iter_done = new_conv | new_stalled | (next_iter >= max_iter)

            def next_dir() -> _OptState:
                ndir, nslope, ndirs, nsteps, ncnt, nstart, nref, nfin, ngram = _history_direction_impl(
                    new_g,
                    st.gradient,
                    new_x,
                    st.reference,
                    st.directions,
                    st.steps,
                    st.count,
                    st.start,
                    jnp.bool_(True),
                    new_needs_reset,
                    new_stalled,
                    st.gram,
                )
                n_alpha0 = jnp.where(~new_stalled & (nslope < zero), jnp.minimum(next_step / half, one), zero)
                return replace(
                    new_st,
                    prev_grad=st.gradient,
                    reference=nref,
                    directions=ndirs,
                    steps=nsteps,
                    gram=ngram,
                    count=ncnt,
                    start=nstart,
                    direction=ndir,
                    slope=nslope,
                    trial_alpha=n_alpha0,
                    done=~nfin,
                    invalid_slope=~nfin,
                )

            return jax.lax.cond(iter_done, lambda: replace(new_st, trial_alpha=zero, done=jnp.bool_(True)), next_dir)

        def on_init() -> _OptState:
            base = replace(
                st,
                phase=jnp.int32(0),
                fin0=ev_fin,
                energy=ev_e,
                gradient=ev_g,
                terms=ev_t,
                prev_grad=ev_g,
                e_hist=st.e_hist.at[0].set(ev_e),
                mg_hist=st.mg_hist.at[0].set(jnp.max(jnp.abs(ev_g), initial=zero)),
                t_hist=st.t_hist.at[0].set(st.x) if record_trajectory else st.t_hist,
            )

            def start_first() -> _OptState:
                ndir, nslope, ndirs, nsteps, ncnt, nstart, nref, nfin, ngram = _history_direction_impl(
                    ev_g,
                    ev_g,
                    st.x,
                    st.x,
                    st.directions,
                    st.steps,
                    st.count,
                    st.start,
                    jnp.bool_(False),
                    jnp.bool_(False),
                    jnp.bool_(False),
                    st.gram,
                )
                n_alpha0 = jnp.where(nslope < zero, jnp.minimum(st.step / half, one), zero)
                return replace(
                    base,
                    reference=nref,
                    directions=ndirs,
                    steps=nsteps,
                    gram=ngram,
                    count=ncnt,
                    start=nstart,
                    direction=ndir,
                    slope=nslope,
                    trial_alpha=n_alpha0,
                    done=~nfin,
                    invalid_slope=~nfin,
                )

            return jax.lax.cond(
                (~ev_fin) | (jnp.int32(max_iter) == 0), lambda: replace(base, done=jnp.bool_(True)), start_first
            )

        def on_init_trial() -> _OptState:
            searching = ~st.stalled & (st.slope < zero)
            linear = ev_phi <= st.energy + st.trial_alpha * c_lin * st.slope
            sufficient = ev_phi <= st.energy + st.trial_alpha * c_suf * st.slope
            return jax.lax.cond(
                searching & linear,
                lambda: replace(
                    st,
                    phase=jnp.int32(1),
                    trial_alpha=st.trial_alpha / half,
                    saved_alpha=st.trial_alpha,
                    saved_x=eval_pt,
                    saved_e=ev_e,
                    saved_g=ev_g,
                    saved_t=ev_t,
                    saved_phi=ev_phi,
                ),
                lambda: jax.lax.cond(
                    searching & ~sufficient,
                    lambda: replace(st, phase=jnp.int32(2), trial_alpha=(st.trial_alpha * half) * half),
                    lambda: finish_iter(
                        jnp.where(searching, st.trial_alpha, zero),
                        jnp.where(searching, eval_pt, st.x),
                        jnp.where(searching, ev_e, st.energy),
                        jnp.where(searching, ev_g, st.gradient),
                        jnp.where(searching, ev_t, st.terms),
                        jnp.where(searching, st.trial_alpha, st.step),
                        jnp.bool_(False),
                    ),
                ),
            )

        def on_try_double() -> _OptState:
            take = ev_phi < st.saved_phi
            acc = jnp.where(take, st.trial_alpha, st.saved_alpha)
            return finish_iter(
                acc,
                jnp.where(take, eval_pt, st.saved_x),
                jnp.where(take, ev_e, st.saved_e),
                jnp.where(take, ev_g, st.saved_g),
                jnp.where(take, ev_t, st.saved_t),
                acc,
                jnp.bool_(False),
            )

        def on_backtrack() -> _OptState:
            ok = ev_phi <= st.energy + st.trial_alpha * c_suf * st.slope
            too_small = st.trial_alpha < minstep_arr

            def bt_finish() -> _OptState:
                take_small = ~ok & too_small & (ev_phi < st.energy)
                failed = ~ok & too_small & ~(ev_phi < st.energy)
                acc = jnp.where(ok | take_small, st.trial_alpha, zero)
                retry = one / jnp.sqrt(jnp.maximum(-st.slope, minstep_arr))
                return finish_iter(
                    acc,
                    jnp.where(failed, st.x, eval_pt),
                    jnp.where(failed, st.energy, ev_e),
                    jnp.where(failed, st.gradient, ev_g),
                    jnp.where(failed, st.terms, ev_t),
                    jnp.where(failed, jnp.minimum(one, retry), acc),
                    failed,
                )

            return jax.lax.cond(
                ok | too_small,
                bt_finish,
                lambda: replace(st, phase=jnp.int32(2), trial_alpha=(st.trial_alpha * half) * half),
            )

        return jax.lax.switch(st.phase + 1, (on_init, on_init_trial, on_try_double, on_backtrack))

    return jax.lax.while_loop(lambda st: ~st.done, body_fn, init)


def _unpack_result(
    final: _OptState,
    shape: tuple[int, ...],
    record_trajectory: bool,
    *,
    has_terms: bool,
    device: str,
) -> MinimizationResult:
    fin0, e_h, stalled, conv, inv_s, iters, evals, eh, sh, mgh, terms = jax.device_get(
        (
            final.fin0,
            final.energy,
            final.stalled,
            final.converged,
            final.invalid_slope,
            final.iteration,
            final.evaluations,
            final.e_hist,
            final.s_hist,
            final.mg_hist,
            final.terms,
        )
    )
    if not bool(fin0):
        raise FloatingPointError("initial minimization energy or gradient is nonfinite")
    if bool(inv_s):
        raise FloatingPointError("nonfinite minimization directional derivative")
    n_it = int(iters)
    status: Literal["converged", "stalled", "max_iter", "no_movable_atoms"] = (
        "stalled" if bool(stalled) else ("converged" if bool(conv) else "max_iter")
    )
    traj = final.t_hist[: n_it + 1].reshape(n_it + 1, *shape) if record_trajectory else None
    return MinimizationResult(
        final.x.reshape(shape),
        float(e_h),
        final.gradient.reshape(shape),
        status,
        n_it,
        int(evals),
        np.asarray(eh[: n_it + 1], np.float64),
        np.asarray(sh[:n_it], np.float64),
        np.asarray(mgh[: n_it + 1], np.float64),
        traj,
        device,
        np.asarray(terms) if has_terms else None,
    )


def minimize(
    objective: Callable[[Array], Array],
    coordinates: Array,
    *,
    options: MinimizationOptions | None = None,
) -> MinimizationResult:
    """Minimize one finite scalar JAX objective over a fixed array layout on-device."""
    options = MinimizationOptions() if options is None else options
    x = jnp.asarray(coordinates)
    if x.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise ValueError("minimization coordinates must use float32 or float64")
    if not bool(jnp.all(jnp.isfinite(x))):
        raise ValueError("minimization coordinates must be finite")
    shape, x_flat = x.shape, x.reshape(-1)
    if x_flat.size == 0:
        val = float(objective(x))
        if not isfinite(val):
            raise FloatingPointError("initial minimization energy or gradient is nonfinite")
        return MinimizationResult(
            x,
            val,
            jnp.zeros_like(x),
            "no_movable_atoms",
            0,
            1,
            np.asarray([val], np.float64),
            np.empty(0, np.float64),
            np.asarray([0.0], np.float64),
            x[None] if options.record_trajectory else None,
            str(x.device),
            None,
        )

    use_x64 = isinstance(x.device, jax.Device) and x.device.platform != "mps"

    def eval_fn(point: Array) -> tuple[Array, Array, Array, Array]:
        val, grad = jax.value_and_grad(objective)(point.reshape(shape))
        g_flat = grad.reshape(-1)
        finite = jnp.isfinite(val) & jnp.all(jnp.isfinite(g_flat)) & jnp.all(jnp.isfinite(point))
        return val.astype(point.dtype), g_flat.astype(point.dtype), finite, jnp.empty(0, point.dtype)

    @jax.jit
    def run(x0: Array) -> _OptState:
        return _run_lbfgs_armijo(
            eval_fn,
            x0,
            max_iter=options.max_iter,
            history_size=options.history_size,
            lr=options.lr,
            atol=options.atol,
            rtol=options.rtol,
            gradtol=options.gradtol,
            patience=options.patience,
            minstep=options.minstep,
            fixed_iterations=options.fixed_iterations,
            record_trajectory=options.record_trajectory,
            use_x64_gram=use_x64,
        )

    with _maybe_x64(use_x64):
        final = run(x_flat)
    return _unpack_result(final, shape, options.record_trajectory, has_terms=False, device=str(x.device))


def _cartesian_relax_impl(
    scorer: BlockScorer,
    weights: Array,
    original: Array,
    indices: Array,
    x0: Array,
    restraints: Callable[[Array], Array] | None,
    *,
    max_iter: int,
    history_size: int,
    lr: float,
    atol: float | None,
    rtol: float | None,
    gradtol: float | None,
    patience: int,
    minstep: float,
    fixed_iterations: bool,
    record_trajectory: bool,
    use_x64_gram: bool,
    all_movable: bool,
) -> _OptState:
    def eval_fn(point: Array) -> tuple[Array, Array, Array, Array]:
        def objective(p: Array) -> tuple[Array, Array]:
            xyz = p.reshape(-1, 3) if all_movable else original.at[indices].set(p.reshape(-1, 3))
            terms = scorer.values(xyz)
            val = jnp.dot(weights, terms)
            if restraints is not None:
                val = val + restraints(xyz)
            return val, terms

        (val, terms), grad = jax.value_and_grad(objective, has_aux=True)(point)
        finite = jnp.isfinite(val) & jnp.all(jnp.isfinite(grad)) & jnp.all(jnp.isfinite(point))
        return val, grad, finite, terms

    return _run_lbfgs_armijo(
        eval_fn,
        x0,
        max_iter=max_iter,
        history_size=history_size,
        lr=lr,
        atol=atol,
        rtol=rtol,
        gradtol=gradtol,
        patience=patience,
        minstep=minstep,
        fixed_iterations=fixed_iterations,
        record_trajectory=record_trajectory,
        use_x64_gram=use_x64_gram,
    )


_run_cartesian_relax = partial(
    jax.jit,
    static_argnames=(
        "max_iter",
        "history_size",
        "lr",
        "atol",
        "rtol",
        "gradtol",
        "patience",
        "minstep",
        "fixed_iterations",
        "record_trajectory",
        "use_x64_gram",
        "all_movable",
    ),
)(_cartesian_relax_impl)


def relax(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    movable: np.ndarray | None = None,
    restraints: RestraintSet | Callable[[Array], Array] | None = None,
    options: MinimizationOptions | None = None,
    execution_device: Literal["auto", "input", "cpu"] = "auto",
) -> MinimizationResult:
    """Minimize a prepared protein in Cartesian space entirely on-device."""
    if execution_device not in ("auto", "input", "cpu"):
        raise ValueError("execution_device must be 'auto', 'input', or 'cpu'")
    options = MinimizationOptions() if options is None else options
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    n_atoms = system.scorer.nonbonded.n_atoms
    if xyz.shape != (n_atoms, 3):
        raise ValueError("relaxation coordinates must have shape (n_atoms, 3)")
    if not bool(jnp.all(jnp.isfinite(xyz))):
        raise ValueError("minimization coordinates must be finite")
    mask = np.ones(n_atoms, bool) if movable is None else np.asarray(movable)
    if mask.shape != (n_atoms,) or mask.dtype != np.bool_:
        raise ValueError("movable must be a boolean mask with one entry per atom")

    input_device = xyz.device
    target_device = jax.devices("cpu")[0] if execution_device == "cpu" else input_device
    if system.blocks is not None and system.blocks.blocks.has_beta2016 == isinstance(system.scorer, Beta2016):
        blocks = system.blocks
    else:
        if system.topology is None:
            raise ValueError("relax requires a system returned by prepare")
        blocks = BlockScorer.from_system(system.topology, system.scorer)
    weights = system.scorer.weights
    rest_fn = _ensure_restraint_fn(restraints)

    with jax.default_device(target_device):
        xyz_dev, blocks_dev, weights_dev = jax.device_put((xyz, blocks, weights), target_device)
        rest_dev = None if rest_fn is None else jax.device_put(rest_fn, target_device)
        if not mask.any():
            terms = _block_values(blocks_dev, xyz_dev)
            energy_val = jnp.dot(weights_dev, terms)
            if rest_dev is not None:
                energy_val = energy_val + rest_dev(xyz_dev)  # type: ignore[operator]
            energy = float(energy_val)
            if not isfinite(energy):
                raise FloatingPointError("initial minimization energy or gradient is nonfinite")
            res = MinimizationResult(
                xyz_dev,
                energy,
                jnp.zeros_like(xyz_dev),
                "no_movable_atoms",
                0,
                1,
                np.asarray([energy], np.float64),
                np.empty(0, np.float64),
                np.asarray([0.0], np.float64),
                xyz_dev[None] if options.record_trajectory else None,
                str(target_device),
                np.asarray(terms),
            )
            return res if target_device == input_device else _result_on_device(res, input_device)

        all_movable = bool(mask.all())
        indices = jnp.asarray(np.flatnonzero(mask), jnp.int32)
        x0 = (xyz_dev if all_movable else xyz_dev[indices]).reshape(-1)
        use_mlx_stage = (
            isinstance(target_device, jax.Device)
            and target_device.platform == "cpu"
            and execution_device != "cpu"
            and mlx_stage_available()
        )
        use_x64 = isinstance(target_device, jax.Device) and target_device.platform != "mps" and not use_mlx_stage
        kw = {
            "max_iter": options.max_iter,
            "history_size": options.history_size,
            "lr": options.lr,
            "atol": options.atol,
            "rtol": options.rtol,
            "gradtol": options.gradtol,
            "patience": options.patience,
            "minstep": options.minstep,
            "fixed_iterations": options.fixed_iterations,
            "record_trajectory": options.record_trajectory,
            "use_x64_gram": use_x64,
            "all_movable": all_movable,
        }
        if use_mlx_stage:
            final = run_mlx_stage(
                ("cartesian_relax", tuple(kw.items())),
                partial(_cartesian_relax_impl, **kw),
                blocks_dev,
                weights_dev,
                xyz_dev,
                indices,
                x0,
                rest_dev,
            )
        else:
            with _maybe_x64(use_x64):
                final = _run_cartesian_relax(blocks_dev, weights_dev, xyz_dev, indices, x0, rest_dev, **kw)

        res = _unpack_result(
            final, (len(indices), 3), options.record_trajectory, has_terms=True, device=str(target_device)
        )
        if not all_movable:
            res = replace(
                res,
                coordinates=xyz_dev.at[indices].set(res.coordinates),
                gradient=jnp.zeros_like(xyz_dev).at[indices].set(res.gradient),
                coordinate_history=(
                    None
                    if res.coordinate_history is None
                    else jax.vmap(lambda c: xyz_dev.at[indices].set(c))(res.coordinate_history)
                ),
            )

    return res if target_device == input_device else _result_on_device(res, input_device)


def _batch_cartesian_relax_impl(
    scorers: BlockScorer,
    coords: Array,
    masks: Array,
    restraints: Callable[[Array], Array] | None,
    *,
    homogeneous: bool,
    max_iter: int,
    history_size: int,
    lr: float,
    atol: float | None,
    rtol: float | None,
    gradtol: float | None,
    patience: int,
    minstep: float,
    fixed_iterations: bool,
    use_x64_gram: bool,
) -> _OptState:
    def minimize_one(scorer: BlockScorer, c: Array, m: Array) -> _OptState:
        m_flat = jnp.repeat(m, 3)

        def eval_fn(point: Array) -> tuple[Array, Array, Array, Array]:
            def objective(p: Array) -> tuple[Array, Array]:
                xyz = p.reshape(-1, 3)
                terms = scorer.values(xyz)
                val = jnp.dot(scorer.weights, terms)
                if restraints is not None:
                    val = val + restraints(xyz)
                return val, terms

            (val, terms), grad = jax.value_and_grad(objective, has_aux=True)(point)
            grad = jnp.where(m_flat, grad, 0.0)
            finite = jnp.isfinite(val) & jnp.all(jnp.isfinite(grad)) & jnp.all(jnp.isfinite(point))
            return val, grad, finite, terms

        return _run_lbfgs_armijo(
            eval_fn,
            c.reshape(-1),
            max_iter=max_iter,
            history_size=history_size,
            lr=lr,
            atol=atol,
            rtol=rtol,
            gradtol=gradtol,
            patience=patience,
            minstep=minstep,
            fixed_iterations=fixed_iterations,
            record_trajectory=False,
            use_x64_gram=use_x64_gram,
        )

    if homogeneous:
        return jax.vmap(lambda c, m: minimize_one(scorers, c, m))(coords, masks)
    return jax.vmap(minimize_one)(scorers, coords, masks)


_run_batch_cartesian_relax = partial(
    jax.jit,
    static_argnames=(
        "homogeneous",
        "max_iter",
        "history_size",
        "lr",
        "atol",
        "rtol",
        "gradtol",
        "patience",
        "minstep",
        "fixed_iterations",
        "use_x64_gram",
    ),
)(_batch_cartesian_relax_impl)


def relax_batch(
    stack: PoseStack,
    *,
    coordinates: Array | None = None,
    movable: Array | None = None,
    restraints: RestraintSet | Callable[[Array], Array] | None = None,
    options: MinimizationOptions | None = None,
) -> BatchMinimizationResult:
    """Minimize all B poses in a PoseStack in parallel via vmapped on-device L-BFGS."""
    options = MinimizationOptions() if options is None else options
    xyz = stack.coordinates if coordinates is None else jnp.asarray(coordinates)
    if xyz.shape != stack.coordinates.shape:
        raise ValueError(f"coordinates must have shape {stack.coordinates.shape}")
    mask = stack.atom_mask if movable is None else (stack.atom_mask & jnp.asarray(movable, bool))
    use_mlx_stage = isinstance(xyz.device, jax.Device) and xyz.device.platform == "cpu" and mlx_stage_available()
    use_x64 = isinstance(xyz.device, jax.Device) and xyz.device.platform != "mps" and not use_mlx_stage
    rest_fn = _ensure_restraint_fn(restraints)
    kw = {
        "homogeneous": stack.homogeneous,
        "max_iter": options.max_iter,
        "history_size": options.history_size,
        "lr": options.lr,
        "atol": options.atol,
        "rtol": options.rtol,
        "gradtol": options.gradtol,
        "patience": options.patience,
        "minstep": options.minstep,
        "fixed_iterations": options.fixed_iterations,
        "use_x64_gram": use_x64,
    }
    if use_mlx_stage:
        final = run_mlx_stage(
            ("batch_cartesian_relax", tuple(kw.items())),
            partial(_batch_cartesian_relax_impl, **kw),
            stack.scorers,
            xyz,
            mask,
            rest_fn,
        )
    else:
        with _maybe_x64(use_x64):
            final = _run_batch_cartesian_relax(stack.scorers, xyz, mask, rest_fn, **kw)

    return BatchMinimizationResult(
        coordinates=final.x.reshape(xyz.shape),
        energies=final.energy,
        gradients=final.gradient.reshape(xyz.shape),
        converged=final.converged,
        stalled=final.stalled,
        iterations=final.iteration,
        evaluations=final.evaluations,
        score_terms=final.terms,
    )


def _result_on_device(result: MinimizationResult, device: jax.Device) -> MinimizationResult:
    xyz, gradient, history = jax.device_put((result.coordinates, result.gradient, result.coordinate_history), device)
    return replace(result, coordinates=xyz, gradient=gradient, coordinate_history=history)
