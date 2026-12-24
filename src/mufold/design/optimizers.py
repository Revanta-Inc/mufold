"""Each batch element is a separate optimization problem and receives fresh random keys at each evaluation."""

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.alphabet import AMINO_ACIDS as AMINO_ACIDS
from mufold.nn.stages import XLA_CUDA_COMPILER_OPTIONS

from .losses import BatchLoss, summed_value_and_grad

_LOG_FLOOR = 1e-5  # added to probabilities before the log, so zeros can recover in log space


def projection_simplex(x: jax.Array, forbidden: jax.Array | None = None) -> jax.Array:
    """Euclidean projection along the final axis; any number of leading axes."""
    if forbidden is None:
        forbidden = jnp.zeros(x.shape[-1], dtype=jnp.bool_)
    k = jnp.arange(1, x.shape[-1] + 1)
    valid = k <= jnp.sum(~forbidden)  # forbidden entries sort last and never count
    u = jnp.where(valid, jnp.sort(jnp.where(forbidden, -jnp.inf, x), axis=-1)[..., ::-1], 0)
    cssv = jnp.cumsum(u, axis=-1) - 1
    rho = jnp.sum((u - cssv / k > 0) & valid, axis=-1, keepdims=True)
    theta = jnp.take_along_axis(cssv, jnp.maximum(rho - 1, 0), axis=-1) / jnp.maximum(rho, 1)
    return jnp.where(forbidden, 0, jnp.maximum(x - theta, 0))


def _softmax(logits: jax.Array, forbidden: jax.Array | None) -> jax.Array:
    return jax.nn.softmax(logits if forbidden is None else jnp.where(forbidden, -jnp.inf, logits), axis=-1)


def _effective_gradient(grad: jax.Array, fixed_mask: jax.Array | None, forbidden: jax.Array | None) -> jax.Array:
    """Gradient restricted to the free tangent space: centered over allowed letters, zero on fixed rows."""
    if forbidden is None:
        grad = grad - grad.mean(axis=-1, keepdims=True)
    else:
        allowed = ~forbidden
        grad = jnp.where(
            allowed, grad - jnp.sum(jnp.where(allowed, grad, 0), axis=-1, keepdims=True) / allowed.sum(), 0
        )
    if fixed_mask is not None:
        grad = jnp.where(fixed_mask[..., None], 0, grad)
    return grad


def _bounded(grad: jax.Array, norms: jax.Array, limit: float | jax.Array, normalize: bool) -> jax.Array:
    """``grad`` clipped to norm ``limit`` per design, or scaled to exactly that norm when ``normalize``."""
    factor = limit / jnp.maximum(norms, 1e-12)
    return grad * (factor if normalize else jnp.minimum(1.0, factor))[:, None, None]


# On CUDA, XLA spends most of this program's compile time autotuning Triton GEMM
# candidates: OpenDDE at 50 binder residues compiled in 123 s with it and 39 s
# without, for a warm step 1% slower. Options are per executable, other backends
# ignore them, and JAX accepts them only on a top-level jit: do not jit around this.
#
# Two GEMM rewrites cost more than they save on pairs: cublas-pad-for-gemms copies
# bf16 operands whose row count is not a multiple of 8 (an [N*N, c] pair's, unless
# 4 divides N) into padded buffers, and dot-merger merges attention's q/k/v/gate
# projections into one GEMM whose output is copied apart. Without them Protenix-v2's
# design step is 9% faster in bf16 and 6% in fp32 (250 tokens, RTX PRO 6000).
#
# The rest of XLA's autotuning stays on: off, a new length compiled 2.5 s faster
# (5.6 s on 4 CPUs) but every step ran 1.4-3.7% slower.
COMPILER_OPTIONS = XLA_CUDA_COMPILER_OPTIONS


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def batch_value_and_grad(loss: Any, x: jax.Array, keys: jax.Array) -> tuple:
    if isinstance(loss, BatchLoss):
        return loss.value_and_grad(x, key=keys)
    return summed_value_and_grad(loss, x, keys)


def evaluation_keys(key: jax.Array, batch_size: int, step: int | jax.Array) -> jax.Array:
    return jax.random.split(jax.random.fold_in(key, step), batch_size)


@functools.partial(jax.jit, static_argnames=("batch_size", "logspace", "no_momentum"))
def _prepare_apgm_step(
    state: jax.Array,
    previous: jax.Array,
    fixed: jax.Array,
    fixed_mask: jax.Array | None,
    letter_mask: jax.Array | None,
    key: jax.Array,
    step: jax.Array,
    momentum: jax.Array,
    *,
    batch_size: int,
    logspace: bool,
    no_momentum: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    probe = state if no_momentum else state + momentum * (state - previous)
    if logspace:
        evaluated = _softmax(probe, letter_mask)
    else:
        evaluated = state if no_momentum else projection_simplex(probe, letter_mask)
    if fixed_mask is not None:
        evaluated = jnp.where(fixed_mask[..., None], fixed, evaluated)
    keys = evaluation_keys(key, batch_size, step)
    return probe, evaluated, keys


@functools.partial(jax.jit, static_argnames=("logspace", "normalize_gradient", "do_update"))
def _finish_apgm_step(
    values: jax.Array,
    grad: jax.Array,
    evaluated: jax.Array,
    probe: jax.Array,
    state: jax.Array,
    held: jax.Array,
    best_x: jax.Array,
    best_values: jax.Array,
    fixed_mask: jax.Array | None,
    letter_mask: jax.Array | None,
    stepsize: jax.Array,
    scale: jax.Array,
    max_gradient_norm: jax.Array,
    *,
    logspace: bool,
    normalize_gradient: bool,
    do_update: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    is_finite = jnp.all(jnp.isfinite(values)) & jnp.all(jnp.isfinite(grad))
    better = values < best_values
    best_x = jnp.where(better[:, None, None], evaluated, best_x)
    best_values = jnp.minimum(best_values, values)
    eff_grad = _effective_gradient(grad, fixed_mask, letter_mask)
    norms = jnp.sqrt(jnp.sum(eff_grad**2, axis=(-2, -1)))
    if not do_update:
        return is_finite, best_x, best_values, norms, state
    bounded = _bounded(eff_grad, norms, max_gradient_norm, normalize_gradient)
    if logspace:
        next_state = scale * (probe - stepsize * bounded)
    else:
        next_state = projection_simplex(scale * (evaluated - stepsize * bounded), letter_mask)
    if fixed_mask is not None:
        next_state = jnp.where(fixed_mask[..., None], held, next_state)
    return is_finite, best_x, best_values, norms, next_state


@functools.partial(jax.jit, static_argnames=("logspace", "normalize_gradient", "do_propose"))
def _backtrack_propose(
    values: jax.Array,
    grad: jax.Array,
    x: jax.Array,
    fixed: jax.Array,
    fixed_mask: jax.Array | None,
    letter_mask: jax.Array | None,
    stepsize: jax.Array,
    scale: jax.Array,
    max_gradient_norm: jax.Array,
    *,
    logspace: bool,
    normalize_gradient: bool,
    do_propose: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    is_finite = jnp.all(jnp.isfinite(values)) & jnp.all(jnp.isfinite(grad))
    eff_grad = _effective_gradient(grad, fixed_mask, letter_mask)
    norms = jnp.sqrt(jnp.sum(eff_grad**2, axis=(-2, -1)))
    if not do_propose:
        return is_finite, norms, x
    bounded = _bounded(eff_grad, norms, max_gradient_norm, normalize_gradient)
    proposal = (
        _softmax(scale * (jnp.log(x + _LOG_FLOOR) - stepsize * bounded), letter_mask)
        if logspace
        else projection_simplex(scale * (x - stepsize * bounded), letter_mask)
    )
    if fixed_mask is not None:
        proposal = jnp.where(fixed_mask[..., None], fixed, proposal)
    return is_finite, norms, proposal


@jax.jit
def _backtrack_candidate(
    base: jax.Array,
    proposal: jax.Array,
    next_x: jax.Array,
    accepted: jax.Array,
    alpha: jax.Array,
    fixed: jax.Array,
    fixed_mask: jax.Array | None,
) -> jax.Array:
    candidate = jnp.where(accepted[:, None, None], next_x, base + alpha * (proposal - base))
    if fixed_mask is not None:
        candidate = jnp.where(fixed_mask[..., None], fixed, candidate)
    return candidate


@jax.jit
def _backtrack_accept(
    trial_values: jax.Array,
    trial_grad: jax.Array,
    values: jax.Array,
    candidate: jax.Array,
    next_x: jax.Array,
    accepted: jax.Array,
    trials: jax.Array,
    fraction: jax.Array,
    alpha: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    is_finite = jnp.all(jnp.isfinite(trial_values)) & jnp.all(jnp.isfinite(trial_grad))
    better = ~accepted & (trial_values < values)
    trials = trials + ~accepted
    fraction = jnp.where(better, alpha, fraction)
    next_x = jnp.where(better[:, None, None], candidate, next_x)
    accepted = accepted | better
    return is_finite, trials, fraction, next_x, accepted, jnp.all(accepted)


def validate_sequence_inputs(
    x: jax.Array | np.ndarray,
    *,
    fixed_mask: jax.Array | np.ndarray | None = None,
    letter_mask: jax.Array | np.ndarray | None = None,
    require_shared_fixed_mask: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Validate and project ``(x[B, L, 20], fixed_mask, letter_mask)`` for APGM and BO.

    ``letter_mask`` restricts only free positions, so fixed scaffold residues (e.g. conserved VHH
    framework cysteines) may hold letters that are forbidden at designed positions.
    """
    x_j = jnp.asarray(x, dtype=jnp.float32)
    if x_j.ndim != 3 or x_j.shape[-1] != 20 or min(x_j.shape[:2]) < 1:
        raise ValueError("x must have shape [B,L,20] with nonempty B and L")
    x_np = np.asarray(x_j)
    if not np.isfinite(x_np).all():
        raise ValueError("initial sequence is not finite")
    if not bool(jnp.all(x_j >= 0) & jnp.all(jnp.abs(x_j.sum(-1) - 1.0) <= 5e-7)):
        x_j = projection_simplex(x_j)
        x_np = np.asarray(x_j)

    fm_j: jax.Array | None = None
    if fixed_mask is not None:
        fm_j = jnp.asarray(fixed_mask)
        if fm_j.dtype != jnp.bool_ or fm_j.shape not in (x_j.shape[1:2], x_j.shape[:2]):
            raise ValueError("fixed_mask must be bool [L] or [B,L]")
        fm_np = np.asarray(fm_j)
        if require_shared_fixed_mask and fm_np.ndim == 2 and not np.all(fm_np == fm_np[0:1]):
            raise ValueError("fixed_mask rows must match across the batch for Bayesian optimization")
        fm_j = jnp.broadcast_to(fm_j, x_j.shape[:2])
        fm_np = np.asarray(fm_j)
        fixed_rows = x_np[fm_np]
        if not (np.all(fixed_rows.max(-1) == 1) and np.all((fixed_rows == 0).sum(-1) == 19)):
            raise ValueError("fixed positions must start as one-hot identities")
        if require_shared_fixed_mask and np.any(fm_np[0]):
            fixed_tokens = x_np[:, fm_np[0], :].argmax(-1)
            if not np.all(fixed_tokens == fixed_tokens[0:1]):
                raise ValueError("fixed positions must carry the same residue identity across the batch")

    lm_j: jax.Array | None = None
    if letter_mask is not None:
        lm_j = jnp.asarray(letter_mask)
        if lm_j.dtype != jnp.bool_ or lm_j.shape != (20,):
            raise ValueError("letter_mask must be bool [20]")
        if np.asarray(lm_j).all():
            raise ValueError("letter_mask must leave at least one letter allowed")
        free_has_forbid = (
            bool(jnp.any(x_j[..., lm_j] != 0))
            if fm_j is None
            else bool(jnp.any(jnp.where(fm_j[..., None], False, x_j[..., lm_j] != 0)))
        )
        if free_has_forbid:
            projected = projection_simplex(x_j, lm_j)
            x_j = projected if fm_j is None else jnp.where(fm_j[..., None], x_j, projected)

    return x_j, fm_j, lm_j


def batched_simplex_APGM(  # noqa: N802
    *,
    loss_function: Any,
    x: jax.Array,
    n_steps: int,
    stepsize: float,
    momentum: float = 0.0,
    key: jax.Array,
    max_gradient_norm: float | None = None,
    normalize_gradient: bool = False,
    scale: float = 1.0,
    logspace: bool = False,
    trajectory_fn: Callable | None = None,
    stop_fn: Callable | None = None,
    fixed_mask: jax.Array | None = None,
    letter_mask: jax.Array | None = None,
    backtracking_steps: int = 0,
) -> tuple:
    """Returns the final evaluated probabilities and the lowest-loss evaluated probabilities for each design. A
    trajectory callback adds a third result. Nonfinite losses or gradients raise FloatingPointError.
    """
    if type(backtracking_steps) is not int or backtracking_steps < 0:
        raise ValueError("backtracking_steps must be a nonnegative integer")
    if backtracking_steps and momentum != 0:
        raise ValueError("backtracking requires momentum=0")
    if n_steps < 0 or stepsize <= 0 or scale <= 0 or not 0 <= momentum < 1:
        raise ValueError("require n_steps >= 0, stepsize/scale > 0, and 0 <= momentum < 1")
    x, fixed_mask, letter_mask = validate_sequence_inputs(x, fixed_mask=fixed_mask, letter_mask=letter_mask)
    max_gradient_norm = float(np.sqrt(x.shape[1])) if max_gradient_norm is None else max_gradient_norm
    if max_gradient_norm <= 0:
        raise ValueError("max_gradient_norm must be positive")
    fixed = x
    if backtracking_steps:
        return _backtracked_simplex(
            loss_function=loss_function,
            x=x,
            n_steps=n_steps,
            stepsize=stepsize,
            key=key,
            max_gradient_norm=max_gradient_norm,
            normalize_gradient=normalize_gradient,
            scale=scale,
            logspace=logspace,
            trajectory_fn=trajectory_fn,
            stop_fn=stop_fn,
            fixed_mask=fixed_mask,
            letter_mask=letter_mask,
            backtracking_steps=backtracking_steps,
        )
    state = jnp.log(x + _LOG_FLOOR) if logspace else x  # the iterate: logits or probabilities
    held = state
    previous = state
    batch_size = x.shape[0]
    best_x, best_values = x, jnp.full((batch_size,), jnp.inf)
    momentum_arr = jnp.asarray(momentum, dtype=jnp.float32)
    stepsize_arr = jnp.asarray(stepsize, dtype=jnp.float32)
    scale_arr = jnp.asarray(scale, dtype=jnp.float32)
    max_norm_arr = jnp.asarray(max_gradient_norm, dtype=jnp.float32)
    async_check = stop_fn is None and trajectory_fn is None
    pending_finite: tuple[int, jax.Array] | None = None
    trajectory = []
    for step in range(n_steps + 1):
        is_final = step == n_steps
        no_momentum = is_final or momentum == 0 or step == 0
        probe, evaluated, keys = _prepare_apgm_step(
            state,
            previous,
            fixed,
            fixed_mask,
            letter_mask,
            key,
            jnp.asarray(step, dtype=jnp.int32),
            momentum_arr,
            batch_size=batch_size,
            logspace=logspace,
            no_momentum=no_momentum,
        )
        (values, aux), grad = batch_value_and_grad(loss_function, evaluated, keys)
        is_finite, best_x, best_values, norms, next_state = _finish_apgm_step(
            values,
            grad,
            evaluated,
            probe,
            state,
            held,
            best_x,
            best_values,
            fixed_mask,
            letter_mask,
            stepsize_arr,
            scale_arr,
            max_norm_arr,
            logspace=logspace,
            normalize_gradient=normalize_gradient,
            do_update=not is_final,
        )
        if async_check:
            # Overlap step t-1's scalar host sync with step t's device execution.
            if pending_finite is not None:
                prev_step, prev_ok = pending_finite
                if not bool(prev_ok):
                    raise FloatingPointError(f"nonfinite loss or gradient at step {prev_step}")
            pending_finite = (step, is_finite)
        elif not bool(is_finite):
            raise FloatingPointError(f"nonfinite loss or gradient at step {step}")
        if not async_check:
            metrics = {"step": step, "loss": values, "grad_norm": norms, "aux": aux}
            stop = False
            if stop_fn is not None:
                stop = bool(stop_fn(metrics, evaluated))
                metrics["stopped_early"] = stop and step < n_steps
            if trajectory_fn is not None:
                trajectory.append(trajectory_fn(metrics, evaluated))
            if stop:
                break
        if not is_final:
            previous = state
            state = next_state
    if pending_finite is not None:
        prev_step, prev_ok = pending_finite
        if not bool(prev_ok):
            raise FloatingPointError(f"nonfinite loss or gradient at step {prev_step}")
    # The final design is the last evaluated point: the iterate itself at the cap, or the stopping point.
    return (evaluated, best_x) if trajectory_fn is None else (evaluated, best_x, trajectory)


def _backtracked_simplex(
    *,
    loss_function: Any,
    x: jax.Array,
    n_steps: int,
    stepsize: float,
    key: jax.Array,
    max_gradient_norm: float,
    normalize_gradient: bool,
    scale: float,
    logspace: bool,
    trajectory_fn: Callable | None,
    stop_fn: Callable | None,
    fixed_mask: jax.Array | None,
    letter_mask: jax.Array | None,
    backtracking_steps: int,
) -> tuple:
    fixed = x
    batch_size = x.shape[0]
    stepsize_arr = jnp.asarray(stepsize, dtype=jnp.float32)
    scale_arr = jnp.asarray(scale, dtype=jnp.float32)
    max_norm_arr = jnp.asarray(max_gradient_norm, dtype=jnp.float32)
    trajectory = []
    fraction = jnp.zeros(batch_size)
    trials = jnp.zeros(batch_size, dtype=jnp.int32)
    stalled = False
    for step in range(n_steps + 1):
        is_final = step == n_steps
        keys = evaluation_keys(key, batch_size, step)
        (values, aux), grad = batch_value_and_grad(loss_function, x, keys)
        is_finite, norms, proposal = _backtrack_propose(
            values,
            grad,
            x,
            fixed,
            fixed_mask,
            letter_mask,
            stepsize_arr,
            scale_arr,
            max_norm_arr,
            logspace=logspace,
            normalize_gradient=normalize_gradient,
            do_propose=not (is_final or stalled),
        )
        if not bool(is_finite):
            raise FloatingPointError("nonfinite loss or gradient during backtracking")
        metrics = {
            "step": step,
            "loss": values,
            "grad_norm": norms,
            "aux": aux,
            "backtracking_fraction": fraction,
            "backtracking_trials": trials,
            "backtracking_stalled": stalled,
        }
        stop = stalled
        if stop_fn is not None:
            stop = bool(stop_fn(metrics, x)) or stop
        metrics["stopped_early"] = stop and step < n_steps
        if trajectory_fn is not None:
            trajectory.append(trajectory_fn(metrics, x))
        if stop or is_final:
            break
        accepted = jnp.zeros(batch_size, dtype=jnp.bool_)
        fraction = jnp.zeros(batch_size)
        trials = jnp.zeros(batch_size, dtype=jnp.int32)
        base, next_x = x, x
        for trial in range(backtracking_steps):
            alpha = jnp.asarray(0.5**trial, dtype=jnp.float32)
            candidate = _backtrack_candidate(base, proposal, next_x, accepted, alpha, fixed, fixed_mask)
            (trial_values, _), trial_grad = batch_value_and_grad(loss_function, candidate, keys)
            trial_finite, trials, fraction, next_x, accepted, all_accepted = _backtrack_accept(
                trial_values, trial_grad, values, candidate, next_x, accepted, trials, fraction, alpha
            )
            if not bool(trial_finite):
                raise FloatingPointError("nonfinite loss or gradient during backtracking")
            if bool(all_accepted):
                break
        x = next_x
        stalled = not bool(jnp.any(accepted))
    # Every accepted update lowered its step's loss; the final evaluated point is returned as the best.
    return (x, x) if trajectory_fn is None else (x, x, trajectory)


def simplex_APGM(*, x: jax.Array, **kwargs: Any) -> tuple:  # noqa: N802
    if x.ndim != 2:
        raise ValueError("x must have shape [L,20]")
    result = batched_simplex_APGM(x=x[None], **kwargs)
    return (result[0][0], result[1][0], *result[2:])
