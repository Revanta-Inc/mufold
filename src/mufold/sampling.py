import warnings
from collections.abc import Callable
from itertools import pairwise
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray

from mufold.geometry import rotations_from_normals
from mufold.progress import emit_step


class SamplerSchedule(NamedTuple):
    sigma_prev: Array
    sigma_next: Array
    gamma: Array
    t_hat: Array
    noise_var: Array
    noise_std: Array
    step_coef: Array

    @property
    def sigma_init(self) -> Array:
        return self.sigma_prev[0]

    @property
    def num_steps(self) -> int:
        return len(self.t_hat)


class StepDraws(NamedTuple):
    """Unit churn noise, a right-multiplied rotation, translation, and optional guidance key."""

    noise: Array
    rotation: Array
    translation: Array
    key: PRNGKeyArray | None = None


class SamplerDraws(NamedTuple):
    """Replay arrays in sample-major order: `init_noise [..., atoms, 3]`, `noise [..., steps, atoms, 3]`, `rotation
    [..., steps, 3, 3]`, and `translation [..., steps, 3]`.
    """

    init_noise: Array
    noise: Array
    rotation: Array
    translation: Array

    @property
    def steps(self) -> StepDraws:
        """Move the step axis first for ``lax.scan``."""
        return StepDraws(
            jnp.moveaxis(self.noise, -3, 0),
            jnp.moveaxis(self.rotation, -3, 0),
            jnp.moveaxis(self.translation, -2, 0),
        )


class StepInfo(NamedTuple):
    step: Array
    num_steps: int
    schedule: SamplerSchedule
    eps: Array
    key: PRNGKeyArray | None


class SamplerTrajectory(NamedTuple):
    """Incoming, noisy, denoised, and aligned coordinates, stacked over steps."""

    x_in: Array
    x_noisy: Array
    x_denoised: Array
    x_aligned: Array


def edm_input(x_noisy: Array, sigma: Array, sigma_data: float = 16.0) -> Array:
    """Scale noisy coordinates to unit variance for EDM preconditioning."""
    t = jnp.asarray(sigma, jnp.float32)
    return x_noisy.astype(jnp.float32) / jnp.sqrt(t * t + sigma_data * sigma_data)


def edm_denoised(x_noisy: Array, r_update: Array, sigma: Array, sigma_data: float = 16.0) -> Array:
    """Combine skip and network output under EDM preconditioning."""
    t = jnp.asarray(sigma, jnp.float32)
    s2 = sigma_data * sigma_data
    t2 = t * t
    return (s2 / (s2 + t2)) * x_noisy.astype(jnp.float32) + ((sigma_data * t) / jnp.sqrt(s2 + t2)) * r_update.astype(
        jnp.float32
    )


def edm_c_noise(sigma: Array, sigma_data: float = 16.0, *, min_ratio: float | None = 1e-20) -> Array:
    """EDM log-noise conditioning scalar ``0.25 * log(sigma / sigma_data)``."""
    ratio = jnp.asarray(sigma, jnp.float32) / sigma_data
    if min_ratio is not None:
        ratio = jnp.maximum(ratio, min_ratio)
    return jnp.log(ratio) * 0.25


def karras_schedule(
    num_steps: int,
    *,
    sigma_min: float = 4e-4,
    sigma_max: float = 160.0,
    sigma_data: float = 16.0,
    rho: float = 7.0,
) -> np.ndarray:
    """Float32 Karras levels including both bounds, followed by zero (Boltz convention)."""
    if num_steps < 1:
        raise ValueError(f"{num_steps=} must be positive")
    if num_steps == 1:
        return np.array([sigma_max * sigma_data, 0.0], dtype=np.float32)
    f32 = np.float32
    edge = sigma_max ** (1 / rho)
    ramp = np.arange(num_steps, dtype=f32) / f32(num_steps - 1)
    base = f32(edge) + ramp * f32(sigma_min ** (1 / rho) - edge)
    return np.concatenate([f32(sigma_data) * np.power(base, f32(rho)), np.zeros(1, f32)])


# The step counts ESMFold2 ships for its shortest samplers (14 and 15) are the first to stay below this.
_MAX_LEFTOVER_NOISE = 0.02


def warn_undersampled(
    sigmas: np.ndarray, *, gamma_0: float, gamma_min: float, noise_scale: float, step_scale: float
) -> None:
    """Warn when even a perfect denoiser would end with noise (in Å) in the coordinates."""
    levels = np.asarray(sigmas, np.float64)
    variance = levels[0] ** 2
    for prev, following in pairwise(levels):
        t_hat = prev * (1 + gamma_0 * (following > gamma_min))
        variance += noise_scale**2 * (t_hat**2 - prev**2)
        variance *= (1 + step_scale * (following / t_hat - 1)) ** 2
    if (leftover := variance**0.5) > _MAX_LEFTOVER_NOISE:
        warnings.warn(
            f"too few sampling steps for step_scale={step_scale:g}: about {leftover:.2g} Å of noise stays in the "
            "coordinates, which pLDDT does not show; use at least 16 steps or step_scale=1",
            stacklevel=2,
        )


def edm_schedule(
    sigmas: np.ndarray,
    *,
    gamma_0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    step_scale: float = 1.5,
    variance_first: bool = False,
) -> SamplerSchedule:
    """Churn and Euler coefficients in float64, rounded to float32 at the tensor boundary."""
    warn_undersampled(sigmas, gamma_0=gamma_0, gamma_min=gamma_min, noise_scale=noise_scale, step_scale=step_scale)
    prev, following = sigmas[:-1].astype(np.float64), sigmas[1:].astype(np.float64)
    gamma = np.where(sigmas[1:] > gamma_min, np.asarray(gamma_0, sigmas.dtype), 0.0).astype(np.float64)
    t_hat = prev * (1 + gamma)
    delta = np.maximum(t_hat**2 - prev**2, 0.0)
    variance = noise_scale**2 * delta
    std = np.sqrt(variance) if variance_first else noise_scale * np.sqrt(delta)
    return SamplerSchedule(
        *(
            jnp.asarray(x, jnp.float32)
            for x in (prev, following, gamma, t_hat, variance, std, step_scale * (following - t_hat))
        )
    )


def atom_noise(key: PRNGKeyArray, shape: tuple[int, ...], dtype: Any = jnp.float32) -> Array:
    """Standard normal `[..., atoms, 3]` that keeps the real atoms' values when padding appends atoms.

    Each value derives from its flat index. In a `[..., atoms, 3]` draw that index counts the atoms of every leading
    row before it, padding included; in an atom-major draw it does not.
    """
    return jnp.moveaxis(jax.random.normal(key, (shape[-2], *shape[:-2], shape[-1]), dtype), 0, -2)


def hoisted_draws(
    key: PRNGKeyArray,
    num_steps: int,
    shape: tuple[int, ...],
    *,
    with_step_key: bool = False,
    dtype: Any = jnp.float32,
) -> tuple[Array, tuple[Array, Array, Array], Callable[[tuple[Array, Array, Array]], StepDraws]]:
    """Pre-draw initial noise, per-step rotations/translations, and per-step keys with a single `split`."""
    lead = shape[:-2]
    n_step_keys = 2 if with_step_key else 1
    all_keys = jax.random.split(key, 2 + num_steps * n_step_keys)
    init_noise = atom_noise(all_keys[0], shape, dtype)
    rot_tr = jax.random.normal(all_keys[1], (num_steps, *lead, 7))
    rotations = rotations_from_normals(rot_tr[..., :4])
    translations = rot_tr[..., 4:]
    step_keys = all_keys[2:].reshape((num_steps, n_step_keys, *all_keys.shape[1:]))

    def draw(inputs: tuple[Array, Array, Array]) -> StepDraws:
        s_keys, rot, tr = inputs
        k_hook = s_keys[1] if with_step_key else None
        return StepDraws(atom_noise(s_keys[0], shape, dtype), rot, tr, k_hook)

    return init_noise, (step_keys, rotations, translations), draw


def replay_draws(
    key: PRNGKeyArray,
    draws: SamplerDraws,
    num_steps: int,
    *,
    key_splits: int,
) -> tuple[Array, tuple[Array, StepDraws], Callable[[tuple[Array, StepDraws]], StepDraws]]:
    """Build ``integrate`` inputs that replay ``draws`` while deriving per-step guidance keys."""
    _, loop_key = jax.random.split(key)
    step_keys = jax.random.split(loop_key, num_steps)

    def draw(inputs: tuple[Array, StepDraws]) -> StepDraws:
        step_key, replayed = inputs
        k_hook = jax.random.split(step_key, key_splits)[-1]
        return replayed._replace(key=k_hook)

    return draws.init_noise, (step_keys, draws.steps), draw


def integrate(
    denoise: Callable[[Array, Array], Array],
    coords: Array,
    schedule: SamplerSchedule,
    inputs: Any,
    *,
    augment: Callable[[Array, Any, StepDraws], tuple[Array, Any]],
    draw: Callable[[Any], StepDraws] | None = None,
    align: Callable[[Array, Array], Array] | None = None,
    guide: Callable[[Any, StepInfo, Array, Array], tuple[Array, Array, Any]] | None = None,
    predictor: Callable[[Array, StepInfo], Array] | None = None,
    state: Any = None,
    noise_first: bool = False,
    remat: bool = False,
    trajectory: bool = False,
    step_offset: Any = 0,
    total_steps: int | None = None,
) -> tuple[tuple[Array, Any], SamplerTrajectory | None]:
    if trajectory and predictor is not None:
        raise ValueError("a custom predictor does not expose a denoising trajectory")
    progress_total = schedule.num_steps if total_steps is None else total_steps

    def step(carry: tuple, xs: tuple) -> tuple:
        coords, state = carry
        sched, index, data = xs
        incoming = coords
        draws = data if draw is None else draw(data)
        if not noise_first:
            coords, state = augment(coords, state, draws)
        eps = sched.noise_std * draws.noise
        noisy = coords + eps
        if noise_first:
            noisy, state = augment(noisy, state, draws)
        info = StepInfo(index, schedule.num_steps, sched, eps, draws.key)
        if predictor is not None:
            predicted = predictor(noisy, info)
            emit_step("diffusion", step_offset + index, progress_total, predicted)
            return (predicted, state), None

        denoised = denoise(noisy, sched.t_hat)
        if guide is not None:
            noisy, denoised, state = guide(state, info, noisy, denoised)
        aligned = noisy if align is None else align(noisy, denoised)
        coords = aligned + sched.step_coef * ((aligned - denoised) / sched.t_hat)
        record = SamplerTrajectory(incoming, noisy, denoised, aligned) if trajectory else None
        emit_step("diffusion", step_offset + index, progress_total, coords)
        return (coords, state), record

    xs = (schedule, jnp.arange(schedule.num_steps), inputs)
    return jax.lax.scan(jax.checkpoint(step) if remat else step, (coords, state), xs)
