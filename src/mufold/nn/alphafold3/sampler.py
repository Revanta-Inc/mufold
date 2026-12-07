from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.geometry import center_coordinates
from mufold.sampling import SamplerDraws, SamplerSchedule, StepDraws, StepInfo, integrate

__all__ = [
    "SamplerConfig",
    "SamplerDraws",
    "center_random_augmentation",
    "corrector_noise",
    "noise_schedule",
    "sample_diffusion",
    "uniform_random_rotation",
]

# (x_noisy, noise_level) -> x_denoised. The sampler passes one noise level
# shared by all samples, shape [1]; denoisers must broadcast it.
type Denoiser = Callable[
    [Float[Array, "... num_samples n_atom 3"], Float[Array, " 1"]],
    Float[Array, "... num_samples n_atom 3"],
]

# Replaces the plain predictor: (x_noisy, t_hat, c_tau, key, step) -> x_next.
# `mufold.models.opendde.tfg.guided_step` is bound into this shape by the caller.
type Guidance = Callable[
    [
        Float[Array, "... num_samples n_atom 3"],
        Float[Array, " 1"],
        Float[Array, ""],
        PRNGKeyArray,
        Array,
    ],
    Float[Array, "... num_samples n_atom 3"],
]


class SamplerConfig(eqx.Module):
    num_steps: int = 200
    num_samples: int = 5
    sigma_max: float = 160.0
    sigma_min: float = 4e-4
    rho: float = 7.0
    sigma_data: float = 16.0
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5


def noise_schedule(
    num_steps: int = 200,
    *,
    sigma_max: float = 160.0,
    sigma_min: float = 4e-4,
    rho: float = 7.0,
    sigma_data: float = 16.0,
    dtype: DTypeLike = jnp.float32,
) -> Float[Array, " num_steps_plus_one"]:
    steps = jnp.arange(num_steps + 1, dtype=dtype) / num_steps
    edge = sigma_max ** (1 / rho)
    levels = sigma_data * (edge + steps * (sigma_min ** (1 / rho) - edge)) ** rho
    return levels.at[-1].set(0.0)


def corrector_noise(
    c_tau_last: Float[Array, ""],
    c_tau: Float[Array, ""],
    *,
    gamma_0: float,
    gamma_min: float,
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    gamma = jnp.where(c_tau > gamma_min, gamma_0, 0.0)
    t_hat = c_tau_last * (gamma + 1)
    # Clamped because gamma == 0 makes the difference exactly zero up to rounding.
    return t_hat, jnp.sqrt(jnp.maximum(t_hat**2 - c_tau_last**2, 0.0))


def uniform_random_rotation(key: PRNGKeyArray, shape: tuple[int, ...] = ()) -> Float[Array, "... 3 3"]:
    """Rotation matrices drawn uniformly from SO(3)."""
    q = jax.random.normal(key, (*shape, 4))
    x, y, z, w = jnp.moveaxis(q / jnp.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return jnp.stack(
        [
            jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            jnp.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            jnp.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=-2,
    )


def center_random_augmentation(
    key: PRNGKeyArray,
    coords: Float[Array, "... n_atom 3"],
    *,
    s_trans: float = 1.0,
    mask: Float[Array, "... n_atom"] | None = None,
    center_only: bool = False,
    eps: float = 1e-12,
    rotation: Float[Array, "... 3 3"] | None = None,
    translation: Float[Array, "... 3"] | None = None,
) -> Float[Array, "... n_atom 3"]:
    centered = center_coordinates(coords, mask, eps=eps)

    if center_only:
        return centered if mask is None else centered * mask[..., None]

    if rotation is None or translation is None:
        key_rot, key_trans = jax.random.split(key)
        lead = coords.shape[:-2]
        rotation = uniform_random_rotation(key_rot, lead)
        translation = s_trans * jax.random.normal(key_trans, (*lead, 3))
    else:
        translation = s_trans * translation

    out = jnp.einsum("...ij,...nj->...ni", rotation, centered) + translation[..., None, :]
    return out if mask is None else out * mask[..., None]


def sample_diffusion(
    denoise: Denoiser,
    key: PRNGKeyArray,
    shape: tuple[int, ...],
    *,
    config: SamplerConfig | None = None,
    schedule: Float[Array, " num_steps_plus_one"] | None = None,
    mask: Float[Array, "... n_atom"] | None = None,
    guidance: Guidance | None = None,
    guide: Callable[[Any, StepInfo, Array, Array], tuple[Array, Array, Any]] | None = None,
    draws: SamplerDraws | None = None,
) -> Float[Array, "... num_samples n_atom 3"]:
    config = config or SamplerConfig()
    if schedule is None:
        schedule = noise_schedule(
            config.num_steps,
            sigma_max=config.sigma_max,
            sigma_min=config.sigma_min,
            rho=config.rho,
            sigma_data=config.sigma_data,
        )

    key_init, key_steps = jax.random.split(key)
    x = schedule[0] * (jax.random.normal(key_init, shape) if draws is None else draws.init_noise)

    def draw(inputs: tuple) -> StepDraws:
        step_key, replayed = inputs
        key_augment, key_noise, key_guidance = jax.random.split(step_key, 3)
        if replayed is not None:
            return replayed._replace(key=key_guidance)
        key_rot, key_trans = jax.random.split(key_augment)
        rotation = uniform_random_rotation(key_rot, shape[:-2])
        return StepDraws(
            jax.random.normal(key_noise, shape, x.dtype),
            jnp.swapaxes(rotation, -1, -2),
            jax.random.normal(key_trans, (*shape[:-2], 3)),
            key_guidance,
        )

    def augment(coords: Array, state: Any, drawn: StepDraws) -> tuple[Array, Any]:
        coords = center_random_augmentation(
            key_init,
            coords,
            mask=mask,
            rotation=jnp.swapaxes(drawn.rotation, -1, -2),
            translation=drawn.translation,
        )
        return coords, state

    def predictor(noisy: Array, info: StepInfo) -> Array:
        assert guidance is not None
        assert info.key is not None
        return guidance(
            noisy, jnp.reshape(info.schedule.t_hat, (1,)), jnp.asarray(info.schedule.sigma_next), info.key, info.step
        )

    num_steps = schedule.shape[0] - 1
    t_hat, delta = corrector_noise(schedule[:-1], schedule[1:], gamma_0=config.gamma_0, gamma_min=config.gamma_min)
    std = config.noise_scale * delta
    coefficients = SamplerSchedule(
        schedule[:-1],
        schedule[1:],
        jnp.where(schedule[1:] > config.gamma_min, config.gamma_0, 0.0),
        t_hat,
        std**2,
        std,
        config.step_scale * (schedule[1:] - t_hat),
    )
    (x, _), _ = integrate(
        lambda coords, level: denoise(coords, jnp.reshape(level, (1,))),
        x,
        coefficients,
        (jax.random.split(key_steps, num_steps), None if draws is None else draws.steps),
        draw=draw,
        augment=augment,
        guide=guide,
        predictor=predictor if guidance is not None else None,
        remat=True,
    )
    return x
