from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.geometry import augment_coordinates, rotations_from_normals, weighted_rigid_align
from mufold.sampling import (
    SamplerDraws,
    SamplerSchedule,
    SamplerTrajectory,
    StepDraws,
    StepInfo,
    atom_noise,
    edm_schedule,
    integrate,
)
from mufold.sampling import karras_schedule as karras_schedule

type Denoiser = Callable[[Float[Array, "atoms 3"], Float[Array, ""]], Float[Array, "atoms 3"]]


def sampler_schedule(
    num_steps: int = 14,
    *,
    sigma_data: float = 16.0,
    sigma_max: float = 160.0,
    sigma_min: float = 4e-4,
    rho: float = 7.0,
    gamma_0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    step_scale: float = 1.5,
    max_inference_sigma: float | None = 256.0,
) -> SamplerSchedule:
    sigmas = karras_schedule(num_steps, sigma_data=sigma_data, sigma_max=sigma_max, sigma_min=sigma_min, rho=rho)
    if max_inference_sigma is not None:
        cap = np.float32(max_inference_sigma)
        sigmas = np.concatenate([np.array([cap]), sigmas[sigmas <= cap]])
    return edm_schedule(sigmas, gamma_0=gamma_0, gamma_min=gamma_min, noise_scale=noise_scale, step_scale=step_scale)


def draw_sampler_noise(
    key: PRNGKeyArray, num_steps: int, num_atoms: int, num_samples: int | None = None
) -> SamplerDraws:
    """Draw independent streams, optionally with a leading sample axis."""
    if num_samples is not None:
        return jax.vmap(lambda k: draw_sampler_noise(k, num_steps, num_atoms))(jax.random.split(key, num_samples))
    k_init, k_rotation, k_translation, k_noise = jax.random.split(key, 4)
    return SamplerDraws(
        init_noise=jax.random.normal(k_init, (num_atoms, 3)),
        noise=atom_noise(k_noise, (num_steps, num_atoms, 3)),
        rotation=rotations_from_normals(jax.random.normal(k_rotation, (num_steps, 4))),
        translation=jax.random.normal(k_translation, (num_steps, 3)),
    )


def _run(
    denoiser: Denoiser,
    schedule: SamplerSchedule,
    draws: SamplerDraws,
    atom_mask: Array,
    *,
    trajectory: bool,
    step_offset: int | Array = 0,
    total_steps: int | None = None,
    guide: Callable[[Any, StepInfo, Array, Array], tuple[Array, Array, Any]] | None = None,
) -> tuple[Array, SamplerTrajectory | None]:
    atom_mask = jnp.asarray(atom_mask, jnp.float32)

    def augment(x: Array, state: None, drawn: StepDraws) -> tuple[Array, None]:
        x = augment_coordinates(
            x, drawn.rotation, drawn.translation, mask=atom_mask, min_weight=1.0, precision=jax.lax.Precision.HIGHEST
        )
        return x, state

    (x, _), record = integrate(
        denoiser,
        jnp.asarray(schedule.sigma_init, jnp.float32) * draws.init_noise,
        schedule,
        draws.steps,
        augment=augment,
        align=lambda noisy, denoised: weighted_rigid_align(
            noisy,
            denoised,
            atom_mask,
            atom_mask,
            stop_alignment_gradient=False,
            min_weight=1e-8,
            precision=jax.lax.Precision.HIGHEST,
        ),
        guide=guide,
        trajectory=trajectory,
        step_offset=step_offset,
        total_steps=total_steps,
    )
    return x, record


def sample(
    denoiser: Denoiser,
    schedule: SamplerSchedule,
    draws: SamplerDraws,
    atom_mask: Array,
    *,
    step_offset: int | Array = 0,
    total_steps: int | None = None,
    guide: Callable[[Any, StepInfo, Array, Array], tuple[Array, Array, Any]] | None = None,
) -> Array:
    return _run(
        denoiser,
        schedule,
        draws,
        atom_mask,
        trajectory=False,
        step_offset=step_offset,
        total_steps=total_steps,
        guide=guide,
    )[0]


def sample_with_trajectory(
    denoiser: Denoiser, schedule: SamplerSchedule, draws: SamplerDraws, atom_mask: Array
) -> tuple[Array, SamplerTrajectory]:
    coords, record = _run(denoiser, schedule, draws, atom_mask, trajectory=True)
    assert record is not None
    return coords, record
