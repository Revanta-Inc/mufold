from collections.abc import Callable
from typing import Any, Protocol

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.geometry import augment_coordinates, random_rotations, weighted_rigid_align
from mufold.models.promera.config import DiffusionConfig
from mufold.sampling import SamplerDraws, StepDraws, StepInfo, edm_schedule, hoisted_draws, integrate

__all__ = [
    "Denoiser",
    "noise_schedule",
    "random_rotations",
    "sample_diffusion",
    "weighted_rigid_align",
]


class Denoiser[C](Protocol):
    def denoise(
        self,
        feats: dict[str, Array],
        ctx: C,
        noised_atom_coords: Float[Array, "S N 3"],
        sigma: Float[Array, " S"],
    ) -> Float[Array, "S N 3"]: ...


def noise_schedule(cfg: DiffusionConfig, num_steps: int) -> np.ndarray:
    """``get_edm_sched_fn`` evaluated at ``linspace(0, 1, steps + 1)``, in float64."""
    t = np.linspace(0, 1, num_steps + 1)
    p = cfg.rho
    sigma_max = cfg.sigma_max * cfg.sigma_data
    sigma_min = cfg.sigma_min * cfg.sigma_data
    return (sigma_min ** (1 / p) + (1 - t) * (sigma_max ** (1 / p) - sigma_min ** (1 / p))) ** p


def sample_diffusion[C](
    diffusion: Denoiser[C],
    feats: dict[str, Array],
    ctx: C,
    cfg: DiffusionConfig,
    *,
    num_samples: int,
    num_steps: int,
    key: PRNGKeyArray,
    remat: bool = False,
    masked_centering: bool = False,
    draws: SamplerDraws | None = None,
    guide: Callable[[Any, StepInfo, Array, Array], tuple[Array, Array, Any]] | None = None,
) -> Float[Array, "S N 3"]:
    schedule = edm_schedule(
        noise_schedule(cfg, num_steps),
        gamma_0=cfg.gamma_0,
        gamma_min=cfg.gamma_min,
        noise_scale=cfg.noise_scale,
        step_scale=cfg.step_scale,
    )
    # ProMERA computes the Euler coefficient after rounding its levels to float32.
    schedule = schedule._replace(
        step_coef=cfg.step_scale * (jnp.asarray(schedule.sigma_next) - jnp.asarray(schedule.t_hat))
    )
    num_atoms = feats["atom_pad_mask"].shape[0]
    shape = (num_samples, num_atoms, 3)
    atom_mask = jnp.broadcast_to(feats["atom_pad_mask"].astype(jnp.float32), shape[:-1])
    if draws is None:
        init_noise, step_inputs, draw = hoisted_draws(key, num_steps, shape, with_step_key=guide is not None)
        coords = jnp.float32(schedule.sigma_init) * init_noise
    else:
        coords = jnp.float32(schedule.sigma_init) * draws.init_noise
        step_inputs = jnp.arange(num_steps)

        def draw(step: Array) -> StepDraws:
            return StepDraws(draws.noise[:, step], draws.rotation[:, step], draws.translation[:, step])

    center_mask = atom_mask if masked_centering else None

    def augment(coords: Array, state: None, drawn: StepDraws) -> tuple[Array, None]:
        return augment_coordinates(coords, drawn.rotation, drawn.translation, mask=center_mask), state

    (coords, _), _ = integrate(
        lambda noisy, level: diffusion.denoise(feats, ctx, noisy, jnp.reshape(level, (1,))),
        coords,
        schedule,
        step_inputs,
        draw=draw,
        augment=augment,
        align=lambda noisy, denoised: weighted_rigid_align(
            noisy, denoised, atom_mask, atom_mask, stop_alignment_gradient=False
        ),
        guide=guide,
        noise_first=True,
        remat=remat,
    )
    return coords
