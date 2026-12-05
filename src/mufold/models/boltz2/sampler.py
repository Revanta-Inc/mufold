from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray, PyTree

from mufold.geometry import augment_coordinates, random_rotations, weighted_rigid_align
from mufold.models.boltz2.config import DiffusionConfig
from mufold.models.boltz2.model.diffusion import AtomDiffusion, ScoreContext
from mufold.nn.precision import autocast
from mufold.sampling import (
    SamplerDraws,
    SamplerSchedule,
    StepDraws,
    StepInfo,
    edm_schedule,
    integrate,
    karras_schedule,
)


class Steering(Protocol):
    def init(self, num_samples: int, n_atoms: int) -> PyTree: ...

    def augment(self, state: Any, rot: Float[Array, "S 3 3"]) -> PyTree: ...

    def guide(
        self,
        state: Any,
        info: StepInfo,
        noisy: Float[Array, "S N 3"],
        denoised: Float[Array, "S N 3"],
    ) -> tuple[Array, Array, PyTree]: ...

    def finish(self, state: Any, coords: Float[Array, "S N 3"]) -> Array: ...


def noise_schedule(cfg: DiffusionConfig, num_steps: int) -> np.ndarray:
    return karras_schedule(
        num_steps, sigma_min=cfg.sigma_min, sigma_max=cfg.sigma_max, sigma_data=cfg.sigma_data, rho=cfg.rho
    )


def step_schedule(cfg: DiffusionConfig, num_steps: int) -> SamplerSchedule:
    return edm_schedule(
        noise_schedule(cfg, num_steps),
        gamma_0=cfg.gamma_0,
        gamma_min=cfg.gamma_min,
        noise_scale=cfg.noise_scale,
        step_scale=cfg.step_scale,
        variance_first=True,
    )


def sample(
    diffusion: AtomDiffusion,
    ctx: ScoreContext,
    cfg: DiffusionConfig,
    *,
    num_samples: int,
    num_steps: int,
    key: PRNGKeyArray,
    draws: SamplerDraws | None = None,
    steering: Steering | None = None,
    masked_centering: bool = False,
    remat: bool = False,
) -> Float[Array, "S N 3"]:
    """Masked centering excludes padded atoms. Supply draws to replay the rollout and remat to recompute denoising steps
    during backpropagation.
    """
    num_atoms = ctx.n_atoms
    shape = (num_samples, num_atoms, 3)
    schedule = step_schedule(cfg, num_steps)
    atom_mask = jnp.broadcast_to(ctx.index.atom_pad_mask, (num_samples, num_atoms))
    init_key, loop_key = jax.random.split(key)
    init_noise = jax.random.normal(init_key, shape) if draws is None else draws.init_noise

    def draw(inputs: tuple) -> StepDraws:
        step_key, replayed = inputs
        k_rot, k_tr, k_eps, k_hook = jax.random.split(step_key, 4)
        if replayed is not None:
            return replayed._replace(key=k_hook)
        return StepDraws(
            jax.random.normal(k_eps, shape),
            random_rotations(k_rot, num_samples),
            jax.random.normal(k_tr, (num_samples, 1, 3)).squeeze(-2),
            k_hook,
        )

    def augment(coords: Array, state: Any, drawn: StepDraws) -> tuple[Array, Any]:
        with autocast(None):
            coords = augment_coordinates(
                coords,
                drawn.rotation,
                drawn.translation,
                mask=atom_mask if masked_centering else None,
                precision=jax.lax.Precision.HIGHEST,
            )
            if steering is not None:
                state = steering.augment(state, drawn.rotation)
        return coords, state

    def align(noisy: Array, denoised: Array) -> Array:
        with autocast(None):
            return weighted_rigid_align(
                noisy,
                denoised,
                atom_mask,
                atom_mask,
                precision=jax.lax.Precision.HIGHEST,
            )

    def guide(state: Any, info: StepInfo, noisy: Array, denoised: Array) -> tuple[Array, Array, Any]:
        assert steering is not None
        with autocast(None):
            return steering.guide(state, info, noisy, denoised)

    (coords, state), _ = integrate(
        lambda noisy, level: diffusion.denoise(ctx, noisy, jnp.reshape(level, (1,))),
        jnp.float32(schedule.sigma_init) * init_noise.astype(jnp.float32),
        schedule,
        (jax.random.split(loop_key, num_steps), None if draws is None else draws.steps),
        draw=draw,
        augment=augment,
        align=align,
        guide=guide if steering is not None else None,
        state=steering.init(num_samples, num_atoms) if steering is not None else None,
        remat=remat,
    )
    return steering.finish(state, coords) if steering is not None else coords
