import dataclasses
import functools
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.models.boltz2.config import SteeringConfig
from mufold.models.boltz2.potentials.potentials import Features, Potential, get_potentials

if TYPE_CHECKING:
    from mufold.sampling import StepInfo

__all__ = [
    "Steering",
    "SteeringState",
    "build_steering",
    "fk_draw",
    "fk_logits",
    "guidance_update",
    "resampling_energy",
    "steer",
]


class SteeringState(eqx.Module):
    scaled_update: Float[Array, "n n_atom 3"] | None
    fk_energy: Float[Array, " n"] | None

    def rotate(self, rot: Float[Array, "n 3 3"]) -> "SteeringState":
        """Apply the step's random rotation (no translation) to ``scaled_update``."""
        if self.scaled_update is None:
            return self
        with jax.default_matmul_precision("highest"):
            rotated = jnp.einsum("bmd,bds->bms", self.scaled_update, rot)
        return dataclasses.replace(self, scaled_update=rotated)


class Steering(eqx.Module):
    potentials: tuple[Potential, ...]
    config: SteeringConfig = eqx.field(static=True)
    num_sampling_steps: int = eqx.field(static=True)
    guidance_terms: tuple[int, ...] = eqx.field(static=True)
    resampling_terms: tuple[int, ...] = eqx.field(static=True)
    replay_draws: Int[Array, "n_step g p"] | None = None

    @property
    def guidance(self) -> bool:
        """Whether any term can move the prediction (else no gradient descent runs)."""
        return bool(self.guidance_terms)

    @property
    def fk_steering(self) -> bool:
        return self.config.fk_steering

    @property
    def particles_per_sample(self) -> int:
        return self.config.num_particles if self.config.fk_steering else 1

    # ---- mufold.models.boltz2.sampler.Steering protocol ----

    def init(self, n_samples: int, n_atoms: int) -> SteeringState:
        if n_samples % self.particles_per_sample:
            raise ValueError(f"num_samples={n_samples} is not a multiple of {self.particles_per_sample} particles")
        return SteeringState(
            scaled_update=(jnp.zeros((n_samples, n_atoms, 3), jnp.float32) if self.guidance else None),
            fk_energy=jnp.zeros((n_samples,), jnp.float32) if self.fk_steering else None,
        )

    def augment(self, state: SteeringState, rot: Float[Array, "n 3 3"]) -> SteeringState:
        return state.rotate(rot)

    def guide(
        self,
        state: SteeringState,
        info: "StepInfo",
        noisy: Float[Array, "n m 3"],
        denoised: Float[Array, "n m 3"],
    ) -> tuple[Float[Array, "n m 3"], Float[Array, "n m 3"], SteeringState]:
        if info.num_steps != self.num_sampling_steps:
            raise ValueError(
                f"steering was built for {self.num_sampling_steps} steps, the sampler runs {info.num_steps}"
            )
        assert info.key is not None
        draws = None if self.replay_draws is None else self.replay_draws[info.step]
        return steer(
            self,
            state,
            key=info.key,
            step_idx=info.step,
            noise_var=info.schedule.noise_var,
            t_hat=info.schedule.t_hat,
            step_coef=info.schedule.step_coef,
            eps=info.eps,
            noisy=noisy,
            denoised=denoised,
            draws=draws,
        )

    def finish(self, state: SteeringState, coords: Float[Array, "n ..."]) -> Array:
        """The FK survivor of each sample after the last step (identity without FK)."""
        del state
        if not self.fk_steering:
            return coords
        p = self.config.num_particles
        return coords.reshape(-1, p, *coords.shape[1:])[:, 0]


def build_steering(
    feats: Features,
    config: SteeringConfig | None = None,
    num_sampling_steps: int = 200,
    *,
    reference_gradients: bool = False,
    pad_multiple: int = 1,
) -> Steering:
    config = config or SteeringConfig()
    potentials: list[Potential] = []
    for cls, parameters in get_potentials(
        fk_steering=config.fk_steering,
        physical_guidance_update=config.physical_guidance_update,
        contact_guidance_update=config.contact_guidance_update,
    ):
        potential = cls.build(
            feats,
            parameters,
            num_sampling_steps,
            pad_multiple=pad_multiple,
            reference_gradients=reference_gradients,
        )
        if potential is not None:
            potentials.append(potential)

    # Gradient descent runs on steps 0 .. n-2; resampling energies only with FK.
    guidance_terms = tuple(
        i
        for i, p in enumerate(potentials)
        if config.num_gd_steps > 0 and np.any(np.asarray(p.guidance_weight)[:-1] > 0)
    )
    resampling_terms = tuple(
        i for i, p in enumerate(potentials) if config.fk_steering and np.any(np.asarray(p.resampling_weight) > 0)
    )
    return Steering(
        potentials=tuple(potentials),
        config=config,
        num_sampling_steps=num_sampling_steps,
        guidance_terms=guidance_terms,
        resampling_terms=resampling_terms,
    )


def _weighted(fn: str, potential: Potential, weight: Array, step: Array, coords: Float[Array, "n m 3"]) -> Array:
    """``weight * potential.<fn>(coords_b, step)`` for every sample b."""
    return weight * jax.vmap(getattr(potential, fn), in_axes=(0, None))(coords, step)


def guidance_update(
    steering: Steering, denoised: Float[Array, "n m 3"], step_idx: Int[Array, ""]
) -> Float[Array, "n m 3"]:
    terms = [steering.potentials[i] for i in steering.guidance_terms]
    if not terms:
        return jnp.zeros_like(denoised)

    def energy_gradient(coords: Array, gd_step: Array) -> Array:
        total = jnp.zeros_like(coords)
        for potential in terms:
            weight = potential.guidance_weight[step_idx]
            active = weight > 0
            if potential.guidance_interval > 1:
                active = active & (gd_step % potential.guidance_interval == 0)
            grad = functools.partial(_weighted, "gradient", potential, weight, step_idx)
            total = total + jax.lax.cond(active, grad, jnp.zeros_like, coords)
        return total

    def body(gd_step: Array, update: Array) -> Array:
        return update - energy_gradient(denoised + update, gd_step)

    return jax.lax.fori_loop(0, steering.config.num_gd_steps, body, jnp.zeros_like(denoised))


def resampling_energy(
    steering: Steering, coords: Float[Array, "n m 3"], step_idx: Int[Array, ""]
) -> Float[Array, " n"]:
    n = coords.shape[0]
    energy = jnp.zeros(n, coords.dtype)
    for i in steering.resampling_terms:
        potential = steering.potentials[i]
        weight = potential.resampling_weight[step_idx]
        term = functools.partial(_weighted, "energy", potential, weight, step_idx)
        energy = energy + jax.lax.cond(weight > 0, term, lambda c: jnp.zeros(c.shape[0], c.dtype), coords)
    return energy


def fk_logits(
    steering: Steering,
    energy: Float[Array, " n"],
    prev_energy: Float[Array, " n"],
    eps: Float[Array, "n m 3"],
    scaled_update: Float[Array, "n m 3"] | None,
    noise_var: Float[Array, ""],
) -> Float[Array, "n_sample p"]:
    log_g = prev_energy - energy
    if scaled_update is None:
        ll_difference = jnp.zeros_like(energy)
    else:
        noisy_step = noise_var > 0
        ll_difference = jnp.sum(eps**2 - (eps + scaled_update) ** 2, axis=(-1, -2)) / (
            2 * jnp.where(noisy_step, noise_var, 1.0)
        )
        ll_difference = jnp.where(noisy_step, ll_difference, 0.0)
    logits = ll_difference + steering.config.fk_lambda * log_g
    return logits.reshape(-1, steering.config.num_particles)


def fk_draw(key: PRNGKeyArray, logits: Float[Array, "g p"], last: Array | bool) -> Int[Array, "g p"]:
    g, p = logits.shape
    draws = jax.random.categorical(key, logits, axis=-1, shape=(p, g)).T
    return jnp.where(last, draws[:, :1], draws)


def steer(
    steering: Steering,
    state: SteeringState,
    *,
    key: PRNGKeyArray,
    step_idx: Int[Array, ""],
    noise_var: Float[Array, ""],
    t_hat: Float[Array, ""],
    step_coef: Float[Array, ""],
    eps: Float[Array, "n m 3"],
    noisy: Float[Array, "n m 3"],
    denoised: Float[Array, "n m 3"],
    draws: Int[Array, "g p"] | None = None,
) -> tuple[Float[Array, "n m 3"], Float[Array, "n m 3"], SteeringState]:
    config = steering.config
    n = denoised.shape[0]
    last = step_idx == steering.num_sampling_steps - 1
    energy, scaled_update = state.fk_energy, state.scaled_update

    if config.fk_steering:
        assert energy is not None
        fk_now = ((step_idx % config.fk_resampling_interval == 0) & (noise_var > 0)) | last
        prev_energy = energy

        def weigh(coords: Array) -> tuple[Array, Array]:
            e = resampling_energy(steering, coords, step_idx)
            return e, fk_logits(steering, e, prev_energy, eps, scaled_update, noise_var)

        def skip(coords: Array) -> tuple[Array, Array]:
            logits = jnp.zeros((n // config.num_particles, config.num_particles), coords.dtype)
            return prev_energy, logits

        energy, logits = jax.lax.cond(fk_now, weigh, skip, denoised)

    if steering.guidance:
        previous = scaled_update

        def guide(coords: Array) -> tuple[Array, Array]:
            update = guidance_update(steering, coords, step_idx)
            return coords + update, update * -1 * step_coef / t_hat

        def keep(coords: Array) -> tuple[Array, Array]:
            assert previous is not None
            return coords, previous

        denoised, scaled_update = jax.lax.cond(last, keep, guide, denoised)

    if config.fk_steering:
        if draws is None:
            draws = fk_draw(key, logits, last)
        g, p = draws.shape
        picks = jnp.where(last, draws[:, :1], draws)
        index = (picks + p * jnp.arange(g)[:, None]).reshape(-1)
        index = jnp.where(fk_now, index, jnp.arange(n))
        noisy, denoised = noisy[index], denoised[index]
        assert energy is not None
        energy = energy[index]
        if scaled_update is not None:
            scaled_update = scaled_update[index]

    return noisy, denoised, SteeringState(scaled_update=scaled_update, fk_energy=energy)
