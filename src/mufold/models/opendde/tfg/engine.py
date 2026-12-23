from collections.abc import Callable, Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.opendde.tfg.potentials import POTENTIALS, Features, PotentialFn
from mufold.models.opendde.tfg.rigid import RigidConfig, RigidPlan
from mufold.sampling import atom_noise, warn_undersampled

__all__ = [
    "GuidanceConfig",
    "RigidConfig",
    "RigidPlan",
    "Term",
    "guided_sample_diffusion",
    "guided_step",
    "total_energy",
]

type Denoiser = Callable[
    [Float[Array, "... n_atom 3"], Float[Array, " n_sample"]],
    Float[Array, "... n_atom 3"],
]


class Term(eqx.Module):
    energy: PotentialFn = eqx.field(static=True)
    weight: float = eqx.field(static=True)
    interval: int = eqx.field(static=True)
    params: Mapping[str, float] = eqx.field(static=True)

    @classmethod
    def named(cls, name: str, *, weight: float, interval: int = 1, **params: float) -> "Term":
        try:
            return cls(POTENTIALS[name], weight, interval, params)
        except KeyError:
            raise ValueError(f"unknown potential {name!r}; available: {sorted(POTENTIALS)}") from None


class GuidanceConfig(eqx.Module):
    terms: Sequence[Term] = ()
    rho: float = 0.0
    mu: float = 0.1
    outer_steps: int = 1
    inner_steps: int = 20
    eps_std: float = 0.0
    eps_batch: int = 1
    rigid: RigidConfig = eqx.field(default_factory=RigidConfig, static=True)

    @property
    def enabled(self) -> bool:
        return (bool(self.terms) and (self.rho != 0.0 or self.mu != 0.0)) or self.rigid.contact != "off"


def total_energy(
    coords: Float[Array, "... n_atom 3"],
    feats: Features,
    terms: Sequence[Term],
    step: Array | int = 0,
) -> Float[Array, "..."]:
    energy = jnp.zeros(coords.shape[:-2], coords.dtype)
    for term in terms:
        active = jnp.asarray(step) % term.interval == 0
        contribution = term.energy(coords, feats, **term.params)
        energy = energy + jnp.where(active, term.weight * contribution, 0.0)
    return energy


def _log_density(
    coords: Float[Array, "... n_atom 3"],
    noise: Float[Array, "k ... n_atom 3"] | None,
    feats: Features,
    terms: Sequence[Term],
    step: Array | int,
) -> Float[Array, "..."]:
    if noise is None:
        return -total_energy(coords, feats, terms, step)
    perturbed = coords[None] + noise
    logp = -jax.vmap(lambda c: total_energy(c, feats, terms, step))(perturbed)
    return logsumexp(logp, axis=0) - jnp.log(noise.shape[0])


def guided_step(
    denoise: Denoiser,
    x_noisy: Float[Array, "... n_sample n_atom 3"],
    t_hat: Float[Array, " n_sample"],
    c_tau: Float[Array, ""],
    *,
    key: PRNGKeyArray,
    feats: Features,
    config: GuidanceConfig,
    step: Array | int,
    step_scale: float,
    rigid_plan: RigidPlan | None = None,
) -> Float[Array, "... n_sample n_atom 3"]:
    key_eps, key_noise = jax.random.split(key)
    noise = None
    if config.eps_std > 0.0 and config.eps_batch > 0:
        noise = config.eps_std * atom_noise(key_eps, (config.eps_batch, *x_noisy.shape), x_noisy.dtype)

    def logp(coords: Array) -> Array:
        return _log_density(coords, noise, feats, config.terms, step).sum()

    if config.outer_steps < 1:
        raise ValueError(f"outer_steps must be at least 1, got {config.outer_steps}")

    x = x_next = x_noisy
    for outer in range(config.outer_steps):
        # 1. Denoiser-path guidance: differentiate log p of the *prediction*
        #    with respect to the noisy input, straight through the network.
        shift = jnp.zeros_like(x)
        if config.rho != 0.0 and config.terms:
            shift = config.rho * jax.grad(lambda c: logp(denoise(c, t_hat)))(x)

        shifted = x + shift
        # 2. The denoiser is a black box on this pass; no gradient is taken.
        x0 = jax.lax.stop_gradient(denoise(shifted, t_hat))

        # 2b. Rigid-body guidance of the clean estimate (no-op unless scheduled).
        if rigid_plan is not None:
            x0 = rigid_plan.early(x0, int(step))

        # 3. Direct refinement: ascend log p of the clean prediction.
        if config.mu != 0.0 and config.inner_steps > 0 and config.terms:
            x0 = jax.lax.fori_loop(
                0,
                config.inner_steps,
                lambda _, c: c + config.mu * jax.grad(logp)(c),
                x0,
            )

        # 4. Predictor-corrector update, in the sampler's sign convention.
        direction = (shifted - x0) / t_hat[..., None, None]
        x_next = shifted + step_scale * (c_tau - t_hat[..., None, None]) * direction

        # 5. Re-noise, so a further outer iteration starts from the right
        #    marginal. The value returned is the one *before* re-noising.
        sigma = jnp.sqrt(jnp.maximum(t_hat[..., None, None] ** 2 - c_tau**2, 0.0))
        x = x_next + sigma * atom_noise(jax.random.fold_in(key_noise, outer), x_next.shape, x_next.dtype)
    return x_next


def guided_sample_diffusion(
    denoise: Denoiser,
    key: PRNGKeyArray,
    shape: tuple[int, int, int],
    *,
    feats: Features,
    config: GuidanceConfig,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    step_scale: float = 1.5,
    num_steps: int = 200,
    sigma_data: float = 16.0,
    s_max: float = 160.0,
    s_min: float = 4e-4,
    rho: float = 7.0,
) -> Float[Array, "n_sample n_atom 3"]:
    from mufold.nn.alphafold3.sampler import center_random_augmentation, noise_schedule

    n_sample, n_atom, _ = shape
    rigid_plan = RigidPlan.build(
        feats,
        config.rigid,
        tfg_enabled=config.enabled,
        n_atom=n_atom,
        num_steps=num_steps,
    )
    restraint = "UserDistanceRestraintPotential"
    terms = tuple(t for t in config.terms if t.energy is not POTENTIALS[restraint])
    if rigid_plan.mode != "off":
        config = eqx.tree_at(lambda c: c.terms, config, terms)
    elif len(terms) == len(config.terms) and np.size(feats.get("user_distance_restraint_index", ())):
        config = eqx.tree_at(lambda c: c.terms, config, (*terms, Term.named(restraint, weight=0.5)))

    schedule = noise_schedule(num_steps, sigma_data=sigma_data, sigma_max=s_max, sigma_min=s_min, rho=rho)
    warn_undersampled(
        np.asarray(schedule), gamma_0=gamma0, gamma_min=gamma_min, noise_scale=noise_scale, step_scale=step_scale
    )
    k_init, key = jax.random.split(key)
    x_l = schedule[0] * atom_noise(k_init, (n_sample, n_atom, 3))

    for step_i in range(num_steps):
        c_tau_last = schedule[step_i]
        c_tau = schedule[step_i + 1]
        k_aug, k_noise, k_step, key = jax.random.split(key, 4)
        x_aug = center_random_augmentation(k_aug, x_l)
        gamma = gamma0 if float(c_tau) > gamma_min else 0.0
        t_hat_scalar = c_tau_last * (gamma + 1.0)
        delta_sigma = jnp.sqrt(jnp.maximum(t_hat_scalar**2 - c_tau_last**2, 0.0))
        x_noisy = x_aug + noise_scale * delta_sigma * atom_noise(k_noise, x_aug.shape, x_aug.dtype)
        t_hat = jnp.broadcast_to(t_hat_scalar, (n_sample,))
        x_l = guided_step(
            denoise,
            x_noisy,
            t_hat,
            c_tau,
            key=k_step,
            feats=feats,
            config=config,
            step=step_i,
            step_scale=step_scale,
            rigid_plan=rigid_plan,
        )
        x_l = rigid_plan.late(x_l, step_i)
    return x_l
