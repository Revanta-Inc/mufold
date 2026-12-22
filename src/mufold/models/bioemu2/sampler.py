from dataclasses import dataclass
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from mufold.geometry import augment_coordinates as _augment_coordinates
from mufold.geometry import rotations_from_normals, weighted_rigid_align
from mufold.models.bioemu2.model import BioEmu2, TrunkEmbeddings
from mufold.progress import emit_step, step_callbacks_enabled
from mufold.sampling import edm_c_noise, edm_schedule, karras_schedule


@dataclass(frozen=True)
class SamplerConfig:
    """Native EDM controls plus bounded conditioning and sample-batch policies."""

    step_scale: float = 1.0
    noise_scale: float = 1.0
    rho: float = 7.0
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    alignment_reverse_diff: bool = True
    cache_conditioning: bool = True
    sample_batch_size: int = 8
    modulation_cache_bytes: int = 0
    algorithm: Literal["edm", "edm_gd", "edm_fk", "edm_fkc"] = "edm"
    resampling_interval: int | None = None
    resampling_group_size: int | None = None
    ess_threshold: float | None = None
    fk_lambda: float = 4.0
    num_gd_steps: int = 20
    weight_update: Literal["smc", "guidance"] = "guidance"
    beta_power: float = 4.0
    reheat: Literal["sigma", "gamma"] = "sigma"

    def __post_init__(self) -> None:
        values = (self.step_scale, self.noise_scale, self.rho, self.gamma_0, self.gamma_min)
        if not np.isfinite(values).all() or min(values) < 0 or self.step_scale <= 0 or self.rho <= 0:
            raise ValueError("invalid EDM sampler settings")
        if (
            not isinstance(self.sample_batch_size, int)
            or isinstance(self.sample_batch_size, bool)
            or self.sample_batch_size < 1
        ):
            raise ValueError("sample_batch_size must be a positive integer")
        if (
            not isinstance(self.modulation_cache_bytes, int)
            or isinstance(self.modulation_cache_bytes, bool)
            or self.modulation_cache_bytes < 0
        ):
            raise ValueError("modulation_cache_bytes must be a nonnegative integer")
        if self.algorithm not in ("edm", "edm_gd", "edm_fk", "edm_fkc"):
            raise ValueError("unknown BioEmu2 sampler algorithm")
        for name, minimum in (("resampling_interval", 1), ("resampling_group_size", 2), ("num_gd_steps", 0)):
            value = getattr(self, name)
            if (value is not None or name == "num_gd_steps") and (
                not isinstance(value, int) or isinstance(value, bool) or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not np.isfinite((self.fk_lambda, self.beta_power)).all() or min(self.fk_lambda, self.beta_power) < 0:
            raise ValueError("fk_lambda and beta_power must be finite and nonnegative")
        if self.ess_threshold is not None and (not np.isfinite(self.ess_threshold) or not 0 <= self.ess_threshold <= 1):
            raise ValueError("ess_threshold must be finite and in [0, 1]")
        if self.weight_update not in ("smc", "guidance") or self.reheat not in ("sigma", "gamma"):
            raise ValueError("invalid FKC weight_update or reheat")
        if self.algorithm == "edm_fkc":
            if (self.resampling_interval is None) == (self.ess_threshold is None):
                raise ValueError("FKC needs exactly one of resampling_interval and ess_threshold")
            if self.weight_update == "guidance" and self.reheat != "sigma":
                raise ValueError("FKC guidance weights require reheat='sigma'")
            if self.step_scale != 1 or self.noise_scale != 1:
                raise ValueError("FKC requires unit step_scale and noise_scale")
        elif self.ess_threshold is not None:
            raise ValueError("ess_threshold is only supported by FKC")
        if self.algorithm == "edm_fk" and self.resampling_interval is None:
            raise ValueError("edm_fk needs resampling_interval; use edm_gd for guidance without resampling")
        if self.algorithm in ("edm", "edm_gd") and self.resampling_interval is not None:
            raise ValueError("resampling_interval requires edm_fk or edm_fkc")

    @property
    def resampling(self) -> bool:
        return self.resampling_interval is not None or self.ess_threshold is not None


def sampler_from_preset(preset: str, *, mode: str = "equilibrium") -> SamplerConfig:
    if mode not in ("structure", "equilibrium"):
        raise ValueError("mode must be structure or equilibrium")
    if preset == "edm_fkc":
        return SamplerConfig(algorithm="edm_fkc", ess_threshold=0.9, gamma_min=0.0)
    if preset not in ("edm", "edm_gd", "edm_fk"):
        raise ValueError("unknown sampler preset; choose edm, edm_gd, edm_fk, or edm_fkc")
    return SamplerConfig(
        algorithm=preset,
        step_scale=1.5 if mode == "structure" else 1.0,
        resampling_interval=3 if preset == "edm_fk" else None,
    )


class SamplerDraws(NamedTuple):
    """Leading sample axis, then the full step axis; seeds do not match torch."""

    init_noise: Array
    rotation_normals: Array
    translations: Array
    noise: Array


DEFAULT_SAMPLER = SamplerConfig()
TIME_CONDITIONING_CACHE_BUDGET = 256 << 20


def draw_sampler_noise(key: Array, *, num_samples: int, num_steps: int, n_atoms: int) -> SamplerDraws:
    keys = jax.random.split(key, 4)
    return SamplerDraws(
        jax.random.normal(keys[0], (num_samples, n_atoms, 3)),
        jax.random.normal(keys[1], (num_samples, num_steps, 4)),
        jax.random.normal(keys[2], (num_samples, num_steps, 3)),
        jax.random.normal(keys[3], (num_samples, num_steps, n_atoms, 3)),
    )


def noise_schedule(
    num_steps: int, *, sigma_min: float = 0.0004, sigma_max: float = 160.0, sigma_data: float = 16.0, rho: float = 7.0
) -> np.ndarray:
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 2:
        raise ValueError("BioEmu2 sampling_steps must be at least 2")
    return karras_schedule(num_steps, sigma_min=sigma_min, sigma_max=sigma_max, sigma_data=sigma_data, rho=rho)


def augment_coordinates(coords: Array, rotation: Array, translation: Array, mask: Array) -> Array:
    return _augment_coordinates(coords, rotation, translation, mask=mask, precision=jax.lax.Precision.HIGHEST)


def sample_structures(
    model: BioEmu2,
    feats: dict[str, Array],
    trunk: TrunkEmbeddings,
    *,
    key: Array,
    num_samples: int = 1,
    sampling_steps: int = 200,
    sampler: SamplerConfig = DEFAULT_SAMPLER,
    draws: SamplerDraws | None = None,
    remat: bool = False,
    potentials: tuple = (),
) -> Array:
    """Return [S,A,3] Angstrom coordinates; context is computed once per design."""
    if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 1:
        raise ValueError("num_samples must be positive")
    if sampler.algorithm != "edm":
        from mufold.models.bioemu2.steering import sample_guided

        return sample_guided(
            model,
            feats,
            trunk,
            key=key,
            num_samples=num_samples,
            sampling_steps=sampling_steps,
            sampler=sampler,
            potentials=potentials,
            draws=draws,
            remat=remat,
        )
    if potentials:
        raise ValueError("potentials require a steering sampler")
    cfg = model.config
    schedule = noise_schedule(
        sampling_steps, sigma_min=cfg.sigma_min, sigma_max=cfg.sigma_max, sigma_data=cfg.sigma_data, rho=sampler.rho
    )
    sched = edm_schedule(
        schedule,
        gamma_0=sampler.gamma_0,
        gamma_min=sampler.gamma_min,
        noise_scale=sampler.noise_scale,
        step_scale=sampler.step_scale,
    )
    scalars = (sched.t_hat, sched.noise_std, sched.step_coef)
    conditions = feats.get("coords_cond", jnp.zeros_like(feats["template_coords"]))
    if conditions.ndim == 3:
        if conditions.shape != (num_samples, len(feats["atom_mask"]), 3):
            raise ValueError("conditioned frames must match the sample and allocated atom axes")
        context_feats = feats | {"coords_cond": conditions[0]}
    else:
        context_feats = feats
        conditions = jnp.broadcast_to(conditions, (num_samples, *conditions.shape))
    context = model.compute_static_context(context_feats, trunk, cache_conditioning=sampler.cache_conditioning)
    c_schedule = None
    if (
        sampler.cache_conditioning
        and sampling_steps * len(trunk.single) * cfg.a_s * 4 <= TIME_CONDITIONING_CACHE_BUDGET
    ):
        # The complete sigma schedule is known before sampling. Use larger
        # GEMMs once, sharing time conditioning across all sample chunks.
        times = edm_c_noise(scalars[0], cfg.sigma_data, min_ratio=None)
        c_schedule = jax.vmap(
            lambda time: model.structure_module.single_conditioner(
                time,
                trunk.single,
                trunk.s_inputs,
                context.dt,
                context.is_dynamics_conditioned,
                base=context.single_base,
            )
        )(times)
    modulations = None
    if c_schedule is not None and sampler.modulation_cache_bytes:
        entries = (
            sampling_steps
            * cfg.diffusion_transformer_depth
            * (len(trunk.single) * 11 * (cfg.a_s + cfg.atom_s) + 9 * cfg.atom_s + 2 * cfg.a_s)
        )
        if entries * c_schedule.dtype.itemsize <= sampler.modulation_cache_bytes:
            modulations = model.structure_module.precompute_modulations(c_schedule)
    n_atoms = len(feats["atom_mask"])
    if draws is None:
        draws = draw_sampler_noise(key, num_samples=num_samples, num_steps=sampling_steps, n_atoms=n_atoms)
    shapes = (
        (num_samples, n_atoms, 3),
        (num_samples, sampling_steps, 4),
        (num_samples, sampling_steps, 3),
        (num_samples, sampling_steps, n_atoms, 3),
    )
    if any(x.shape != shape for x, shape in zip(draws, shapes, strict=True)):
        raise ValueError("sampler draws must match num_samples, sampling_steps, and the allocated atom axis")

    tracked = step_callbacks_enabled()
    step_indices = jnp.arange(sampling_steps) if tracked else None
    batch_size = min(sampler.sample_batch_size, num_samples)
    n_batches = -(-num_samples // max(batch_size, 1))
    total_steps = n_batches * sampling_steps

    def one(inputs: tuple) -> Array:
        draw, condition, step_offset = inputs
        rotations = rotations_from_normals(draw.rotation_normals)

        def step(carry: tuple[Array, Array], inputs: tuple) -> tuple[tuple[Array, Array], None]:
            x, cond = carry
            sigma, noise_std, step_coef, rotation, translation, noise, c, mods, step_idx = inputs
            x = augment_coordinates(x, rotation, translation, context.atom_mask)
            cond = augment_coordinates(cond, rotation, translation, context.atom_mask)
            current = context._replace(coords_cond=cond, layer_modulations=mods)
            noisy = x + noise_std * noise
            denoised = model.denoise(current, trunk, noisy, sigma, remat=remat, single_conditioning=c)
            if sampler.alignment_reverse_diff:
                noisy = weighted_rigid_align(
                    noisy[None],
                    denoised[None],
                    context.atom_mask[None],
                    context.atom_mask[None],
                    stop_alignment_gradient=False,
                )[0]
            direction = (noisy - denoised) / sigma
            x = noisy + step_coef * direction
            if tracked:
                emit_step("diffusion", step_offset + step_idx, total_steps, x)
            return (x, cond), None

        xs = (*scalars, rotations, draw.translations, draw.noise, c_schedule, modulations, step_indices)
        body = jax.checkpoint(step) if remat else step
        (coords, _), _ = jax.lax.scan(body, (draw.init_noise * schedule[0], condition), xs)
        return coords

    offsets = (jnp.arange(num_samples, dtype=jnp.int32) // max(batch_size, 1)) * sampling_steps
    return jax.lax.map(one, (draws, conditions, offsets), batch_size=None if batch_size == 1 else batch_size)
