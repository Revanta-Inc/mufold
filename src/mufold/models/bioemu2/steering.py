from dataclasses import replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from mufold.geometry import rotations_from_normals, weighted_rigid_align
from mufold.models.bioemu2.model import BioEmu2, TrunkEmbeddings
from mufold.models.bioemu2.sampler import (
    SamplerConfig,
    SamplerDraws,
    augment_coordinates,
    draw_sampler_noise,
    noise_schedule,
)


def grouped_softmax(log_weights: Array, group_size: int | None) -> Array:
    size = group_size or len(log_weights)
    return jnp.concatenate(
        [jax.nn.softmax(log_weights[start : start + size]) for start in range(0, len(log_weights), size)]
    )


def systematic_resample(weights: Array, group_size: int | None, *, key: Array) -> Array:
    size = group_size or len(weights)
    groups = list(range(0, len(weights), size))
    keys = jax.random.split(key, len(groups))
    indices = []
    for start, rng in zip(groups, keys, strict=True):
        group = weights[start : start + size]
        positions = (jnp.arange(len(group), dtype=weights.dtype) + jax.random.uniform(rng)) / len(group)
        indices.append(start + jnp.minimum(jnp.searchsorted(jnp.cumsum(group), positions), len(group) - 1))
    return jnp.concatenate(indices)


def fk_log_increment(energy_now: Array, energy_prev: Array | None) -> Array:
    return -energy_now if energy_prev is None else energy_prev - energy_now


def girsanov_ll_difference(eps: Array, scaled_guidance_update: Array, noise_var: Array) -> Array:
    difference = jnp.sum(eps**2 - (eps + scaled_guidance_update) ** 2, axis=(-1, -2))
    return difference / (2 * noise_var)


def _time(sigma: float, model: BioEmu2, rho: float) -> float:
    cfg = model.config
    root_min, root_max = cfg.sigma_min ** (1 / rho), cfg.sigma_max ** (1 / rho)
    root = max(sigma / cfg.sigma_data, cfg.sigma_min) ** (1 / rho)
    return min(max((root - root_min) / (root_max - root_min), 0.0), 1.0)


def _beta(sigma: float, model: BioEmu2, sampler: SamplerConfig) -> float:
    cfg = model.config
    t = _time(sigma, model, sampler.rho)
    absolute = (
        cfg.sigma_data
        * (
            cfg.sigma_min ** (1 / sampler.rho)
            + t * (cfg.sigma_max ** (1 / sampler.rho) - cfg.sigma_min ** (1 / sampler.rho))
        )
        ** sampler.rho
    )
    return (1 + 0.1 * (cfg.sigma_data * cfg.sigma_min) ** 2) * (1 - t) ** sampler.beta_power / (1 + 0.1 * absolute**2)


def sample_guided(
    model: BioEmu2,
    feats: dict,
    trunk: TrunkEmbeddings,
    *,
    key: Array,
    num_samples: int,
    sampling_steps: int,
    sampler: SamplerConfig,
    potentials: tuple,
    draws: SamplerDraws | None,
    remat: bool,
) -> Array:
    from mufold.models.bioemu2.sampler import sample_structures

    if sampler.algorithm != "edm_fkc" and (not potentials or (not sampler.resampling and sampler.num_gd_steps == 0)):
        plain = replace(sampler, algorithm="edm", resampling_interval=None, resampling_group_size=None)
        return sample_structures(
            model,
            feats,
            trunk,
            key=key,
            num_samples=num_samples,
            sampling_steps=sampling_steps,
            sampler=plain,
            draws=draws,
            remat=remat,
        )
    cfg = model.config
    schedule = noise_schedule(
        sampling_steps, sigma_min=cfg.sigma_min, sigma_max=cfg.sigma_max, sigma_data=cfg.sigma_data, rho=sampler.rho
    )
    n_atoms = len(feats["atom_mask"])
    if draws is None:
        draws = draw_sampler_noise(key, num_samples=num_samples, num_steps=sampling_steps, n_atoms=n_atoms)
    shapes = (
        (num_samples, n_atoms, 3),
        (num_samples, sampling_steps, 4),
        (num_samples, sampling_steps, 3),
        (num_samples, sampling_steps, n_atoms, 3),
    )
    if any(value.shape != shape for value, shape in zip(draws, shapes, strict=True)):
        raise ValueError("sampler draws must match num_samples, sampling_steps, and the allocated atom axis")
    conditions = feats.get("coords_cond", jnp.zeros_like(feats["template_coords"]))
    if conditions.ndim == 2:
        conditions = jnp.broadcast_to(conditions, (num_samples, n_atoms, 3))
    if conditions.shape != (num_samples, n_atoms, 3):
        raise ValueError("conditioned frames must match the sample and allocated atom axes")
    if sampler.resampling:
        size = sampler.resampling_group_size or num_samples
        mismatch = jnp.any(
            jnp.stack(
                [
                    jnp.any(conditions[start : start + size] != conditions[start])
                    for start in range(0, num_samples, size)
                ]
            )
        )
        conditions = eqx.error_if(
            conditions, mismatch, "resampling requires identical conditioning frames within every group"
        )
    context = model.compute_static_context(
        feats | {"coords_cond": conditions[0]}, trunk, cache_conditioning=sampler.cache_conditioning
    )
    mask = context.atom_mask
    batch_size = min(sampler.sample_batch_size, num_samples)

    def denoise(coords: Array, sigma: Array, cond: Array) -> Array:
        sigmas = jnp.broadcast_to(sigma, (num_samples,))

        def one(values: tuple) -> Array:
            x, s, c = values
            return model.denoise(context._replace(coords_cond=c), trunk, x, s, remat=remat)

        return jax.lax.map(one, (coords, sigmas, cond), batch_size=None if batch_size == 1 else batch_size)

    def potential_value(potential: Any, coords: Array, time: Array) -> Array:
        def one(x: Array) -> Array:
            value = potential(x[None].astype(jnp.float32), t=time)
            if value.shape != (1,):
                raise ValueError("a steering potential must return one scalar energy per particle")
            return value[0].astype(jnp.float32)

        return jax.lax.map(one, coords, batch_size=None if batch_size == 1 else batch_size)

    def energy(coords: Array, time: Array, *, weighted: bool = False) -> Array:
        result = jnp.zeros(num_samples, jnp.float32)
        for potential in potentials:
            value = potential_value(potential, coords, time)
            weight = (potential.compute_parameters(time) or {}).get("resampling_weight", 1.0) if weighted else 1.0
            result = result + weight * value
        return result

    def augment(x: Array, cond: Array, step: Array) -> tuple:
        rotation = jax.vmap(rotations_from_normals)(draws.rotation_normals[:, step])
        translation = draws.translations[:, step]
        x = jax.vmap(lambda a, r, t: augment_coordinates(a, r, t, mask))(x, rotation, translation)
        cond = jax.vmap(lambda a, r, t: augment_coordinates(a, r, t, mask))(cond, rotation, translation)
        return x, cond, rotation

    def resample_key(step: Array) -> Array:
        return jax.random.fold_in(jax.random.fold_in(key, 19843), step)

    initial = draws.init_noise * schedule[0]
    if sampler.algorithm != "edm_fkc":
        previous, following = schedule[:-1].astype(np.float64), schedule[1:].astype(np.float64)
        gamma = np.where(following > sampler.gamma_min, np.float32(sampler.gamma_0), 0).astype(np.float64)
        hats = previous * (1 + gamma)
        variances = sampler.noise_scale**2 * np.maximum(hats**2 - previous**2, 0)
        tables = tuple(
            jnp.asarray(x, jnp.float32)
            for x in (hats, np.sqrt(variances), variances, sampler.step_scale * (following - hats))
        )

        def step(carry: tuple, index: Array) -> tuple:
            coords, cond, scaled, previous_energy = carry
            coords, cond, rotation = augment(coords, cond, index)
            scaled = jnp.einsum("bad,bds->bas", scaled, rotation)
            sigma, std, variance, coefficient = (table[index] for table in tables)
            eps = std * draws.noise[:, index]
            noisy = coords + eps
            predicted = denoise(noisy, sigma, cond)
            time = 1.0 - (index + 1) / sampling_steps
            resample_now = (
                (index % (sampler.resampling_interval or sampling_steps) == 0) | (index == sampling_steps - 1)
            ) & sampler.resampling
            current_energy = jax.lax.cond(
                resample_now, lambda _: energy(predicted, time, weighted=True), lambda _: previous_energy, None
            )
            log_g = previous_energy - current_energy
            ll = (
                jax.lax.cond(
                    variance > 0,
                    lambda _: girsanov_ll_difference(eps, scaled, variance),
                    lambda _: jnp.zeros_like(current_energy),
                    None,
                )
                if sampler.num_gd_steps
                else jnp.zeros_like(current_energy)
            )
            log_weights = ll + sampler.fk_lambda * log_g
            log_weights = jnp.where(jnp.isfinite(log_weights), log_weights, -1e4)
            weights = grouped_softmax(log_weights, sampler.resampling_group_size)

            def guide(pred: Array) -> tuple:
                def inner(guidance_step: Array, update: Array) -> Array:
                    def objective(x: Array) -> Array:
                        total = jnp.float32(0)
                        for potential in potentials:
                            params = potential.compute_parameters(time) or {}
                            weight = params.get("guidance_weight", 0.0)
                            active = (guidance_step % params.get("guidance_interval", 1) == 0) & (weight != 0)
                            total = total + jax.lax.cond(
                                active,
                                lambda p=potential, w=weight: w * potential_value(p, x, time).sum(),
                                lambda: jnp.float32(0),
                            )
                        return total

                    return update - jax.grad(objective)(pred + update)

                update = jax.lax.fori_loop(0, sampler.num_gd_steps, inner, jnp.zeros_like(pred))
                return pred + update, update * (-coefficient / jnp.maximum(sigma, 1e-12))

            if sampler.num_gd_steps:
                predicted, scaled = jax.lax.cond(
                    index < sampling_steps - 1, guide, lambda pred: (pred, scaled), predicted
                )
            ancestry = jax.lax.cond(
                resample_now,
                lambda _: systematic_resample(weights, sampler.resampling_group_size, key=resample_key(index)),
                lambda _: jnp.arange(num_samples),
                None,
            )
            noisy, predicted, cond, scaled = (array[ancestry] for array in (noisy, predicted, cond, scaled))
            current_energy = current_energy[ancestry]
            if sampler.alignment_reverse_diff:
                noisy = jax.vmap(lambda x, y: weighted_rigid_align(x[None], y[None], mask[None], mask[None])[0])(
                    noisy, predicted
                )
            coords = noisy + coefficient * ((noisy - predicted) / jnp.maximum(sigma, 1e-12))
            return (coords, cond, scaled, current_energy), None

        result, _ = jax.lax.scan(
            step, (initial, conditions, jnp.zeros_like(initial), jnp.zeros(num_samples)), jnp.arange(sampling_steps)
        )
        return result[0]

    sigmas = schedule.astype(np.float64)
    hats = np.asarray(
        [
            sigmas[max(0, i - 1)]
            if sampler.reheat == "sigma"
            else s * (1 + (sampler.gamma_0 if sigmas[i + 1] > sampler.gamma_min else 0))
            for i, s in enumerate(sigmas[:-1])
        ]
    )
    stds = np.sqrt(np.maximum(hats**2 - sigmas[:-1] ** 2, 0))
    table_values = (
        sigmas[:-1],
        sigmas[1:],
        hats,
        stds,
        hats**2 - sigmas[:-1] ** 2,
        [_time(s, model, sampler.rho) for s in hats],
        [_beta(s, model, sampler) for s in sigmas[:-1]],
        [_beta(s, model, sampler) for s in sigmas[1:]],
        [_beta(s, model, sampler) for s in hats],
    )
    tables = tuple(jnp.asarray(x, jnp.float32) for x in table_values)

    def corrector_step(carry: tuple, index: Array) -> tuple:
        coords, cond, log_weight, potential_current = carry
        coords, cond, _ = augment(coords, cond, index)
        current, following, hat, std, variance, time_hat, beta_current, beta_next, beta_hat = (
            table[index] for table in tables
        )
        reheated = coords + std * draws.noise[:, index]
        time_current = jnp.maximum(1.0 - index / sampling_steps, 0.0)
        time_next = jnp.maximum(1.0 - (index + 1) / sampling_steps, 0.0)
        if potentials and sampler.weight_update == "guidance":

            def objective(x: Array, sigma: Array) -> tuple:
                pred = denoise(x, sigma, cond)
                total = energy(pred, time_hat)
                return total.sum(), (pred, total)

            (_, (predicted, _)), (gradient, grad_sigma) = jax.value_and_grad(objective, argnums=(0, 1), has_aux=True)(
                reheated, jnp.full((num_samples,), hat)
            )
        else:
            predicted = denoise(reheated, hat, cond)
        score = (predicted - reheated) / hat**2
        if potentials and sampler.weight_update == "guidance":
            energy_current, energy_next = energy(predicted, time_current), energy(predicted, time_next)
            alignment = jnp.sum((-beta_hat * gradient) * score * (current**2 - following**2) / 2, axis=(-1, -2))
            log_weight = (
                log_weight
                - beta_next * energy_next
                + beta_current * energy_current
                + alignment
                + beta_hat * grad_sigma * (current - following)
            )
            shift = -0.5 * variance * beta_hat * gradient
        elif potentials:
            potential_hat = -beta_hat * energy(predicted, time_hat)
            log_weight = log_weight + potential_hat - potential_current
        coords = reheated + hat * (hat - following) * score
        if potentials and sampler.weight_update == "guidance":
            coords = coords + shift
        if potentials and sampler.weight_update == "smc":
            predicted_next = jax.lax.cond(following > 0, lambda x: denoise(x, following, cond), lambda x: x, coords)
            potential_next = -beta_next * energy(predicted_next, time_next)
            log_weight = log_weight + potential_next - potential_hat
        else:
            potential_next = potential_current
        coords = eqx.error_if(
            coords, ~jnp.isfinite(log_weight).all(), "Non-finite FKC potential energy or particle log-weight"
        )
        weights = grouped_softmax(log_weight, sampler.resampling_group_size)
        size = sampler.resampling_group_size or num_samples
        if sampler.ess_threshold is not None:
            ess = jnp.min(
                jnp.stack(
                    [
                        1 / (len(weights[start : start + size]) * jnp.square(weights[start : start + size]).sum())
                        for start in range(0, num_samples, size)
                    ]
                )
            )
            do_resample = ess < sampler.ess_threshold
        else:
            assert sampler.resampling_interval is not None
            do_resample = (index + 1) % sampler.resampling_interval == 0
        do_resample = (do_resample | (index == sampling_steps - 1)) & bool(potentials)
        ancestry = jax.lax.cond(
            do_resample,
            lambda _: systematic_resample(weights, sampler.resampling_group_size, key=resample_key(index)),
            lambda _: jnp.arange(num_samples),
            None,
        )
        return (
            coords[ancestry],
            cond[ancestry],
            jnp.where(do_resample, 0.0, log_weight),
            potential_next[ancestry],
        ), None

    result, _ = jax.lax.scan(
        corrector_step,
        (initial, conditions, jnp.zeros(num_samples), jnp.zeros(num_samples)),
        jnp.arange(sampling_steps),
    )
    return result[0]
