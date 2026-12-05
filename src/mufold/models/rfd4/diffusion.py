import math
from collections.abc import Mapping
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from mufold.models.rfd4.config import ModalitySampler, SamplerConfig


class SpatialState(NamedTuple):
    clean_latents: Array
    ca_noise: Array
    latent_noise: Array


class FlowState(NamedTuple):
    """Only per-particle values; both flow modalities use nanometers internally."""

    bb_ca: Array
    local_latents: Array
    sequence_logits: Array
    insertion_logits: Array
    spatial: SpatialState | None
    feature_key: Array


def schedule(cfg: ModalitySampler, sampler: SamplerConfig) -> np.ndarray:
    steps = sampler.num_steps
    indices = np.arange(steps + 1)
    if sampler.tail_steps:
        base = steps - (sampler.tail_step_multiplier - 1) * sampler.tail_steps
        steps = base * sampler.tail_step_multiplier
        tail = (base - sampler.tail_steps) * sampler.tail_step_multiplier
        indices = np.r_[np.arange(0, tail, sampler.tail_step_multiplier), np.arange(tail, steps + 1)]
    eps = 1e-3 if cfg.sampling_mode == "vf_tsr" else 0.0
    if cfg.schedule == "uniform":
        times = np.linspace(eps, 1, steps + 1, dtype=np.float32)
    elif cfg.schedule == "power":
        times = np.linspace(eps ** (1 / cfg.power), 1, steps + 1, dtype=np.float32) ** np.float32(cfg.power)
    else:
        # Use epsilon as the log-space schedule endpoint.
        times = 1 - np.logspace(-cfg.power, eps, steps + 1, dtype=np.float32)[::-1]
        times -= times.min() - eps
        times /= times.max()
    return times[indices].copy()


def tsr_ratio(t: Array, cfg: ModalitySampler, *, tsr_k: Array | None = None, tsr_sigma: Array | None = None) -> Array:
    k = cfg.tsr_k if tsr_k is None else tsr_k
    sigma = cfg.tsr_sigma if tsr_sigma is None else tsr_sigma
    snr = t**2 / (1 - t) ** 2
    return (snr * sigma**2 + 1) / (snr * sigma**2 / k + 1)


def noise_schedule(
    t: Array, cfg: ModalitySampler, *, tsr_k: Array | None = None, tsr_sigma: Array | None = None
) -> Array:
    t = jnp.clip(t, 0, 1 - 1e-5)
    if cfg.gt_mode == "ode":
        return jnp.zeros_like(t)
    if cfg.gt_mode == "1/t":
        g = 1 / (t + 1e-2)
    elif cfg.gt_mode == "1-t/t":
        g = (1 - t) / (t + 1e-2)
    else:
        angle = (1 - t) * math.pi / 2
        g = math.pi / 2 * jnp.sin(angle) / (jnp.cos(angle) + 1e-2)
    return g / tsr_ratio(t, cfg, tsr_k=tsr_k, tsr_sigma=tsr_sigma) ** 2 if cfg.sampling_mode == "vf_tsr" else g


def center(x: Array, mask: Array) -> Array:
    mean = (x * mask[:, None]).sum(0) / jnp.maximum(mask.sum(), 1)
    return (x - mean) * mask[:, None]


def ca_noise(
    noise: Array,
    offsets: Array,
    features: Mapping[str, Array],
    molecule_ids: Array,
    *,
    zero_com: bool,
) -> Array:
    mask = features["padding_mask"] & ~features["is_in_context_conditioning"]
    noise = noise * mask[:, None]
    if zero_com:
        noise = center(noise, mask)
    assignments = features["molecule_iid"][:, None] == molecule_ids[None, :]
    offset = assignments.astype(noise.dtype) @ offsets
    return noise + offset * (mask & ~features["coord_cond_mask"])[:, None]


def forward_marginal(target: Array, noise: Array, t: Array, mask: Array) -> Array:
    """Interpolate clean CA coordinates or latents with explicit, masked noise."""
    clean = jnp.where(mask[:, None], target, 0)
    base = jnp.where(mask[:, None], noise, 0)
    return (1 - t) * base + t * clean


def simulation_step(
    x: Array,
    v: Array,
    t: Array,
    dt: Array,
    gt: Array,
    mask: Array,
    noise: Array,
    cfg: ModalitySampler,
    *,
    tsr_k: Array | None = None,
    tsr_sigma: Array | None = None,
) -> Array:
    if cfg.sampling_mode == "vf":
        delta = v * dt
    else:
        score = (t * v - x) / (1 - t)
        if cfg.sampling_mode == "sc":
            scaled_v = (x + (1 - t) * score * 1.5) / jnp.maximum(t, 1e-10)
            delta = jnp.where(
                t > cfg.t_lim_ode,
                scaled_v * dt,
                (v + gt * score) * dt + jnp.sqrt(2 * gt * cfg.sc_scale_noise * dt) * noise,
            )
        else:
            scaled_score = score * tsr_ratio(t, cfg, tsr_k=tsr_k, tsr_sigma=tsr_sigma)
            scaled_v = (x + (1 - t) * scaled_score) / jnp.maximum(t, 1e-10)
            stochastic = (t <= cfg.t_lim_ode) & (t >= cfg.t_lim_ode_below)
            delta = scaled_v * dt + jnp.where(
                stochastic, gt * scaled_score * dt + jnp.sqrt(2 * gt * cfg.sc_scale_noise * dt) * noise, 0
            )
            delta = jnp.where(t == 0, jnp.zeros_like(delta), delta)
    out = (x + delta) * mask[:, None]
    return center(out, mask) if cfg.center_every_step else out
