import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.models.genie3.config import DiffusionConfig, SamplerConfig

__all__ = ["Schedule", "cosine_beta_schedule", "ddim_advance", "ddim_step", "ddim_table", "reconstruct", "sample"]


def cosine_beta_schedule(n_timestep: int) -> np.ndarray:
    """`n_timestep + 1` betas, one-indexed."""
    steps = n_timestep + 1
    x = np.linspace(0, n_timestep, steps, dtype=np.float64)
    alphas_cumprod = np.cos((x / steps) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.concatenate([np.zeros(1), np.clip(betas, 0, 0.999)])


class Schedule:
    """Precomputed diffusion coefficients, indexed by one-based timestep."""

    def __init__(self, cfg: DiffusionConfig) -> None:
        if cfg.schedule != "cosine":
            raise ValueError(f"unknown schedule {cfg.schedule!r}")
        self.n_timestep = cfg.n_timestep
        betas = cosine_beta_schedule(cfg.n_timestep)
        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas)
        self.one_minus_alphas_cumprod = 1.0 - self.alphas_cumprod
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(self.one_minus_alphas_cumprod)


type Denoise = Callable[[Float[Array, "n 3"], Float[Array, ""]], Float[Array, "n 3"]]


def ddim_table(cfg: SamplerConfig, *, steps: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-step DDIM coefficients, stacked in sampling order."""
    schedule = Schedule(cfg.diffusion)
    n_timestep = schedule.n_timestep
    if steps is None:
        step_size = n_timestep // cfg.n_sample_step
        steps = np.arange(1, n_timestep + 1, step_size)[::-1]
    else:
        steps = np.asarray(steps)
        if (
            steps.ndim != 1
            or steps.size == 0
            or not np.issubdtype(steps.dtype, np.integer)
            or np.any(steps < 1)
            or np.any(steps > n_timestep)
            or np.any(steps[:-1] <= steps[1:])
        ):
            raise ValueError("steps must be strictly decreasing integer diffusion timesteps in [1,n_timestep]")
        steps = steps.astype(np.int64, copy=False)
    prev = np.concatenate([steps[1:], [0]])

    final = prev <= 0
    safe_prev = np.where(final, 1, prev)
    sigma = cfg.eta * np.sqrt(
        (schedule.one_minus_alphas_cumprod[safe_prev] / schedule.one_minus_alphas_cumprod[steps])
        * (1.0 - schedule.alphas_cumprod[steps] / schedule.alphas_cumprod[safe_prev])
    )
    return {
        "t": steps.astype(np.float32) / n_timestep,
        "sqrt_one_minus_acp_s": schedule.sqrt_one_minus_alphas_cumprod[steps],
        "sqrt_acp_s": schedule.sqrt_alphas_cumprod[steps],
        "sqrt_acp_t": schedule.sqrt_alphas_cumprod[safe_prev],
        "sigma": sigma,
        "direction": np.sqrt(np.maximum(1 - schedule.alphas_cumprod[safe_prev] - sigma**2, 0.0)),
        "final": final.astype(np.float32),
    }


def reconstruct(
    denoise: Denoise, xl: Float[Array, "n 3"], c: dict[str, Array], atom_mask: Float[Array, " n"]
) -> tuple[Float[Array, "n 3"], Float[Array, "n 3"]]:
    zs_out = xl - denoise(xl, c["t"])
    xs_out = ((xl - c["sqrt_one_minus_acp_s"] * zs_out) / c["sqrt_acp_s"]) * atom_mask[:, None]
    return zs_out, xs_out


def ddim_step(
    denoise: Denoise,
    xl: Float[Array, "n 3"],
    c: dict[str, Array],
    key: PRNGKeyArray,
    atom_mask: Float[Array, " n"],
    cfg: SamplerConfig,
) -> Float[Array, "n 3"]:
    zs_out, xs_out = reconstruct(denoise, xl, c, atom_mask)
    noise = jax.random.normal(key, xl.shape)
    nxt = (
        c["sqrt_acp_t"] * xs_out + cfg.direction_scale * c["direction"] * zs_out + cfg.noise_scale * c["sigma"] * noise
    )
    # The last step returns the reconstruction itself, with no noise added.
    return jnp.where(c["final"] > 0, xs_out, nxt)


def sample(
    denoise: Denoise,
    atom_mask: Float[Array, " n"],
    cfg: SamplerConfig,
    *,
    key: PRNGKeyArray,
) -> Float[Array, "n 3"]:
    xs = {k: jnp.asarray(v, jnp.float32) for k, v in ddim_table(cfg).items()}
    init_key, loop_key = jax.random.split(key)
    xl = jax.random.normal(init_key, (atom_mask.shape[0], 3))
    return ddim_advance(denoise, xl, xs, atom_mask, cfg, key=loop_key)


def ddim_advance(
    denoise: Denoise,
    state: Float[Array, "n 3"],
    table: dict[str, Array],
    atom_mask: Float[Array, " n"],
    cfg: SamplerConfig,
    *,
    key: PRNGKeyArray,
    start: int | Int[Array, ""] = 0,
    stop: int | Int[Array, ""] | None = None,
) -> Float[Array, "n 3"]:
    """Shared full or partial rollout; row `i` always uses `split(key, len(table['t']))[i]`."""
    stop = len(table["t"]) if stop is None else stop
    keys = jax.random.split(key, len(table["t"]))

    def step(i: int | Array, xl: Array) -> Array:
        return ddim_step(denoise, xl, {name: column[i] for name, column in table.items()}, keys[i], atom_mask, cfg)

    return jax.lax.fori_loop(start, stop, step, state)
