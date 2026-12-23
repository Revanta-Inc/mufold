from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from mufold.models.simplefold2.config import SamplerConfig
from mufold.models.simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
from mufold.progress import emit_step
from mufold.sampling import atom_noise, warn_undersampled

__all__ = [
    "SamplerConfig",
    "center_coords",
    "karras_sigmas",
    "sample_structure",
    "sample_with_noise",
]


def center_coords(atom_coords: Float[Array, "b n 3"], atom_mask: Bool[Array, "b n"]) -> Float[Array, "b n 3"]:
    """Subtract the masked centroid along axis 1."""
    m = atom_mask[..., None].astype(jnp.float32)
    mean = jnp.sum(atom_coords.astype(jnp.float32) * m, axis=1, keepdims=True) / jnp.maximum(
        jnp.sum(m, axis=1, keepdims=True), 1.0
    )
    return (atom_coords.astype(jnp.float32) - mean).astype(atom_coords.dtype)


def karras_sigmas(
    num_timesteps: int,
    s_max: float = 160.0,
    s_min: float = 4e-4,
    rho: float = 7.0,
) -> np.ndarray:
    """AF3 Karras EDM noise ladder in units of ``sigma_data``, computed in float64."""
    i = np.arange(num_timesteps + 1, dtype=np.float64) / float(num_timesteps)
    sigma = (s_max ** (1.0 / rho) + i * (s_min ** (1.0 / rho) - s_max ** (1.0 / rho))) ** rho
    sigma[-1] = 0.0
    return sigma.astype(np.float32)


def sample_with_noise(
    model: BioMoleculeFlowTransformer,
    encoding_latent: Float[Array, "1 m c"],
    res_feat: Float[Array, "1 m 37"],
    feats: Mapping[str, Array],
    init_noise: Float[Array, "1 n 3"],
    step_noises: Float[Array, "steps 1 n 3"],
    *,
    sampler: SamplerConfig,
    token_mask: Bool[Array, "1 m"] | None = None,
    atom_mask: Bool[Array, "1 n"] | None = None,
    remat: bool = False,
) -> Float[Array, "1 n 3"]:
    """Run the Karras/EDM flow sampler with explicit initial and per-step noise tensors."""
    sigmas = karras_sigmas(sampler.num_steps, sampler.s_max, sampler.s_min, sampler.rho)
    warn_undersampled(
        sigmas * sampler.sigma_data,
        gamma_0=sampler.gamma_0,
        gamma_min=sampler.gamma_min,
        noise_scale=sampler.noise_scale,
        step_scale=sampler.step_scale,
    )
    gamma_min_r = sampler.gamma_min / sampler.sigma_data
    self_cond = sampler.use_self_cond and model.config.use_self_conditioning
    mask = jnp.ones(init_noise.shape[:2], dtype=jnp.bool_) if atom_mask is None else atom_mask

    x0 = sigmas[0] * init_noise.astype(jnp.float32)
    step_cache = model.precompute_step_cache(feats, res_feat)

    def body(
        carry: tuple[Array, Array, Array],
        step_in: tuple[Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array], None]:
        x, sc_pos, use_sc = carry
        step_idx, s_last, s_next, eps = step_in
        if sampler.center_of_mass:
            x = center_coords(x, mask)

        gamma = jnp.where(s_next > gamma_min_r, sampler.gamma_0, 0.0)
        s_hat = s_last * (1.0 + gamma)
        x_noisy = x + sampler.noise_scale * jnp.sqrt(jnp.maximum(s_hat * s_hat - s_last * s_last, 0.0)) * eps.astype(
            jnp.float32
        )

        t = 1.0 / (1.0 + s_hat)
        y = t * x_noisy
        v, _ = model.denoise_step(
            y,
            jnp.broadcast_to(t, (x.shape[0],)),
            feats,
            encoding_latent,
            res_feat,
            self_cond_pos=sc_pos if self_cond else None,
            use_self_cond_mask=use_sc,
            token_mask=token_mask,
            atom_mask=atom_mask,
            step_cache=step_cache,
            remat=remat,
        )
        x_denoised = y + (1.0 - t) * v.astype(jnp.float32)
        x_next = x_noisy + sampler.step_scale * (s_next - s_hat) * ((x_noisy - x_denoised) / s_hat)

        if self_cond:
            t_next = 1.0 / (1.0 + s_next)
            in_window = t_next >= sampler.self_cond_t_min
            if sampler.self_cond_t_max is not None:
                in_window = in_window & (t_next <= sampler.self_cond_t_max)
            sc_next = center_coords(x_denoised, mask)
        else:
            in_window, sc_next = jnp.asarray(False), sc_pos

        emit_step("diffusion", step_idx, sampler.num_steps, x_next)
        return (x_next, sc_next, in_window), None

    (x_final, _, _), _ = jax.lax.scan(
        jax.checkpoint(body) if remat else body,
        (x0, jnp.zeros_like(x0), jnp.asarray(False)),
        (jnp.arange(sampler.num_steps), jnp.asarray(sigmas[:-1]), jnp.asarray(sigmas[1:]), step_noises),
    )
    return x_final


def sample_structure(
    model: BioMoleculeFlowTransformer,
    encoding_latent: Float[Array, "1 m c"],
    res_feat: Float[Array, "1 m 37"],
    feats: Mapping[str, Array],
    *,
    key: PRNGKeyArray,
    sampler: SamplerConfig,
    scale: float = 16.0,
    token_mask: Bool[Array, "1 m"] | None = None,
    atom_mask: Bool[Array, "1 n"] | None = None,
    remat: bool = False,
) -> Float[Array, "n 3"]:
    """Sample one all-atom structure in Angstroms (centered), with padding-invariant noise draws."""
    n_atoms = feats["ref_pos"].shape[1]
    keys = jax.random.split(key, 1 + sampler.num_steps)
    init_noise = atom_noise(keys[0], (1, n_atoms, 3), jnp.float32)
    step_noises = jax.vmap(lambda k: atom_noise(k, (1, n_atoms, 3), jnp.float32))(keys[1:])
    x = sample_with_noise(
        model,
        encoding_latent,
        res_feat,
        feats,
        init_noise,
        step_noises,
        sampler=sampler,
        token_mask=token_mask,
        atom_mask=atom_mask,
        remat=remat,
    )
    mask = jnp.ones((1, n_atoms), dtype=jnp.bool_) if atom_mask is None else atom_mask
    return (center_coords(x, mask) * jnp.asarray(scale, dtype=jnp.float32))[0]
