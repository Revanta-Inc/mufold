import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.alphafold3.sampler import (
    SamplerConfig,
    center_random_augmentation,
    corrector_noise,
    sample_diffusion,
    uniform_random_rotation,
)


@pytest.mark.parametrize("shape", [(), (3,), (2, 4)])
def test_rotations_are_in_so3(shape):
    r = uniform_random_rotation(jax.random.key(0), shape)
    assert r.shape == (*shape, 3, 3)
    eye = jnp.broadcast_to(jnp.eye(3), r.shape)
    np.testing.assert_allclose(r @ jnp.swapaxes(r, -1, -2), eye, atol=1e-5)
    np.testing.assert_allclose(jnp.linalg.det(r), jnp.ones(shape), atol=1e-5)


def test_rotations_cover_the_sphere():
    r = uniform_random_rotation(jax.random.key(1), (4096,))
    directions = r @ jnp.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(directions.mean(axis=0), 0.0, atol=0.05)
    second = jnp.einsum("ni,nj->ij", directions, directions) / directions.shape[0]
    np.testing.assert_allclose(second, jnp.eye(3) / 3, atol=0.05)


def test_augmentation_centers_and_independently_moves_each_sample():
    coords = jnp.broadcast_to(jax.random.normal(jax.random.key(4), (8, 3)) + 100.0, (4, 8, 3))
    centered = center_random_augmentation(jax.random.key(3), coords, center_only=True)
    np.testing.assert_allclose(centered.mean(axis=-2), 0.0, atol=1e-4)
    moved = center_random_augmentation(jax.random.key(5), coords)

    def distances(x):
        return jnp.linalg.norm(x[..., :, None, :] - x[..., None, :, :], axis=-1)

    np.testing.assert_allclose(distances(moved), distances(coords), atol=1e-4)
    assert not jnp.allclose(moved[0], moved[1], atol=1e-3)


def test_masked_centering_ignores_masked_atoms():
    coords = jnp.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [1e4, 0.0, 0.0]])
    mask = jnp.array([1.0, 1.0, 0.0])
    centered = center_random_augmentation(jax.random.key(8), coords, mask=mask, center_only=True)
    np.testing.assert_allclose(centered[:2, 0], jnp.array([-5.0, 5.0]), atol=1e-4)
    np.testing.assert_allclose(centered[2], 0.0, atol=0)


def constant_denoiser(target):
    def denoise(x_noisy, noise_level):
        assert noise_level.shape == (1,)
        return jnp.broadcast_to(target, x_noisy.shape)

    return denoise


def test_final_step_lands_exactly_on_the_denoiser_output():
    n_sample, n_atom = 2, 5
    target = jax.random.normal(jax.random.key(9), (n_sample, n_atom, 3))
    config = SamplerConfig(num_steps=4, step_scale=1.0)
    out = sample_diffusion(constant_denoiser(target), jax.random.key(10), (n_sample, n_atom, 3), config=config)
    np.testing.assert_allclose(out, target, atol=1e-4)


def test_sampler_shape_and_determinism():
    shape = (3, 7, 3)
    config = SamplerConfig(num_steps=3)
    denoise = constant_denoiser(jnp.zeros(shape))
    run = jax.jit(lambda key: sample_diffusion(denoise, key, shape, config=config))
    first, again, other = (run(jax.random.key(k)) for k in (11, 11, 12))

    assert first.shape == shape
    assert jnp.isfinite(first).all()
    np.testing.assert_array_equal(first, again)
    assert not jnp.allclose(first, other)


@pytest.mark.parametrize(
    ("sigma_next", "expected_level", "expected_noise"),
    [(5.0, 18.0, np.sqrt(224.0)), (0.5, 10.0, 0.0), (0.0, 10.0, 0.0)],
)
def test_corrector_boosts_noise_only_above_gamma_min(sigma_next, expected_level, expected_noise):
    level, noise = corrector_noise(jnp.float32(10.0), jnp.float32(sigma_next), gamma_0=0.8, gamma_min=1.0)
    np.testing.assert_allclose(level, expected_level, rtol=1e-6)
    np.testing.assert_allclose(noise, expected_noise, rtol=1e-5)


def test_scan_traces_the_denoiser_once():
    traces = 0

    def counting_denoise(x_noisy, noise_level):
        nonlocal traces
        traces += 1
        return jnp.zeros_like(x_noisy)

    jax.eval_shape(
        lambda: sample_diffusion(counting_denoise, jax.random.key(15), (1, 4, 3), config=SamplerConfig(num_steps=200))
    )
    assert traces == 1, f"denoiser traced {traces} times; the scan is unrolling"
