import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.geometry import augment_coordinates
from mufold.models.esmfold2.config import esmfold2_0, esmfold2_experimental_critic
from mufold.models.esmfold2.model.sampler import sampler_schedule
from mufold.nn.alphafold3.sampler import SamplerConfig, sample_diffusion
from mufold.sampling import StepDraws, edm_schedule, integrate, karras_schedule


@pytest.mark.parametrize(("noise_first", "expected"), [(False, np.sqrt(3) / 4), (True, 0.0)])
def test_integration_preserves_augmentation_timing(noise_first, expected):
    schedule = edm_schedule(
        np.array([1.0, 0.5], dtype=np.float32), gamma_0=1.0, gamma_min=0.0, noise_scale=1.0, step_scale=1.0
    )
    (out, _), _ = integrate(
        lambda x, sigma: jnp.zeros_like(x),
        jnp.zeros((1, 3)),
        schedule,
        StepDraws(jnp.ones((1, 1, 3)), jnp.eye(3)[None], jnp.zeros((1, 3))),
        augment=lambda x, state, drawn: (augment_coordinates(x, drawn.rotation, drawn.translation), state),
        noise_first=noise_first,
    )
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_churn_uses_the_next_sigma():
    schedule = edm_schedule(np.array([10.0, 2.0, 0.5, 0.0], dtype=np.float32))
    np.testing.assert_allclose(schedule.gamma, [0.8, 0.0, 0.0])
    np.testing.assert_allclose(schedule.t_hat, [18.0, 2.0, 0.5])
    np.testing.assert_array_equal(schedule.noise_std[1:], 0.0)
    np.testing.assert_array_equal(schedule.noise_var[1:], 0.0)


def _sample_with_perfect_denoiser(num_steps: int, step_scale: float) -> float:
    config = SamplerConfig(num_steps=num_steps, step_scale=step_scale)
    run = jax.jit(lambda key: sample_diffusion(lambda x, _: jnp.zeros_like(x), key, (1, 4000, 3), config=config)[0])
    coords = np.asarray(run(jax.random.key(0)))
    return float((coords - coords.mean(0)).std())


@pytest.mark.parametrize("num_steps", [8, 10, 12, 14])
def test_too_few_steps_warn_with_the_noise_they_leave(num_steps):
    with pytest.warns(UserWarning, match="too few sampling steps for step_scale=1.5") as caught:
        left = _sample_with_perfect_denoiser(num_steps, 1.5)
    (reported,) = re.findall(r"about (\S+) Å", str(caught[0].message))
    assert left == pytest.approx(float(reported), rel=0.1)


def test_enough_steps_unit_step_scale_and_shipped_presets_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _sample_with_perfect_denoiser(16, 1.5) < 0.02
        assert _sample_with_perfect_denoiser(4, 1.0) < 0.02
        edm_schedule(karras_schedule(16, sigma_min=1e-4))
        for preset in (esmfold2_0(), esmfold2_experimental_critic("biohub/ESMC-300M", 960, 30)):
            head = preset.structure_head
            sampler_schedule(
                head.inference_num_steps,
                rho=head.inference_p,
                gamma_0=head.gamma_0,
                gamma_min=head.gamma_min,
                noise_scale=head.noise_scale,
                step_scale=head.step_scale,
            )
