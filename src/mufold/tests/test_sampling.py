import jax.numpy as jnp
import numpy as np
import pytest

from mufold.geometry import augment_coordinates
from mufold.sampling import StepDraws, edm_schedule, integrate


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
