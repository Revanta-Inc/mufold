import dataclasses
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.boltz2.config import DiffusionConfig, SteeringConfig
from mufold.models.boltz2.model.diffusion import AtomDiffusion, ScoreContext
from mufold.models.boltz2.potentials.steering import (
    Steering,
    SteeringState,
    build_steering,
    fk_draw,
    fk_logits,
    resampling_energy,
)
from mufold.models.boltz2.sampler import sample
from mufold.models.boltz2.tests._fixtures import load_fixture
from mufold.sampling import SamplerDraws, StepInfo
from mufold.tests._fixtures import highest_precision as highest_precision

pytestmark = pytest.mark.parity

CFG = DiffusionConfig()
STEPS, SAMPLES, PARTICLES = 8, 2, 3
CONFIG = SteeringConfig(
    fk_steering=True,
    num_particles=PARTICLES,
    fk_lambda=0.5,
    fk_resampling_interval=3,
    physical_guidance_update=True,
    contact_guidance_update=True,
    num_gd_steps=20,
)


@pytest.fixture(scope="module")
def fx() -> dict[str, np.ndarray]:
    return load_fixture("potentials", "sample")


def _features(fx: dict) -> dict[str, np.ndarray]:
    return {k.removeprefix("feat."): v for k, v in fx.items() if k.startswith("feat.")}


class _DummyDiffusion:
    def __init__(self, fx: dict) -> None:
        self.target, self.w1, self.w2 = (jnp.asarray(fx[k]) for k in ("target", "w1", "w2"))

    def denoise(self, ctx: Any, noisy: jax.Array, t_hat: jax.Array) -> jax.Array:
        sigma, sd = t_hat[0], CFG.sigma_data
        r_noisy = noisy / jnp.sqrt(sigma**2 + sd**2)
        times = jnp.log(jnp.maximum(sigma / sd, 1e-20)) * 0.25
        s = 16.0 * jnp.exp(4.0 * times)
        inner_skip = 256.0 / (s**2 + 256.0)
        inner_out = s * 16.0 / jnp.sqrt(256.0 + s**2)
        wiggle = 0.5 * jnp.tanh(r_noisy @ self.w1) @ self.w2
        r_update = ((1 - inner_skip) * self.target + wiggle) / inner_out
        c_skip = sd**2 / (sigma**2 + sd**2)
        c_out = sigma * sd / jnp.sqrt(sd**2 + sigma**2)
        return c_skip * noisy + c_out * r_update


class _Recording:
    def __init__(self, inner: Steering) -> None:
        self.inner = inner
        self.state: Any = None
        self.coords: Any = None

    def init(self, n_samples: int, n_atoms: int) -> tuple:
        weights = jnp.zeros((STEPS, n_samples // PARTICLES, PARTICLES))
        noisy = jnp.zeros((STEPS, n_samples, n_atoms, 3))
        return self.inner.init(n_samples, n_atoms), weights, noisy

    def augment(self, state: tuple, rot: jax.Array) -> tuple:
        return self.inner.augment(state[0], rot), *state[1:]

    def guide(self, state: tuple, info: StepInfo, noisy: jax.Array, denoised: jax.Array) -> tuple:
        inner, weights, inputs = state
        assert isinstance(inner, SteeringState)
        assert inner.fk_energy is not None
        energy = resampling_energy(self.inner, denoised, info.step)
        noise_var = info.schedule.noise_var
        logits = fk_logits(self.inner, energy, inner.fk_energy, info.eps, inner.scaled_update, noise_var)
        weights = weights.at[info.step].set(jax.nn.softmax(logits, axis=-1))
        inputs = inputs.at[info.step].set(noisy)
        noisy, denoised, inner = self.inner.guide(inner, info, noisy, denoised)
        return noisy, denoised, (inner, weights, inputs)

    def finish(self, state: tuple, coords: jax.Array) -> jax.Array:
        self.state, self.coords = state, coords
        return self.inner.finish(state[0], coords)


def _sample(fx: dict, steering: Any, n_samples: int, *, replay: bool = True, key: int = 0):
    mask = jnp.asarray(_features(fx)["atom_pad_mask"])
    ctx = SimpleNamespace(n_atoms=mask.shape[0], index=SimpleNamespace(atom_pad_mask=mask))
    draws = None
    if replay:
        draws = SamplerDraws(
            jnp.asarray(fx["init_noise"]),
            jnp.asarray(fx["eps"]).swapaxes(0, 1),
            jnp.asarray(fx["rot"]).swapaxes(0, 1),
            jnp.asarray(fx["trans"]).squeeze(-2).swapaxes(0, 1),
        )
        draws = jax.tree.map(lambda x: x[:n_samples], draws)
    return sample(
        cast(AtomDiffusion, _DummyDiffusion(fx)),
        cast(ScoreContext, ctx),
        CFG,
        num_samples=n_samples,
        num_steps=STEPS,
        key=jax.random.key(key),
        draws=draws,
        steering=steering,
    )


@pytest.fixture(scope="module")
def recorded(fx) -> tuple[_Recording, jax.Array]:
    steering = build_steering(_features(fx), CONFIG, STEPS, reference_gradients=True)
    steering = dataclasses.replace(steering, replay_draws=jnp.asarray(fx["draws"]))
    recording = _Recording(steering)
    return recording, _sample(fx, recording, SAMPLES * PARTICLES)


def test_steered_sample_matches_reference(fx, recorded):
    recording, coords = recorded
    assert coords.shape == fx["coords"].shape == (SAMPLES, 48, 3)
    np.testing.assert_allclose(coords, fx["coords"], atol=5e-3)
    _, weights, inputs = recording.state
    for step in range(2):
        scale = np.abs(fx["noisy"][step]).max()
        np.testing.assert_allclose(inputs[step], fx["noisy"][step], atol=2e-6 * scale)
    for step in fx["fk_steps"]:
        np.testing.assert_allclose(weights[step], fx["weights"][step], atol=1e-4)


def test_fk_steps_and_final_selection(fx, recorded):
    np.testing.assert_array_equal(fx["fk_steps"], [0, 3, 7])
    last = np.asarray(recorded[0].coords).reshape(SAMPLES, PARTICLES, 48, 3)
    np.testing.assert_array_equal(last, np.broadcast_to(last[:, :1], last.shape))


def test_steered_sample_with_random_draws(fx):
    steering = build_steering(_features(fx), CONFIG, STEPS)
    n = SAMPLES * steering.particles_per_sample
    a, b = (_sample(fx, steering, n, replay=False, key=k) for k in (1, 2))
    assert a.shape == (SAMPLES, 48, 3)
    assert np.isfinite(a).all()
    assert np.isfinite(b).all()
    assert not np.allclose(a, b)


def test_disabled_steering_is_bit_identical_to_none(fx):
    off = SteeringConfig(fk_steering=False, physical_guidance_update=False, contact_guidance_update=False)
    steering = build_steering(_features(fx), off, STEPS)
    assert steering.potentials == ()
    assert not steering.guidance
    assert not steering.fk_steering
    np.testing.assert_array_equal(_sample(fx, steering, SAMPLES), _sample(fx, None, SAMPLES))


def test_steering_checks_the_sampler_setup(fx):
    steering = build_steering(_features(fx), CONFIG, STEPS + 1)
    with pytest.raises(ValueError, match="built for 9 steps"):
        _sample(fx, steering, SAMPLES * PARTICLES)
    with pytest.raises(ValueError, match="multiple of 3"):
        build_steering(_features(fx), CONFIG, STEPS).init(4, 48)


def test_fk_draw_distribution():
    logits = jnp.log(jnp.asarray([[0.7, 0.2, 0.1], [0.05, 0.05, 0.9]]))
    keys = jax.random.split(jax.random.key(0), 4000)
    draws = np.asarray(jax.vmap(lambda k: fk_draw(k, logits, False))(keys))
    for g in range(2):
        freq = np.bincount(draws[:, g].ravel(), minlength=3) / draws[:, g].size
        np.testing.assert_allclose(freq, np.exp(logits[g]), atol=0.02)
    last = np.asarray(fk_draw(jax.random.key(3), logits, True))
    np.testing.assert_array_equal(last, np.broadcast_to(last[:, :1], last.shape))
