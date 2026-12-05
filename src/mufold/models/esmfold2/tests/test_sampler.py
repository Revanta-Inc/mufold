import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.geometry import augment_coordinates, rotations_from_normals, weighted_rigid_align
from mufold.models.esmfold2.model.sampler import (
    draw_sampler_noise,
    sample,
    sample_with_trajectory,
    sampler_schedule,
)
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.sampling import SamplerDraws, karras_schedule
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "sampler"
SIGMA_DATA = 16.0
SAMPLER_REL = 2e-5
GEOMETRY_TOL = {"atol": 3e-5, "rtol": 1e-5}

pytestmark = fx_.needs(AREA)


def stub_denoiser(inp):
    def denoiser(x_noisy, t_hat):
        sigma2 = SIGMA_DATA**2
        update = jnp.tanh(x_noisy / jnp.sqrt(t_hat * t_hat + sigma2) @ inp["stub_w1"]) @ inp["stub_w2"]
        update = update + inp["stub_atom_bias"]
        return sigma2 / (sigma2 + t_hat**2) * x_noisy + SIGMA_DATA * t_hat / jnp.sqrt(sigma2 + t_hat**2) * update

    return denoiser


def reference_draws(inp):
    return SamplerDraws(
        inp["init_noise"], inp["noise"], rotations_from_normals(inp["rotation_normals"]), inp["translations"]
    )


def _run_sampler(inp, schedule):
    draws = reference_draws(inp)
    x, trajectory = jax.vmap(lambda d: sample_with_trajectory(stub_denoiser(inp), schedule, d, inp["atom_mask"]))(draws)
    return {
        "x": x,
        "x_in": trajectory.x_in,
        "x_noisy": trajectory.x_noisy,
        "x_denoised": trajectory.x_denoised,
        "x_aligned": trajectory.x_aligned,
        "t_hat": jnp.asarray(schedule.t_hat),
    }


def run_sampler_published_14(fx, inp):
    return _run_sampler(inp, sampler_schedule(int(fx["in.num_steps"])))


def run_sampler_uncapped_5(fx, inp):
    schedule = sampler_schedule(
        int(fx["in.num_steps"]),
        max_inference_sigma=None,
        noise_scale=float(fx["in.noise_scale"]),
        step_scale=float(fx["in.step_scale"]),
    )
    return _run_sampler(inp, schedule)


def run_schedule(fx, inp):
    out = {f"karras_{n}": karras_schedule(n) for n in (1, 2, 14, 68, 200)}
    out |= {f"t_hat_{n}": np.asarray(sampler_schedule(n).t_hat) for n in (14, 200)}
    return out


def run_random_rotation(fx, inp):
    return rotations_from_normals(inp["q"])


def run_center_random_augmentation(fx, inp):
    rotation = rotations_from_normals(inp["q"])
    x = augment_coordinates(
        inp["x"],
        rotation,
        inp["translation"],
        mask=inp["atom_mask"],
        min_weight=1.0,
        precision=jax.lax.Precision.HIGHEST,
    )
    mask = inp["atom_mask"][:, None]
    mean = (inp["x"] * mask).sum(0) / jnp.maximum(mask.sum(), 1.0)
    return {"x": x, "second": (inp["second"] - mean) @ rotation + inp["translation"]}


def run_weighted_rigid_align(fx, inp):
    return weighted_rigid_align(
        inp["x"],
        inp["x_gt"],
        inp["w"],
        inp["mask"],
        stop_alignment_gradient=False,
        min_weight=1e-8,
        precision=jax.lax.Precision.HIGHEST,
    )


RUNNERS = {name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_matches_torch_reference(name):
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx))
    if name.startswith("sampler"):
        for key, ref in fx_.expected(fx).items():
            atol = SAMPLER_REL * max(float(np.abs(ref).max()), 1e-30)
            np.testing.assert_allclose(out[key], ref, rtol=0, atol=atol, err_msg=key)
    else:
        tol = {"atol": 0.0, "rtol": 1e-6} if name == "schedule" else GEOMETRY_TOL
        fx_.compare(out, fx, **tol)


def test_sampler_returns_the_final_x_not_the_denoised_estimate():
    fx = fx_.load_fixture(AREA, "sampler_published_14")
    inp = fx_.inputs(fx)
    schedule = sampler_schedule(int(fx["in.num_steps"]))
    assert float(np.abs(fx["out.x"] - fx["out.x_denoised"][:, -1]).max()) > 1e-3
    x = jax.vmap(lambda d: sample(stub_denoiser(inp), schedule, d, inp["atom_mask"]))(reference_draws(inp))
    assert float(np.abs(np.asarray(x) - fx["out.x"]).max()) <= SAMPLER_REL * float(np.abs(fx["out.x"]).max())


def test_oracle_denoiser_converges_to_the_target_up_to_a_rigid_motion():
    rng = np.random.default_rng(0)
    target = jnp.asarray(rng.standard_normal((30, 3)).astype(np.float32) * 5.0)
    mask = jnp.ones(30).at[-4:].set(0.0)
    schedule = sampler_schedule(14)
    draws = draw_sampler_noise(jax.random.key(0), schedule.num_steps, 30, num_samples=3)
    xs = jax.jit(jax.vmap(lambda d: sample(lambda x_noisy, t_hat: target, schedule, d, mask)))(draws)
    for x in xs:
        aligned = weighted_rigid_align(x, target, mask, mask)
        err = jnp.sqrt(jnp.sum((aligned - target) ** 2, axis=-1))[:-4]
        assert float(err.max()) < 0.1


def test_draw_sampler_noise_shapes_and_independent_streams():
    steps, atoms, samples = 4, 8, 2
    draw = jax.jit(draw_sampler_noise, static_argnums=(1, 2, 3))
    draws = draw(jax.random.key(0), steps, atoms, samples)
    assert draws.init_noise.shape == (samples, atoms, 3)
    assert draws.rotation.shape == (samples, steps, 3, 3)
    assert draws.translation.shape == (samples, steps, 3)
    assert draws.noise.shape == (samples, steps, atoms, 3)
    single = draw(jax.random.key(0), steps, atoms, None)
    assert single.noise.shape == (steps, atoms, 3)
    assert not np.allclose(np.asarray(draws.noise[0, 0, :, :3]), np.asarray(draws.init_noise[0]))
    assert float(jnp.abs(draws.noise[0] - draws.noise[1]).max()) > 0.1
