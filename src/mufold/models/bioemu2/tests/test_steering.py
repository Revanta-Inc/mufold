from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.potentials import Potential
from mufold.models.bioemu2.sampler import SamplerConfig, SamplerDraws, sample_structures, sampler_from_preset
from mufold.models.bioemu2.steering import grouped_softmax, systematic_resample


class Context(NamedTuple):
    coords_cond: jax.Array
    atom_mask: jax.Array
    layer_modulations: None = None


class ToyModel(eqx.Module):
    config: object = eqx.field(static=True)

    def __init__(self):
        self.config = replace(tiny_config(), sigma_min=0.01, sigma_max=0.5, sigma_data=1.0)

    def compute_static_context(self, features, trunk, **options):
        return Context(features["coords_cond"], features["atom_mask"])

    def denoise(self, context, trunk, coords, sigma, **options):
        return (0.4 * coords + 0.3 * context.coords_cond) / (1 + sigma**2)


class Quadratic(Potential):
    def __init__(self):
        super().__init__({"guidance_weight": 0.02, "guidance_interval": 2})

    def energy(self, coords, t):
        return jnp.sum(coords[:3] ** 2) * (0.5 + t) * 0.4

    def compute_parameters(self, t):
        return super().compute_parameters(t) | {"resampling_weight": 0.7 + 0.2 * t}


@pytest.fixture(scope="module")
def fixture():
    with np.load(Path(__file__).parent / "fixtures/propagation.npz") as data:
        return dict(data)


def _inputs(fixture):
    features = {
        "coords_cond": jnp.asarray(fixture["condition"]),
        "atom_mask": jnp.asarray(fixture["atom_mask"]),
        "template_coords": jnp.zeros((4, 3)),
    }
    draws = SamplerDraws(*(jnp.asarray(fixture[name]) for name in SamplerDraws._fields))
    return features, draws


@pytest.mark.parity
@pytest.mark.parametrize("case", ["gd", "fk", "fkc_guidance", "fkc_smc"])
def test_upstream_sampler_coordinates_and_resampling_weights(fixture, monkeypatch, case):
    from mufold.models.bioemu2 import steering

    recorded = []

    def identity(weights, group_size, *, key):
        del group_size, key
        jax.debug.callback(lambda values: recorded.append(np.asarray(values).copy()), weights, ordered=True)
        return jnp.arange(len(weights))

    monkeypatch.setattr(steering, "systematic_resample", identity)
    sampler = replace(
        sampler_from_preset("edm_fkc" if case.startswith("fkc") else "edm_fk" if case == "fk" else "edm_gd"),
        rho=3,
        sample_batch_size=2,
        cache_conditioning=False,
        resampling_group_size=2,
        num_gd_steps=3,
        gamma_min=0 if case.startswith("fkc") else 0.05,
        alignment_reverse_diff=case == "fk",
    )
    if case == "fk":
        sampler = replace(sampler, resampling_interval=2)
    if case == "fkc_smc":
        sampler = replace(sampler, resampling_interval=2, ess_threshold=None, weight_update="smc", reheat="gamma")
    features, draws = _inputs(fixture)
    result = eqx.filter_jit(
        lambda model, f, d: sample_structures(
            model,
            f,
            None,
            key=jax.random.key(7),
            num_samples=5,
            sampling_steps=5,
            sampler=sampler,
            draws=d,
            potentials=(Quadratic(),),
        )
    )(ToyModel(), features, draws)
    result.block_until_ready()
    jax.effects_barrier()
    np.testing.assert_allclose(result, fixture[f"expected.{case}"], atol=2e-5, rtol=2e-5)
    if recorded:
        np.testing.assert_allclose(np.stack(recorded), fixture[f"weights.{case}"], atol=3e-5, rtol=3e-5)
    else:
        assert fixture[f"weights.{case}"].shape == (0, 5)


def test_empty_guided_terms_reduce_bitwise_to_edm(fixture):
    features, draws = _inputs(fixture)
    model = ToyModel()

    def evaluate(algorithm):
        sampler = replace(sampler_from_preset(algorithm), rho=3, cache_conditioning=False)
        return eqx.filter_jit(
            lambda f, d: sample_structures(
                model, f, None, key=jax.random.key(1), num_samples=5, sampling_steps=5, sampler=sampler, draws=d
            )
        )(features, draws)

    np.testing.assert_array_equal(evaluate("edm_gd"), evaluate("edm"))
    np.testing.assert_array_equal(evaluate("edm_fk"), evaluate("edm"))


def test_grouped_weights_and_systematic_offspring_never_cross_groups():
    weights = grouped_softmax(jnp.asarray([-1000, 1000, 1000, -1000, 50], jnp.float32), 2)
    np.testing.assert_array_equal(weights, [0, 1, 1, 0, 1])
    indices = systematic_resample(weights, 2, key=jax.random.key(0))
    np.testing.assert_array_equal(indices, [1, 1, 2, 2, 4])
    weights = jnp.asarray([0.2, 0.3, 0.5], jnp.float32)
    indices = systematic_resample(weights, None, key=jax.random.key(1))
    counts = np.bincount(np.asarray(indices), minlength=3)
    assert np.all((counts == np.floor(3 * weights)) | (counts == np.ceil(3 * weights)))


@pytest.mark.parametrize(
    "options",
    [
        {"resampling_interval": 0},
        {"resampling_group_size": 1},
        {"num_gd_steps": None},
        {"num_gd_steps": True},
        {"algorithm": "edm_fkc"},
        {"algorithm": "edm_fkc", "ess_threshold": np.nan},
        {"algorithm": "edm_fkc", "ess_threshold": 0.9, "reheat": "gamma"},
        {"algorithm": "edm_fkc", "ess_threshold": 0.9, "step_scale": 1.5},
        {"algorithm": "edm_fkc", "ess_threshold": 0.9, "resampling_interval": 2},
        {"algorithm": "edm", "resampling_interval": 2},
    ],
)
def test_invalid_steering_settings_rejected(options):
    with pytest.raises(ValueError, match=r"must|needs|require|only"):
        SamplerConfig(**options)


def test_fkc_rejects_nonfinite_energy(fixture):
    class Nonfinite(Potential):
        def energy(self, coords, t):
            return jnp.sum(coords) * jnp.nan

    features, draws = _inputs(fixture)
    sampler = replace(
        sampler_from_preset("edm_fkc"), cache_conditioning=False, rho=3, weight_update="smc", resampling_group_size=2
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="Non-finite FKC"):
        eqx.filter_jit(
            lambda f: sample_structures(
                ToyModel(),
                f,
                None,
                key=jax.random.key(1),
                num_samples=5,
                sampling_steps=5,
                sampler=sampler,
                draws=draws,
                potentials=(Nonfinite(),),
            )
        )(features).block_until_ready()
