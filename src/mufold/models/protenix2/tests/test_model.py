from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.protenix2.inputs import model_inputs
from mufold.models.protenix2.model.protenix import Protenix, TrunkDraws
from mufold.models.protenix2.tests._fixtures import FIXTURES
from mufold.models.protenix2.tests._tiny import TINY as TWO_CYCLES
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.sampling import SamplerDraws
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._fixtures import load

KERNELS = {"trimul_kernel": "xla", "triattn_kernel": "xla"}

pytestmark = FIXTURES.needs("model")

TINY = TWO_CYCLES.evolve(n_cycle=3)
TOLERANCE = 2e-4


def features(fx: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k.removeprefix("feat."): v for k, v in fx.items() if k.startswith("feat.")}


def trunk_draws(fx: dict[str, np.ndarray]) -> TrunkDraws:
    dropout = fx.get("draw.dropout")
    return TrunkDraws(
        msa_rows=jnp.asarray(fx["draw.msa_rows"]),
        mc_dropout=jnp.asarray(dropout is not None),
        dropout_mask=None if dropout is None else jnp.asarray(dropout),
    )


def sampler_draws(fx: dict[str, np.ndarray]) -> SamplerDraws:
    return SamplerDraws(
        jnp.asarray(fx["draw.init"]),
        jnp.asarray(fx["draw.noise"]).swapaxes(0, 1),
        jnp.asarray(fx["draw.rotation"]).swapaxes(-1, -2).swapaxes(0, 1),
        jnp.asarray(fx["draw.translation"]).swapaxes(0, 1),
    )


def run(model: Protenix, fx: dict[str, np.ndarray], n_cycle: int) -> dict[str, Any]:
    batch = model_inputs(features(fx))
    trunk = eqx.filter_jit(lambda m, b: m.embed_trunk(b, trunk_draws(fx), n_cycle=n_cycle, **KERNELS))(model, batch)
    n_sample = fx["out.coords"].shape[0]
    n_step = fx["out.schedule"].shape[0] - 1
    config = SamplerConfig(num_steps=n_step, num_samples=n_sample)
    coords = eqx.filter_jit(
        lambda m, b, t: m.sample_coordinates(b, t, key=jax.random.key(0), config=config, draws=sampler_draws(fx))
    )(model, batch, trunk)
    confidence = eqx.filter_jit(lambda m, b, t, x: m.confidence(b, t, x, **KERNELS))(model, batch, trunk, coords)
    return {
        "s_inputs": trunk.s_inputs,
        "s": trunk.s,
        "z": trunk.z,
        "coords": coords,
        "distogram": model.distogram(trunk),
        "plddt": confidence.plddt,
        "pae": confidence.pae,
        "pde": confidence.pde,
        "resolved": confidence.resolved,
    }


def check(got: dict[str, Any], fx: dict[str, np.ndarray], tolerance: float) -> dict[str, float]:
    worst = {}
    for key, value in got.items():
        ref = fx[f"out.{key}"]
        scale = float(np.abs(ref).max())
        worst[key] = float(np.abs(np.asarray(value) - ref).max()) / scale
    bad = {k: v for k, v in worst.items() if v > tolerance}
    assert not bad, f"relative deviations above {tolerance}: {bad} (all: {worst})"
    return worst


@pytest.mark.parametrize("name", ["tiny", "tiny_dropout"])
def test_tiny_model_matches_the_reference(name: str) -> None:
    fx = FIXTURES.load_fixture("model", name)
    model = load(Protenix(TINY, key=jax.random.key(0)), fx)
    check(run(model, fx, TINY.n_cycle), fx, TOLERANCE)
