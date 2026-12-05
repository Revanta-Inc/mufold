import dataclasses
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.promera.config import promera_2606
from mufold.models.promera.data.features import to_model_dtypes
from mufold.models.promera.model import PromeraModel
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

WEIGHTS = repo_path("promera", "promera.safetensors.index.json")
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "promera" / "ubiquitin.npz"
REL_TOL = 5e-5

pytestmark = [
    pytest.mark.skipif(not exists(WEIGHTS), reason="promera weights not converted"),
    pytest.mark.skipif(
        not FIXTURE.exists(),
        reason="promera reference capture missing; run scripts/promera/capture_reference.py",
    ),
]


def assert_close(actual: jax.Array, expected: jax.Array) -> None:
    scale = float(jnp.abs(expected).max())
    np.testing.assert_allclose(actual, expected, rtol=0, atol=REL_TOL * scale)


@pytest.fixture(scope="module")
def case():
    model = load_weights(eqx.filter_eval_shape(PromeraModel, promera_2606(), key=jax.random.key(0)), WEIGHTS)
    ref = dict(np.load(FIXTURE))
    feats = {k.removeprefix("feat."): v for k, v in ref.items() if k.startswith("feat.")}
    feats = {k: jnp.asarray(v) for k, v in to_model_dtypes(feats).items()}
    trunk = {k: jnp.asarray(ref[f"trunk2.{k}"]) for k in ("s_inputs", "s", "z", "relpos")}
    return model.structure_module, feats, trunk, jnp.asarray(ref["denoise.noisy"])


def denoise(case, sigma, *, hoist=True):
    diffusion, feats, trunk, noisy = case
    ctx = diffusion.score_model.context(
        feats, trunk["s_inputs"], trunk["s"], trunk["z"], trunk["relpos"], noisy.shape[0]
    )
    assert ctx.encoder_conditions is not None
    if not hoist:
        ctx = dataclasses.replace(ctx, encoder_conditions=None, decoder_conditions=None)
    return eqx.filter_jit(diffusion.denoise)(feats, ctx, noisy, sigma)


def test_hoisted_atom_conditioning_matches_per_step(case):
    sigma = jnp.array([40.0, 2.5])
    on = denoise(case, sigma)
    off = denoise(case, sigma, hoist=False)
    assert float(jnp.abs(off).max()) > 1.0
    assert_close(on, off)


def test_shared_noise_level_matches_per_sample_levels(case):
    t_hat = jnp.float32(12.0)
    per_sample = denoise(case, jnp.full((2,), t_hat))
    shared = denoise(case, jnp.reshape(t_hat, (1,)))
    assert_close(shared, per_sample)
