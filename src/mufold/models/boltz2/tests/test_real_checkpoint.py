import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.boltz2.config import DiffusionConfig, boltz2_conf
from mufold.models.boltz2.metrics import confidence_features
from mufold.models.boltz2.model.boltz2 import Boltz2
from mufold.models.boltz2.sampler import sample
from mufold.models.boltz2.tests._fixtures import load_fixture, needs
from mufold.sampling import SamplerDraws
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import path as weights_path

CASES = ("protein", "complex")
RECYCLES = 3
REL_TOL = 1e-4
PAIR_CONF_KEYS = {"pde_logits", "pae_logits", "pde", "pae"}


@pytest.fixture(scope="module")
def released() -> Boltz2:
    path = weights_path("boltz2", "boltz2_conf.safetensors.index.json")
    if not exists(path):
        pytest.skip(f"no converted checkpoint at {path}: run mufold.models.boltz2.convert")
    shape = eqx.filter_eval_shape(Boltz2, boltz2_conf(), key=jax.random.key(0))
    return load_weights(shape, path)


def _check_rel(name: str, got: jax.Array, want: np.ndarray, tol: float = REL_TOL) -> None:
    value = np.asarray(got)
    assert value.shape == want.shape, f"{name}: {value.shape} != {want.shape}"
    worst, scale = float(np.max(np.abs(value - want))), max(float(np.abs(want).max()), 1e-8)
    assert worst <= tol * scale, f"{name}: {worst:.2e} > {tol} * {scale:.1f}"


@pytest.mark.parity
@needs("reference")
@pytest.mark.parametrize("name", CASES)
def test_released_model_matches_the_reference(released: Boltz2, name: str) -> None:
    ref = load_fixture("reference", name)
    raw = {k.removeprefix("feat."): v for k, v in ref.items() if k.startswith("feat.")}
    feats = {k: jnp.asarray(v) for k, v in (raw | confidence_features(raw)).items()}

    trunk = eqx.filter_jit(lambda m: m.trunk(feats, recycling_steps=RECYCLES, templates=True, kernel="xla"))(released)
    _check_rel(f"{name}/s_inputs", trunk.s_inputs, ref["s_inputs"])
    _check_rel(f"{name}/s", trunk.s, ref["s"])
    _check_rel(f"{name}/z", trunk.z, ref["z"])
    _check_rel(f"{name}/pdistogram", trunk.pdistogram, ref["pdistogram"][:, :, 0])
    bfactor = released.bfactor(trunk)
    assert bfactor is not None
    _check_rel(f"{name}/pbfactor", bfactor, ref["pbfactor"])

    ctx = eqx.filter_jit(released.score_context)(feats, trunk)
    draws = SamplerDraws(
        jnp.asarray(ref["rollout.init_noise"]),
        jnp.asarray(ref["rollout.eps"]).swapaxes(0, 1),
        jnp.asarray(ref["rollout.rot"]).swapaxes(0, 1),
        jnp.asarray(ref["rollout.trans"]).squeeze(-2).swapaxes(0, 1),
    )
    coords = eqx.filter_jit(
        lambda m, c: sample(
            m.structure_module,
            c,
            DiffusionConfig(),
            num_samples=draws.init_noise.shape[0],
            num_steps=int(ref["rollout.steps"]),
            key=jax.random.key(0),
            draws=draws,
        )
    )(released, ctx)
    np.testing.assert_allclose(
        np.asarray(coords), ref["rollout.coords"], atol=2e-2, rtol=1e-4, err_msg=f"{name}/coords"
    )

    conf = eqx.filter_jit(lambda m: m.confidence(feats, trunk, coords, kernel="xla", keep_pair_logits=True))(released)
    conf_keys = sorted(k.removeprefix("conf.") for k in ref if k.startswith("conf."))
    assert len(conf_keys) == 15, conf_keys
    for key in conf_keys:
        atol, rtol = (5e-3, 1e-3) if key in PAIR_CONF_KEYS else (1e-3, 1e-3)
        np.testing.assert_allclose(
            np.asarray(conf[key]), ref[f"conf.{key}"], atol=atol, rtol=rtol, err_msg=f"{name}/{key}"
        )
