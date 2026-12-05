import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmfold2.model.embedders import (
    LanguageModelShim,
    ResIdxAsymIdSymIdEntityIdEncoding,
    SingleToPair,
)
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.nn.precision import autocast
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "embedders"
TOL = {"atol": 1e-5, "rtol": 1e-5}
KEY = jax.random.key(0)


def run_rel_pos(fx, inp):
    return fx_.load(ResIdxAsymIdSymIdEntityIdEncoding(32, 2, 32, key=KEY), fx)(**inp)


def run_rel_pos_small_bins(fx, inp):
    return fx_.load(ResIdxAsymIdSymIdEntityIdEncoding(3, 1, 32, key=KEY), fx)(**inp)


def run_single_to_pair(fx, inp):
    return fx_.load(SingleToPair(24, 16, 20, key=KEY), fx)(inp["x"])


def run_language_model_shim(fx, inp):
    return fx_.load(LanguageModelShim(32, 48, 5, key=KEY), fx)(inp["hidden_states"])


def run_language_model_shim_dropout(fx, inp):
    shim = fx_.load(LanguageModelShim(32, 48, 5, key=KEY), fx)
    return shim(inp["hidden_states"], dropout_keep=inp["keep"], lm_dropout=float(inp["lm_dropout"]))


def run_language_model_shim_single_token(fx, inp):
    shim = fx_.load(LanguageModelShim(32, 48, 5, key=KEY), fx)
    try:
        shim(inp["hidden_states"])
    except ValueError:
        return {"raises": np.array(True)}
    return {"raises": np.array(False)}


RUNNERS = {name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")}

pytestmark = fx_.needs(AREA)


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_matches_torch_reference(name):
    fx = fx_.load_fixture(AREA, name)
    # Replay the captured dropout draw.
    out = RUNNERS[name](fx, fx_.inputs(fx))
    worst = fx_.compare(out, fx, **TOL)
    print(f"{name}: worst abs deviation {worst:.2e}")


def test_lm_dropout_rate_without_a_keep_mask_is_an_error():
    shim = LanguageModelShim(32, 48, 5, key=KEY)
    with pytest.raises(ValueError, match="dropout_keep"):
        shim(jnp.ones((3, 6, 48)), lm_dropout=0.25)


def test_fp16_shim_normalizes_large_pair_features_before_narrowing():
    shim = LanguageModelShim(8, 16, 2, key=KEY)
    shim = eqx.tree_at(lambda m: m.base_z_mlp[0].downproject.weight, shim, replace_fn=lambda w: w * 4096)
    hidden = jax.random.normal(jax.random.key(1), (3, 3, 16))
    expected = shim(hidden)
    with autocast(jnp.float16):
        actual = shim(hidden)
    np.testing.assert_allclose(actual, expected, rtol=0.01, atol=0.01)
