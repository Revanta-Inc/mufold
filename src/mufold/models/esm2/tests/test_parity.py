import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esm2 import Esm2Config, Esm2ForMaskedLM, load_esm2
from mufold.tests._fixtures import compare, inputs, load

from ._fixtures import FIXTURES, load_fixture, needs

ATOL, RTOL = 1e-5, 1e-4

SMALL = Esm2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)


def small_model() -> Esm2ForMaskedLM:
    return Esm2ForMaskedLM(SMALL, key=jax.random.key(0))


@pytest.mark.parity
@needs("modules")
def test_model_matches_reference():
    FIXTURES.assert_not_vacuous("modules", "model")
    fx = load_fixture("modules", "model")
    out = load(small_model(), fx)(**inputs(fx), precision="fp32")
    compare({"last_hidden_state": out.last_hidden_state, "logits": out.logits}, fx, atol=ATOL, rtol=RTOL)


def test_padding_leaves_the_logits_unchanged():
    model = small_model()
    ids = jnp.asarray([0, 20, 32, 11, 5, 19, 2])
    padded = jnp.pad(ids, (0, 6), constant_values=SMALL.pad_token_id)
    mask = (jnp.arange(len(padded)) < len(ids)).astype(jnp.float32)
    want = model(ids, precision="fp32").logits
    got = model(padded, mask, precision="fp32").logits
    assert np.isfinite(np.asarray(got)).all()
    np.testing.assert_allclose(np.asarray(got)[: len(ids)], np.asarray(want), atol=ATOL, rtol=RTOL)


def test_verify_is_refused_where_nothing_would_be_checked(tmp_path):
    with pytest.raises(ValueError, match="verify=True"):
        load_esm2(tmp_path, verify=True)
