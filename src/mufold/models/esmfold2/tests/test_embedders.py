import jax
import jax.numpy as jnp
import pytest

from mufold.models.esmfold2.model.embedders import LanguageModelShim


def test_lm_dropout_rate_without_a_keep_mask_is_an_error():
    shim = LanguageModelShim(32, 48, 5, key=jax.random.key(0))
    with pytest.raises(ValueError, match="dropout_keep"):
        shim(jnp.ones((3, 6, 48)), lm_dropout=0.25)
