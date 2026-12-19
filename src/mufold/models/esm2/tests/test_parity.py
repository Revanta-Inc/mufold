import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esm2 import (
    Esm2Config,
    Esm2ForMaskedLM,
    EsmEmbeddings,
    EsmRotaryEmbedding,
)

from ._fixtures import compare, inputs, load, load_fixture, needs

ATOL, RTOL = 1e-5, 1e-4

SMALL = Esm2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)


def key() -> jax.Array:
    return jax.random.key(0)


@pytest.mark.parity
@needs("modules")
def test_model_matches_reference():
    fx = load_fixture("modules", "model")
    outputs = [v for k, v in fx.items() if k.startswith("out") and v.dtype.kind == "f"]
    assert outputs
    assert max(float(np.abs(o).max()) for o in outputs) > 1e-2
    assert any(k.startswith("w.") for k in fx)
    model = load(Esm2ForMaskedLM(SMALL, key=key()), fx)
    out = model(**inputs(fx), precision="fp32")
    compare({"last_hidden_state": out.last_hidden_state, "logits": out.logits}, fx, atol=ATOL, rtol=RTOL)


def test_token_dropout_rescales_by_0_88():
    module = EsmEmbeddings(SMALL, key=key())
    ids = jnp.asarray([0, 4, 5, 6, 2], dtype=jnp.int32)
    table = module.word_embeddings.weight[ids]
    np.testing.assert_allclose(np.asarray(module(ids)), np.asarray(table * 0.88), atol=0, rtol=1e-6)

    disabled = dataclasses.replace(SMALL, token_dropout=False)
    without = eqx.tree_at(
        lambda m: m.word_embeddings.weight,
        EsmEmbeddings(disabled, key=key()),
        module.word_embeddings.weight,
    )
    np.testing.assert_allclose(np.asarray(without(ids)), np.asarray(table), atol=0, rtol=1e-6)


@pytest.mark.parity
@needs("modules")
def test_inv_freq_comes_from_the_checkpoint_not_the_formula():
    fx = load_fixture("modules", "model")
    stored = fx["w.esm.encoder.layer.0.attention.self.rotary_embeddings.inv_freq"]
    formula = np.asarray(EsmRotaryEmbedding(SMALL).inv_freq)
    np.testing.assert_allclose(formula, stored, atol=1e-3)
    assert "esm.encoder.layer.0.attention.self.rotary_embeddings.inv_freq" in checkpoint_keys()


def checkpoint_keys() -> set[str]:
    from mufold.convert import tree_keys

    model = eqx.filter_eval_shape(Esm2ForMaskedLM, SMALL, key=key())
    return {name for name, _ in tree_keys(model)}


def test_attention_mask_is_additive_and_finite():
    model = eqx.filter_eval_shape(Esm2ForMaskedLM, SMALL, key=key())
    bias = model.esm.attention_bias(jnp.asarray([1.0, 1.0, 0.0]))
    assert bias is not None
    assert np.isfinite(np.asarray(bias)).all()
    assert float(bias[0, 0, 2]) < -1e30
    assert model.esm.attention_bias(None) is None
