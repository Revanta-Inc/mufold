import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esm2 import (
    Esm2Config,
    Esm2ForMaskedLM,
    EsmAttention,
    EsmEmbeddings,
    EsmEncoder,
    EsmLayer,
    EsmLMHead,
    EsmRotaryEmbedding,
    EsmSelfAttention,
)

from ._fixtures import compare, inputs, load, load_fixture, needs

pytestmark = [pytest.mark.parity, needs("modules")]

ATOL, RTOL = 1e-5, 1e-4

SMALL = Esm2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)


def key() -> jax.Array:
    return jax.random.key(0)


def _embeddings(fx):
    module = load(EsmEmbeddings(SMALL, key=key()), fx)
    return module(**inputs(fx))


def _rotary(fx):
    module = load(EsmRotaryEmbedding(SMALL), fx)
    cos, sin = module(**inputs(fx))
    return {"cos": cos, "sin": sin}


def _self_attention(fx):
    return load(EsmSelfAttention(SMALL, key=key()), fx)(**inputs(fx))


def _attention(fx):
    return load(EsmAttention(SMALL, key=key()), fx)(**inputs(fx))


def _layer(fx):
    return load(EsmLayer(SMALL, key=key()), fx)(**inputs(fx))


def _encoder(fx):
    return load(EsmEncoder(SMALL, key=key()), fx)(**inputs(fx)).last_hidden_state


def _lm_head(fx):
    return load(EsmLMHead(SMALL, key=key()), fx)(**inputs(fx))


def _model(fx):
    model = load(Esm2ForMaskedLM(SMALL, key=key()), fx)
    out = model(**inputs(fx), precision="fp32")
    return {"last_hidden_state": out.last_hidden_state, "logits": out.logits}


RUNNERS = {
    "embeddings": _embeddings,
    "embeddings_token_dropout": _embeddings,
    "rotary": _rotary,
    "self_attention": _self_attention,
    "attention": _attention,
    "layer": _layer,
    "encoder": _encoder,
    "lm_head": _lm_head,
    "model": _model,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_module_matches_reference(name):
    fx = load_fixture("modules", name)
    outputs = [v for k, v in fx.items() if k.startswith("out") and v.dtype.kind == "f"]
    assert outputs
    assert max(float(np.abs(o).max()) for o in outputs) > 1e-2
    if name != "rotary":
        assert any(k.startswith("w.") for k in fx)
    compare(RUNNERS[name](fx), fx, atol=ATOL, rtol=RTOL)


def test_token_dropout_rescales_by_0_88():
    fx = load_fixture("modules", "embeddings")
    module = load(EsmEmbeddings(SMALL, key=key()), fx)
    ids = inputs(fx)["input_ids"]
    table = module.word_embeddings.weight[ids]
    np.testing.assert_allclose(np.asarray(module(ids)), np.asarray(table * 0.88), atol=0, rtol=1e-6)

    disabled = dataclasses.replace(SMALL, token_dropout=False)
    without = load(EsmEmbeddings(disabled, key=key()), fx)
    np.testing.assert_allclose(np.asarray(without(ids)), np.asarray(table), atol=0, rtol=1e-6)


def test_inv_freq_comes_from_the_checkpoint_not_the_formula():
    fx = load_fixture("modules", "rotary")
    stored = fx["w.inv_freq"]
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
