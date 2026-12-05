from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert.load import load_weights
from mufold.models.esmc import (
    EsmcConfig,
    EsmcForMaskedLM,
    EsmcForSequenceClassification,
    EsmcForTokenClassification,
    EsmcSaeLayer,
    EsmcSaeParams,
    EsmcTokenizer,
)
from mufold.models.esmc.layers import (
    EsmcLayerNormLinear,
    EsmcLayerNormMLP,
    EsmcMultiHeadAttention,
    EsmcRotaryEmbedding,
    EsmcTransformerStack,
    EsmcUnifiedTransformerBlock,
)

CONFIG = EsmcConfig(hidden_size=32, num_attention_heads=4, num_hidden_layers=3)
pytestmark = [pytest.mark.parity, pytest.mark.usefixtures("fp32_reference")]


def fixture(name, area="modules"):
    path = Path(__file__).with_name("fixtures") / area / f"{name}.npz"
    if not path.is_file():
        pytest.skip(f"missing {path.name}; run scripts/esmc/capture_reference.py")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def load(module, data):
    weights = {k[2:]: value for k, value in data.items() if k.startswith("w.")}
    assert weights, "A parameterized fixture must contain weights"
    assert any(np.std(value) > 0.01 for value in weights.values() if value.size > 1)
    return load_weights(module, weights)


def close(actual, expected, *, atol=1e-5, rtol=1e-4):
    assert actual.shape == expected.shape
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    ("name", "cls", "width"),
    [
        ("ln_linear", EsmcLayerNormLinear, 96),
        ("ln_mlp", EsmcLayerNormMLP, 256),
    ],
)
def test_normalized_projection_and_gradient(name, cls, width):
    data = fixture(name)
    module = load(cls(32, width, key=jax.random.key(0)), data)
    x = jnp.asarray(data["in.x"])
    close(module(x), data["out.y"])
    close(eqx.filter_jit(module)(x), data["out.y"])
    grad = jax.grad(lambda x: (module(x) * data["out.cotangent"]).sum())(x)
    close(grad, data["out.grad"])


def test_rotary_offset():
    data = fixture("rotary")
    q, k = EsmcRotaryEmbedding(8)(jnp.asarray(data["in.q"]), jnp.asarray(data["in.k"]), seqlen_offset=3)
    close(q, data["out.q"])
    close(k, data["out.k"])


@pytest.mark.parametrize("name", ["attention", "block"])
def test_attention_and_block(name):
    data = fixture(name)
    module = (
        EsmcMultiHeadAttention(32, 4, key=jax.random.key(0))
        if name == "attention"
        else EsmcUnifiedTransformerBlock(32, 4, key=jax.random.key(0), residue_scaling_factor=0.5)
    )
    module = load(module, data)
    x, mask = jnp.asarray(data["in.x"]), jnp.asarray(data["in.mask"])
    out, attention = eqx.filter_jit(module)(x, mask, output_attentions=True)
    close(out, data["out.y"])
    close(attention, data["out.attentions"])
    close(module(x)[0], data["out.plain"])


def test_stack_hidden_state_indices():
    data = fixture("stack")
    model = load(EsmcTransformerStack(32, 4, 3, key=jax.random.key(0)), data)
    out, prenorm, states, attention = eqx.filter_jit(model)(
        jnp.asarray(data["in.x"]),
        jnp.asarray(data["in.mask"]),
        layers_to_collect=(0, 1, 2, 3),
        output_attentions=True,
    )
    close(out, data["out.y"])
    close(prenorm, data["out.prenorm"])
    close(jnp.stack(states), data["out.states"])
    close(jnp.stack(attention), data["out.attentions"])


def test_tokenization():
    data = fixture("tokenizer")
    out = EsmcTokenizer()(data["in.sequences"].tolist(), padding=True, return_tensors="np")
    for name, value in out.items():
        np.testing.assert_array_equal(value, data["out." + name])


def masked_lm():
    return load(EsmcForMaskedLM(CONFIG, key=jax.random.key(0)), fixture("masked_lm"))


def test_masked_lm():
    data = fixture("masked_lm")
    model = masked_lm()
    ids = jnp.asarray(data["in.input_ids"])
    out = eqx.filter_jit(model)(
        ids,
        labels=jnp.asarray(data["in.labels"]),
        output_hidden_states=True,
        output_attentions=True,
    )
    for name in (
        "logits",
        "loss",
        "last_hidden_state",
        "hidden_states",
        "last_hidden_state_prenorm",
    ):
        close(getattr(out, name), data["out." + name])
    close(jnp.stack(out.attentions), data["out.attentions"])
    chain = model(ids, sequence_id=jnp.asarray(data["in.sequence_id"]))
    close(chain.logits, data["out.chain_logits"])


@pytest.mark.parametrize("remat", [False, True])
def test_soft_sequence_gradient(remat):
    data = fixture("soft_gradient")
    model = masked_lm()
    probabilities = jnp.asarray(data["in.probabilities"])
    mask = jnp.asarray(data["in.attention_mask"])

    @eqx.filter_jit
    def objective(model, probabilities):
        logits = model(soft_tokens=probabilities, attention_mask=mask, remat=remat).logits
        return (logits * data["in.cotangent"]).sum(), logits

    (_, logits), grad = jax.value_and_grad(lambda p: objective(model, p), has_aux=True)(probabilities)
    close(logits, data["out.logits"])
    close(grad, data["out.grad"], atol=5e-5)
    assert float(jnp.linalg.norm(grad)) > 1


@pytest.mark.parametrize(
    ("name", "cls"),
    [
        ("sequence_classifier", EsmcForSequenceClassification),
        ("token_classifier", EsmcForTokenClassification),
    ],
)
def test_classifier(name, cls):
    config = EsmcConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=3,
        num_labels=3,
        classifier_dropout=0,
    )
    data = fixture(name)
    model = load(cls(config, key=jax.random.key(0)), data)
    out = eqx.filter_jit(model)(jnp.asarray(data["in.input_ids"]), labels=jnp.asarray(data["in.labels"]))
    close(out.logits, data["out.logits"])
    close(out.loss, data["out.loss"])


def sae_layer(residual=False):
    return EsmcSaeLayer(EsmcSaeParams(32, 48, 5, 2, residual), key=jax.random.key(1))


@pytest.mark.parametrize("name", ["sae", "sae_constant"])
def test_sae_values_reconstruction_gradient(name):
    data = fixture(name)
    layer = load(sae_layer(), data)
    x = jnp.asarray(data["in.x"])
    out = eqx.filter_jit(layer)(x)
    close(out.feature_magnitudes, data["out.features"])
    close(out.reconstruction_loss, data["out.loss"])
    close(jax.grad(lambda x: layer(x).reconstruction_loss.sum())(x), data["out.grad"])
    assert np.max(np.count_nonzero(out.feature_magnitudes, axis=-1)) == 5


@pytest.mark.parametrize("residual", [False, True])
def test_attached_sae(residual, on_cpu):
    data = fixture("sae_residual" if residual else "sae_attached")
    model = EsmcForMaskedLM(CONFIG, key=jax.random.key(0)).add_sae_models([sae_layer(residual)])
    model = load(model, data)
    ids = jnp.asarray(data["in.input_ids"])
    out = eqx.filter_jit(model)(ids, normalize_sae=True, output_hidden_states=True)
    close(out.logits, data["out.logits"])
    close(out.hidden_states, data["out.states"])
    features = np.asarray(out.sae_outputs["layer2"])
    close(features[np.asarray(ids) != 1], data["out.features"])
    assert np.all(features[np.asarray(ids) == 1] == 0)
    close(model(ids, normalize_sae=True).sae_outputs["layer2"], features)


def test_end_to_end_soft_sae_gradient():
    data = fixture("soft_sae_gradient")
    model = EsmcForMaskedLM(CONFIG, key=jax.random.key(0)).add_sae_models([sae_layer()])
    model = load(model, data)
    mask = jnp.asarray(data["in.attention_mask"])

    @eqx.filter_jit
    def objective(model, probabilities):
        features = model(soft_tokens=probabilities, attention_mask=mask, normalize_sae=True).sae_outputs["layer2"]
        return (features * data["in.cotangent"]).sum(), features

    (_, features), grad = jax.value_and_grad(lambda p: objective(model, p), has_aux=True)(
        jnp.asarray(data["in.probabilities"])
    )
    close(features, data["out.features"])
    close(grad, data["out.grad"], atol=5e-5)
    assert float(jnp.linalg.norm(grad)) > 1
