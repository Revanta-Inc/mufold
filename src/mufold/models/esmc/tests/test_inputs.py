from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmc import (
    EsmcForSequenceClassification,
    EsmcModel,
    EsmcTokenizer,
    amino_acid_probabilities,
)
from mufold.models.esmc.layers import EsmcMultiHeadAttention
from mufold.nn.precision import autocast

from .test_parity import CONFIG, close, fixture, load, masked_lm, sae_layer

pytestmark = pytest.mark.usefixtures("fp32_reference")


def test_one_hot_sequences_and_inputs_embeds_reproduce_hard_tokens(on_cpu):
    model = masked_lm()
    ids = jnp.asarray(fixture("masked_lm")["in.input_ids"])
    mask = ids != 1
    expected = model(ids).logits
    soft = model(soft_tokens=jax.nn.one_hot(ids, 64), attention_mask=mask).logits
    embedded = model(inputs_embeds=model.esmc.embed(ids), attention_mask=mask).logits
    close(soft, expected)
    close(embedded, expected)
    assert model(ids, return_dict=False)[-1] == ()


def test_soft_amino_acids_preserve_order_mass_and_gradient():
    p = jax.nn.softmax(jnp.arange(20, dtype=jnp.float32)[None, None, :] / 20, axis=-1)
    out = amino_acid_probabilities(p)
    ids = np.asarray(EsmcTokenizer().encode("ARNDCQEGHILKMFPSTWYV", add_special_tokens=False))
    close(out[..., ids], p)
    close(out.sum(axis=-1), p.sum(axis=-1))
    assert np.all(np.asarray(out)[..., [0, 1, 2, 3, 32]] == 0)
    close(jax.grad(lambda p: amino_acid_probabilities(p).sum())(p), jnp.ones_like(p))
    with pytest.raises(ValueError, match="last axis"):
        amino_acid_probabilities(jnp.zeros((1, 19)))


def test_mask_and_sequence_ids_are_combined_as_in_reference():
    model = masked_lm()
    data = fixture("masked_lm")
    ids, chains = jnp.asarray(data["in.input_ids"]), jnp.asarray(data["in.sequence_id"])
    mask = jnp.ones_like(ids, dtype=bool).at[:, 2].set(False)
    combined = model(ids, attention_mask=mask, sequence_id=chains).logits
    folded = model(ids, sequence_id=jnp.where(mask, chains, -1)).logits
    close(combined, folded)


def test_position_ids_preserves_packed_chain_states(on_cpu):
    model = EsmcModel(CONFIG, key=jax.random.key(0))
    tok = EsmcTokenizer()
    chain_a, chain_b = tok.encode("ACD"), tok.encode("EFGH")
    ids = jnp.asarray([chain_a + chain_b], dtype=jnp.int32)
    seq_id = jnp.asarray([[0] * len(chain_a) + [1] * len(chain_b)], dtype=jnp.int32)
    packed = model(ids, sequence_id=seq_id, output_hidden_states=True).hidden_states
    split_b = model(
        jnp.asarray([chain_b], dtype=jnp.int32),
        sequence_id=jnp.ones((1, len(chain_b)), dtype=jnp.int32),
        position_ids=jnp.arange(len(chain_a), len(chain_a) + len(chain_b), dtype=jnp.int32),
        output_hidden_states=True,
    ).hidden_states
    assert packed is not None
    assert split_b is not None
    close(split_b, packed[:, :, len(chain_a) :])
    with pytest.raises(ValueError, match="position_ids"):
        model(ids, position_ids=jnp.arange(3, dtype=jnp.int32))
    with pytest.raises(ValueError, match="seqlen_offset"):
        model.transformer.blocks[0].attn.rotary.cos_sin(
            4, jnp.float32, seqlen_offset=1, position_ids=jnp.arange(4, dtype=jnp.int32)
        )


def test_sdpa_all_masked_queries_are_zero_with_finite_zero_gradients(on_cpu):
    module = load(EsmcMultiHeadAttention(32, 4, key=jax.random.key(0)), fixture("attention"))
    x = jnp.asarray(fixture("attention")["in.x"])
    mask = jnp.zeros((2, 1, 1, 7), bool)
    output, _ = module(x, mask)
    np.testing.assert_array_equal(output, np.zeros_like(output))
    grad = eqx.filter_jit(jax.grad(lambda x: module(x, mask)[0].sum()))(x)
    np.testing.assert_array_equal(grad, np.zeros_like(grad))
    manual, attention = module(x, mask, output_attentions=True)
    assert np.isnan(manual).all()
    assert np.isnan(attention).all()


def test_attached_sae_rejects_masked_hard_tokens_but_can_be_disabled(on_cpu):
    model = masked_lm().add_sae_models([load(sae_layer(), fixture("sae"))])
    ids = jnp.asarray(fixture("masked_lm")["in.input_ids"])
    with pytest.raises(eqx.EquinoxRuntimeError, match="unmasked sequences"):
        eqx.filter_jit(model)(ids)
    assert model(ids, compute_sae=False).sae_outputs is None
    with pytest.raises(ValueError, match="already registered"):
        model.add_sae_models([sae_layer()])


def test_invalid_input_shapes_are_rejected():
    model = masked_lm()
    ids = jnp.zeros((1, 4), jnp.int32)
    with pytest.raises(ValueError, match="exactly one"):
        model()
    with pytest.raises(ValueError, match="exactly one"):
        model(ids, soft_tokens=jnp.zeros((1, 4, 64)))
    with pytest.raises(ValueError, match="vocab_size"):
        model(soft_tokens=jnp.zeros((1, 4, 20)))
    with pytest.raises(ValueError, match="integer"):
        model(ids.astype(jnp.float32))
    with pytest.raises(ValueError, match="attention_mask"):
        model(ids, attention_mask=jnp.ones((1, 3)))


def test_tokenizer_truncation_padding_and_empty_sequence():
    tokenizer = EsmcTokenizer()
    out = tokenizer(["ACDEF", ""], truncation=True, max_length=4, padding="max_length")
    assert out == {
        "input_ids": [[0, 5, 23, 2], [0, 2, 1, 1]],
        "attention_mask": [[1, 1, 1, 1], [1, 1, 0, 0]],
    }
    assert tokenizer.decode([0, 5, 23, 2]) == "<cls> A C <eos>"
    assert tokenizer.decode([0, 33, 63, 5, 2]) == "<cls> A <eos>"
    assert tokenizer.decode([0, 5, 23, 2], skip_special_tokens=True) == "A C"
    with pytest.raises(ValueError, match="padding"):
        tokenizer(["ACD", "A"], return_tensors="jax")
    with pytest.raises(ValueError, match="padding must be"):
        tokenizer(["ACD", "A"], padding="longets")


@pytest.mark.parametrize(
    ("padding", "lengths"),
    [
        (False, [3, 4]),
        ("do_not_pad", [3, 4]),
        (True, [4, 4]),
        ("longest", [4, 4]),
        ("max_length", [6, 6]),
    ],
)
def test_tokenizer_padding_strategies(padding, lengths):
    out = EsmcTokenizer()(["A", "AC"], padding=padding, max_length=6)
    assert [len(row) for row in out["input_ids"]] == lengths


@pytest.mark.parametrize("problem", ["regression", "single_label_classification", "multi_label_classification"])
def test_classification_losses_are_fp32_under_bf16_and_dropout_applies(problem):
    config = replace(CONFIG, num_labels=3, problem_type=problem, classifier_dropout=0.2)
    model = EsmcForSequenceClassification(config, key=jax.random.key(0))
    ids = jnp.asarray([[0, 5, 6, 7, 8, 2], [0, 9, 10, 2, 1, 1]])
    labels = jnp.asarray([1, 2]) if problem.startswith("single") else jnp.asarray([[1.0, 0.0, 0.4], [0.0, 1.0, 0.2]])
    with autocast(jnp.bfloat16):
        out = model(ids, labels=labels)
        trained = model(ids, inference=False, key=jax.random.key(1))
    assert out.logits.dtype == jnp.bfloat16
    logits = np.asarray(out.logits, np.float32)
    if problem == "regression":
        expected = np.mean((logits - labels) ** 2)
    elif problem == "single_label_classification":
        expected = np.mean(np.logaddexp.reduce(logits, axis=-1) - logits[np.arange(2), labels])
    else:
        expected = np.mean(np.logaddexp(0, logits) - logits * labels)
    np.testing.assert_allclose(out.loss, expected, rtol=1e-6)
    assert not np.allclose(trained.logits, out.logits)
