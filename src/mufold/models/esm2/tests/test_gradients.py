import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.models.esm2 import (
    AMINO_ACIDS,
    Esm2ForMaskedLM,
    Esm2Tokenizer,
    amino_acid_probabilities,
    embed_sequence,
    embed_soft_sequence,
    load_esm2,
)

from ._fixtures import load_fixture, needs
from .test_parity import SMALL, key
from .test_released import available_checkpoint, released_checkpoint

GRADIENT_MODEL = "esm2_t6_8M_UR50D"


def small_model() -> Esm2ForMaskedLM:
    return Esm2ForMaskedLM(SMALL, key=key())


def test_gradient_is_finite_and_reaches_every_position_and_letter():
    model = small_model()
    probabilities = jnp.full((5, len(AMINO_ACIDS)), 1.0 / len(AMINO_ACIDS))
    grad = jax.grad(lambda p: (embed_soft_sequence(model, p) ** 2).sum())(probabilities)
    assert grad.shape == probabilities.shape
    assert bool(jnp.isfinite(grad).all())
    assert bool((jnp.abs(grad).max(axis=-1) > 0).all())
    assert bool((jnp.abs(grad).max(axis=0) > 0).all())


def test_mask_column_only_moves_the_token_dropout_rescale():
    tokens = jnp.full((4, 33), 1.0 / 33)

    def scalar(model, t):
        mask = jnp.ones((t.shape[0],), jnp.float32)
        return model.esm(attention_mask=mask, soft_tokens=t).last_hidden_state.sum()

    column = Esm2Tokenizer.mask_token_id
    grad = jax.grad(scalar, argnums=1)(small_model(), tokens)
    through_ratio = np.asarray(grad[:, column])
    assert np.ptp(through_ratio) == 0.0, "the ratio depends only on the column's sum"
    assert float(jnp.abs(jnp.delete(grad, column, axis=1)).max()) > 0.0

    without = Esm2ForMaskedLM(dataclasses.replace(SMALL, token_dropout=False), key=key())
    blocked = jax.grad(scalar, argnums=1)(without, tokens)
    assert float(jnp.abs(blocked[:, column]).max()) == 0.0


def test_soft_embedding_jits_and_vmaps():
    model = small_model()
    batch = jnp.full((3, 6, len(AMINO_ACIDS)), 1.0 / len(AMINO_ACIDS))

    @eqx.filter_jit
    def batched(p):
        return jax.vmap(lambda q: embed_soft_sequence(model, q)[0])(p)

    out = jax.block_until_ready(batched(batch))
    assert out.shape == (3, 8, SMALL.hidden_size)
    grads = eqx.filter_jit(jax.grad(lambda p: batched(p).sum()))(batch)
    assert bool(jnp.isfinite(grads).all())


def test_amino_acid_probabilities_scatter_is_differentiable():
    probabilities = jnp.full((4, 20), 0.05)
    scattered = amino_acid_probabilities(probabilities)
    assert scattered.shape == (4, 33)
    np.testing.assert_allclose(np.asarray(scattered.sum(-1)), 1.0, atol=1e-6)
    grad = jax.grad(lambda p: (amino_acid_probabilities(p) ** 2).sum())(probabilities)
    assert float(jnp.abs(grad).min()) > 0.0


@pytest.mark.parametrize(
    "precision",
    ["fp32", pytest.param("bf16", marks=pytest.mark.skipif(hpf_jax.active_backend() != "mlx", reason="requires MLX"))],
)
def test_remat_preserves_the_gradient_within_compute_precision(precision):
    model = small_model()
    probabilities = jnp.full((6, len(AMINO_ACIDS)), 0.05)
    # A random probe avoids cancellation from summing the residual stream.
    probe = jax.random.normal(jax.random.key(3), (8, SMALL.hidden_size))

    def scalar(p, remat):
        return (embed_soft_sequence(model, p, remat=remat, precision=precision)[0] * probe).sum()

    plain = jax.grad(scalar)(probabilities, False)
    remat = jax.grad(scalar)(probabilities, True)
    assert float(jnp.abs(plain).max()) > 1e-2
    if precision == "fp32":
        np.testing.assert_allclose(np.asarray(remat), np.asarray(plain), atol=1e-4, rtol=1e-4)
    else:
        assert np.linalg.norm(remat - plain) < float(jnp.finfo(jnp.bfloat16).eps) * np.linalg.norm(plain)


@pytest.mark.parity
@needs("gradients")
def test_gradient_matches_torch_autograd(fp32_reference):
    fx = load_fixture("gradients", GRADIENT_MODEL)
    model = load_esm2(released_checkpoint(GRADIENT_MODEL), name=GRADIENT_MODEL)
    logits = jnp.asarray(fx["in.logits"])
    probe = jnp.asarray(fx["in.probe"])
    relaxed = jax.nn.softmax(logits, axis=-1)

    def scalar(tokens):
        mask = jnp.ones((tokens.shape[0],), jnp.float32)
        hidden = model.esm(attention_mask=mask, soft_tokens=tokens).last_hidden_state
        return (hidden * probe).sum()

    value, grad = eqx.filter_jit(jax.value_and_grad(scalar))(relaxed)
    np.testing.assert_allclose(float(value), float(fx["out.value"]), rtol=1e-4)
    reference = fx["out.grad"]
    assert np.asarray(grad).shape == reference.shape
    np.testing.assert_allclose(np.asarray(grad), reference, atol=1e-4, rtol=1e-3)


def test_embed_soft_sequence_adds_bos_and_eos():
    checkpoint = available_checkpoint(GRADIENT_MODEL)
    model = load_esm2(checkpoint, name=GRADIENT_MODEL) if checkpoint is not None else small_model()
    sequence = "ACDWYKLMEFGHINPQRSTV"
    probabilities = jnp.eye(20)[jnp.asarray([AMINO_ACIDS.index(letter) for letter in sequence])].astype(jnp.float32)
    soft = embed_soft_sequence(model, probabilities)
    hard = embed_sequence(model, sequence)
    assert soft.shape == hard.shape == (1, len(sequence) + 2, model.config.hidden_size)
    np.testing.assert_array_equal(np.asarray(soft), np.asarray(hard))
