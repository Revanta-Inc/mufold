import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    AMINO_ACIDS,
    BigramExcess,
    BinderTargetContact,
    UnigramExcess,
    batch_value_and_grad,
)
from mufold.design.structure import _natural_marginals
from mufold.tests._design import TinyAdapter, inputs

UNIGRAM, BIGRAM = _natural_marginals()


def soft_sequence(length=14, seed=0, temperature=1.0):
    return jax.nn.softmax(jax.random.normal(jax.random.key(seed), (length, 20)) * temperature, -1)


def homopolymer(residue="A", length=14):
    return jnp.zeros((length, 20)).at[:, AMINO_ACIDS.index(residue)].set(1.0)


def call(term, sequence):
    return term(sequence, None, key=jax.random.key(0))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unigram_and_bigram_excess_match_the_formulas(seed):
    x = np.asarray(soft_sequence(seed=seed), np.float64)
    unigram = (np.maximum(x.mean(0) - UNIGRAM, 0) ** 2).sum()
    bigram = (np.maximum(np.einsum("ia,ib->ab", x[:-1], x[1:]) / (len(x) - 1) - BIGRAM, 0) ** 2).sum()
    value, aux = call(UnigramExcess(), jnp.asarray(x, jnp.float32))
    np.testing.assert_allclose(value, unigram, rtol=1e-4)
    assert aux["unigram_excess"] == value
    value, aux = call(BigramExcess(), jnp.asarray(x, jnp.float32))
    np.testing.assert_allclose(value, bigram, rtol=1e-4)
    assert aux["bigram_excess"] == value


def test_only_over_representation_is_penalized():
    below = jnp.tile(jnp.asarray(UNIGRAM) * 0.5, (10, 1))
    assert call(UnigramExcess(), below)[0] == 0
    at_natural = call(UnigramExcess(), jnp.tile(jnp.asarray(UNIGRAM), (10, 1)))[0]
    np.testing.assert_allclose(at_natural, 0, atol=1e-12)
    assert call(UnigramExcess(), homopolymer())[0] > 0
    assert call(BigramExcess(), homopolymer())[0] > 0
    pairs = jnp.tile(jnp.asarray(BIGRAM).sum(0) * 0.5, (10, 1))
    assert call(BigramExcess(natural=jnp.ones((20, 20))), pairs)[0] == 0


@pytest.mark.parametrize("term", [UnigramExcess, BigramExcess])
def test_gradient_lowers_the_over_represented_residue(term):
    x = homopolymer("A")
    grad = jax.grad(lambda s: call(term(), s)[0])(x)
    column = AMINO_ACIDS.index("A")
    assert (grad[:, column] > 0).all()
    assert np.isfinite(grad).all()


def test_bigram_needs_two_positions():
    with pytest.raises(ValueError, match="at least two"):
        call(BigramExcess(), soft_sequence(length=1))


def test_composes_with_structure_losses_and_differentiates_through_an_adapter():
    loss = TinyAdapter(BinderTargetContact() + 2.0 * (UnigramExcess() + BigramExcess()))
    x, keys = inputs(2)
    x = x * 0 + homopolymer("A", 2)
    (values, aux), grad = batch_value_and_grad(loss, x, keys)
    assert values.shape == (2,)
    assert np.isfinite(values).all()
    assert np.isfinite(grad).all()
    assert (aux["1"]["unigram_excess"] > 0).all()
    assert (aux["2"]["bigram_excess"] > 0).all()
