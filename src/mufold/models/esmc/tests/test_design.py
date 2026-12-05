import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmc import EsmcDesigner, FeatureTerm, amino_acid_probabilities
from mufold.models.esmc.design import Reduction, _masked_naturalness, _naturalness_positions, _tokens

from .test_parity import fixture, load, masked_lm, sae_layer


@pytest.fixture(scope="module")
def setup():
    model = masked_lm().add_sae_models([load(sae_layer(), fixture("sae"))])
    p = jax.nn.softmax(jax.random.normal(jax.random.key(13), (2, 5, 20)), axis=-1)
    features = model(soft_tokens=_tokens(p), normalize_sae=True).sae_outputs["layer2"][:, 1:-1]
    active = np.argsort(np.asarray(features.mean(axis=(0, 1))))[-3:]
    reductions: tuple[Reduction, ...] = ("mean", "max", "sum")
    terms = tuple(
        FeatureTerm(int(index), weight=0.5 + i, reduction=reduction, maximize=i != 1)
        for i, (index, reduction) in enumerate(zip(active, reductions, strict=True))
    )
    return EsmcDesigner(model, layer=2), p, terms


@eqx.filter_jit
def original(model, p, terms, weight, positions):
    def objective(p):
        batch, length, _ = p.shape
        residues = amino_acid_probabilities(p)
        bos = jax.nn.one_hot(jnp.zeros((batch, 1), jnp.int32), 64)
        eos = jax.nn.one_hot(jnp.full((batch, 1), 2, jnp.int32), 64)
        tokens = jnp.concatenate((bos, residues, eos), axis=1)
        total = jnp.zeros(batch)
        pooled = {}
        if terms:
            features = model(soft_tokens=tokens, normalize_sae=True).sae_outputs["layer2"][:, 1:-1]
            for term in terms:
                values = features[..., term.feature]
                value = {"mean": jnp.mean, "max": jnp.max, "sum": jnp.sum}[term.reduction](values, axis=1)
                pooled[term.feature] = value
                total += (-1 if term.maximize else 1) * term.weight * value

        def score(i):
            masked = tokens.at[:, i + 1].set(jax.nn.one_hot(32, 64))
            logits = model(soft_tokens=masked, compute_sae=False).logits[:, i + 1]
            return -(residues[:, i] * jax.nn.log_softmax(logits)).sum(axis=-1)

        all_nll = jax.lax.map(score, jnp.arange(length))
        naturalness = all_nll[positions].mean(axis=0)
        total += weight * naturalness
        return total.sum(), (total, pooled, naturalness)

    (_, aux), grad = jax.value_and_grad(objective, has_aux=True)(p)
    return *aux, grad


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("chunk", [1, 2, 4, 8])
def test_exact_values_and_gradients_match_original(setup, chunk):
    designer, p, terms = setup
    expected, pooled, naturalness, grad = original(designer.model, p, terms, 0.1, jnp.arange(5))
    out = designer.loss_and_grad(p, terms, naturalness_weight=0.1, mask_batch_size=chunk)
    close(out.total, expected)
    close(out.naturalness, naturalness)
    close(out.grad, grad)
    assert float(jnp.linalg.norm(out.grad)) > 0.1
    for feature, value in pooled.items():
        close(out.pooled[feature], value)


def test_sampled_scores_keep_single_masks_and_context_gradients(setup):
    designer, p, _ = setup
    key = jax.random.key(31)
    positions = jax.random.permutation(key, 5)[:2]
    expected, _, naturalness, grad = original(designer.model, p, (), 0.1, positions)
    out = designer.loss_and_grad(
        p,
        (),
        naturalness_weight=0.1,
        naturalness_samples=2,
        mask_batch_size=2,
        key=key,
    )
    close(out.total, expected)
    close(out.naturalness, naturalness)
    close(out.grad, grad)
    unscored = np.setdiff1d(np.arange(5), np.asarray(positions))
    assert float(jnp.linalg.norm(out.grad[:, unscored])) > 1e-4
    repeated = designer.loss_and_grad(
        p,
        (),
        naturalness_weight=0.1,
        naturalness_samples=2,
        mask_batch_size=2,
        key=key,
    )
    np.testing.assert_array_equal(repeated.grad, out.grad)


def test_position_estimates_average_to_exact_loss_and_gradient(setup):
    designer, p, _ = setup

    @eqx.filter_jit
    def evaluate(model, p, positions):
        return jax.value_and_grad(lambda p: _masked_naturalness(model, _tokens(p), positions, mask_batch_size=2).sum())(
            p
        )

    losses, gradients = zip(*(evaluate(designer.model, p, jnp.asarray([i])) for i in range(p.shape[1])), strict=True)
    full_loss, full_grad = evaluate(designer.model, p, jnp.arange(p.shape[1]))
    close(jnp.stack(losses).mean(), full_loss)
    close(jnp.stack(gradients).mean(axis=0), full_grad)


def test_batch_scaling_and_single_design_shapes(setup):
    designer, p, terms = setup
    options = {
        "naturalness_weight": 0.1,
        "naturalness_samples": 2,
        "mask_batch_size": 2,
        "key": jax.random.key(3),
    }
    batch = designer.loss_and_grad(p, terms, **options)
    for i, row in enumerate(p):
        single = designer.loss_and_grad(row, terms, **options)
        assert single.total.shape == single.naturalness.shape == ()
        assert single.grad.shape == row.shape
        close(single.total, batch.total[i])
        close(single.naturalness, batch.naturalness[i])
        close(single.grad, batch.grad[i])
        for feature in batch.pooled:
            close(single.pooled[feature], batch.pooled[feature][i])


def test_exact_when_sample_count_covers_all_positions(setup):
    designer, p, _ = setup
    exact = designer.loss_and_grad(p, (), naturalness_weight=1.0, mask_batch_size=2)
    for count in (5, 10):
        out = designer.loss_and_grad(p, (), naturalness_weight=1.0, naturalness_samples=count, mask_batch_size=2)
        close(out.total, exact.total)
        close(out.grad, exact.grad)


def test_sampling_configuration_and_disabled_penalty(setup):
    designer, p, _ = setup
    out = designer.loss_and_grad(p, (), naturalness_samples=2)
    assert out.naturalness is None
    assert out.pooled == {}
    np.testing.assert_array_equal(out.grad, jnp.zeros_like(p))
    with pytest.raises(ValueError, match="explicit PRNG key"):
        designer.loss_and_grad(p, (), naturalness_weight=1.0, naturalness_samples=2)
    with pytest.raises(ValueError, match="naturalness_samples must be positive"):
        designer.loss_and_grad(p, (), naturalness_weight=1.0, naturalness_samples=0)
    with pytest.raises(ValueError, match="mask_batch_size must be positive"):
        designer.loss_and_grad(p, (), mask_batch_size=0)
    indices = _naturalness_positions(32, 8, jax.random.key(0))
    assert len(np.unique(indices)) == 8
    assert np.all((np.asarray(indices) >= 0) & (np.asarray(indices) < 32))
    assert not np.array_equal(indices, _naturalness_positions(32, 8, jax.random.key(1)))
