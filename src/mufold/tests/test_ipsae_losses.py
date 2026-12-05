from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import IPSAE, BinderTargetIPSAE, IPSAEMin, TargetBinderIPSAE
from mufold.tests._design import confidence_output

TERMS = (BinderTargetIPSAE, TargetBinderIPSAE)


def reference(pae, rows, cols, mask, cutoff):
    scores, gradients = [], []
    for i in rows:
        eligible = [j for j in cols if mask[i] and mask[j] and pae[i, j] < cutoff]
        gradient = np.zeros_like(pae)
        if not eligible:
            scores.append(0.0)
        else:
            n = len(eligible)
            d0 = max(1.0, 1.24 * (max(n, 26) - 15) ** (1 / 3) - 1.8)
            values = pae[i, eligible]
            scores.append(np.mean(1 / (1 + (values / d0) ** 2)))
            gradient[i, eligible] = 2 * values / d0**2 / (1 + (values / d0) ** 2) ** 2 / n
        gradients.append(gradient)
    best = int(np.argmax(scores))
    return -scores[best], gradients[best]


@pytest.mark.parametrize("cls", TERMS)
def test_values_and_gradients_follow_alignment_row_counts(cls):
    output = confidence_output(48, 8)
    pae = np.full((48, 48), 20.0, dtype=np.float32)
    for i in range(8):
        pae[i, 8 : 8 + 1 + 5 * i] = 0.8 + i * 0.03
    for i in range(8, 48):
        pae[i, :8] = 1.5 + (i - 8) * 0.1
    output = replace(output, pae=jnp.asarray(pae))
    rows, cols = (
        (output.binder_rows, output.target_rows)
        if cls is BinderTargetIPSAE
        else (output.target_rows, output.binder_rows)
    )
    expected, expected_grad = reference(pae, rows, cols, np.ones(48, bool), 10)
    evaluate = jax.jit(
        jax.value_and_grad(lambda x: cls()(output.full_sequence[:8], replace(output, pae=x), key=jax.random.key(0))[0])
    )
    value, gradient = evaluate(output.pae)
    np.testing.assert_allclose(value, expected, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(gradient, expected_grad, rtol=2e-5, atol=1e-7)
    assert np.linalg.norm(gradient) > 0
    changed = replace(output, asym_id=jnp.zeros(48, dtype=int))
    np.testing.assert_allclose(cls()(output.full_sequence[:8], changed, key=jax.random.key(0))[0], value)


@pytest.mark.parametrize("cls", TERMS)
def test_cutoff_is_strict_and_empty_interfaces_have_zero_gradient(cls):
    output = replace(confidence_output(12, 4), pae=jnp.full((12, 12), 10.0))
    evaluate = jax.jit(
        jax.value_and_grad(lambda x: cls()(output.full_sequence[:4], replace(output, pae=x), key=jax.random.key(0))[0])
    )
    value, gradient = evaluate(output.pae)
    assert value == 0
    np.testing.assert_array_equal(gradient, 0)
    value, aux = cls(pae_cutoff=11)(output.full_sequence[:4], output, key=jax.random.key(0))
    np.testing.assert_allclose(value, -1 / 101, rtol=1e-6)
    np.testing.assert_allclose(next(iter(aux.values())), -value)
    masked = replace(output, token_mask=jnp.zeros(12, bool), pae=jnp.full((12, 12), jnp.nan))
    value, gradient = jax.value_and_grad(
        lambda x: cls()(output.full_sequence[:4], replace(masked, pae=x), key=jax.random.key(0))[0]
    )(masked.pae)
    assert value == 0
    np.testing.assert_array_equal(gradient, 0)


@pytest.mark.parametrize("cls", TERMS)
def test_without_a_cutoff_every_pair_counts_and_the_gradient_is_positive(cls):
    output = confidence_output(12, 4)
    pae = 12 + 0.3 * jnp.arange(12.0)[:, None] + 0.1 * jnp.arange(12.0)[None, :]
    mask = np.ones(12, bool)
    mask[-1] = False
    output = replace(output, pae=pae.at[-1, :].set(jnp.nan).at[:, -1].set(jnp.nan), token_mask=jnp.asarray(mask))
    rows, cols = (
        (output.binder_rows, output.target_rows)
        if cls is BinderTargetIPSAE
        else (output.target_rows, output.binder_rows)
    )

    sequence, key = output.full_sequence[:4], jax.random.key(0)

    def evaluate(term):
        return jax.jit(jax.value_and_grad(lambda x: term(sequence, replace(output, pae=x), key=key)[0]))(output.pae)

    value, gradient = evaluate(cls())
    assert value == 0
    np.testing.assert_array_equal(gradient, 0)
    value, gradient = evaluate(cls(pae_cutoff=None))
    expected, expected_grad = reference(np.asarray(output.pae), np.asarray(rows), np.asarray(cols), mask, np.inf)
    assert value < 0
    np.testing.assert_allclose(value, expected, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(gradient, expected_grad, rtol=2e-5, atol=1e-7)
    best = int(np.asarray(rows)[0])
    real = np.asarray(cols)[mask[np.asarray(cols)]]
    assert (np.asarray(gradient)[best, real] > 0).all()
    assert np.isfinite(gradient).all()


@pytest.mark.parametrize("cls", TERMS)
def test_gradient_reaches_pae_logits_and_matches_finite_differences(cls):
    output = confidence_output(12, 4)
    logits = output.pae_logits - output.pae_bins[None, None, :] / 2

    def forward(x):
        pae = jax.nn.softmax(x, -1) @ output.pae_bins
        return cls()(output.full_sequence[:4], replace(output, pae=pae, pae_logits=x), key=jax.random.key(0))[0]

    value, grad = jax.jit(jax.value_and_grad(forward))(logits)
    assert value < 0
    assert np.isfinite(grad).all()
    assert np.linalg.norm(grad) > 0
    direction = grad / jnp.linalg.norm(grad)
    epsilon = 0.003
    finite = (forward(logits + epsilon * direction) - forward(logits - epsilon * direction)) / (2 * epsilon)
    np.testing.assert_allclose(finite, jnp.sum(grad * direction), rtol=0.005, atol=1e-5)


def test_pae_based_score_is_not_an_expectation_over_bins():
    output = confidence_output(4, 2)
    output = replace(output, pae=jnp.full((4, 4), 2.0))
    value, _ = BinderTargetIPSAE()(output.full_sequence[:2], output, key=jax.random.key(0))
    assert float(value) == pytest.approx(-0.2)
    changed = replace(output, pae_logits=output.pae_logits * 100)
    np.testing.assert_array_equal(
        BinderTargetIPSAE()(output.full_sequence[:2], changed, key=jax.random.key(0))[0], value
    )


@pytest.mark.parametrize("cutoff", [3.0, 10.0, None])
def test_ipsae_is_equal_weight_directional_average_in_value_and_gradient(cutoff):
    output = confidence_output(12, 4)
    pae = jnp.full((12, 12), 20.0).at[:4, 4:].set(2.0).at[4:, :4].set(4.0)
    sequence, key = output.full_sequence[:4], jax.random.key(0)

    def evaluate(term):
        return jax.jit(jax.value_and_grad(lambda x: term(sequence, replace(output, pae=x), key=key), has_aux=True))(pae)

    (value, aux), grad = evaluate(IPSAE(pae_cutoff=cutoff))
    (bt, _), bt_grad = evaluate(BinderTargetIPSAE(pae_cutoff=cutoff))
    (tb, _), tb_grad = evaluate(TargetBinderIPSAE(pae_cutoff=cutoff))
    np.testing.assert_allclose(value, (bt + tb) / 2, atol=1e-7)
    np.testing.assert_allclose(grad, (bt_grad + tb_grad) / 2, atol=1e-7)
    assert bt != tb
    np.testing.assert_allclose(aux["ipsae"], -value)
    np.testing.assert_allclose(aux["bt_ipsae"], -bt)
    np.testing.assert_allclose(aux["tb_ipsae"], -tb)


def test_ipsae_min_takes_the_soft_variant_of_both_directions():
    output = confidence_output(12, 4)
    pae = jnp.full((12, 12), 20.0).at[:4, 4:].set(12.0).at[4:, :4].set(14.0)
    output = replace(output, pae=pae)
    sequence, key = output.full_sequence[:4], jax.random.key(0)
    value, _ = IPSAEMin(pae_cutoff=None)(sequence, output, key=key)
    bt, _ = BinderTargetIPSAE(pae_cutoff=None)(sequence, output, key=key)
    tb, _ = TargetBinderIPSAE(pae_cutoff=None)(sequence, output, key=key)
    np.testing.assert_allclose(value, max(bt, tb), atol=1e-7)
    assert value < 0
    assert IPSAEMin()(sequence, output, key=key)[0] == 0
