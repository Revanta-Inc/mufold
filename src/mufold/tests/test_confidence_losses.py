from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    IPSAE,
    BinderPTMLoss,
    BinderTargetIPSAE,
    BinderTargetIPTM,
    BinderTargetPAE,
    InterfacePDE,
    IPSAEMin,
    IPTMLoss,
    OffTargetIPTM,
    OutputRequirements,
    PLDDTLoss,
    TargetBinderIPSAE,
    TargetBinderPAE,
    WithinBinderPAE,
    pTMEnergy,
)
from mufold.tests._design import confidence_output, output_for

TERMS = (
    PLDDTLoss,
    WithinBinderPAE,
    BinderTargetPAE,
    TargetBinderPAE,
    InterfacePDE,
    BinderTargetIPSAE,
    TargetBinderIPSAE,
    IPSAE,
    IPSAEMin,
    IPTMLoss,
    BinderTargetIPTM,
    BinderPTMLoss,
    pTMEnergy,
)


@pytest.mark.parametrize("cls", TERMS)
def test_padding_reordering_values_and_gradients(cls):
    output = confidence_output()
    if cls in (BinderTargetIPSAE, TargetBinderIPSAE, IPSAE, IPSAEMin):
        output = replace(output, pae=output.pae * 0.4)
    n, padded_n = 25, 30
    indices = jax.random.permutation(jax.random.key(3), padded_n)[:n]
    padded = replace(
        confidence_output(padded_n),
        token_mask=jnp.zeros(padded_n, bool).at[indices].set(True),
        binder_rows=indices[output.binder_rows],
        target_rows=indices[output.target_rows],
        plddt_token=jnp.full(padded_n, 1000.0).at[indices].set(output.plddt_token),
        pae=jnp.full((padded_n, padded_n), 1000.0).at[indices[:, None], indices[None, :]].set(output.pae),
        pde=jnp.full((padded_n, padded_n), 1000.0).at[indices[:, None], indices[None, :]].set(output.pde),
        pae_logits=jnp.full((padded_n, padded_n, 64), 10.0)
        .at[indices[:, None], indices[None, :]]
        .set(output.pae_logits),
    )
    logit_terms = (IPTMLoss, BinderTargetIPTM, BinderPTMLoss, pTMEnergy)
    field = (
        "pae_logits"
        if cls in logit_terms
        else "plddt_token"
        if cls is PLDDTLoss
        else "pde"
        if cls is InterfacePDE
        else "pae"
    )
    seq, key = output.full_sequence[output.binder_rows], jax.random.key(0)

    def evaluate(out):
        return jax.value_and_grad(lambda v: cls()(seq, replace(out, **{field: v}), key=key)[0])(getattr(out, field))

    value, grad = evaluate(output)
    padded_value, padded_grad = evaluate(padded)
    selected = padded_grad[indices] if field == "plddt_token" else padded_grad[indices[:, None], indices[None, :]]
    np.testing.assert_allclose(value, padded_value, atol=2e-6)
    np.testing.assert_allclose(grad, selected, atol=2e-6)
    valid = padded.token_mask if field == "plddt_token" else padded.token_mask[:, None] & padded.token_mask[None, :]
    np.testing.assert_array_equal(padded_grad[~valid], 0)


def test_directional_pae_and_diagonal_normalization():
    output = confidence_output(12)
    seq, key = output.full_sequence[:8], jax.random.key(0)
    assert BinderTargetPAE()(seq, output, key=key)[0] != TargetBinderPAE()(seq, output, key=key)[0]
    output = replace(output, pae=jnp.ones((12, 12)))
    np.testing.assert_allclose(WithinBinderPAE(target=0)(seq, output, key=key)[0], 7 / 8)


@pytest.mark.parametrize(
    ("mean_pae", "target", "expected"),
    [(4.0, 6.0, 0.0), (6.0, 6.0, 0.0), (8.0, 6.0, 2.0), (8.0, 9.0, 0.0), (8.0, 3.0, 5.0)],
)
def test_within_binder_pae_hinge_values_and_gradients(mean_pae, target, expected):
    output = confidence_output(5, binder_length=3)
    pairs = (jnp.array([0, 1]), jnp.array([1, 0]))
    pae = jnp.full((5, 5), jnp.nan).at[pairs].set(2 * mean_pae).at[jnp.diag_indices(5)].set(1000.0)
    output = replace(output, pae=pae, token_mask=jnp.array([1, 1, 0, 1, 1], bool))
    term = WithinBinderPAE() if target == 6.0 else WithinBinderPAE(target=target)
    sequence, key = output.full_sequence[output.binder_rows], jax.random.key(0)
    (value, metrics), gradient = jax.jit(
        jax.value_and_grad(lambda x: term(sequence, replace(output, pae=x), key=key), has_aux=True)
    )(pae)
    np.testing.assert_allclose(value, expected)
    np.testing.assert_allclose(metrics["bb_pae"], mean_pae)
    expected_gradient = jnp.zeros((5, 5)).at[pairs].set(0.25 if mean_pae > target else 0.0)
    np.testing.assert_array_equal(gradient, expected_gradient)


def test_directional_pae_keeps_the_epitope_alone():
    output = confidence_output(12)
    seq, key = output.full_sequence[output.binder_rows], jax.random.key(0)
    epitope = (0, 2)
    rows, binder = output.target_rows[jnp.asarray(epitope)], output.binder_rows
    np.testing.assert_allclose(
        TargetBinderPAE(epitope_idx=epitope)(seq, output, key=key)[0],
        output.pae[rows[:, None], binder].mean(),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        BinderTargetPAE(epitope_idx=epitope)(seq, output, key=key)[0],
        output.pae[binder[:, None], rows].mean(),
        rtol=1e-6,
    )
    with pytest.raises(ValueError, match="nonempty"):
        TargetBinderPAE(epitope_idx=())(seq, output, key=key)


def test_ptm_energy_reads_both_interface_directions_and_only_them():
    output = confidence_output(12, binder_length=3)
    sequence, key = output.full_sequence[:3], jax.random.key(0)
    (value, aux), gradient = jax.jit(
        jax.value_and_grad(
            lambda logits: pTMEnergy()(sequence, replace(output, pae_logits=logits), key=key), has_aux=True
        )
    )(output.pae_logits)
    np.testing.assert_array_equal(aux["pTMEnergy"], value)
    binder = jnp.arange(12) < 3
    pairs = binder[:, None] != binder[None, :]
    np.testing.assert_array_equal(gradient[~pairs], 0)
    assert float(jnp.abs(gradient[:3, 3:]).sum()) > 0
    assert float(jnp.abs(gradient[3:, :3]).sum()) > 0
    np.testing.assert_allclose(gradient.sum(-1)[pairs], 0, atol=1e-6)


@pytest.mark.parametrize("offset", [-1000.0, 1000.0])
def test_ptm_energy_is_the_log_expected_tm_kernel_whatever_the_logits_level(offset):
    output = confidence_output(12, binder_length=3)
    sequence, key = output.full_sequence[:3], jax.random.key(0)
    term = pTMEnergy()
    value, aux = term(sequence, output, key=key)
    shifted, _ = term(sequence, replace(output, pae_logits=output.pae_logits.at[:3, 3:].add(offset)), key=key)
    np.testing.assert_allclose(shifted, value, atol=1e-5)
    np.testing.assert_array_equal(aux["pTMEnergy"], value)
    d0 = 1.24 * (19 - 15) ** (1 / 3) - 1.8
    kernel = 1 / (1 + np.square(np.asarray(output.pae_bins)) / d0**2)
    expected = np.log(np.asarray(jax.nn.softmax(output.pae_logits, -1)) @ kernel)
    binder = np.arange(12) < 3
    pairs = binder[:, None] != binder[None, :]
    np.testing.assert_allclose(value, -expected[pairs].mean(), rtol=1e-5)
    assert float(value) >= 0


def test_ptm_energy_excludes_masked_rows_from_interface():
    output = confidence_output()
    output = replace(output, token_mask=output.token_mask.at[jnp.array([0, 24])].set(False))
    filtered = replace(output, binder_rows=output.binder_rows[1:], target_rows=output.target_rows[:-1])
    sequence, key = output.full_sequence[1:8], jax.random.key(0)

    def evaluate(out):
        return jax.value_and_grad(lambda v: pTMEnergy()(sequence, replace(out, pae_logits=v), key=key)[0])(
            out.pae_logits
        )

    actual = evaluate(output)
    expected = evaluate(filtered)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6)
    valid = output.token_mask.astype(bool)
    np.testing.assert_array_equal(actual[1][~(valid[:, None] & valid[None, :])], 0)


@pytest.mark.parametrize("field", ["pae_logits", "pae_bins"])
def test_ptm_energy_requires_both_pae_outputs(field):
    output = replace(confidence_output(), **{field: None})
    with pytest.raises(ValueError, match="pTMEnergy requires pae_logits and pae_bins"):
        pTMEnergy()(output.full_sequence[:8], output, key=jax.random.key(0))


@pytest.mark.parametrize("cls", TERMS)
def test_requires_confidence_and_reports_missing_outputs(cls):
    term = cls()
    assert term.requires_confidence
    output = output_for(jnp.zeros((12, 12, 64)), 8)
    with pytest.raises(ValueError, match=r"requires?"):
        term(output.full_sequence[:8], output, key=jax.random.key(0))


def test_off_target_iptm_is_a_hinge_on_the_binder_target_score():
    output = confidence_output(12, binder_length=3)
    sequence, key = output.full_sequence[:3], jax.random.key(0)
    score = -BinderTargetIPTM()(sequence, output, key=key)[0]
    below, above = score - 0.1, score + 0.1
    value, metrics = OffTargetIPTM(below)(sequence, output, key=key)
    np.testing.assert_allclose(value, 0.1, atol=1e-6)
    np.testing.assert_array_equal(metrics["off_target_iptm"], score)
    np.testing.assert_array_equal(OffTargetIPTM(above)(sequence, output, key=key)[0], 0)
    assert OffTargetIPTM(0.5).requirements == OutputRequirements(pae_logits=True)


def test_off_target_iptm_has_no_gradient_below_the_ceiling_and_lowers_the_score_above_it():
    output = confidence_output(12, binder_length=3)
    sequence, key = output.full_sequence[:3], jax.random.key(0)

    def gradient(term):
        return jax.grad(lambda logits: term(sequence, replace(output, pae_logits=logits), key=key)[0])(
            output.pae_logits
        )

    score = -BinderTargetIPTM()(sequence, output, key=key)[0]
    np.testing.assert_array_equal(gradient(OffTargetIPTM(score + 0.1)), 0)
    np.testing.assert_allclose(gradient(OffTargetIPTM(score - 0.1)), -gradient(BinderTargetIPTM()), atol=1e-7)
    assert float(jnp.abs(gradient(OffTargetIPTM(score - 0.1))).sum()) > 0


def test_interface_pde_modes_selections_and_masked_nans():
    output = confidence_output(6, binder_length=3)
    # Deliberately asymmetric PDE with NaNs on masked token row 2 to test symmetrization and NaN-safe gradients.
    pde = jnp.full((6, 6), 10.0)
    pde = pde.at[0, 3].set(0.4).at[3, 0].set(0.8)  # sym = 0.6 (smallest)
    pde = pde.at[1, 4].set(1.2).at[4, 1].set(1.2)  # sym = 1.2 (2nd)
    pde = pde.at[0, 5].set(3.0).at[5, 0].set(3.0)  # sym = 3.0 (3rd)
    pde = pde.at[2, :].set(jnp.nan).at[:, 2].set(jnp.nan)
    output = replace(output, pde=pde, token_mask=jnp.array([1, 1, 0, 1, 1, 1], bool))
    seq, key = output.full_sequence[output.binder_rows], jax.random.key(0)

    def eval_vg(term):
        return jax.jit(jax.value_and_grad(lambda x: term(seq, replace(output, pde=x), key=key), has_aux=True))(pde)

    (v1, m1), g1 = eval_vg(InterfacePDE(top_k=1))
    np.testing.assert_allclose(v1, 0.6, atol=1e-6)
    np.testing.assert_allclose(m1["min_ipde"], 0.6, atol=1e-6)
    expected_g1 = jnp.zeros((6, 6)).at[0, 3].set(0.5).at[3, 0].set(0.5)
    np.testing.assert_allclose(g1, expected_g1, atol=1e-6)

    (v2, _), g2 = eval_vg(InterfacePDE(top_k=2))
    np.testing.assert_allclose(v2, 0.9, atol=1e-6)
    assert np.isfinite(g2).all()
    np.testing.assert_array_equal(np.asarray(g2)[2, :], 0)
    np.testing.assert_array_equal(np.asarray(g2)[:, 2], 0)

    # top_k larger than the 6 valid interface pairs averages only finite valid pairs and matches top_k=None.
    (v_over, _), g_over = eval_vg(InterfacePDE(top_k=32))
    (v_all, _), g_all = eval_vg(InterfacePDE(top_k=None))
    np.testing.assert_allclose(v_over, v_all, atol=1e-6)
    np.testing.assert_allclose(g_over, g_all, atol=1e-6)

    # Paratope / epitope subselection
    v_sub, m_sub = InterfacePDE(top_k=1, paratope_idx=(1,), epitope_idx=(1, 2))(seq, output, key=key)
    np.testing.assert_allclose(v_sub, 1.2, atol=1e-6)
    np.testing.assert_allclose(m_sub["min_ipde"], 1.2, atol=1e-6)

    # Empty target or all-masked NaN interface returns zero with finite zero gradients.
    for edge in (
        replace(output, target_rows=jnp.zeros((0,), jnp.int32)),
        replace(output, token_mask=jnp.zeros(6, bool), pde=jnp.full((6, 6), jnp.nan)),
    ):
        for tk in (1, 16, None):
            (ve, me), ge = jax.jit(
                jax.value_and_grad(
                    lambda x, _e=edge, _k=tk: InterfacePDE(top_k=_k)(seq, replace(_e, pde=x), key=key),
                    has_aux=True,
                )
            )(edge.pde)
            np.testing.assert_array_equal(ve, 0.0)
            np.testing.assert_array_equal(me["min_ipde"], 0.0)
            np.testing.assert_array_equal(ge, 0.0)

    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="top_k"):
            InterfacePDE(top_k=bad)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="paratope_idx"):
        InterfacePDE(paratope_idx=())(seq, output, key=key)
    with pytest.raises(ValueError, match="epitope_idx"):
        InterfacePDE(epitope_idx=())(seq, output, key=key)
    with pytest.raises(ValueError, match="epitope_idx"):
        InterfacePDE(epitope_idx=(3,))(seq, output, key=key)
