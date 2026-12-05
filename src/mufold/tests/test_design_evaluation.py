from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    ActualRadiusOfGyration,
    BinderTargetContact,
    EvaluationOptions,
    GradientPolicy,
    IPTMLoss,
    OutputCapabilities,
    OutputConventions,
    OutputLoss,
    OutputRequirements,
    PLDDTLoss,
    batch_value_and_grad,
    evaluation,
    validate_output,
)
from mufold.design.validation import (
    check_batch_independence,
    check_directional_derivatives,
    check_gradient_boundary,
    check_native_parity,
    tangent_direction,
)
from mufold.tests._design import TinyAdapter, inputs


class SampledLoss(OutputLoss):
    @property
    def requirements(self):
        return OutputRequirements(coordinates=True)

    def __call__(self, sequence, output, *, key):
        value = (sequence * jnp.arange(20)).sum() * jax.random.uniform(key) + output.structure_coordinates.mean()
        return value, {"value": value}


@pytest.mark.parametrize("batch_size", [None, 1, 2])
def test_batch_independence_and_directional_derivatives(batch_size):
    loss = TinyAdapter(BinderTargetContact(), evaluation=EvaluationOptions(batch_size=batch_size))
    x, keys = inputs()
    check_batch_independence(loss, x, keys, alternative=TinyAdapter(BinderTargetContact()))
    (_, _), gradient = batch_value_and_grad(loss, x, keys)
    direction = tangent_direction(gradient)
    check_directional_derivatives(
        lambda p: loss(p, key=keys)[0].sum(), x, gradient, direction, epsilons=(0.003,), atol=3e-4
    )


def test_actual_radius_of_gyration_requires_coordinate_gradients():
    terms = BinderTargetContact() + ActualRadiusOfGyration(4.0)
    assert terms.requirements.coordinate_gradients
    assert not BinderTargetContact().requirements.coordinate_gradients
    with pytest.raises(ValueError, match="coordinate_gradients=True"):
        TinyAdapter(terms)
    loss = TinyAdapter(terms, gradients=GradientPolicy(coordinate_gradients=True))
    x, keys = inputs(1)
    (_, _), gradient = batch_value_and_grad(loss, x, keys)
    assert np.abs(gradient).max() > 0


def test_additional_output_requirements_validate_products_and_the_existing_gradient_policy():
    loss = TinyAdapter(BinderTargetContact())
    loss.validate_requirements(OutputRequirements(coordinates=True))
    with pytest.raises(ValueError, match="plddt_ca"):
        loss.validate_requirements(OutputRequirements(plddt_ca=True))
    with pytest.raises(ValueError, match="coordinate_gradients=True"):
        loss.validate_requirements(ActualRadiusOfGyration(4.0).requirements)
    assert not loss.gradients.coordinate_gradients


@pytest.mark.parametrize("batch_size", [None, 1, 2])
@pytest.mark.parametrize("coordinate_gradients", [False, True])
def test_backward_microbatching_preserves_values_aux_and_gradients(batch_size, coordinate_gradients):
    options = EvaluationOptions(batch_size=batch_size, num_samples=2)
    policy = GradientPolicy(coordinate_gradients=coordinate_gradients)
    terms = BinderTargetContact() + SampledLoss() + PLDDTLoss()
    mapped = TinyAdapter(terms, evaluation=options, gradients=policy)
    joint = TinyAdapter(terms, evaluation=replace(options, gradient_batching="joint"), gradients=policy)
    x, keys = inputs(3)
    result = batch_value_and_grad(mapped, x, keys)
    reference = batch_value_and_grad(joint, x, keys)
    for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(reference), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    for i in range(3):
        single = batch_value_and_grad(mapped, x[i : i + 1], keys[i : i + 1])
        np.testing.assert_allclose(result[1][i], single[1][0], rtol=2e-5, atol=2e-6)


def test_isolated_matches_the_direct_call_in_values_gradients_and_under_jit():
    def fn(args):
        x, key = args
        value = (jnp.tanh(x) * jax.random.normal(key, x.shape)).sum()
        return value, {"count": jnp.arange(3), "positive": value > 0, "doubled": x * 2}

    x, key = jnp.linspace(-1, 1, 6).reshape(2, 3), jax.random.key(0)
    direct = fn((x, key))
    for actual, expected in zip(
        jax.tree.leaves(evaluation.isolated(fn, (x, key))), jax.tree.leaves(direct), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    under_jit = jax.jit(lambda x, key: evaluation.isolated(fn, (x, key)))(x, key)
    for actual, expected in zip(jax.tree.leaves(under_jit), jax.tree.leaves(direct), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
    gradient = jax.grad(lambda x: evaluation.isolated(fn, (x, key))[0])(x)
    np.testing.assert_allclose(gradient, jax.grad(lambda x: fn((x, key))[0])(x), rtol=1e-6)


def test_isolated_traces_the_function_once():
    calls = []

    def fn(args):
        calls.append(1)
        return (args[0] * 2).sum()

    jax.jit(lambda x: evaluation.isolated(fn, (x,)))(jnp.ones(3))
    assert len(calls) == 1


@pytest.mark.parametrize(("batch", "batch_size"), [(1, 1), (2, 2), (1, 3)])
@pytest.mark.parametrize("gradient_batching", ["mapped", "joint"])
def test_single_microbatch_isolation_preserves_values_aux_and_gradients(
    monkeypatch, batch, batch_size, gradient_batching
):
    # Run eagerly so the changed gate is visible outside the JIT cache.
    terms = BinderTargetContact() + SampledLoss() + PLDDTLoss()
    options = EvaluationOptions(batch_size=batch_size, num_samples=2, gradient_batching=gradient_batching)
    loss = TinyAdapter(terms, evaluation=options)
    x, keys = inputs(batch)
    monkeypatch.setattr(evaluation, "_isolates", lambda: False)
    reference = (loss(x, key=keys), loss.value_and_grad(x, key=keys))
    monkeypatch.setattr(evaluation, "_isolates", lambda: True)
    result = (loss(x, key=keys), loss.value_and_grad(x, key=keys))
    for actual, expected in zip(jax.tree.leaves(result), jax.tree.leaves(reference), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_only_an_evaluation_that_would_not_loop_is_isolated(monkeypatch):
    loss = TinyAdapter(BinderTargetContact(), evaluation=EvaluationOptions(batch_size=1))

    def lowered(batch, adapter=loss):
        x, keys = inputs(batch)
        return jax.jit(lambda x, keys: adapter.value_and_grad(x, key=keys)).lower(x, keys).as_text()

    monkeypatch.setattr(evaluation, "_isolates", lambda: True)
    assert "stablehlo.case" in lowered(1)
    assert "stablehlo.case" not in lowered(3)
    vmapped = TinyAdapter(BinderTargetContact(), evaluation=EvaluationOptions(batch_size=None))
    assert "stablehlo.case" not in lowered(1, vmapped)
    monkeypatch.setattr(evaluation, "_isolates", lambda: False)
    assert "stablehlo.case" not in lowered(1)


@pytest.mark.parametrize("num_samples", [1, 3])
@pytest.mark.parametrize("randomness", ["independent", "boltz2_legacy"])
@pytest.mark.parametrize("sample_aux", ["always", "multiple"])
def test_sample_reduction_and_historical_random_keys(num_samples, randomness, sample_aux):
    loss = TinyAdapter(
        SampledLoss(),
        evaluation=EvaluationOptions(num_samples=num_samples, randomness=randomness, sample_aux=sample_aux),
    )
    x, keys = inputs(1)
    (values, aux), grad = batch_value_and_grad(loss, x, keys)
    k = keys[0] if randomness == "boltz2_legacy" else jax.random.split(keys[0], 3)[2]
    loss_keys = k[None] if randomness == "boltz2_legacy" and num_samples == 1 else jax.random.split(k, num_samples)
    coefficient = jax.vmap(jax.random.uniform)(loss_keys).mean()
    np.testing.assert_allclose(grad, jnp.broadcast_to(coefficient * jnp.arange(20), x.shape), rtol=1e-6)
    if sample_aux == "always" or num_samples > 1:
        assert aux["samples"]["value"].shape == (1, num_samples)
        np.testing.assert_allclose(values, aux["samples"]["value"].mean(-1))
    else:
        np.testing.assert_array_equal(values, aux["value"])
    repeated = eqx.filter_jit(lambda f, p, k: f(p, key=k))(loss, x, keys)
    check_native_parity((values, aux), repeated, atol=2e-6)


def test_stage_skipping_and_trunk_shared_by_composed_losses(monkeypatch):
    calls = []
    for name in ("trunk", "sample", "output"):
        method = getattr(TinyAdapter, name)

        def record(self, *args, _name=name, _method=method, **kwargs):
            calls.append(_name)
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(TinyAdapter, name, record)
    x, keys = inputs(1)
    TinyAdapter(BinderTargetContact() + 2 * BinderTargetContact())(x, key=keys)
    assert calls == ["trunk", "output"]
    calls.clear()
    TinyAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=EvaluationOptions(num_samples=3))(x, key=keys)
    assert calls == ["trunk", "sample", "output"]


def test_confidence_retains_trunk_gradient_and_coordinate_policy():
    loss = TinyAdapter(PLDDTLoss())
    full = TinyAdapter(PLDDTLoss(), gradients=GradientPolicy(coordinate_gradients=True))
    x, keys = inputs(1)
    coords = loss.sample(loss.trunk(x[0], key=keys[0]), key=keys[0])

    def frozen(adapter, p, k, xyz):
        return adapter.evaluate_one(p, key=k, coordinates=xyz)[0]

    check_gradient_boundary(eqx.Partial(frozen, loss, x[0], keys[0]), eqx.Partial(frozen, full, x[0], keys[0]), coords)
    gradient = jax.grad(lambda p: frozen(loss, p, keys[0], coords))(x[0])
    assert np.linalg.norm(gradient) > 0
    check_directional_derivatives(
        lambda p: frozen(loss, p, keys[0], coords), x[0], gradient, tangent_direction(gradient)
    )
    model_grad = eqx.filter_grad(lambda f: frozen(f, x[0], keys[0], coords))(loss)
    assert np.linalg.norm(model_grad.weights) > 0


def test_precise_requirements_and_early_capability_validation():
    required = (BinderTargetContact() + PLDDTLoss() + IPTMLoss()).requirements
    assert required == OutputRequirements(distogram=True, plddt=True, pae_logits=True)
    assert required.structure
    assert required.confidence
    assert PLDDTLoss().requires_confidence
    with pytest.raises(ValueError, match="pae_logits"):
        TinyAdapter(IPTMLoss())
    with pytest.raises(ValueError, match="Angstrom"):
        OutputCapabilities(OutputRequirements(), OutputConventions(distance_unit="nm")).validate(OutputRequirements())
    with pytest.raises(ValueError, match="representative"):
        OutputCapabilities(OutputRequirements(plddt=True)).validate(PLDDTLoss().requirements)


def test_adapter_cannot_silently_change_declared_output_conventions():
    class WrongConvention(TinyAdapter):
        __init__ = TinyAdapter.__init__

        def output(self, state, coordinates, *, requirements):
            out = super().output(state, coordinates, requirements=requirements)
            return replace(out, conventions=OutputConventions(plddt="ca"))

    x, keys = inputs(1)
    with pytest.raises(ValueError, match="declared capabilities"):
        WrongConvention(BinderTargetContact())(x, key=keys)


def test_output_shape_units_and_padding_contract():
    loss = TinyAdapter(SampledLoss() + PLDDTLoss())
    x, keys = inputs(1)
    state = loss.trunk(x[0], key=keys[0])
    out = loss.output(state, loss.sample(state, key=keys[0])[0], requirements=loss.terms.requirements)
    required = loss.terms.requirements | OutputRequirements(distogram=True, backbone=True)
    validate_output(out, required, check_values=True)
    for changed, message in (
        ({"plddt": out.plddt * 100 + 1}, "pLDDT"),
        ({"binder_rows": jnp.array([4])}, "padding"),
        ({"target_rows": out.binder_rows}, "disjoint"),
        ({"distogram_bins": jnp.ones(3)}, "distogram_bins"),
        ({"structure_mask": None}, "structure_mask"),
        ({"token_mask": jnp.ones(5) * 2}, "binary"),
        ({"pae": jnp.full((5, 5), jnp.nan)}, "nonfinite"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_output(replace(out, **changed), required, check_values=True)


@pytest.mark.parametrize(
    "kwargs", [{"num_samples": 0}, {"batch_size": 0}, {"recycling_steps": -1}, {"sampling_steps": 1.5}]
)
def test_invalid_evaluation_options(kwargs):
    with pytest.raises(ValueError, match="invalid"):
        EvaluationOptions(**kwargs)


def test_invalid_batch_and_sample_shapes():
    loss = TinyAdapter(SampledLoss())
    x, keys = inputs(1)
    for p, k in ((x[0], keys), (x, keys[0]), (x, keys[:0]), (x[:0], keys[:0])):
        with pytest.raises(ValueError, match=r"expected|key"):
            loss(p, key=k)
    with pytest.raises(ValueError, match="sampled coordinates"):
        loss.evaluate_one(x[0], key=keys[0], coordinates=jnp.zeros((2, 20, 3)))


def test_argmax_and_simplex_guards_in_derivative_checks():
    p = jnp.full((1, 20), 0.05)
    direction = tangent_direction(jnp.arange(20.0)[None])
    with pytest.raises(ValueError, match="argmax"):
        check_directional_derivatives(lambda p: p.sum(), p, jnp.ones_like(p), direction, preserve_argmax=True)
    with pytest.raises(ValueError, match="simplex"):
        check_directional_derivatives(lambda p: p.sum(), p, jnp.ones_like(p), direction, epsilons=(10,))
    with pytest.raises(AssertionError, match="mismatch"):
        check_directional_derivatives(lambda p: (p * direction).sum(), p, jnp.zeros_like(p), direction)


def test_structure_only_backend_does_not_need_distogram():
    class StructureOnly(TinyAdapter):
        __init__ = TinyAdapter.__init__

        @property
        def capabilities(self):
            return OutputCapabilities(OutputRequirements(backbone=True, coordinates=True))

        def output(self, state, coordinates, *, requirements):
            out = super().output(state, coordinates, requirements=requirements)
            return replace(out, distogram_logits=None, distogram_bins=None)

    x, keys = inputs(1)
    values, _ = StructureOnly(SampledLoss())(x, key=keys)
    assert np.isfinite(values).all()
    with pytest.raises(ValueError, match="distogram"):
        StructureOnly(BinderTargetContact())


def test_evaluation_precision_is_scoped_to_adapter_trace():
    traces = []

    class PrecisionAdapter(TinyAdapter):
        __init__ = TinyAdapter.__init__

        def trunk(self, sequence, *, key):
            traces.append(jax.config.jax_default_matmul_precision)
            return super().trunk(sequence, key=key)

    x, keys = inputs(batch=1)
    with jax.default_matmul_precision("default"):
        for precision in ("highest", None):
            adapter = PrecisionAdapter(BinderTargetContact(), evaluation=EvaluationOptions(matmul_precision=precision))
            batch_value_and_grad(adapter, x, keys)
            assert jax.config.jax_default_matmul_precision == "default"
    assert traces == ["highest", "default"]
    with pytest.raises(ValueError, match="matmul_precision"):
        EvaluationOptions(matmul_precision="typo")  # ty: ignore[invalid-argument-type]
