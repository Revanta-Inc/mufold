import functools
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    BigramExcess,
    BinderTargetContact,
    BinderTargetIPTM,
    Constraint,
    DistogramCE,
    EvaluationOptions,
    GradientPolicy,
    OffTargetIPTM,
    OutputCapabilities,
    OutputLoss,
    OutputRequirements,
    PairContacts,
    PairDistanceRange,
    PLDDTLoss,
    PooledDistogramLoss,
    StraightThrough,
    TargetTemplateRMSD,
    TelemetryBatch,
    WithinBinderContact,
    WithinBinderPAE,
)
from mufold.design.bo.telemetry import ScalarLossAdapter, StructureTelemetryAdapter, adapt_objective, constraint_labels
from mufold.design.constraint import promote_guardrails
from mufold.design.losses import BatchLoss
from mufold.design.optimizers import batch_value_and_grad
from mufold.tests._design import TinyAdapter, confidence_output, inputs

KEY = jax.random.key(0)
ONE_SAMPLE = EvaluationOptions(num_samples=1, batch_size=None)


class ConfidentAdapter(TinyAdapter):
    """TinyAdapter with PAE and distogram boundaries. ``trunks`` counts traced folding passes."""

    trunks = 0

    @property
    def capabilities(self):
        return OutputCapabilities(
            OutputRequirements(
                distogram=True, backbone=True, coordinates=True, plddt_token=True, pae=True, pae_logits=True
            )
        )

    def trunk(self, sequence, *, key):
        ConfidentAdapter.trunks += 1
        return super().trunk(sequence, key=key)

    def output(self, state, coordinates, *, requirements):
        out = super().output(state, coordinates, requirements=requirements)
        # Confidence varies by sample, so aggregation over samples is visible.
        s = state[1] + (0.0 if coordinates is None else coordinates.mean())
        logits = (s[:, None, None] + s[None, :, None]) * jnp.linspace(-0.5, 0.5, 8)
        bins = jnp.linspace(0.5, 31.5, 8)
        return replace(
            out,
            pae=(jax.nn.softmax(logits, axis=-1) * bins).sum(-1),
            pae_logits=logits,
            pae_bins=bins,
            distogram_boundaries=jnp.array([4.0, 10.0, 22.0]),
        )


class ResidueFraction(BatchLoss):
    """A standalone scorer: the fraction of one amino acid."""

    index: int = 0

    def __call__(self, x, *, key):
        value = x[..., self.index].mean(-1)
        return value, {"fraction": value}


def one_hot_inputs(batch=3):
    _, keys = inputs(batch)
    tokens = jax.random.randint(jax.random.key(8), (batch, 2), 0, 20)
    return jax.nn.one_hot(tokens, 20), keys


def test_constraint_is_a_hinge_with_the_terms_gradient():
    output, sequence = confidence_output(), jnp.full((8, 20), 0.05)
    score = BinderTargetIPTM()(sequence, output, key=KEY)[0]
    for slack in (-0.1, 0.1):
        term = Constraint(BinderTargetIPTM(), upper=float(score) + slack)
        value, metrics = term(sequence, output, key=KEY)
        np.testing.assert_allclose(value, max(-slack, 0), atol=1e-6)
        assert set(metrics) == {"bt_iptm"}
        gradient = jax.grad(lambda pae, t=term: t(sequence, replace(output, pae_logits=pae), key=KEY)[0])
        plain = jax.grad(lambda pae: BinderTargetIPTM()(sequence, replace(output, pae_logits=pae), key=KEY)[0])
        expected = plain(output.pae_logits) * (slack < 0)
        np.testing.assert_allclose(gradient(output.pae_logits), expected, atol=1e-7)
    assert Constraint(PLDDTLoss(), upper=0.0).requirements == PLDDTLoss().requirements
    assert Constraint(WithinBinderContact(), upper=0.0).distogram_cutoffs == (14.0,)


def test_wrapping_a_hinge_bounds_its_raw_metric():
    output, sequence = confidence_output(), jnp.full((8, 20), 0.05)
    for hinge, name in ((OffTargetIPTM(0.01), "off_target_iptm"), (WithinBinderPAE(0.5), "bb_pae")):
        value, metrics = hinge(sequence, output, key=KEY)
        raw, upper, _ = Constraint(hinge, upper=0.2).constraint_spec(sequence, output, key=KEY)
        np.testing.assert_allclose(raw, metrics[name])
        assert float(value) > 0
        np.testing.assert_allclose(
            Constraint(hinge, upper=0.2)(sequence, output, key=KEY)[0], max(float(value) - 0.2, 0), atol=1e-6
        )
        np.testing.assert_allclose(raw - upper, value - 0.2, atol=1e-6)


def test_constraint_rejects_bounds_and_nestings_that_would_hide_the_metric():
    pairs = [[0, 2]]
    with pytest.raises(ValueError, match="can never be met"):
        Constraint(PairContacts(pairs, cutoff=8.0), upper=0.0)
    Constraint(PairContacts(pairs, cutoff=8.0), upper=0.06)
    Constraint(PairContacts(pairs, cutoff=8.0, target_probability=1.0), upper=0.0)
    with pytest.raises(ValueError, match="never negative"):
        Constraint(OffTargetIPTM(0.3), upper=-0.1)
    with pytest.raises(ValueError, match="another Constraint"):
        Constraint(Constraint(PLDDTLoss(), upper=0.0), upper=0.0)
    with pytest.raises(ValueError, match="constrain each term"):
        Constraint(PLDDTLoss() + OffTargetIPTM(0.3), upper=0.0)
    with pytest.raises(ValueError, match="constrain each term"):
        Constraint(ResidueFraction(0) + Constraint(ResidueFraction(1), upper=0.1), upper=0.0)
    with pytest.raises(ValueError, match="finite scalar"):
        Constraint(PLDDTLoss(), upper=float("nan"))
    with pytest.raises(TypeError, match="OutputLoss or a BatchLoss"):
        Constraint(lambda x: x, upper=0.0)
    member = ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE)
    pool = PooledDistogramLoss((member, member), names=("a", "b"), output_loss=BinderTargetContact())
    with pytest.raises(ValueError, match="inside PooledDistogramLoss"):
        Constraint(pool, upper=0.0)
    for negated in (-Constraint(PLDDTLoss(), upper=0.0), -1.0 * (PLDDTLoss() + Constraint(PLDDTLoss(), upper=0.0))):
        with pytest.raises(ValueError, match="positive weight"):
            adapt_objective(TinyAdapter(negated))
    with pytest.raises(ValueError, match="positive weight"):
        adapt_objective(member - Constraint(ResidueFraction(), upper=0.1))


def test_same_structure_constraints_share_one_folding_pass_and_leave_the_objective():
    x, keys = one_hot_inputs()
    free = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    terms = PLDDTLoss() + 0.5 * Constraint(BinderTargetIPTM(), upper=-0.9) + BinderTargetContact()
    held = ConfidentAdapter(terms + 2.0 * OffTargetIPTM(0.02), evaluation=ONE_SAMPLE)
    adapter = adapt_objective(held)
    ConfidentAdapter.trunks = 0
    telemetry = adapter(x, key=keys)
    assert ConfidentAdapter.trunks == 1
    assert adapter.constraint_names == ("BinderTargetIPTM", "OffTargetIPTM")

    values, aux = held(x, key=keys)
    raw = np.stack([-np.asarray(aux["samples"]["1"]["bt_iptm"]), np.asarray(aux["samples"]["3"]["off_target_iptm"])])
    np.testing.assert_allclose(telemetry.constraint_values.T, raw[..., 0], rtol=1e-5)
    np.testing.assert_allclose(telemetry.constraint_upper, np.tile([-0.9, 0.02], (3, 1)), rtol=1e-6)
    assert (telemetry.constraint_values[:, 1] < 0.02).any(), "the raw metric, not its hinge"
    hinges = np.maximum(telemetry.constraint_values - telemetry.constraint_upper, 0) @ [0.5, 2.0]
    np.testing.assert_allclose(telemetry.penalty, hinges, rtol=1e-5)
    np.testing.assert_allclose(telemetry.total + telemetry.penalty, values, rtol=1e-5)
    assert jax.tree.structure(telemetry.aux) == jax.tree.structure(aux)

    reference = adapt_objective(free)(x, key=keys)
    assert reference.constraint_values is None
    np.testing.assert_allclose(telemetry.fold_total, reference.fold_total, rtol=1e-6)
    np.testing.assert_allclose(telemetry.interface_total, reference.interface_total, rtol=1e-6)
    assert adapter.structure == adapt_objective(free).structure


def test_guardrails_are_promoted_by_mro_weight_and_tolerance():
    def names(terms):
        return adapt_objective(ConfidentAdapter(terms, evaluation=ONE_SAMPLE)).constraint_names

    class OnlyCall(OffTargetIPTM):
        def __call__(self, sequence, output, *, key):
            value, metrics = super().__call__(sequence, output, key=key)
            return value + 100.0, metrics

    class OnlyPerResidue(OffTargetIPTM):
        def per_residue_score(self, sequence, output, *, key):
            value, metrics = self(sequence, output, key=key)
            return value, metrics, jnp.full(sequence.shape[0], value)

    class Both(OnlyCall):
        def constraint_spec(self, sequence, output, *, key):
            return jnp.asarray(1.0), 2.0, {}

    contact = BinderTargetContact()
    assert names(contact + OffTargetIPTM(0.3)) == ("OffTargetIPTM",)
    assert names(contact + OnlyCall(0.3)) == ()
    assert names(contact + OnlyPerResidue(0.3)) == ()
    assert names(contact + Both(0.3)) == ("Both",)
    assert names(contact - OffTargetIPTM(0.3)) == ()
    assert names(contact + WithinBinderPAE(6.0)) == ()
    assert names(contact + Constraint(WithinBinderPAE(6.0), upper=0.0)) == ("WithinBinderPAE",)
    assert names(contact + PairContacts([[0, 2]], cutoff=8.0)) == ()

    x, keys = one_hot_inputs()
    shifted = ConfidentAdapter(OnlyCall(0.3), evaluation=ONE_SAMPLE)
    np.testing.assert_allclose(adapt_objective(shifted)(x, key=keys).total, shifted(x, key=keys)[0], rtol=1e-6)
    assert adapt_objective(shifted).structure.n_interface_states == 1

    # A tolerance of zero minimizes the RMSD; as a constraint it could never be met.
    template = jnp.zeros((2, 3))
    assert TargetTemplateRMSD(template, tolerance=2.0).is_guardrail
    assert not TargetTemplateRMSD(template).is_guardrail


def test_constraint_values_are_the_worst_case_over_samples():
    x, keys = one_hot_inputs()
    loss = ConfidentAdapter(
        BinderTargetContact() + Constraint(BinderTargetIPTM(), upper=-0.3),
        evaluation=EvaluationOptions(num_samples=4, batch_size=None),
    )
    telemetry = adapt_objective(loss)(x, key=keys)
    values, aux = loss(x, key=keys)
    per_sample = -np.asarray(aux["samples"]["1"]["bt_iptm"])
    assert np.ptp(per_sample, axis=1).min() > 1e-4
    np.testing.assert_allclose(telemetry.constraint_values[:, 0], per_sample.max(1), rtol=1e-6)
    np.testing.assert_allclose(telemetry.penalty, np.maximum(per_sample + 0.3, 0).mean(1), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(telemetry.total + telemetry.penalty, values, rtol=1e-5)


@pytest.mark.parametrize("mode", ["distribution", "loss"])
def test_pooled_constraints_hold_every_member(mode):
    class Shifted(ConfidentAdapter):
        def trunk(self, sequence, *, key):
            full, s = super().trunk(sequence, key=key)
            return full, s * 1.7

    members = (
        ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE),
        Shifted(PLDDTLoss(), evaluation=ONE_SAMPLE),
    )
    pool = PooledDistogramLoss(
        members,
        names=("a", "b"),
        output_loss=WithinBinderContact() + Constraint(BinderTargetContact(), upper=1.0) + BinderTargetContact(),
        member_loss=PLDDTLoss() + 3.0 * OffTargetIPTM(0.05),
        mode=mode,
    )
    assert pool._pooled_paths == ((0,), (1,), (2,))
    x, keys = one_hot_inputs()
    adapter = adapt_objective(pool)
    assert adapter.constraint_names == ("BinderTargetContact", "OffTargetIPTM")
    ConfidentAdapter.trunks = 0
    telemetry = adapter(x, key=keys)
    assert ConfidentAdapter.trunks == 2, "one pass per member"
    values, aux = pool(x, key=keys)
    assert jax.tree.structure(telemetry.aux) == jax.tree.structure(aux)

    by_member = aux["pool"]["members"]
    contact = [-np.asarray(by_member[m]["distogram"]["1"]["target_contact"]) for m in "ab"]
    if mode == "distribution":
        contact.append(-np.asarray(aux["1"]["target_contact"]))
    iptm = [np.asarray(by_member[m]["structure"]["1"]["off_target_iptm"]) for m in "ab"]
    expected = np.stack([np.max(contact, 0), np.max(iptm, 0)], -1)
    np.testing.assert_allclose(telemetry.constraint_values, expected, rtol=1e-5)
    np.testing.assert_allclose(telemetry.total + telemetry.penalty, values, rtol=1e-5)


def test_batch_constraints_cover_other_complexes_and_standalone_scorers():
    x, keys = one_hot_inputs()
    on = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    off = ConfidentAdapter(-1.0 * BinderTargetIPTM(), evaluation=EvaluationOptions(num_samples=3, batch_size=None))
    loss = 2.0 * Constraint(off, upper=0.2) + on + Constraint(StraightThrough(ResidueFraction(4)), upper=0.0)
    adapter = adapt_objective(loss)
    telemetry = adapter(x, key=keys)
    _, aux = loss(x, key=keys)
    np.testing.assert_allclose(
        telemetry.total, np.asarray(on(x, key=jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys))[0]), rtol=1e-6
    )
    np.testing.assert_allclose(
        telemetry.constraint_values[:, 0], np.asarray(aux["0"]["samples"]["0"]["bt_iptm"]).max(1), rtol=1e-5
    )
    np.testing.assert_allclose(telemetry.constraint_values[:, 1], np.asarray(x)[..., 4].mean(1))
    np.testing.assert_allclose(telemetry.constraint_upper, np.tile([0.2, 0.0], (3, 1)), rtol=1e-6)
    assert adapter.structure.n_channels == 2
    # The binder's contacts come from an objective's complex even when a constraint is listed first.
    own = adapter.adapters[1](x, key=jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys))
    np.testing.assert_array_equal(telemetry.contacts, own.contacts)

    # A hinge inside its own complex is unhinged as well.
    guarded = adapt_objective(on + ConfidentAdapter(OffTargetIPTM(0.4), evaluation=ONE_SAMPLE))
    assert guarded.constraint_names == ("OffTargetIPTM",)
    assert guarded.structure == adapt_objective(on).structure
    assert constraint_labels(
        adapt_objective(on + off + Constraint(off, upper=1.0) + Constraint(off, upper=2.0)), 2
    ) == (
        "BinderTargetIPTM[0]",
        "BinderTargetIPTM[1]",
    )


def test_gradients_follow_the_objective_and_add_the_penalty_only_where_asked():
    x, keys = inputs(3)
    policy = GradientPolicy(coordinate_gradients=True)
    objective = PLDDTLoss() + BinderTargetContact()
    free = ConfidentAdapter(objective, evaluation=ONE_SAMPLE, gradients=policy)
    held = ConfidentAdapter(
        objective + 0.7 * Constraint(BinderTargetIPTM(), upper=-0.99), evaluation=ONE_SAMPLE, gradients=policy
    )
    standalone = 3.0 * Constraint(ResidueFraction(4), upper=0.0)
    for loss, plain in ((held, free), (free + standalone, 1.0 * free)):
        adapter = adapt_objective(loss, with_grad=True)
        _, full = batch_value_and_grad(loss, x, keys)
        _, bare = batch_value_and_grad(plain, x, keys)
        assert float(jnp.abs(full - bare).max()) > 1e-4
        np.testing.assert_allclose(adapter(x, key=keys).grad, bare, atol=2e-6)
        mixed = adapter(x, key=keys, penalty_weights=jnp.array([1.0, 0.0, 1.0]))
        np.testing.assert_allclose(mixed.grad[[0, 2]], np.asarray(full)[[0, 2]], atol=2e-6)
        np.testing.assert_allclose(mixed.grad[1], np.asarray(bare)[1], atol=2e-6)


def test_constraint_only_losses_have_no_objective():
    x, keys = one_hot_inputs()
    loss = ConfidentAdapter(OffTargetIPTM(0.1), evaluation=ONE_SAMPLE)
    adapter = StructureTelemetryAdapter(loss)
    assert adapter.structure.n_channels == 0
    np.testing.assert_array_equal(adapter(x, key=keys).total, 0)
    rewrapped = adapt_objective(adapter, with_grad=True)
    assert rewrapped.constraint_names == ("OffTargetIPTM",)
    assert isinstance(OffTargetIPTM(0.1), OutputLoss)


def test_the_weight_of_a_whole_state_decides_what_its_guardrails_are():
    on = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    off = ConfidentAdapter(OffTargetIPTM(0.05), evaluation=ONE_SAMPLE)
    assert adapt_objective(on + 0.5 * off).constraint_names == ("OffTargetIPTM",)
    x, keys = one_hot_inputs()
    for weight in (0.0, -1.0):
        loss = on + weight * off
        adapter = adapt_objective(loss)
        assert adapter.constraint_names == ()
        np.testing.assert_allclose(adapter(x, key=keys).total, loss(x, key=keys)[0], rtol=1e-5)
        explicit = ConfidentAdapter(PLDDTLoss() + Constraint(BinderTargetIPTM(), upper=0.0), evaluation=ONE_SAMPLE)
        for state in (explicit, StraightThrough(Constraint(ResidueFraction(), upper=0.1))):
            with pytest.raises(ValueError, match="positive weight"):
                adapt_objective(on + weight * state)
    # Weights multiply through nested sums and into pools.
    assert adapt_objective(on - StraightThrough(on + 0.5 * off)).constraint_names == ()
    assert adapt_objective(on - StraightThrough(on - 0.5 * off)).constraint_names == ("OffTargetIPTM",)
    for slot in ("output_loss", "member_loss"):
        terms = {"output_loss": BinderTargetContact()} | {slot: OffTargetIPTM(0.05)}
        pool = PooledDistogramLoss((on, on), names=("a", "b"), **terms)
        assert adapt_objective(on + pool).constraint_names == ("OffTargetIPTM",)
        assert adapt_objective(on - pool).constraint_names == ()


class OwnEvaluation(ConfidentAdapter):
    def evaluate_one(self, sequence, *, key, coordinates=None):
        return super().evaluate_one(sequence, key=key, coordinates=coordinates)


class Doubled(OutputLoss):
    inner: OutputLoss

    def __call__(self, sequence, output, *, key):
        value, metrics = self.inner(sequence, output, key=key)
        return 2 * value, metrics


class Shifted(BatchLoss):
    inner: BatchLoss

    def __call__(self, x, *, key):
        values, aux = self.inner(x, key=key)
        return values + 1, aux


def test_constraints_that_cannot_be_read_are_refused():
    held = PLDDTLoss() + Constraint(BinderTargetIPTM(), upper=-0.9)
    plain = ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE)
    for loss in (
        OwnEvaluation(held, evaluation=ONE_SAMPLE),
        plain + OwnEvaluation(held, evaluation=ONE_SAMPLE),
        ConfidentAdapter(Doubled(Constraint(BinderTargetIPTM(), upper=-0.9)) + PLDDTLoss(), evaluation=ONE_SAMPLE),
        Shifted(Constraint(ResidueFraction(), upper=0.1)),
        plain + Constraint(Shifted(Constraint(ResidueFraction(), upper=0.1)), upper=0.1),
        ConfidentAdapter(
            PLDDTLoss() + Constraint(Doubled(Constraint(BinderTargetIPTM(), upper=-0.9)), upper=0.1),
            evaluation=ONE_SAMPLE,
        ),
    ):
        with pytest.raises(ValueError, match="cannot read the Constraint inside"):
            adapt_objective(loss)
    # A guardrail there is a hinge objective, as for any overridden __call__, and other losses are left alone.
    own = OwnEvaluation(PLDDTLoss() + OffTargetIPTM(0.1), evaluation=ONE_SAMPLE)
    for loss in (own, Shifted(ResidueFraction())):
        assert not getattr(adapt_objective(loss), "constraint_names", ())
    assert adapt_objective(plain + Constraint(own, upper=0.3)).constraint_names == ("OwnEvaluation",)


def test_constraints_behind_a_function_are_refused():
    loss = ResidueFraction(3) + Constraint(ResidueFraction(4), upper=-1.0)
    x, keys = one_hot_inputs()
    jitted = eqx.filter_jit(loss)
    jitted(x, key=keys)  # already traced, so evaluating it again would not run the Constraint
    for wrapper in (jitted, functools.partial(loss), loss.__call__, ScalarLossAdapter):
        with pytest.raises(ValueError, match="cannot read the Constraint"):
            wrapper(loss) if wrapper is ScalarLossAdapter else adapt_objective(wrapper)
    for with_grad in (False, True):
        adapter = adapt_objective(lambda x, *, key: loss(x, key=key), with_grad=with_grad)
        with pytest.raises(ValueError, match="cannot read the Constraint"):
            adapter(x, key=keys)

    # An evaluator that reports its own telemetry may use the hinge as it likes.
    def evaluate(x, *, key):
        return TelemetryBatch(total=np.asarray(loss(x, key=key)[0], dtype=np.float64))

    assert adapt_objective(evaluate)(x, key=keys).total.shape == (3,)
    assert adapt_objective(eqx.filter_jit(ResidueFraction(3)))(x, key=keys).total.shape == (3,)


def test_a_value_on_the_bound_is_feasible():
    x = jax.nn.one_hot(jnp.array([[0] * 3 + [1] * 7]), 20)
    loss = Constraint(ResidueFraction(0), upper=0.3)
    telemetry = adapt_objective(loss, with_grad=True)(x, key=KEY[None], penalty_weights=jnp.ones(1))
    assert float(loss(x, key=KEY[None])[0][0]) == 0
    assert telemetry.constraint_values[0, 0] <= telemetry.constraint_upper[0]
    assert telemetry.penalty[0] == 0
    np.testing.assert_array_equal(telemetry.grad, 0)


def test_scaled_losses_cannot_average_a_violation_away():
    member = ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE)
    pool = PooledDistogramLoss((member, member), names=("a", "b"), output_loss=BinderTargetContact())
    sampled = ConfidentAdapter(PLDDTLoss(), evaluation=EvaluationOptions(num_samples=3, batch_size=None))
    for loss in (1.0 * pool, StraightThrough(StraightThrough(1.0 * pool)), 2.0 * sampled, member + sampled):
        with pytest.raises(ValueError, match="mean over its samples and models"):
            Constraint(loss, upper=0.0)
    with pytest.raises(ValueError, match="inside PooledDistogramLoss"):
        Constraint(StraightThrough(StraightThrough(pool)), upper=0.0)
    Constraint(sampled, upper=0.0)
    Constraint(2.0 * member, upper=0.0)
    # Without a sampled structure there is nothing to average.
    twice = EvaluationOptions(num_samples=2, batch_size=None)
    Constraint(2.0 * ConfidentAdapter(BinderTargetContact(), evaluation=twice), upper=0.0)
    with pytest.raises(ValueError, match="mean over its samples"):
        Constraint(2.0 * ConfidentAdapter(PLDDTLoss(), evaluation=twice), upper=0.0)

    x, keys = one_hot_inputs()
    worst = adapt_objective(Constraint(sampled, upper=0.0))(x, key=keys).constraint_values
    nested = adapt_objective(Constraint(StraightThrough(StraightThrough(sampled)), upper=0.0))
    assert nested.constraint_names == ("PLDDTLoss",)
    np.testing.assert_array_equal(nested(x, key=keys).constraint_values, worst)


def test_a_met_batch_constraint_adds_no_gradient_even_where_its_own_is_infinite():
    class Root(BatchLoss):
        def __call__(self, x, *, key):
            value = jnp.sqrt(x[..., 4].sum(-1))
            return value, {"root": value}

    x = jax.nn.one_hot(jnp.array([[1, 2], [4, 2]]), 20)
    adapter = adapt_objective(Constraint(Root(), upper=0.5), with_grad=True)
    telemetry = adapter(x, key=jax.random.split(KEY, 2), penalty_weights=jnp.ones(2))
    np.testing.assert_array_equal(telemetry.grad[0], 0)
    assert np.abs(telemetry.grad[1]).max() > 0


def test_re_adapting_for_gradients_keeps_the_constraint():
    adapter = adapt_objective(Constraint(ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE), upper=-0.8))
    assert adapt_objective(adapter, with_grad=True).constraint_names == ("PLDDTLoss",)


@pytest.mark.parametrize("mode", ["distribution", "loss"])
@pytest.mark.parametrize("num_samples", [1, 2])
def test_pool_metrics_match_the_plain_loss_for_bare_constraints(mode, num_samples):
    evaluation = EvaluationOptions(num_samples=num_samples, batch_size=None)
    member = ConfidentAdapter(PLDDTLoss(), evaluation=evaluation)
    x, keys = one_hot_inputs()
    for terms in (
        {"output_loss": Constraint(BinderTargetContact(), upper=1.0), "member_loss": OffTargetIPTM(0.0)},
        {"output_loss": Constraint(BigramExcess(), upper=0.0)},
    ):
        pool = PooledDistogramLoss((member, member), names=("a", "b"), weights=(0.3, 0.7), mode=mode, **terms)
        values, aux = pool(x, key=keys)
        assert float(np.max(values)) > 0
        telemetry = adapt_objective(pool)(x, key=keys)
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6), telemetry.aux, aux)
        np.testing.assert_array_equal(telemetry.total, 0)
        np.testing.assert_allclose(telemetry.penalty, values, rtol=1e-5)


def test_hinges_inside_a_constrained_sum_are_refused():
    for terms in (2.0 * WithinBinderPAE(17.0), PLDDTLoss() + WithinBinderPAE(6.0)):
        with pytest.raises(ValueError, match="hide the metric"):
            Constraint(terms, upper=0.5)
        with pytest.raises(ValueError, match="hide the metric"):
            Constraint(ConfidentAdapter(terms, evaluation=ONE_SAMPLE), upper=0.5)
    for terms in (WithinBinderPAE(17.0), OffTargetIPTM(0.3), PLDDTLoss() + Constraint(PLDDTLoss(), upper=0.0)):
        with pytest.raises(ValueError, match="hide the metric"):
            Constraint(2.0 * ConfidentAdapter(terms, evaluation=ONE_SAMPLE), upper=0.5)
    with pytest.raises(ValueError, match="another Constraint"):
        Constraint(Constraint(ResidueFraction(), upper=0.1), upper=0.0)

    class RawRMSD(TargetTemplateRMSD):
        def __call__(self, sequence, output, *, key):
            rmsd = self._rmsd(output)
            return rmsd, {"rmsd": rmsd}

    # Nothing is hidden where the bound is zero, or where a subclass reports the metric itself.
    template = jnp.zeros((2, 3))
    for term in (TargetTemplateRMSD(template), WithinBinderPAE(0.0), RawRMSD(template, tolerance=2.0)):
        Constraint(PLDDTLoss() + 0.1 * term, upper=0.5)


def _pair_output(*probabilities):
    """An output whose pairs (0, 1), (1, 2), ... are in contact with the given probabilities."""
    p = jnp.array(probabilities)
    logits = (
        jnp.zeros((5, 5, 2))
        .at[jnp.arange(p.size), jnp.arange(1, p.size + 1)]
        .set(jnp.stack([jnp.log(p), jnp.log1p(-p)], -1))
    )
    output = confidence_output()
    return replace(output, distogram_logits=logits, distogram_boundaries=jnp.array([8.0]), token_mask=jnp.ones(5, bool))


@pytest.mark.parametrize("kind", ["contacts", "range"])
@pytest.mark.parametrize("options", [{}, {"max_loss": 2.0}, {"distance_weight": 0.1}, {"target_probability": 1.0}])
def test_a_wrapped_pair_restraint_keeps_its_bound_and_shows_how_far_it_is_met(kind, options):
    pairs = [[0, 1], [1, 2]]
    term = (
        PairContacts(pairs, cutoff=8.0, **options)
        if kind == "contacts"
        else PairDistanceRange(pairs, max_distance=8.0, **options)
    )
    sequence = jnp.zeros((2, 20))
    floor = float(term._per_pair_loss(jnp.zeros(())))
    raws = {}
    for p in ((0.3, 0.4), (0.9999, 0.9), (0.9999, 0.93), (0.9999, 0.949), (0.951, 0.96), (0.98, 0.99), (0.999, 0.9995)):
        value = float(term(sequence, _pair_output(*p), key=KEY)[0])
        for upper in (floor + 1e-3, 0.06 + floor, 0.4):
            held = Constraint(term, upper=upper)
            raw, bound, _ = held.constraint_spec(sequence, _pair_output(*p), key=KEY)
            assert bool(raw <= bound) == (value <= upper)
            np.testing.assert_allclose(held(sequence, _pair_output(*p), key=KEY)[0], max(value - upper, 0), atol=1e-6)
        raws[p] = float(raw)
    # No plateau: a surer design has a lower metric, and nothing jumps where the last pair meets its target.
    assert raws[(0.999, 0.9995)] < raws[(0.98, 0.99)] < raws[(0.951, 0.96)] < raws[(0.9999, 0.9)]
    assert abs(raws[(0.9999, 0.949)] - raws[(0.951, 0.96)]) < 0.02
    # Unwrapped it stays an objective.
    assert promote_guardrails(term).channel != "constraint"


@pytest.mark.parametrize("gap", [2.0, 60.0, 100.0, 1000.0])
def test_a_wrapped_pair_restraint_has_the_gradient_of_the_plain_one_while_violated(gap):
    output, sequence = _pair_output(0.5), jnp.zeros((2, 20))
    term = PairContacts([[0, 1]], cutoff=8.0)

    def loss(contact, objective):
        logits = output.distogram_logits.at[0, 1].set(jnp.stack([contact, -contact]))
        return objective(sequence, replace(output, distogram_logits=logits), key=KEY)[0]

    plain, held = (jax.grad(loss)(jnp.array(-gap / 2), t) for t in (term, Constraint(term, upper=0.5)))
    assert float(plain) < 0
    np.testing.assert_allclose(held, plain, rtol=1e-6)


def test_pair_restraint_floor_applies_to_the_built_in_loss_only():
    class Raw(PairContacts):
        def __call__(self, sequence, output, *, key):
            value, metrics = super().__call__(sequence, output, key=key)
            return value - 1.0, metrics

    class Unfloored(PairContacts):
        def _per_pair_loss(self, log_event):
            return -log_event

    for kind in (Raw, Unfloored):
        term = kind([[0, 1], [1, 2]], cutoff=8.0)
        output = _pair_output(0.97, 0.98)
        raw, bound, _ = Constraint(term, upper=0.0).constraint_spec(jnp.zeros((2, 20)), output, key=KEY)
        np.testing.assert_allclose(raw, term(jnp.zeros((2, 20)), output, key=KEY)[0])
        assert bound == 0


def test_pooled_constraints_reject_mixed_bin_layouts():
    member = ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE)
    target = jnp.zeros(81).at[3].set(1.0)
    for other in (PLDDTLoss(), BigramExcess()):
        with pytest.raises(ValueError, match="pooled DistogramCE"):
            PooledDistogramLoss(
                (member, member),
                names=("a", "b"),
                output_loss=Constraint(DistogramCE(target=target) + other, upper=1.0),
            )


def test_pools_still_route_their_own_distogram_targets_to_the_members():
    class ConfidentCE(DistogramCE):
        """Needs more than the pooled distogram, so each member scores it."""

        @property
        def requirements(self):
            return super().requirements | PLDDTLoss().requirements

    member = ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE)
    terms = BinderTargetContact() + ConfidentCE(target=jnp.zeros(4).at[1].set(1.0))
    x, keys = one_hot_inputs()
    pool = PooledDistogramLoss((member, member), names=("a", "b"), output_loss=terms)
    np.testing.assert_allclose(adapt_objective(pool)(x, key=keys).total, pool(x, key=keys)[0], rtol=1e-5)


def test_contacts_come_from_the_first_state_with_an_objective():
    class SequenceScore(OutputLoss):
        def __call__(self, sequence, output, *, key):
            value = sequence[:, 3].mean()
            return value, {"score": value}

    x, keys = one_hot_inputs()
    scored = ConfidentAdapter(SequenceScore() + Constraint(PLDDTLoss(), upper=0.0), evaluation=ONE_SAMPLE)
    other = ConfidentAdapter(BinderTargetContact(), evaluation=ONE_SAMPLE)
    adapter = adapt_objective(scored + other)
    first = adapter.adapters[0](x, key=jax.vmap(lambda k: jax.random.fold_in(k, 0))(keys))
    np.testing.assert_array_equal(adapter(x, key=keys).contacts, first.contacts)

    held = ConfidentAdapter(Constraint(BinderTargetIPTM(), upper=0.0), evaluation=ONE_SAMPLE)
    free = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    adapter = adapt_objective(StraightThrough(held + 1.0 * held) + free)
    second = adapter.adapters[1](x, key=jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys))
    telemetry = adapter(x, key=keys)
    np.testing.assert_array_equal(telemetry.contacts, second.contacts)
    np.testing.assert_array_equal(telemetry.plddt, second.plddt)
