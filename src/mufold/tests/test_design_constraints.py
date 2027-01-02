from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    BigramExcess,
    BinderTargetContact,
    BinderTargetIPTM,
    Constraint,
    EvaluationOptions,
    GradientPolicy,
    NoGrad,
    OffTargetIPTM,
    PairContacts,
    PLDDTLoss,
    PooledDistogramLoss,
    StraightThrough,
    TargetTemplateRMSD,
    WithinBinderContact,
)
from mufold.design.bo.telemetry import adapt_objective, constraint_labels
from mufold.design.constraint import promote_guardrails
from mufold.design.losses import BatchLoss
from mufold.design.optimizers import batch_value_and_grad
from mufold.tests._design import ONE_SAMPLE, ConfidentAdapter, confidence_output, inputs

KEY = jax.random.key(0)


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

    # Around a guardrail, the bound applies to its raw metric.
    guard = OffTargetIPTM(0.01)
    value, metrics = guard(sequence, output, key=KEY)
    raw, upper, _ = Constraint(guard, upper=0.2).constraint_spec(sequence, output, key=KEY)
    np.testing.assert_allclose(raw, metrics["off_target_iptm"])
    np.testing.assert_allclose(raw - upper, value - 0.2, atol=1e-6)


def test_misplaced_constraints_are_refused():
    member = ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE)
    held = ConfidentAdapter(PLDDTLoss() + Constraint(PLDDTLoss(), upper=0.0), evaluation=ONE_SAMPLE)
    pool = PooledDistogramLoss((member, member), names=("a", "b"), output_loss=BinderTargetContact())
    fraction = Constraint(ResidueFraction(), upper=0.1)
    for nested in (Constraint(PLDDTLoss(), upper=0.0), held.terms, held, fraction, ResidueFraction(1) + fraction):
        with pytest.raises(ValueError, match="another Constraint"):
            Constraint(nested, upper=0.0)
    for averaged in (
        pool,
        StraightThrough(StraightThrough(pool)),
        NoGrad(pool),
        1.0 * pool,
        2.0 * member,
        member + member,
    ):
        with pytest.raises(ValueError, match="only the mean over its samples and models"):
            Constraint(averaged, upper=0.0)
    with pytest.raises(ValueError, match="finite scalar"):
        Constraint(PLDDTLoss(), upper=float("nan"))
    with pytest.raises(TypeError, match="OutputLoss or a BatchLoss"):
        Constraint(lambda x: x, upper=0.0)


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


def test_which_terms_act_as_constraints_without_being_wrapped():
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
    assert names(contact + PairContacts([[0, 2]], cutoff=8.0)) == ()

    x, keys = one_hot_inputs()
    shifted = ConfidentAdapter(OnlyCall(0.3), evaluation=ONE_SAMPLE)
    shifted_t = adapt_objective(shifted)(x, key=keys)
    np.testing.assert_allclose(shifted_t.total, shifted(x, key=keys)[0], rtol=1e-6)
    assert shifted_t.interface_total is not None
    assert shifted_t.fold_total is None

    # A tolerance of zero minimizes the RMSD; as a constraint it could never be met.
    template = jnp.zeros((2, 3))
    assert promote_guardrails(TargetTemplateRMSD(template)).channel == "fold"
    assert promote_guardrails(TargetTemplateRMSD(template, tolerance=2.0)).channel == "constraint"

    # Weights multiply through states, nested sums and pools. Zero or below leaves an ordinary objective.
    on, off = (ConfidentAdapter(t, evaluation=ONE_SAMPLE) for t in (PLDDTLoss() + contact, OffTargetIPTM(0.05)))
    pool = PooledDistogramLoss((on, on), names=("a", "b"), output_loss=contact, member_loss=OffTargetIPTM(0.05))
    nested = StraightThrough(on + 0.5 * off)
    for state in (off, nested, pool):
        assert adapt_objective(on + 0.5 * state).constraint_names == ("OffTargetIPTM",)
        for weight in (0.0, -1.0):
            loss = on + weight * state
            adapter = adapt_objective(loss)
            assert adapter.constraint_names == ()
            assert adapt_objective(adapter, with_grad=True).constraint_names == ()
            if weight < 0:
                np.testing.assert_allclose(adapter(x, key=keys).total, loss(x, key=keys)[0], rtol=1e-5)
    held = ConfidentAdapter(contact + Constraint(BinderTargetIPTM(), upper=0.0), evaluation=ONE_SAMPLE)
    for state in (held, StraightThrough(Constraint(ResidueFraction(), upper=0.1))):
        with pytest.raises(ValueError, match="positive weight"):
            adapt_objective(on - state)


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
    x, keys = one_hot_inputs()
    adapter = adapt_objective(pool)
    assert adapter.constraint_names == ("BinderTargetContact", "OffTargetIPTM")
    ConfidentAdapter.trunks = 0
    telemetry = adapter(x, key=keys)
    assert ConfidentAdapter.trunks == 2, "one pass per member"
    values, aux = pool(x, key=keys)
    assert jax.tree.structure(telemetry.aux) == jax.tree.structure(aux)

    by_member = aux["pool"]["members"]
    contact = [-np.asarray(by_member[m]["structure"]["0"]["1"]["target_contact"]) for m in "ab"]
    iptm = [np.asarray(by_member[m]["structure"]["2"]["off_target_iptm"]) for m in "ab"]
    expected = np.stack([np.max(contact, 0), np.max(iptm, 0)], -1)
    np.testing.assert_allclose(telemetry.constraint_values, expected, rtol=1e-5)
    np.testing.assert_allclose(telemetry.total + telemetry.penalty, values, rtol=1e-5)


@pytest.mark.parametrize(
    ("mode", "num_samples", "terms"),
    [
        (
            "distribution",
            2,
            {"output_loss": Constraint(BinderTargetContact(), upper=1.0), "member_loss": OffTargetIPTM(0.0)},
        ),
        ("loss", 1, {"output_loss": Constraint(BigramExcess(), upper=0.0)}),
    ],
)
def test_pool_metrics_match_the_plain_loss_for_bare_constraints(mode, num_samples, terms):
    evaluation = EvaluationOptions(num_samples=num_samples, batch_size=None)
    member = ConfidentAdapter(PLDDTLoss(), evaluation=evaluation)
    x, keys = one_hot_inputs()
    pool = PooledDistogramLoss((member, member), names=("a", "b"), weights=(0.3, 0.7), mode=mode, **terms)
    values, aux = pool(x, key=keys)
    assert float(np.max(values)) > 0
    telemetry = adapt_objective(pool)(x, key=keys)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6), telemetry.aux, aux)
    np.testing.assert_array_equal(telemetry.total, 0)
    np.testing.assert_allclose(telemetry.penalty, values, rtol=1e-5)


def test_batch_constraints_cover_other_complexes_and_standalone_scorers():
    x, keys = one_hot_inputs()
    on = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE)
    off = ConfidentAdapter(-1.0 * BinderTargetIPTM(), evaluation=EvaluationOptions(num_samples=3, batch_size=None))
    loss = (
        2.0 * StraightThrough(Constraint(off, upper=0.2))
        + on
        + Constraint(StraightThrough(ResidueFraction(4)), upper=0.0)
    )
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
    assert telemetry.fold_total is not None
    assert telemetry.interface_total is not None
    # The binder's contacts come from an objective's complex even when a constraint is listed first.
    own = adapter.adapters[1](x, key=jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys))
    np.testing.assert_array_equal(telemetry.contacts, own.contacts)

    labelled = adapt_objective(on + off + Constraint(off, upper=1.0) + Constraint(off, upper=2.0))
    assert constraint_labels(labelled, 2) == ("BinderTargetIPTM[0]", "BinderTargetIPTM[1]")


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

    # An off-target complex has no objective, so an objective's gradient step must not run its backward pass.
    guard = adapt_objective(ConfidentAdapter(OffTargetIPTM(0.0), evaluation=ONE_SAMPLE), with_grad=True)
    assert guard(x, key=keys).grad is None
    assert np.abs(guard(x, key=keys, penalty_weights=jnp.ones(3)).grad).max() > 0


def test_a_met_bound_costs_nothing():
    class Root(BatchLoss):
        def __call__(self, x, *, key):
            value = jnp.sqrt(x[..., 4].mean(-1))
            return value, {"root": value}

    # On its bound to float32 precision; and where the metric's own gradient is infinite.
    on_bound = jax.nn.one_hot(jnp.array([[0] * 3 + [1] * 7]), 20)
    for loss, x in ((ResidueFraction(0), on_bound), (Root(), on_bound)):
        held = Constraint(loss, upper=0.3)
        telemetry = adapt_objective(held, with_grad=True)(x, key=KEY[None], penalty_weights=jnp.ones(1))
        assert float(held(x, key=KEY[None])[0][0]) == telemetry.penalty[0] == 0
        assert telemetry.constraint_values[0, 0] <= telemetry.constraint_upper[0]
        np.testing.assert_array_equal(telemetry.grad, 0)


def test_at_most_and_at_least_methods_cover_output_and_batch_losses():
    x, keys = one_hot_inputs()
    policy = GradientPolicy(coordinate_gradients=True)
    on = ConfidentAdapter(PLDDTLoss() + BinderTargetContact(), evaluation=ONE_SAMPLE, gradients=policy)
    off = ConfidentAdapter(BinderTargetIPTM(), evaluation=EvaluationOptions(num_samples=3, batch_size=None))

    # OutputLoss.at_most / at_least
    output, seq = confidence_output(), jnp.full((8, 20), 0.05)
    score = float(BinderTargetIPTM()(seq, output, key=KEY)[0])
    np.testing.assert_allclose(BinderTargetIPTM().at_most(score - 0.1)(seq, output, key=KEY)[0], 0.1, atol=1e-6)
    np.testing.assert_allclose(BinderTargetIPTM().at_least(score + 0.1)(seq, output, key=KEY)[0], 0.1, atol=1e-6)
    np.testing.assert_allclose(BinderTargetIPTM().at_least(score - 0.1)(seq, output, key=KEY)[0], 0.0, atol=1e-6)

    # BatchLoss.at_least on both a StructureDesignLoss (per-sample!) and a standalone BatchLoss (plus NoGrad).
    frac = ResidueFraction(4)
    loss = on + 2.0 * off.at_least(-0.2) + 3.0 * frac.at_least(0.8)
    ad = adapt_objective(loss, with_grad=True)
    telem = ad(x, key=keys, penalty_weights=jnp.ones(3))
    assert ad.constraint_names == ("BinderTargetIPTM", "ResidueFraction")
    _, aux = loss(x, key=keys)
    # off.at_least(-0.2) holds -bt_iptm >= -0.2, i.e., bt_iptm <= 0.2 on every diffusion sample.
    np.testing.assert_allclose(
        telem.constraint_values[:, 0], np.asarray(aux["1"]["samples"]["bt_iptm"]).max(1), rtol=1e-5
    )
    np.testing.assert_allclose(telem.constraint_values[:, 1], -np.asarray(x)[..., 4].mean(1), rtol=1e-6)
    np.testing.assert_allclose(telem.constraint_upper, np.tile([0.2, -0.8], (3, 1)), rtol=1e-6)
    _, full_g = batch_value_and_grad(on + 3.0 * frac.at_least(0.8), x, keys)
    telem_f = adapt_objective(on + 3.0 * frac.at_least(0.8), with_grad=True)(x, key=keys, penalty_weights=jnp.ones(3))
    np.testing.assert_allclose(telem_f.grad, np.asarray(full_g), atol=2e-6)

    # NoGrad(off).at_least(-0.2) stays forward-only on off.
    _, bare_g = batch_value_and_grad(1.0 * on, x, keys)
    ad_ng = adapt_objective(on + NoGrad(off).at_least(-0.2), with_grad=True)
    telem_ng = ad_ng(x, key=keys, penalty_weights=jnp.ones(3))
    assert telem_ng.constraint_values is not None
    np.testing.assert_allclose(telem_ng.grad, np.asarray(bare_g), atol=2e-6)

    # StraightThrough evaluates on rounded(x) even for soft inputs.
    soft_x, soft_keys = inputs(3)
    st_loss = StraightThrough(on)
    (st_v, _), st_g = batch_value_and_grad(st_loss, soft_x, soft_keys)
    st_t = adapt_objective(st_loss, with_grad=True)(soft_x, key=soft_keys)
    np.testing.assert_allclose(st_t.total, np.asarray(st_v), rtol=1e-5)
    np.testing.assert_allclose(st_t.grad, np.asarray(st_g), atol=2e-6)

    with pytest.raises(ValueError, match="exactly one of upper or lower"):
        Constraint(PLDDTLoss())
    with pytest.raises(ValueError, match="exactly one of upper or lower"):
        Constraint(PLDDTLoss(), upper=0.0, lower=-1.0)
