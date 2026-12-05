from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    ActualRadiusOfGyration,
    DistogramCE,
    DistogramIPTMProxy,
    DistogramRadiusOfGyration,
    ESMFoldGlobularity,
    ESMFoldInterContact,
    HelixLoss,
    MAERadiusOfGyration,
    StrandLoss,
)
from mufold.design.structure import OutputCombination, contact_cross_entropy, contact_log_probability
from mufold.tests._design import output_for

N, LENGTH, BINS = 18, 11, 64
PROFILE = jax.nn.softmax(jax.random.normal(jax.random.key(4), (BINS,)))


def distogram_output(logits=None, n=N, length=LENGTH):
    logits = jax.random.normal(jax.random.key(0), (n, n, BINS)) if logits is None else logits
    return replace(
        output_for(logits, length),
        backbone_coordinates=jax.random.normal(jax.random.key(5), (n, 4, 3)) * 9,
        backbone_mask=jnp.ones((n, 4)),
    )


def reference_esmfold_inter_contact(out, length, contact_distance=22.0, num_contacts=1):
    block = out.distogram_logits[length:, :length]
    con_loss = -contact_cross_entropy(block, contact_distance, out.distogram_bins)
    return jnp.sort(con_loss, axis=-1)[:, :num_contacts].mean(-1).mean()


def reference_helix(out, length, max_distance=6.0, target_value=-2.0):
    block = out.distogram_logits[:length, :length]
    value = jnp.diagonal(contact_log_probability(block, max_distance, out.distogram_bins), 3).mean()
    return jax.nn.elu(target_value - value)


def reference_strand(out, length, min_distance=8.0, target_fraction=0.4):
    block = out.distogram_logits[:length, :length]
    near = jnp.exp(jnp.diagonal(contact_log_probability(block, min_distance, out.distogram_bins), 3))
    return jax.nn.elu(target_fraction - (1.0 - near).mean())


# Dividing by L² changes the radius estimate by a factor of sqrt(2).
def reference_radius_of_gyration(out, length, clamp_max=None):
    bins = out.distogram_bins if clamp_max is None else jnp.minimum(out.distogram_bins, clamp_max)
    probs = jax.nn.softmax(out.distogram_logits)[:length, :length]
    rg = jnp.sqrt(jnp.tril((probs * bins**2).sum(-1), k=-1).sum() / (length * length) + 1e-8)
    return jax.nn.elu(rg - 2.38 * length**0.365)


def reference_mae_radius_of_gyration(out, length):
    probs = jax.nn.softmax(out.distogram_logits)[:length, :length]
    mean_distance = jnp.tril((probs * out.distogram_bins).sum(-1), k=-1).sum() / (length * (length - 1) / 2)
    return jax.nn.elu(mean_distance - 2.38 * length**0.365)


def reference_distogram_ce(out, length, f, lower=-np.inf, upper=np.inf):
    f = jnp.expand_dims(f, list(range(3 - f.ndim)))
    logp = jax.nn.log_softmax(out.distogram_logits)[:length, :length]
    ce = -jnp.fill_diagonal((logp * f).sum(-1), 0, inplace=False).mean()
    return ce.clip(lower, upper)


def reference_distogram_iptm_proxy(out, length, contact_distance=8.0):
    block = out.distogram_logits[:length, length:]
    mask = out.distogram_bins < contact_distance
    scores = -(jax.nn.softmax(block, axis=-1, where=mask) * jax.nn.log_softmax(block, axis=-1)).sum(-1)
    bottom = -jax.lax.top_k(-scores.reshape(-1), k=length)[0]
    return -jnp.clip(1.0 - bottom.mean() / jnp.log(mask.sum().astype(scores.dtype)), 0.0, 1.0)


def reference_actual_radius_of_gyration(out, length, target_radius):
    xyz = out.backbone_coordinates[:length, 1]
    return jax.nn.elu(jnp.sqrt(((xyz - xyz.mean(0)) ** 2).sum(-1).mean()) - target_radius)


TERMS = (
    (ESMFoldInterContact(), reference_esmfold_inter_contact),
    (
        ESMFoldInterContact(contact_distance=14.0, num_contacts=3),
        lambda o, n: reference_esmfold_inter_contact(o, n, 14, 3),
    ),
    (HelixLoss(), reference_helix),
    (HelixLoss(max_distance=9.0, target_value=-1.0), lambda o, n: reference_helix(o, n, 9.0, -1.0)),
    (StrandLoss(), reference_strand),
    (StrandLoss(min_distance=7.0, target_fraction=0.25), lambda o, n: reference_strand(o, n, 7.0, 0.25)),
    (DistogramRadiusOfGyration(), reference_radius_of_gyration),
    (MAERadiusOfGyration(), reference_mae_radius_of_gyration),
    (ESMFoldGlobularity(), lambda o, n: reference_radius_of_gyration(o, n, 27.0)),
    (ESMFoldGlobularity(clamp_max=8.0), lambda o, n: reference_radius_of_gyration(o, n, 8.0)),
    (DistogramCE(PROFILE), lambda o, n: reference_distogram_ce(o, n, PROFILE)),
    (DistogramCE(PROFILE, lower=0.0, upper=1.5), lambda o, n: reference_distogram_ce(o, n, PROFILE, 0.0, 1.5)),
    (DistogramIPTMProxy(), reference_distogram_iptm_proxy),
    (DistogramIPTMProxy(contact_distance=20.0), lambda o, n: reference_distogram_iptm_proxy(o, n, 20.0)),
    (ActualRadiusOfGyration(12.0), lambda o, n: reference_actual_radius_of_gyration(o, n, 12.0)),
)


@pytest.mark.parametrize(("term", "reference"), TERMS)
def test_reference_values_and_gradients_survive_padding_and_reordering(term, reference):
    output = distogram_output()
    padded_n = N + 7
    indices = jax.random.permutation(jax.random.key(3), padded_n)[:N]
    field = "backbone_coordinates" if isinstance(term, ActualRadiusOfGyration) else "distogram_logits"
    scatter = (
        jnp.full((padded_n, 4, 3), 1e3).at[indices].set(output.backbone_coordinates)
        if field == "backbone_coordinates"
        else jnp.full((padded_n, padded_n, BINS), 1e3)
        .at[indices[:, None], indices[None, :]]
        .set(output.distogram_logits)
    )
    padded = replace(
        distogram_output(n=padded_n),
        token_mask=jnp.zeros(padded_n, bool).at[indices].set(True),
        binder_rows=indices[output.binder_rows],
        target_rows=indices[output.target_rows],
        **{field: scatter},
    )
    sequence, key = output.full_sequence[:LENGTH], jax.random.key(0)

    def evaluate(out):
        return jax.value_and_grad(lambda v: term(sequence, replace(out, **{field: v}), key=key), has_aux=True)(
            getattr(out, field)
        )

    (value, metrics), gradient = evaluate(output)
    (padded_value, _), padded_gradient = evaluate(padded)
    selected = (
        padded_gradient[indices]
        if field == "backbone_coordinates"
        else padded_gradient[indices[:, None], indices[None, :]]
    )
    np.testing.assert_allclose(value, reference(output, LENGTH), atol=2e-6)
    assert metrics
    assert all(jnp.ndim(metric) == 0 for name, metric in metrics.items() if name != "pair_probability")
    if "pair_probability" in metrics:
        assert metrics["pair_probability"].shape == (LENGTH, LENGTH)
        np.testing.assert_allclose(metrics["pair_probability"], metrics["pair_probability"].clip(0, 1))
    np.testing.assert_allclose(value, padded_value, atol=2e-6)
    np.testing.assert_allclose(gradient, selected, atol=2e-6)


def test_radius_of_gyration_matches_the_coordinates_behind_the_distogram():
    xyz = jax.random.normal(jax.random.key(11), (LENGTH, 3)) * 4
    bins = jnp.linspace(2, 22, BINS)
    distances = jnp.sqrt(jnp.square(xyz[:, None] - xyz[None, :]).sum(-1))
    nearest = jnp.abs(distances[..., None] - bins).argmin(-1)
    logits = jnp.zeros((N, N, BINS)).at[:LENGTH, :LENGTH].set(jax.nn.one_hot(nearest, BINS) * 50)
    expected = jnp.sqrt(jnp.square(xyz - xyz.mean(0)).sum(-1).mean())
    sequence, key = jnp.full((LENGTH, 20), 0.05), jax.random.key(0)

    _, metrics = DistogramRadiusOfGyration()(sequence, distogram_output(logits), key=key)
    np.testing.assert_allclose(metrics["radius_of_gyration"], expected, rtol=0.02)
    _, clamped = ESMFoldGlobularity()(sequence, distogram_output(logits), key=key)
    np.testing.assert_allclose(clamped["esmfold_rg"], expected, rtol=0.02)


def test_metrics_report_the_named_quantity_not_the_loss():
    output, key = distogram_output(), jax.random.key(0)
    sequence = output.full_sequence[:LENGTH]
    loss, metrics = ESMFoldInterContact()(sequence, output, key=key)
    np.testing.assert_allclose(metrics["esmfold_inter_contact"], -loss, atol=2e-6)
    loss, metrics = HelixLoss()(sequence, output, key=key)
    np.testing.assert_allclose(loss, jax.nn.elu(-2.0 - metrics["helix"]), atol=2e-6)
    assert float(metrics["helix"]) < 0


def test_a_combination_records_each_terms_own_loss_beside_its_metrics():
    output, key = distogram_output(), jax.random.key(0)
    sequence = output.full_sequence[:LENGTH]
    helix, radius = HelixLoss(), DistogramRadiusOfGyration(target_radius=1.0)
    nested = OutputCombination((radius,), (jnp.array(5.0),))
    total, metrics = OutputCombination((helix, nested), (jnp.array(2.0), jnp.array(3.0)))(sequence, output, key=key)
    helix_loss, radius_loss = helix(sequence, output, key=key)[0], radius(sequence, output, key=key)[0]
    np.testing.assert_allclose(metrics["0"]["loss"], helix_loss)
    assert set(metrics["1"]) == {"0"}
    np.testing.assert_allclose(metrics["1"]["0"]["loss"], radius_loss)
    np.testing.assert_allclose(total, 2 * helix_loss + 15 * radius_loss, rtol=1e-6)

    class Clashing(HelixLoss):
        def __call__(self, sequence, output, *, key):
            value, _ = super().__call__(sequence, output, key=key)
            return value, {"loss": value}

    with pytest.raises(ValueError, match="may not be named 'loss'"):
        OutputCombination((Clashing(),), (jnp.array(1.0),))(sequence, output, key=key)


def test_helix_rewards_helical_spacing():
    key = jax.random.key(7)
    bins = jnp.linspace(2, 22, BINS)
    close = jnp.where(bins < 6, 8.0, 0.0)
    logits = jnp.zeros((N, N, BINS))
    helical = logits.at[jnp.arange(N - 3), jnp.arange(3, N)].set(close)
    output, sequence = distogram_output(logits), jnp.full((LENGTH, 20), 0.05)
    flat, _ = HelixLoss()(sequence, output, key=key)
    biased, _ = HelixLoss()(sequence, distogram_output(helical), key=key)
    assert float(biased) < float(flat)


def test_strand_rewards_extended_spacing_up_to_its_target_share():
    key = jax.random.key(7)
    bins = jnp.linspace(2, 22, BINS)
    sequence = jnp.full((LENGTH, 20), 0.05)
    rows, partners = jnp.arange(N - 3), jnp.arange(3, N)
    helical = jnp.zeros((N, N, BINS)).at[rows, partners].set(jnp.where(jnp.abs(bins - 5) < 0.2, 30.0, 0.0))
    extended = jnp.zeros((N, N, BINS)).at[rows, partners].set(jnp.where(jnp.abs(bins - 10) < 0.2, 30.0, 0.0))
    helix_loss, helix_metrics = StrandLoss()(sequence, distogram_output(helical), key=key)
    strand_loss, strand_metrics = StrandLoss()(sequence, distogram_output(extended), key=key)
    np.testing.assert_allclose(helix_metrics["extended_fraction"], 0.0, atol=1e-4)
    np.testing.assert_allclose(strand_metrics["extended_fraction"], 1.0, atol=1e-4)
    np.testing.assert_allclose(helix_loss, 0.4, atol=1e-4)
    np.testing.assert_allclose(strand_loss, jax.nn.elu(-0.6), atol=1e-4)
    half = jnp.where((jnp.arange(N - 3) % 2 == 0)[:, None], 10.0, 5.0)
    mixed = jnp.zeros((N, N, BINS)).at[rows, partners].set(jnp.where(jnp.abs(bins[None] - half) < 0.2, 30.0, 0.0))
    mixed_loss, mixed_metrics = StrandLoss()(sequence, distogram_output(mixed), key=key)
    assert 0.4 < float(mixed_metrics["extended_fraction"]) < 0.7
    assert float(strand_loss) < float(mixed_loss) < 0


def test_inter_contact_scores_every_target_residue():
    contact = jnp.where(jnp.linspace(2, 22, BINS) < 20, 8.0, 0.0)
    logits = jnp.zeros((N, N, BINS)).at[0, LENGTH:].set(contact).at[LENGTH:, 0].set(contact)
    output, sequence = distogram_output(logits), jnp.full((LENGTH, 20), 0.05)
    focused, _ = ESMFoldInterContact()(sequence, output, key=jax.random.key(0))
    spread, _ = ESMFoldInterContact(num_contacts=3)(sequence, output, key=jax.random.key(0))
    assert float(focused) < float(spread)


def test_inter_contact_epitope_idx_scores_only_those_rows():
    contact = jnp.where(jnp.linspace(2, 22, BINS) < 20, 8.0, 0.0)
    logits = jnp.zeros((N, N, BINS)).at[LENGTH, 0].set(contact).at[0, LENGTH].set(contact)
    output, sequence = distogram_output(logits), jnp.full((LENGTH, 20), 0.05)
    chosen, metrics = ESMFoldInterContact(epitope_idx=(0,), contact_distance=20.0)(
        sequence, output, key=jax.random.key(0)
    )
    row = contact_cross_entropy(logits[LENGTH : LENGTH + 1, :LENGTH], 20.0, output.distogram_bins)
    expected = -jnp.sort(row, descending=True, axis=-1)[:, :1].mean()
    np.testing.assert_allclose(chosen, expected, atol=2e-6)
    np.testing.assert_allclose(metrics["esmfold_inter_contact"], -chosen, atol=2e-6)
    whole, _ = ESMFoldInterContact(contact_distance=20.0)(sequence, output, key=jax.random.key(0))
    assert float(chosen) < float(whole)
    with pytest.raises(ValueError, match="epitope_idx"):
        ESMFoldInterContact(epitope_idx=())(sequence, output, key=jax.random.key(0))


def test_inter_contact_paratope_idx_limits_binder_partners():
    contact = jnp.where(jnp.linspace(2, 22, BINS) < 20, 8.0, 0.0)
    logits = jnp.zeros((N, N, BINS)).at[0, LENGTH:].set(contact).at[LENGTH:, 0].set(contact)
    output, sequence = distogram_output(logits), jnp.full((LENGTH, 20), 0.05)
    key = jax.random.key(0)
    whole, _ = ESMFoldInterContact(contact_distance=20.0)(sequence, output, key=key)
    kept, metrics = ESMFoldInterContact(paratope_idx=(0, 1), contact_distance=20.0)(sequence, output, key=key)
    np.testing.assert_allclose(kept, whole, atol=2e-6)
    np.testing.assert_allclose(metrics["esmfold_inter_contact"], -kept, atol=2e-6)
    missed, _ = ESMFoldInterContact(paratope_idx=(1, 2), contact_distance=20.0)(sequence, output, key=key)
    assert float(missed) > float(whole)
    rows = contact_cross_entropy(logits[LENGTH:, 1:3], 20.0, output.distogram_bins)
    np.testing.assert_allclose(missed, -rows.max(-1).mean(), atol=2e-6)
    with pytest.raises(ValueError, match="paratope_idx"):
        ESMFoldInterContact(paratope_idx=())(sequence, output, key=key)
    with pytest.raises(ValueError, match="num_contacts"):
        ESMFoldInterContact(paratope_idx=(0,), num_contacts=2)(sequence, output, key=key)


def test_inter_contact_min_reduction_keeps_the_worst_residue():
    contact = jnp.where(jnp.linspace(2, 22, BINS) < 8, 8.0, 0.0)
    logits = jnp.zeros((N, N, BINS)).at[LENGTH, 0].set(contact).at[0, LENGTH].set(contact)
    output, sequence = distogram_output(logits), jnp.full((LENGTH, 20), 0.05)
    key = jax.random.key(0)
    mean_loss, mean_metrics = ESMFoldInterContact(epitope_idx=(0, 1), contact_distance=8.0, reduction="mean")(
        sequence, output, key=key
    )
    min_loss, min_metrics = ESMFoldInterContact(epitope_idx=(0, 1), contact_distance=8.0, reduction="min")(
        sequence, output, key=key
    )
    rows = contact_cross_entropy(logits[LENGTH : LENGTH + 2, :LENGTH], 8.0, output.distogram_bins)
    per_target = jnp.sort(rows, descending=True, axis=-1)[:, :1].mean(-1)
    np.testing.assert_allclose(mean_metrics["esmfold_inter_contact"], per_target.mean(), atol=2e-6)
    np.testing.assert_allclose(min_metrics["esmfold_inter_contact"], per_target.min(), atol=2e-6)
    np.testing.assert_allclose(mean_loss, -per_target.mean(), atol=2e-6)
    assert float(min_loss) > float(mean_loss)
    bad, _ = ESMFoldInterContact(epitope_idx=(1,), contact_distance=8.0, reduction="min")(sequence, output, key=key)
    np.testing.assert_allclose(min_loss, bad, atol=2e-6)
    with pytest.raises(ValueError, match="reduction"):
        ESMFoldInterContact(epitope_idx=(0,), reduction="sum")(sequence, output, key=key)


@pytest.mark.parametrize(
    ("term", "message"),
    [
        (ESMFoldInterContact(), "ESMFoldInterContact requires distogram"),
        (HelixLoss(), "HelixLoss requires distogram"),
        (DistogramRadiusOfGyration(), "distogram geometry losses require"),
        (MAERadiusOfGyration(), "distogram geometry losses require"),
        (ESMFoldGlobularity(), "distogram geometry losses require"),
        (DistogramCE(PROFILE), "DistogramCE requires distogram logits"),
        (DistogramIPTMProxy(), "DistogramIPTMProxy requires distogram"),
        (ActualRadiusOfGyration(12.0), "ActualRadiusOfGyration requires backbone"),
    ],
)
def test_reports_missing_outputs(term, message):
    output = replace(distogram_output(), distogram_logits=None, backbone_coordinates=None)
    with pytest.raises(ValueError, match=message):
        term(output.full_sequence[:LENGTH], output, key=jax.random.key(0))


def test_helix_rejects_binders_shorter_than_the_i_plus_three_diagonal():
    output = replace(distogram_output(), binder_rows=jnp.arange(3))
    with pytest.raises(ValueError, match="at least four binder rows"):
        HelixLoss()(output.full_sequence[:3], output, key=jax.random.key(0))
