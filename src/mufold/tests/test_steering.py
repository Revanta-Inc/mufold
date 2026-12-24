import dataclasses
from types import SimpleNamespace
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import AtomArray
from mufold.design import (
    BinderTargetContact,
    DistogramCE,
    ESMFoldInterContact,
    PairContacts,
    PairDistanceRange,
    TargetTemplateDistogram,
    WithinBinderContact,
)
from mufold.design.structure import OutputCombination
from mufold.distributions import DistanceDistribution
from mufold.nn.recycling import RecyclingState
from mufold.prediction import StructurePrediction, make_sample
from mufold.prepared import PreparedJob
from mufold.steering import (
    SteeringConfig,
    TrunkState,
    _gradient,
    _jsd_distogram,
    _jsd_weights,
    _output,
    _RoundLoss,
    bypass_report,
    pair_diagnostics,
    restraint_ranking,
    sampled_report,
    steer,
)


class ToyAdapter(eqx.Module):
    mask: jax.Array
    gain: float = eqx.field(static=True, default=0.8)

    def state(self, carry):
        logits = jnp.stack([carry.z[..., 0], -carry.z[..., 0]], axis=-1)
        distribution = DistanceDistribution(
            logits,
            bins=jnp.array([3.0, 8.0]),
            boundaries=jnp.array([5.0]),
            token_mask=self.mask,
        )
        return TrunkState({"s": carry.s, "z": carry.z}, carry, distribution)

    def advance(self, carry, *, key):
        return self.state(RecyclingState(carry.s + 1, self.gain * carry.z + 0.1))


def fixture(padding=0, gain=0.8):
    n = 3 + padding
    z = np.zeros((n, n, 2), np.float32)
    z[:3, :3] = np.linspace(-1, 1, 18).reshape(3, 3, 2)
    mask = jnp.arange(n) < 3
    adapter = ToyAdapter(mask, gain)
    return adapter, adapter.state(RecyclingState(jnp.zeros((n, 2)), jnp.asarray(z)))


def test_one_update_then_release_uses_the_final_offset_once():
    adapter, initial = fixture()
    objective = PairContacts([[0, 2]], cutoff=5.0)
    config = SteeringConfig(
        steps=1, lr=0.07, release=2, lookahead=1, rounds=1, jsd_weight=0.0, reg_weight=0.0, max_pair_norm=None
    )
    key = jax.random.key(3)
    result, report = steer(adapter, initial, objective, key=key, config=config)
    z = initial.carry.z
    scale = z.std()
    mask = jnp.ones((3, 3, 1), bool)
    loss = _RoundLoss(objective, jnp.arange(3), mask, scale, jnp.array(z.size), None, 1.0, 0.0, 0.0)
    *_, grad = _gradient(loss, adapter, initial.carry, jnp.zeros_like(z), (jax.random.fold_in(key, 1),))
    g_rms2 = jnp.square(grad).sum() / z.size
    step_vec = config.lr * grad / jnp.maximum(jnp.sqrt(g_rms2), 1e-12)
    s_rms = jnp.sqrt(jnp.mean(jnp.square(step_vec), axis=-1, keepdims=True) + 1e-12)
    step_vec = step_vec * jnp.minimum(1.0, (5.0 * config.lr) / s_rms)
    offset = -step_vec
    expected = RecyclingState(initial.carry.s, z + scale * offset)
    for _ in range(config.lookahead + config.release):
        expected = adapter.advance(expected, key=key).carry
    np.testing.assert_allclose(result.carry.z, expected.z, atol=1e-6)
    np.testing.assert_array_equal(result.output["s"], expected.s)
    assert report.steps == 1
    assert report.offset_rms == pytest.approx(float(jnp.sqrt(jnp.mean(offset**2))), rel=1e-5)


def test_steering_improves_the_released_contact_and_preserves_the_anchor():
    adapter, initial = fixture(gain=1.0)
    original = np.asarray(initial.carry.z).copy()
    result, report = steer(
        adapter, initial, PairContacts([[0, 2]], cutoff=5.0), key=jax.random.key(0), config=SteeringConfig(steps=16)
    )
    assert report.loss_before_release < report.loss_at_zero_offset
    assert report.loss_after_release < report.loss_before
    assert report.probabilities_after is not None
    assert report.probabilities_before is not None
    assert report.probabilities_after[0] > report.probabilities_before[0]
    assert report.effective_cutoff == pytest.approx(5.0)
    assert report.contact_probability is not None
    assert report.max_pair_offset_rms > 0.0
    assert report.distogram_jsd >= 0.0
    np.testing.assert_array_equal(initial.carry.z, original)
    assert not np.array_equal(result.carry.z, original)


def test_release_probes_follow_same_trajectory_without_changing_sampling_state():
    adapter, initial = fixture()
    objective = PairContacts([[0, 2]], cutoff=5.0)
    cfg = SteeringConfig(steps=3, release=1)
    key = jax.random.key(11)
    plain, base = steer(adapter, initial, objective, key=key, config=cfg)
    sampled, traced = steer(
        adapter, initial, objective, key=key, config=dataclasses.replace(cfg, probe_releases=(2, 4))
    )
    np.testing.assert_array_equal(plain.carry.z, sampled.carry.z)
    np.testing.assert_array_equal(base.probabilities_after, traced.probabilities_after)
    for depth in (2, 4):
        _, direct = steer(adapter, initial, objective, key=key, config=dataclasses.replace(cfg, release=depth))
        np.testing.assert_array_equal(traced.release_metrics[depth]["pair_probability"], direct.probabilities_after)


@pytest.mark.parametrize(("rounds", "lookahead"), [(1, 1), (1, 2), (2, 2)])
def test_padding_does_not_change_the_real_entry_update(rounds, lookahead):
    runs = []
    config = SteeringConfig(steps=4, rounds=rounds, lookahead=lookahead)
    for padding in (0, 3):
        adapter, initial = fixture(padding)
        result, report = steer(
            adapter, initial, PairContacts([[0, 2]], cutoff=5.0), key=jax.random.key(0), config=config
        )
        runs.append((result, report))
    np.testing.assert_allclose(runs[0][0].carry.z, runs[1][0].carry.z[:3, :3], atol=1e-5)
    assert runs[0][1].scale == pytest.approx(runs[1][1].scale)
    assert runs[0][1].offset_rms == pytest.approx(runs[1][1].offset_rms, abs=1e-5)
    assert runs[0][1].max_pair_offset_rms == pytest.approx(runs[1][1].max_pair_offset_rms, abs=1e-5)
    assert runs[0][1].distogram_jsd == pytest.approx(runs[1][1].distogram_jsd, abs=1e-5)
    np.testing.assert_allclose(runs[0][1].loss_curve, runs[1][1].loss_curve, atol=1e-5)


def test_zero_steps_bypasses_advance_and_tolerance_still_releases():
    adapter, initial = fixture()
    objective = PairContacts([[0, 2]], cutoff=5.0)
    result, report = steer(adapter, initial, objective, key=jax.random.key(0), config=SteeringConfig(steps=0))
    assert result is initial
    assert report.steps == len(report.loss_curve) == 0
    assert SteeringConfig(steps=0).extra_passes == 0
    assert SteeringConfig(steps=30, rounds=2, lookahead=2, release=1).extra_passes == 4
    cfg = SteeringConfig(steps=10, tolerance=100)
    result, report = steer(adapter, initial, objective, key=jax.random.key(0), config=cfg)
    assert report.steps == 0
    assert len(report.loss_curve) == 1
    np.testing.assert_array_equal(result.carry.s, initial.carry.s + cfg.lookahead + cfg.release)


def test_zero_gradient_is_a_finite_no_update():
    adapter, initial = fixture(gain=0.0)
    _, report = steer(
        adapter, initial, PairContacts([[0, 2]], cutoff=5), key=jax.random.key(0), config=SteeringConfig(steps=3)
    )
    assert report.steps == 0
    assert report.offset_rms == 0
    assert np.isfinite(report.loss_after_release)


def test_per_pair_trust_region_clamps_offset():
    adapter, initial = fixture(gain=1.0)
    config = SteeringConfig(steps=12, lr=0.5, lookahead=1, rounds=1, jsd_weight=0.0, reg_weight=0.0, max_pair_norm=0.4)
    _, report = steer(adapter, initial, PairContacts([[0, 2]], cutoff=5.0), key=jax.random.key(0), config=config)
    assert report.max_pair_offset_rms <= 0.4 + 1e-5


@pytest.mark.parametrize(("lookahead", "jsd_w", "reg_w"), [(1, 0.0, 0.0), (2, 0.3, 0.05)])
def test_carry_gradient_matches_finite_difference(lookahead, jsd_w, reg_w):
    adapter, initial = fixture()
    term = PairContacts([[0, 2], [1, 2]], cutoff=5, contact=[True, False])
    offset = jnp.zeros_like(initial.carry.z)
    key = jax.random.key(0)
    mask = jnp.ones((3, 3, 1), bool)
    ref_probs = jax.nn.softmax(initial.distribution.logits, axis=-1)
    weights = _jsd_weights(initial.distribution, True, 0.25)
    loss = _RoundLoss(
        term, jnp.arange(3), mask, jnp.array(0.7), jnp.array(18.0), (ref_probs, weights), 0.25, jsd_w, reg_w
    )
    keys = tuple(jax.random.split(key, lookahead))
    out = _gradient(loss, adapter, initial.carry, offset, keys)
    grad = out[-1]
    direction = jnp.asarray(np.random.default_rng(2).normal(size=offset.shape), jnp.float32)
    eps = 0.001
    plus = _gradient(loss, adapter, initial.carry, offset + eps * direction, keys)[0]
    minus = _gradient(loss, adapter, initial.carry, offset - eps * direction, keys)[0]
    np.testing.assert_allclose((plus - minus) / (2 * eps), (grad * direction).sum(), rtol=2e-3, atol=1e-4)


def test_repeatability_and_existing_objectives():
    adapter, initial = fixture()
    objectives = [
        DistogramCE(jnp.array([0.9, 0.1])),
        TargetTemplateDistogram(jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])),
        BinderTargetContact(contact_distance=4.0),
        WithinBinderContact(max_contact_distance=4.0, min_sequence_separation=1, num_contacts_per_residue=1),
    ]
    for objective in objectives:
        a, ra = steer(adapter, initial, objective, key=jax.random.key(1), config=SteeringConfig(steps=2))
        b, rb = steer(adapter, initial, objective, key=jax.random.key(1), config=SteeringConfig(steps=2))
        np.testing.assert_array_equal(a.carry.z, b.carry.z)
        np.testing.assert_array_equal(ra.loss_curve, rb.loss_curve)
    assert ra.steps >= 0
    report = bypass_report(objectives[0], initial.distribution)
    assert report.steps == 0
    assert np.isfinite(report.loss_before)


def test_open_ended_distogram_cutoffs_are_rejected():
    adapter, initial = fixture()
    for objective in (BinderTargetContact(contact_distance=20.0), ESMFoldInterContact(contact_distance=22.0)):
        with pytest.raises(ValueError, match="exceeds the model's last finite bin boundary"):
            steer(adapter, initial, objective, key=jax.random.key(0), config=SteeringConfig(steps=1))
        with pytest.raises(ValueError, match="exceeds the model's last finite bin boundary"):
            bypass_report(objective, initial.distribution)


@pytest.mark.parametrize(
    "objective",
    [
        DistogramCE(jnp.array([0.9, 0.1])),
        TargetTemplateDistogram(jnp.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]), cutoff=3.0),
    ],
)
def test_weighted_and_nested_objectives_retain_pair_probabilities(objective):
    adapter, initial = fixture()
    key = jax.random.key(1)
    config = SteeringConfig(steps=2, jsd_weight=0.0, reg_weight=0.0)
    _, direct = steer(adapter, initial, objective, key=key, config=config)
    _, weighted = steer(adapter, initial, 2.0 * objective, key=key, config=config)
    nested = OutputCombination((2.0 * objective,), (jnp.array(3.0),))
    _, combined = steer(adapter, initial, nested, key=key, config=config)
    for phase in ("metrics_before", "metrics_before_release", "metrics_after_release"):
        expected = getattr(direct, phase)["pair_probability"]
        np.testing.assert_allclose(getattr(weighted, phase)["0"]["pair_probability"], expected, atol=2e-6)
        np.testing.assert_allclose(getattr(combined, phase)["0"]["0"]["pair_probability"], expected, atol=2e-6)
    bypass = bypass_report(nested, initial.distribution)
    np.testing.assert_array_equal(
        bypass.metrics_after_release["0"]["0"]["pair_probability"], direct.probabilities_before
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps": -1},
        {"steps": True},
        {"release": 0},
        {"probe_releases": (0,)},
        {"probe_releases": (True,)},
        {"probe_releases": [2, 4]},
        {"lookahead": 0},
        {"lookahead": (1,)},
        {"lookahead": (0, 2)},
        {"lookahead": (True, 2)},
        {"rounds": 0},
        {"rank": 0},
        {"rank": True},
        {"pair_scope": "invalid"},
        {"confidence_trunk": "invalid"},
        {"lr": 0},
        {"lr": float("nan")},
        {"lr_floor": -0.01},
        {"lr_floor": 1.1},
        {"jsd_interchain_weight": 1.1},
        {"jsd_entropy_weighting": "yes"},
        {"tolerance": float("inf")},
        {"pass1_weight": -0.1},
        {"pass1_weight": 1.5},
        {"jsd_weight": -0.1},
        {"reg_weight": -0.1},
        {"max_pair_norm": 0.0},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError, match="must be"):
        SteeringConfig(**kwargs)


def test_invalid_pairs_are_rejected_instead_of_clamped():
    adapter, initial = fixture(padding=1)
    for pairs in ([[0, 9]], [[0, 3]]):
        with pytest.raises(eqx.EquinoxRuntimeError):
            steer(
                adapter, initial, PairContacts(pairs, cutoff=5), key=jax.random.key(0), config=SteeringConfig(steps=0)
            )
    with pytest.raises(ValueError, match="unique"):
        PairContacts([[0, 1], [1, 0]], cutoff=5)
    with pytest.raises(ValueError, match="out of range"):
        PairContacts([[0, 2**32]], cutoff=5)


def test_contacts_snap_training_boundaries_and_normalize_over_pairs():
    distribution = DistanceDistribution(
        jnp.broadcast_to(jnp.log(jnp.array([0.1, 0.2, 0.3, 0.4])), (3, 3, 4)),
        bins=jnp.array([1.0, 2.0, 3.0, 99.0]),
        boundaries=jnp.array([4.0, 6.0, 8.0]),
    )
    output = _output(distribution, jnp.arange(3))
    objective = PairContacts([[0, 1], [0, 2]], cutoff=6.1, contact=[True, False])
    loss, metrics = objective(jnp.zeros((3, 20)), output, key=jax.random.key(0))
    np.testing.assert_allclose(metrics["pair_probability"], [0.3, 0.7], atol=1e-7)
    assert metrics["effective_cutoff"] == 6.0
    assert float(loss) == pytest.approx(-np.log([0.3, 0.7]).mean())
    tied = PairContacts([[0, 1]], cutoff=5.0)
    assert float(tied(jnp.zeros((3, 20)), output, key=jax.random.key(0))[1]["effective_cutoff"]) == 4.0


def test_contact_log_likelihood_does_not_subtract_from_one():
    _, initial = fixture()
    logits = jnp.broadcast_to(jnp.array([1000.0, -1000.0]), (3, 3, 2))
    distribution = dataclasses.replace(initial.distribution, logits=logits)
    objective = PairContacts([[0, 1]], cutoff=5.0, contact=False)
    loss, _ = objective(jnp.zeros((3, 20)), _output(distribution, jnp.arange(3)), key=jax.random.key(0))
    assert float(loss) == 2000.0
    grad = jax.grad(
        lambda values: objective(
            jnp.zeros((3, 20)),
            _output(dataclasses.replace(distribution, logits=values), jnp.arange(3)),
            key=jax.random.key(0),
        )[0]
    )(logits)
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0


def test_contact_margin_drops_only_satisfied_pair_gradients():
    _, initial = fixture()
    objective = PairContacts([[0, 1], [1, 2]], cutoff=5, contact=[False, True], target_probability=0.9)
    logits = jnp.zeros((3, 3, 2)).at[0, 1].set(jnp.array([-3.0, 3.0]))

    def loss(values):
        output = _output(dataclasses.replace(initial.distribution, logits=values), jnp.arange(3))
        return objective(jnp.zeros((3, 20)), output, key=jax.random.key(0))

    (value, metrics), grad = jax.value_and_grad(loss, has_aux=True)(logits)
    assert float(value) == pytest.approx(-np.log([0.9, 0.5]).mean())
    assert metrics["pair_probability"][0] > 0.99
    assert metrics["contact_probability"][0] < 0.01
    np.testing.assert_array_equal(grad[0, 1], 0)
    assert jnp.linalg.norm(grad[1, 2]) > 0


def test_satisfied_round_advances_and_rechecks_after_the_carry_changes():
    adapter, initial = fixture(gain=0.5)
    initial = adapter.state(RecyclingState(initial.carry.s, jnp.full_like(initial.carry.z, 4.0)))
    objective = PairContacts([[0, 1]], cutoff=5.0, target_probability=0.97)
    config = SteeringConfig(steps=8, rounds=2, lookahead=1)
    out, report = steer(adapter, initial, objective, key=jax.random.key(0), config=config)
    assert 0 < report.steps <= 4
    assert len(report.loss_curve) <= 5
    np.testing.assert_array_equal(out.carry.s, initial.carry.s + config.extra_passes)


def test_entropy_and_chain_weights_use_only_valid_pairs_and_preserve_scale():
    logits = jnp.broadcast_to(jnp.array([3.0, -3.0]), (4, 4, 2)).at[0, 1].set(0)
    d = DistanceDistribution(logits, asym_id=jnp.array([5, 5, 9, 0]), token_mask=jnp.arange(4) < 3)
    w = np.asarray(_jsd_weights(d, True, 0.25))
    np.testing.assert_array_equal(_output(d, jnp.arange(3)).asym_id, d.asym_id)
    assert w.sum() == pytest.approx(1)
    assert w[0, 1] == 0
    assert w[1, 2] == pytest.approx(0.25 * w[1, 0])
    np.testing.assert_array_equal(w[3], 0)
    np.testing.assert_allclose(_jsd_weights(d, False, 1), d.pair_mask / 9)
    np.testing.assert_array_equal(_jsd_weights(dataclasses.replace(d, logits=jnp.zeros_like(logits)), True, 1), 0)


def test_jsd_ignores_absent_bins_and_padding_in_the_forward_and_backward_pass():
    p = jnp.array([[[1.0, 0.0], [jnp.nan, jnp.nan]]])
    logits = jnp.array([[[-jnp.inf, 0.0], [-jnp.inf, -jnp.inf]]])
    weights = jnp.array([[1.0, 0.0]])
    value, grad = jax.value_and_grad(lambda q: _jsd_distogram(p, q, weights))(logits)
    assert float(value) == pytest.approx(np.log(2))
    assert np.isfinite(grad).all()
    np.testing.assert_array_equal(grad[0, 1], 0)


def test_lr_floor_keeps_late_updates_larger_at_the_same_budget():
    adapter, initial = fixture(gain=1.0)
    term = PairContacts([[0, 2]], cutoff=5.0, target_probability=1)
    config = SteeringConfig(steps=5, lr=0.01, lookahead=1, rounds=1, jsd_weight=0, reg_weight=0, lr_floor=0)
    _, decay = steer(adapter, initial, term, key=jax.random.key(0), config=config)
    _, constant = steer(adapter, initial, term, key=jax.random.key(0), config=dataclasses.replace(config, lr_floor=1))
    assert decay.steps == constant.steps == config.steps
    assert decay.offset_rms < constant.offset_rms


def test_binder_target_contact_uses_cross_chain_partners_on_shared_steering_rows():
    _, initial = fixture()
    chains = jnp.array([8, 8, 3])
    same = chains[:, None] == chains[None, :]
    logits = jnp.where(same[..., None], jnp.array([10.0, -10.0]), jnp.array([-1.0, 1.0]))
    distribution = dataclasses.replace(initial.distribution, logits=logits, asym_id=chains)
    wanted = float(-jax.nn.log_softmax(jnp.array([-1.0, 1.0]))[0])
    for target in (None, (2,)):
        objective = BinderTargetContact(contact_distance=4.0, epitope_idx=target)
        assert bypass_report(objective, distribution).loss_before == pytest.approx(wanted)
    with pytest.raises(eqx.EquinoxRuntimeError, match="too few eligible"):
        bypass_report(BinderTargetContact(contact_distance=4.0, epitope_idx=(0,), paratope_idx=(1,)), distribution)


def test_interval_probability_uses_native_bins_and_rejects_empty_intervals():
    p = jnp.array([0.1, 0.2, 0.3, 0.4])
    d = DistanceDistribution(jnp.broadcast_to(jnp.log(p), (3, 3, 4)), boundaries=jnp.array([4.0, 6.0, 25.0]))
    objective = PairDistanceRange([[0, 1], [0, 2]], min_distance=[0, 5.8], max_distance=[6.1, 24.9])
    report = bypass_report(objective, d)
    assert report.probabilities_after is not None
    np.testing.assert_allclose(report.probabilities_after, [0.3, 0.3], atol=1e-6)
    np.testing.assert_allclose(report.metrics_after_release["effective_range"], [[0, 6], [6, 25]])
    assert report.loss_before == pytest.approx(-np.log(0.3))
    with pytest.raises(eqx.EquinoxRuntimeError, match="no resolvable native bin"):
        bypass_report(PairDistanceRange([[0, 1]], min_distance=23, max_distance=25), d)
    with pytest.raises(ValueError, match="min_distance"):
        PairDistanceRange([[0, 1]], min_distance=7, max_distance=6)


@pytest.mark.parametrize("rep_key", ["token_to_rep_atom", "one_hot", "distogram_atom_idx", "distogram_rep_atom_mask"])
def test_chain_pairs_and_sampled_intervals_use_native_atoms_across_padding(rep_key):
    atoms = AtomArray(5)
    atoms.chain_id = np.array(["R", "R", "L", "L", "A"])
    atoms.res_id = np.array([7, 7, 1, 1, 9])
    atoms.atom_name = np.array(["P", "C4", "C1", "C2", "N"])
    atoms.coord = np.zeros((5, 3), np.float32)
    atoms.coord[:, 0] = [0, 2, 24, 27, 28]
    features = {
        "token_index": np.arange(5),
        "ref_pos": np.zeros((6, 3)),
        "atom_pad_mask": np.array([1, 1, 0, 1, 1, 1], bool),
        "token_pad_mask": np.array([1, 0, 1, 1, 1], bool),
        "atom_to_token": np.array([0, 0, 0, 2, 3, 4]),
    }
    if rep_key == "distogram_rep_atom_mask":
        features[rep_key] = np.array([0, 1, 0, 1, 1, 0])
    elif rep_key == "one_hot":
        matrix = np.zeros((5, 6), int)
        matrix[[0, 2, 3], [1, 3, 4]] = 1
        features["token_to_rep_atom"] = matrix
    else:
        features[rep_key] = np.array([1, 0, 3, 4, -1])
    job = PreparedJob(features, atoms)
    pairs = job.resolve_pairs([(("R", 7), ("L", 1, "C1")), (("L", 1, "C2"), ("R", 7)), (("A", 9), ("R", 7))])
    np.testing.assert_array_equal(pairs, [[0, 2], [3, 0], [4, 0]])
    with pytest.raises(ValueError, match="ambiguous"):
        job.resolve_pairs([(("R", 7), ("L", 1))])
    with pytest.raises(ValueError, match="no prepared token"):
        job.resolve_pairs([(("R", 1), ("A", 9))])

    sample = make_sample(
        index=0,
        atoms=atoms,
        coords=atoms.coord,
        atom_token=np.array([0, 0, 1, 2, 3]),
        token_mol_type=["rna", "ligand", "ligand", "protein"],
    )
    d = DistanceDistribution(
        np.zeros((5, 5, 3), np.float32),
        boundaries=np.array([6.0, 22.0]),
        token_mask=job.token_mask,
    )
    pred = cast(StructurePrediction, SimpleNamespace(job=job, distogram_distribution=d, samples=lambda: [sample]))
    ranges = PairDistanceRange(pairs, min_distance=[6, 6, 0], max_distance=25)
    report = sampled_report(pred, bypass_report(ranges, d))
    assert report.sampled_pair_distances is not None
    np.testing.assert_allclose(report.sampled_pair_distances, [[22, 25, np.nan]])
    np.testing.assert_array_equal(report.sampled_pair_satisfied, [[True, True, False]])
    np.testing.assert_array_equal(report.metrics_after_release["effective_range"][:, 1], 22)
    contact = PairContacts(pairs, cutoff=22, contact=[True, False, False])
    np.testing.assert_array_equal(
        sampled_report(pred, bypass_report(contact, d)).sampled_pair_satisfied, [[True, True, False]]
    )


def test_pair_distance_range_margin_and_validation():
    _, initial = fixture()
    for probability in (0.0, 1.1, np.nan, True, False):
        with pytest.raises(ValueError, match="target_probability"):
            PairDistanceRange([[0, 1]], max_distance=5.0, target_probability=probability)
        with pytest.raises(ValueError, match="target_probability"):
            PairContacts([[0, 1]], cutoff=5.0, target_probability=probability)

    objective = PairDistanceRange([[0, 1], [1, 2]], min_distance=0.0, max_distance=5.0, target_probability=0.9)
    logits = jnp.zeros((3, 3, 2)).at[0, 1].set(jnp.array([3.0, -3.0]))

    def loss(values):
        output = _output(dataclasses.replace(initial.distribution, logits=values), jnp.arange(3))
        return objective(jnp.zeros((3, 20)), output, key=jax.random.key(0))

    (value, metrics), grad = jax.value_and_grad(loss, has_aux=True)(logits)
    assert float(value) == pytest.approx(-np.log([0.9, 0.5]).mean())
    assert metrics["pair_probability"][0] > 0.95
    np.testing.assert_array_equal(grad[0, 1], 0)
    assert jnp.linalg.norm(grad[1, 2]) > 0
    assert not bool(objective.margin_satisfied(metrics))

    both_high = logits.at[1, 2].set(jnp.array([3.0, -3.0]))
    _, both_metrics = loss(both_high)
    assert bool(objective.margin_satisfied(both_metrics))
    assert PairDistanceRange([[0, 1]], max_distance=5.0, target_probability=1.0).margin_satisfied(both_metrics) is None


def test_composable_margin_early_stopping():
    adapter, initial = fixture(gain=0.5)
    initial = adapter.state(RecyclingState(initial.carry.s, jnp.full_like(initial.carry.z, 4.0)))
    config = SteeringConfig(steps=8, rounds=2, lookahead=1)

    # PairDistanceRange, weighted PairContacts, and combined pair restraints all early-stop on margin.
    range_obj = PairDistanceRange([[0, 1]], min_distance=0.0, max_distance=5.0, target_probability=0.97)
    weighted_obj = 2.0 * PairContacts([[0, 1]], cutoff=5.0, target_probability=0.97)
    combined_obj = PairContacts([[0, 1]], cutoff=5.0, target_probability=0.97) + PairDistanceRange(
        [[0, 2]], min_distance=0.0, max_distance=5.0, target_probability=0.97
    )
    for obj in (range_obj, weighted_obj, combined_obj):
        _, report = steer(adapter, initial, obj, key=jax.random.key(0), config=config)
        assert 0 < report.steps <= 4
        assert len(report.loss_curve) <= 5

    # Mixed margined + unbounded objective and negatively weighted objectives must not early-stop on margin.
    mixed = PairContacts([[0, 1]], cutoff=5.0, target_probability=0.5) + DistogramCE(jnp.array([0.9, 0.1]))
    output = _output(initial.distribution, jnp.arange(3))
    _, mixed_metrics = mixed(jnp.zeros((3, 20)), output, key=jax.random.key(0))
    assert mixed.margin_satisfied(mixed_metrics) is None

    neg = -1.0 * PairContacts([[0, 1]], cutoff=5.0, target_probability=0.5)
    _, neg_metrics = neg(jnp.zeros((3, 20)), output, key=jax.random.key(0))
    assert not bool(neg.margin_satisfied(neg_metrics))


def test_deterministic_adapter_skips_redundant_best_offset_probe(monkeypatch):
    import mufold.steering as steering_mod

    class DetAdapter(ToyAdapter):
        @property
        def deterministic(self) -> bool:
            return True

    adapter_nd, initial = fixture(gain=1.0)
    adapter_det = DetAdapter(adapter_nd.mask, adapter_nd.gain)
    objective = PairContacts([[0, 2]], cutoff=5.0, target_probability=1.0)
    config = SteeringConfig(steps=6, lr=0.05, rounds=2, lookahead=2, jsd_weight=0.0, reg_weight=0.0)

    calls = 0
    real_advance = steering_mod._advance

    def counting_advance(adapter, carry, key):
        nonlocal calls
        calls += 1
        return real_advance(adapter, carry, key)

    monkeypatch.setattr(steering_mod, "_advance", counting_advance)

    out_nd, rep_nd = steer(adapter_nd, initial, objective, key=jax.random.key(0), config=config)
    calls_nd = calls
    calls = 0
    out_det, rep_det = steer(adapter_det, initial, objective, key=jax.random.key(0), config=config)
    calls_det = calls

    np.testing.assert_allclose(out_det.carry.z, out_nd.carry.z, atol=1e-6)
    np.testing.assert_allclose(rep_det.loss_curve, rep_nd.loss_curve, atol=1e-6)
    # Skipping redundant best_offset re-evaluation saves lookahead passes on every improving round.
    assert calls_det == calls_nd - config.rounds * config.lookahead

    # When the final step overshoots (large lr), deterministic adapter still selects best_offset accurately.
    overshoot = SteeringConfig(steps=4, lr=2.0, rounds=1, lookahead=1, jsd_weight=0.0, reg_weight=0.5)
    out_nd2, _ = steer(adapter_nd, initial, objective, key=jax.random.key(1), config=overshoot)
    out_det2, _ = steer(adapter_det, initial, objective, key=jax.random.key(1), config=overshoot)
    np.testing.assert_allclose(out_det2.carry.z, out_nd2.carry.z, atol=1e-6)


class _StubModel(eqx.Module):
    attrs: tuple[tuple[str, Any], ...] = eqx.field(static=True)

    def __getattr__(self, name: str) -> Any:
        for key, value in self.attrs:
            if key == name:
                return value
        raise AttributeError(name)


def _stub(**attrs: Any) -> Any:
    return _StubModel(tuple(attrs.items()))


def test_opendde_steering_adapter_forwards_msa_options_and_determinism():
    from mufold.models.opendde.model.opendde import TrunkOutputs
    from mufold.models.opendde.steering import SteeringAdapter

    recorded: list[dict] = []

    def embed_trunk(batch, *, initial_state, msa_key, msa_depth, **kwargs):
        recorded.append({"msa_key": msa_key, "msa_depth": msa_depth})
        return TrunkOutputs(s_inputs=initial_state.s, s=initial_state.s, z=initial_state.z)

    model = _stub(
        config=_stub(msa_depth=8),
        embed_trunk=embed_trunk,
        distogram_head=lambda z: jnp.zeros((*z.shape[:2], 4), jnp.float32),
    )
    msa = {"msa": jnp.zeros((10, 3), jnp.int8)}
    dist = DistanceDistribution(jnp.zeros((3, 3, 4), jnp.float32))
    carry = RecyclingState(jnp.zeros((3, 4), jnp.float32), jnp.zeros((3, 3, 4), jnp.float32))
    key = jax.random.key(7)

    def make(msa_val=msa, **kw):
        return SteeringAdapter(model, {}, msa_val, None, dist, "xla", "xla", "fp32", **kw)

    stoch = make(msa_sampling=True, msa_depth=4)
    assert not stoch.deterministic
    stoch.advance(carry, key=key)
    assert recorded[-1]["msa_depth"] == 4
    np.testing.assert_array_equal(
        jax.random.key_data(recorded[-1]["msa_key"]), jax.random.key_data(jax.random.fold_in(key, 1))
    )

    det_off = make(msa_sampling=False, msa_depth=4)
    assert det_off.deterministic
    det_off.advance(carry, key=key)
    assert recorded[-1] == {"msa_key": None, "msa_depth": 4}

    assert make(msa_val=None, msa_sampling=True).deterministic
    assert make(msa_sampling=True, msa_depth=10).deterministic


def test_model_steering_adapters_report_determinism():
    from mufold.models.boltz2.steering import SteeringAdapter as Boltz2Adapter
    from mufold.models.promera.steering import SteeringAdapter as PromeraAdapter
    from mufold.models.promera2.steering import SteeringAdapter as Promera2Adapter
    from mufold.models.protenix2.steering import SteeringAdapter as Protenix2Adapter

    dist = DistanceDistribution(jnp.zeros((3, 3, 2), jnp.float32))
    assert Boltz2Adapter(cast(Any, None), {}, dist, "xla", False, "fp32", False).deterministic

    promera_model = _stub(msas_per_trunk_iter=4)
    assert PromeraAdapter(promera_model, {"msa": jnp.zeros((4, 3), jnp.int8)}, dist, "xla", "fp32", False).deterministic
    assert not PromeraAdapter(
        promera_model, {"msa": jnp.zeros((5, 3), jnp.int8)}, dist, "xla", "fp32", False
    ).deterministic
    assert Promera2Adapter(
        promera_model, {"msa": jnp.zeros((4, 3), jnp.int8)}, dist, "xla", "fp32", False
    ).deterministic
    assert not Promera2Adapter(
        promera_model, {"msa": jnp.zeros((5, 3), jnp.int8)}, dist, "xla", "fp32", False
    ).deterministic

    assert Protenix2Adapter(cast(Any, None), {}, dist, "xla", "xla", False, False, "fp32", False).deterministic
    assert not Protenix2Adapter(cast(Any, None), {}, dist, "xla", "xla", False, True, "fp32", False).deterministic
    assert not Protenix2Adapter(cast(Any, None), {}, dist, "xla", "xla", None, False, "fp32", False).deterministic


def test_steering_adapters_forward_precomputed_embeddings():
    from mufold.models.boltz2.model.boltz2 import TrunkOutput
    from mufold.models.boltz2.steering import SteeringAdapter as Boltz2Adapter
    from mufold.models.boltz2.steering import embed_inputs as boltz2_embed_inputs
    from mufold.models.opendde.steering import SteeringAdapter as OpenDDEAdapter
    from mufold.models.opendde.steering import embed_inputs as opendde_embed_inputs
    from mufold.models.promera.model import TrunkOutputs as PromeraTrunkOutputs
    from mufold.models.promera.steering import SteeringAdapter as PromeraAdapter
    from mufold.models.promera.steering import embed_from_trunk
    from mufold.models.promera2.model import TrunkOutputs as Promera2TrunkOutputs
    from mufold.models.promera2.steering import SteeringAdapter as Promera2Adapter
    from mufold.models.promera2.steering import embed_from_trunk as promera2_embed_from_trunk
    from mufold.models.protenix2.steering import SteeringAdapter as Protenix2Adapter
    from mufold.models.protenix2.steering import embed_inputs as protenix2_embed_inputs
    from mufold.nn.recycling import EmbeddedInputs

    dist = DistanceDistribution(jnp.zeros((3, 3, 2)), boundaries=jnp.array([4.0]))
    carry = RecyclingState(jnp.zeros((3, 2)), jnp.zeros((3, 3, 2)))
    key = jax.random.key(0)
    ones_s, ones_z = jnp.ones((3, 2), jnp.float32), jnp.ones((3, 3, 2), jnp.float32)
    zeros_z = jnp.zeros((3, 3, 2), jnp.float32)
    seen: dict[str, dict[str, Any]] = {name: {} for name in ("boltz2", "opendde", "promera", "promera2", "protenix2")}

    def record(name: str, result: Any):
        def _fn(*_args, **kw):
            seen[name].update(kw)
            return result

        return _fn

    # Boltz-2: adapter forwarding + s_inputs reuse without calling input_embedder.
    emb_b2 = EmbeddedInputs(s_inputs=ones_s, s_init=ones_s, z_init=ones_z, relpos=ones_z, msa_num_mask=jnp.ones((3, 3)))
    fake_b2 = _stub(
        trunk=record("boltz2", TrunkOutput(ones_s, carry.s, carry.z, ones_z, jnp.empty((0, 0, 0), carry.z.dtype))),
        distogram_module=lambda z: z[:, :, None, :],
    )
    Boltz2Adapter(fake_b2, {}, dist, "xla", False, "bf16", False, embedded=emb_b2).advance(carry, key=key)
    assert seen["boltz2"]["embedded"] is emb_b2
    assert seen["boltz2"]["compute_distogram"] is False

    embed_calls = {"n": 0}

    def fail_embedder(_f):
        embed_calls["n"] += 1
        return ones_s

    fake_b2_embed = _stub(
        input_embedder=fail_embedder,
        s_init=lambda x: x * 2.0,
        z_init_1=lambda x: x,
        z_init_2=lambda x: x,
        rel_pos=lambda _f: zeros_z,
        token_bonds=lambda _x: zeros_z,
        token_bonds_type=lambda _x: zeros_z,
        contact_conditioning=lambda _f: zeros_z,
    )
    b2_feats = {
        "msa_mask": jnp.ones((2, 3), jnp.float32),
        "token_bonds": jnp.zeros((3, 3, 1), jnp.float32),
        "type_bonds": jnp.zeros((3, 3), jnp.int32),
    }
    given_si = jnp.full((3, 2), 3.0, jnp.float32)
    out_reuse = boltz2_embed_inputs(fake_b2_embed, b2_feats, "fp32", s_inputs=given_si)
    assert embed_calls["n"] == 0
    np.testing.assert_allclose(out_reuse.s_inputs, given_si)
    assert out_reuse.s_init is not None
    np.testing.assert_allclose(out_reuse.s_init, given_si * 2.0)
    assert out_reuse.msa_num_mask is not None
    np.testing.assert_allclose(out_reuse.msa_num_mask, jnp.full((3, 3), 2.0))

    # OpenDDE & Protenix-2: embed_inputs + adapter forwarding.
    trunk_stub = SimpleNamespace(recycling_state=carry, z=carry.z)

    def pair_fn(s_init, _batch):
        return s_init[:, None] + s_init[None, :]

    def make_emb(n):
        return EmbeddedInputs(s_inputs=jnp.ones((n, 2)), s_init=jnp.full((n, 2), 2.0), z_init=jnp.ones((n, n, 2)))

    fake_od = _stub(
        config=_stub(msa_depth=8),
        embed_inputs=lambda _batch, n_token: make_emb(n_token),
        initial_pair=pair_fn,
        embed_trunk=record("opendde", trunk_stub),
        distogram_head=lambda z: z,
    )
    od_emb = opendde_embed_inputs(fake_od, {}, 3)
    assert od_emb.z_init.shape == (3, 3, 2)
    OpenDDEAdapter(fake_od, {}, None, None, dist, "xla", "xla", "fp32", embedded=od_emb).advance(carry, key=key)
    assert seen["opendde"]["embedded"] is od_emb

    fake_px = _stub(
        config=_stub(n_cycle=1, msa_depth=4, mc_dropout_rate=0.0, msa_sampling=False),
        embed_inputs=lambda _batch: make_emb(3),
        initial_pair=pair_fn,
        embed_trunk=record("protenix2", trunk_stub),
        distogram=lambda out: out.z,
    )
    px_emb = protenix2_embed_inputs(fake_px, {})
    assert px_emb.z_init.shape == (3, 3, 2)
    Protenix2Adapter(
        fake_px,
        {"msa_row_mask": jnp.ones((2,), bool)},
        dist,
        "xla",
        "xla",
        False,
        False,
        "fp32",
        False,
        embedded=px_emb,
    ).advance(carry, key=key)
    assert seen["protenix2"]["embedded"] is px_emb

    # Promera: embed_from_trunk dtype restoration + adapter forwarding.
    widened_pr = PromeraTrunkOutputs(s_inputs=ones_s, s_init=ones_s, z_init=ones_z, relpos=ones_z, s=carry.s, z=carry.z)
    emb_pr_bf16 = embed_from_trunk(widened_pr, "bf16", has_distogram_emb=False)
    assert emb_pr_bf16.s_inputs.dtype == jnp.float32
    assert emb_pr_bf16.s_init is not None
    assert emb_pr_bf16.s_init.dtype == jnp.bfloat16
    assert emb_pr_bf16.z_init.dtype == jnp.bfloat16
    assert emb_pr_bf16.relpos is not None
    assert emb_pr_bf16.relpos.dtype == jnp.bfloat16
    assert embed_from_trunk(widened_pr, "bf16", has_distogram_emb=True).z_init.dtype == jnp.float32

    fake_pr = _stub(
        msas_per_trunk_iter=4,
        pairformer_forward=record("promera", widened_pr),
        distogram_module=lambda z: z,
    )
    PromeraAdapter(
        fake_pr, {"msa": jnp.zeros((1, 3), jnp.int8)}, dist, "xla", "bf16", False, embedded=emb_pr_bf16
    ).advance(carry, key=key)
    assert seen["promera"]["embedded"] is emb_pr_bf16
    assert seen["promera"]["compute_distogram"] is False

    # Promera-2: pair-only embed_from_trunk dtype restoration + adapter forwarding.
    pair_carry = RecyclingState(None, carry.z)
    widened_p2 = Promera2TrunkOutputs(s_inputs=ones_s, z_init=ones_z, relpos=ones_z, z=carry.z)
    emb_p2_bf16 = promera2_embed_from_trunk(widened_p2, "bf16", has_distogram_emb=False)
    assert emb_p2_bf16.s_inputs.dtype == jnp.float32
    assert emb_p2_bf16.s_init is None
    assert emb_p2_bf16.z_init.dtype == jnp.bfloat16
    assert emb_p2_bf16.relpos is not None
    assert emb_p2_bf16.relpos.dtype == jnp.bfloat16
    assert promera2_embed_from_trunk(widened_p2, "bf16", has_distogram_emb=True).z_init.dtype == jnp.float32

    fake_p2 = _stub(
        msas_per_trunk_iter=4,
        pairformer_forward=record("promera2", widened_p2),
        distogram_module=lambda z: z,
    )
    Promera2Adapter(
        fake_p2, {"msa": jnp.zeros((1, 3), jnp.int8)}, dist, "xla", "bf16", False, embedded=emb_p2_bf16
    ).advance(pair_carry, key=key)
    assert seen["promera2"]["embedded"] is emb_p2_bf16
    assert seen["promera2"]["compute_distogram"] is False


def test_global_rms_preserves_sparse_pair_step_hierarchy():
    # Global RMS preserves the gradient-magnitude hierarchy so hot pairs take up to 5*lr steps
    # while weak background pairs move proportionally less instead of being equalized.
    from mufold.steering import _MAX_PAIR_STEP_MULT, _step_leaf

    param = jnp.zeros((10, 10, 4), jnp.float32)
    grad = jnp.full((10, 10, 4), 1e-3, jnp.float32).at[0, 1].set(1.0)
    mask = jnp.ones((10, 10, 1), bool)
    lr = 0.08
    new_p, _, _ = _step_leaf(
        param, grad, jnp.zeros_like(param), jnp.zeros((), jnp.float32), mask, jnp.asarray(1.0), jnp.asarray(lr)
    )
    hot_rms = float(jnp.sqrt(jnp.mean(jnp.square(new_p[0, 1]))))
    bg_rms = float(jnp.sqrt(jnp.mean(jnp.square(new_p[5, 6]))))
    assert hot_rms == pytest.approx(_MAX_PAIR_STEP_MULT * lr, rel=1e-4)
    assert bg_rms < 0.05 * hot_rms


def test_ordinal_distance_shaping_provides_long_range_gradients():
    for bad in (-0.1, np.nan, True):
        with pytest.raises(ValueError, match="distance_weight"):
            PairContacts([[0, 1]], cutoff=4.0, distance_weight=bad)
        with pytest.raises(ValueError, match="distance_weight"):
            PairDistanceRange([[0, 1]], max_distance=4.0, distance_weight=bad)

    boundaries = jnp.array([4.0, 6.0, 8.0])

    def eval_logits(objective, bin_logits):
        logits = jnp.zeros((3, 3, 4), jnp.float32).at[0, 1].set(bin_logits)
        dist = DistanceDistribution(logits, boundaries=boundaries)
        return objective(jnp.zeros((3, 20)), _output(dist, jnp.arange(3)), key=jax.random.key(0))

    # Moving mass from bin 3 (9 A) to bin 2 (7 A) drops loss when target is < 4 A.
    far = jnp.array([-20.0, -20.0, -20.0, 0.0])
    closer = jnp.array([-20.0, -20.0, 0.0, -20.0])
    contact_plain = PairContacts([[0, 1]], cutoff=4.0, distance_weight=0.0)
    contact_shaped = PairContacts([[0, 1]], cutoff=4.0, distance_weight=0.1)
    assert float(eval_logits(contact_plain, closer)[0]) == pytest.approx(float(eval_logits(contact_plain, far)[0]))
    l_far, m_far = eval_logits(contact_shaped, far)
    l_closer, m_closer = eval_logits(contact_shaped, closer)
    assert float(l_closer) < float(l_far)
    assert float(m_closer["expected_violation"][0]) < float(m_far["expected_violation"][0])

    # Forbidden contact pushes mass smoothly from 3 A -> 5 A -> >6 A.
    very_near = jnp.array([0.0, -20.0, -20.0, -20.0])
    mid_near = jnp.array([-20.0, 0.0, -20.0, -20.0])
    forbid_shaped = PairContacts([[0, 1]], cutoff=6.0, contact=False, distance_weight=0.1)
    assert float(eval_logits(forbid_shaped, mid_near)[0]) < float(eval_logits(forbid_shaped, very_near)[0])

    # PairDistanceRange [4, 6] penalizes both below (bin 0) and above (bin 3), zero inside (bin 1).
    rng_shaped = PairDistanceRange([[0, 1]], min_distance=4.0, max_distance=6.0, distance_weight=0.1)
    _, m_in = eval_logits(rng_shaped, jnp.array([-20.0, 0.0, -20.0, -20.0]))
    _, m_lo = eval_logits(rng_shaped, very_near)
    _, m_hi = eval_logits(rng_shaped, far)
    assert float(m_in["expected_violation"][0]) < 1e-6
    assert float(m_lo["expected_violation"][0]) > 0.5
    assert float(m_hi["expected_violation"][0]) > 2.0


def test_low_rank_steering_respects_norm_and_padding_invariance():
    objective = PairContacts([[0, 2]], cutoff=5.0)
    cfg = SteeringConfig(steps=6, lr=0.2, rounds=1, lookahead=1, rank=2, max_pair_norm=0.4, jsd_weight=0.0)
    runs = []
    for padding in (0, 3):
        adapter, initial = fixture(padding=padding, gain=1.0)
        out, rep = steer(adapter, initial, objective, key=jax.random.key(0), config=cfg)
        assert rep.loss_after_release < rep.loss_before
        assert rep.max_pair_offset_rms <= 0.4 + 1e-5
        runs.append((out, rep))
    np.testing.assert_allclose(runs[0][0].carry.z, runs[1][0].carry.z[:3, :3], atol=1e-5)
    np.testing.assert_allclose(runs[0][1].loss_curve, runs[1][1].loss_curve, atol=1e-5)


def test_pair_scope_interchain_and_local_mask_perturbations():
    class ChainToyAdapter(ToyAdapter):
        asym_id: jax.Array = eqx.field(default_factory=lambda: jnp.array([0, 0, 1, 1]))

        def state(self, carry):
            st = super().state(carry)
            return dataclasses.replace(st, distribution=dataclasses.replace(st.distribution, asym_id=self.asym_id))

    n = 4
    z = jnp.asarray(np.linspace(-1, 1, n * n * 2, dtype=np.float32).reshape(n, n, 2))
    adapter = ChainToyAdapter(jnp.ones(n, bool), gain=1.0)
    initial = adapter.state(RecyclingState(jnp.zeros((n, 2)), z))
    unsteered_z = z + 0.2  # 1 lookahead + 1 release pass with gain=1.0, +0.1 per pass

    # Interchain scope leaves all intra-chain entries untouched.
    out_inter, _ = steer(
        adapter,
        initial,
        PairContacts([[0, 2], [0, 1]], cutoff=5.0),
        key=jax.random.key(0),
        config=SteeringConfig(steps=4, rounds=1, lookahead=1, pair_scope="interchain", jsd_weight=0.0),
    )
    delta_inter = np.asarray(out_inter.carry.z - unsteered_z)
    assert np.linalg.norm(delta_inter[0, 2]) > 0
    np.testing.assert_allclose(delta_inter[:2, :2], 0.0, atol=1e-6)
    np.testing.assert_allclose(delta_inter[2:, 2:], 0.0, atol=1e-6)

    # Local scope only perturbs rows/cols touching restrained tokens {0, 2}.
    out_local, _ = steer(
        adapter,
        initial,
        PairContacts([[0, 2]], cutoff=5.0),
        key=jax.random.key(0),
        config=SteeringConfig(steps=4, rounds=1, lookahead=1, pair_scope="local", jsd_weight=0.0),
    )
    delta_local = np.asarray(out_local.carry.z - unsteered_z)
    assert np.linalg.norm(delta_local[0, 2]) > 0
    np.testing.assert_allclose(delta_local[1, 3], 0.0, atol=1e-6)
    np.testing.assert_allclose(delta_local[3, 1], 0.0, atol=1e-6)

    # Invalid scope/input combinations raise clearly.
    with pytest.raises(ValueError, match="explicit pair restraints"):
        steer(
            adapter,
            initial,
            DistogramCE(jnp.array([0.9, 0.1])),
            key=jax.random.key(0),
            config=SteeringConfig(steps=2, pair_scope="local"),
        )
    mono_adapter, mono_init = fixture()
    with pytest.raises(ValueError, match="chain IDs"):
        steer(
            mono_adapter,
            mono_init,
            PairContacts([[0, 2]], cutoff=5.0),
            key=jax.random.key(0),
            config=SteeringConfig(steps=2, pair_scope="interchain"),
        )


def test_curriculum_lookahead_schedule():
    adapter, initial = fixture(gain=1.0)
    objective = PairContacts([[0, 2]], cutoff=5.0, target_probability=1.0)
    cfg = SteeringConfig(steps=6, rounds=2, lookahead=(1, 2), release=1, jsd_weight=0.3)
    assert cfg.extra_passes == 4
    out, rep = steer(adapter, initial, objective, key=jax.random.key(0), config=cfg)
    assert rep.steps == 6
    assert rep.loss_after_release < rep.loss_before
    np.testing.assert_array_equal(out.carry.s, initial.carry.s + cfg.extra_passes)


def test_robust_max_loss_caps_outlier_restraint_and_reports_pair_diagnostics():
    for bad in (0.0, -1.0, np.nan, True):
        with pytest.raises(ValueError, match="max_loss"):
            PairContacts([[0, 1]], cutoff=5.0, max_loss=bad)

    _, initial = fixture()
    # Pair (0,1) is wildly inconsistent (extreme wrong logits); pair (1,2) is moderately off.
    logits = (
        jnp.zeros((3, 3, 2), jnp.float32).at[0, 1].set(jnp.array([-50.0, 50.0])).at[1, 2].set(jnp.array([0.0, 1.0]))
    )
    dist = dataclasses.replace(initial.distribution, logits=logits)
    out = _output(dist, jnp.arange(3))

    uncapped = PairContacts([[0, 1], [1, 2]], cutoff=5.0)
    capped = PairContacts([[0, 1], [1, 2]], cutoff=5.0, max_loss=2.0)
    loss_u, metrics_u = uncapped(jnp.zeros((3, 20)), out, key=jax.random.key(0))
    loss_c, metrics_c = capped(jnp.zeros((3, 20)), out, key=jax.random.key(0))
    assert float(loss_u) > 40.0
    assert float(loss_c) < 2.0
    assert float(metrics_c["pair_loss"][0]) == pytest.approx(2.0, abs=0.05)
    assert float(metrics_c["pair_loss"][1]) < float(metrics_c["pair_loss"][0])
    assert float(metrics_u["pair_loss"][0]) > 90.0

    # Gradient on the extreme outlier saturates near zero while the normal pair keeps strong gradient.
    grad_c = jax.grad(
        lambda v: capped(
            jnp.zeros((3, 20)),
            _output(dataclasses.replace(dist, logits=v), jnp.arange(3)),
            key=jax.random.key(0),
        )[0]
    )(logits)
    assert float(jnp.linalg.norm(grad_c[0, 1])) < 1e-3
    assert float(jnp.linalg.norm(grad_c[1, 2])) > 0.1


def test_sampled_pair_violation_diagnostics_and_restraint_ranking():
    atoms = AtomArray(3)
    atoms.chain_id = np.array(["A", "A", "A"])
    atoms.res_id = np.array([1, 2, 3])
    atoms.atom_name = np.array(["CA", "CA", "CA"])
    atoms.res_name = np.array(["GLY", "GLY", "GLY"])

    def mk_sample(idx: int, d01: float, d02: float, rank_score: float):
        coords = np.array([[0.0, 0.0, 0.0], [d01, 0.0, 0.0], [0.0, d02, 0.0]], np.float32)
        return make_sample(
            index=idx,
            atoms=atoms,
            coords=coords,
            atom_token=np.array([0, 1, 2]),
            token_mol_type=["protein", "protein", "protein"],
            ranking_score=rank_score,
        )

    # Sample 0: high confidence (0.9) but violates pair (0,1) by 6 A.
    # Sample 1: lower confidence (0.7) but satisfies both pairs.
    # Sample 2: moderate confidence (0.8) and violates pair (0,1) by 2 A.
    samples = [mk_sample(0, 12.0, 4.0, 0.9), mk_sample(1, 5.0, 4.0, 0.7), mk_sample(2, 8.0, 4.0, 0.8)]
    d = DistanceDistribution(np.zeros((3, 3, 2), np.float32), boundaries=np.array([6.0]))
    pred = cast(StructurePrediction, SimpleNamespace(job=None, distogram_distribution=d, samples=lambda: samples))

    report = sampled_report(pred, bypass_report(PairContacts([[0, 1], [0, 2]], cutoff=6.0), d))
    assert report.sampled_pair_violation is not None
    np.testing.assert_allclose(report.sampled_pair_violation, [[6.0, 0.0], [0.0, 0.0], [2.0, 0.0]], atol=1e-5)

    diag = pair_diagnostics(report)
    np.testing.assert_allclose(diag["sample_satisfaction_rate"], [1.0 / 3.0, 1.0], atol=1e-5)
    np.testing.assert_allclose(diag["mean_violation"], [8.0 / 3.0, 0.0], atol=1e-5)
    assert "pair_loss" in diag

    # Sample 1 ranks first (100% satisfied), then sample 2 (smaller violation than sample 0), then sample 0.
    np.testing.assert_array_equal(restraint_ranking(pred, report), [1, 2, 0])


def test_lookahead_checkpoints_earlier_passes_without_changing_gradients():
    from mufold.steering import _RoundLoss

    adapter, initial = fixture()
    loss = _RoundLoss(
        PairContacts([[0, 1]], cutoff=5.0), jnp.arange(3), jnp.ones((3, 3, 1), bool),
        jnp.float32(1.0), jnp.float32(9.0), None, pass1_weight=0.5, jsd_weight=0.0, reg_weight=0.0,
    )  # fmt: skip
    offset = jnp.zeros_like(initial.carry.z)
    keys = (jax.random.key(0), jax.random.key(1))
    assert "remat2" in str(jax.make_jaxpr(jax.grad(lambda d: loss(adapter, initial.carry, d, keys).total))(offset))
    assert "remat2" not in str(
        jax.make_jaxpr(jax.grad(lambda d: loss(adapter, initial.carry, d, keys[:1]).total))(offset)
    )
    assert "remat2" not in str(jax.make_jaxpr(lambda d: loss(adapter, initial.carry, d, keys).total)(offset))
    got_val, got_grad = jax.value_and_grad(lambda d: loss(adapter, initial.carry, d, keys).total)(offset)
    assert jnp.isfinite(got_val)
    assert jnp.isfinite(got_grad).all()
