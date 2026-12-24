from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_ndtr

from mufold.design import (
    BinderTargetContact,
    BinderTargetIPTM,
    BOConfig,
    Constraint,
    OffTargetIPTM,
    PLDDTLoss,
    PooledDistogramLoss,
    TelemetryBatch,
    WithinBinderContact,
    batched_simplex_APGM,
    bayesian_optimize,
)
from mufold.design.bo import optimizer as bo_optimizer
from mufold.design.bo.acquisition import ConstraintPosterior, hypervolume_improvement, select_batch
from mufold.design.bo.basis import build_aa_basis
from mufold.design.bo.portfolio import (
    IncumbentTracker,
    constrained_merit,
    constraint_scales,
    hypervolume_2d,
    pareto_front_indices,
)
from mufold.tests.test_design_constraints import ONE_SAMPLE, ConfidentAdapter

L, B = 10, 4
PHI = build_aa_basis(r_epistasis=3).phi1.astype(np.float64)
TARGETS = np.random.default_rng(5).integers(0, 20, size=(4, L))


@pytest.fixture(scope="module", autouse=True)
def _release_compiled_code():
    """Hundreds of small compilations would otherwise exhaust XLA's code memory in a long-lived test worker."""
    yield
    jax.clear_caches()


def _fast(**overrides: Any) -> BOConfig:
    return BOConfig(
        **{
            "d_max": 4,
            "r_epistasis": 3,
            "lml_steps": 1,
            "lml_init_steps": 2,
            "n_rff": 16,
            "n_restarts": 2,
            "n_gibbs_sweeps": 3,
            "D_adj": 8,
            "C_max": 8,
            "T_max": 64,
            "n_mc_samples": 32,
            "n_scouts": 128,
            "n_hv_probes": 128,
            "enable_layer3_tournament": False,
        }
        | overrides
    )


def _distance(x: Any, k: int) -> np.ndarray:
    u = np.einsum("bla,ar->blr", np.asarray(x, dtype=np.float64), PHI)
    return 0.5 * np.mean(np.sum((u - PHI[TARGETS[k]]) ** 2, axis=-1), axis=-1)


class Problem:
    """M distances to minimize while K others stay under ``upper``, recording every design it scores."""

    def __init__(self, n_objectives: int, upper: tuple[float, ...], *, scales: tuple[float, float] = (1.0, 1.0)):
        self.n_objectives, self.upper, self.scales = n_objectives, upper, scales
        self.seen: list[np.ndarray] = []

    def __call__(self, x: jax.Array, *, key: jax.Array) -> TelemetryBatch:
        del key
        self.seen.extend(np.asarray(x).argmax(-1))
        y = np.stack([_distance(x, k) for k in range(self.n_objectives)], 1) * self.scales[0]
        c = np.stack([_distance(x, 3 - k) for k in range(len(self.upper))], 1) * self.scales[1]
        channels = {"fold_total": y[:, 0], "interface_total": y[:, 1]} if self.n_objectives == 2 else {}
        if self.n_objectives == 3:
            channels = {"fold_total": y[:, 0], "state_interfaces": y[:, 1:]}
        return TelemetryBatch(
            total=y.sum(1),
            constraint_values=c,
            constraint_upper=np.array(self.upper) * self.scales[1],
            **channels,
        )

    def run(self, n_steps: int = 8, seed: int = 0, **config: Any):
        return bayesian_optimize(self, length=L, n_steps=n_steps, key=jax.random.key(seed), config=_fast(**config))


# --- acquisition ---


def test_two_objective_improvement_is_exact():
    rng = np.random.default_rng(0)
    front, candidates = rng.random((3, 9, 2)) * 1.3 - 0.1, rng.random((3, 20, 2)) * 1.3 - 0.1
    gains = hypervolume_improvement(candidates, front)
    one = np.ones(2)
    for s in range(3):
        base = hypervolume_2d(front[s][pareto_front_indices(front[s])], one)
        for p in range(20):
            joined = np.vstack([front[s], candidates[s, p]])
            expected = hypervolume_2d(joined[pareto_front_indices(joined)], one) - base
            assert gains[s, p] == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(
        hypervolume_improvement(candidates[..., :1], front[..., :1]),
        np.maximum(np.minimum(front[..., 0].min(1), 1)[:, None] - candidates[..., 0], 0),
    )


def test_monte_carlo_hypervolume_matches_a_known_volume():
    front = np.array([[[0.5, 0.5, 0.5]]])
    candidates = np.array([[[0.0, 0.5, 0.5], [0.5, 0.5, 0.5], [0.2, 0.2, 0.2], [0.9, 0.1, 1.1]]])
    probes = np.random.default_rng(1).random((200_000, 3))
    gains = hypervolume_improvement(candidates, front, probes=probes)[0]
    np.testing.assert_allclose(gains, [0.125, 0.0, 0.8**3 - 0.125, 0.0], atol=4e-3)


@pytest.mark.parametrize("n_objectives", [1, 2, 3])
def test_batch_picks_complement_each_other(n_objectives):
    # Two copies of the best candidate and one modest candidate elsewhere on the front.
    best, other = np.full(n_objectives, 0.3), np.full(n_objectives, 0.6)
    other[0] = 0.1 if n_objectives > 1 else 0.6
    mean = np.stack([best, best, other, np.full(n_objectives, 1.2)])
    candidates = np.repeat(mean[None], 16, axis=0)
    front = np.full((16, 1, n_objectives), 0.9)
    picks, scores = select_batch(
        candidates, front, None, eligible=np.ones(4, bool), n_select=2, rng=np.random.default_rng(0), n_probes=4096
    )
    assert picks[0] in (0, 1)
    if n_objectives > 1:
        assert picks[1] == 2, "the duplicate adds nothing once its copy is in the batch"
    assert np.argmin(scores) == 3
    assert np.isfinite(scores).all()


def test_feasibility_is_summed_in_log_space():
    # Far enough out that every probability underflows, and so does their product.
    mean = np.array([[60.0, 50.0, 45.0], [60.0, 55.0, 70.0]])
    posterior = ConstraintPosterior(mean, np.stack([np.eye(3)] * 2), np.zeros(2), np.zeros(2))
    log_p = posterior.log_feasible()
    np.testing.assert_allclose(log_p, log_ndtr(-mean).sum(0))
    assert (np.exp(log_p) == 0).all()
    picks, scores = select_batch(
        None, None, posterior, eligible=np.array([True, True, True]), n_select=2, rng=np.random.default_rng(0)
    )
    assert picks == [1, 2]
    np.testing.assert_array_equal(np.argsort(-scores), [1, 2, 0])

    # The same margins still order candidates of equal improvement.
    draws = np.full((8, 3, 2), 0.5)
    picks, _ = select_batch(
        draws, np.full((8, 1, 2), 0.9), posterior, eligible=np.ones(3, bool), n_select=1, rng=np.random.default_rng(0)
    )
    assert picks == [1]


def test_infeasible_batches_spread_over_uncertain_regions():
    # Candidates 0 and 1 are near copies; 2 is a little worse but independent of them.
    cov = np.array([[[1.0, 0.99, 0.0], [0.99, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    posterior = ConstraintPosterior(np.array([[2.0, 2.01, 2.3]]), cov, np.array([1e-4]), np.zeros(1))
    picks, _ = select_batch(None, None, posterior, eligible=np.ones(3, bool), n_select=2, rng=np.random.default_rng(0))
    assert picks == [0, 2]


# --- feasibility bookkeeping ---


def test_merit_puts_feasible_designs_first_and_keeps_constant_objectives_out():
    objs = np.array([[0.0, 5.0], [9.0, 5.0], [1.0, 5.0], [2.0, 5.0]])
    violation = np.array([3.0, 0.0, 1.0, 0.0])
    merit = constrained_merit(objs, violation)
    np.testing.assert_array_equal(np.argsort(merit[:, 0]), [3, 1, 2, 0])
    np.testing.assert_array_equal(merit[:, 1], 5.0)
    np.testing.assert_allclose(constrained_merit(objs * 1e-3 + 7, violation), merit * 1e-3 + 7)
    assert constrained_merit(objs, np.zeros(4)) is objs
    # With nothing to optimize, violation alone orders designs.
    np.testing.assert_array_equal(
        np.argsort(constrained_merit(np.zeros((3, 1)), np.array([2.0, 0.0, 1.0]))[:, 0]), [1, 2, 0]
    )

    margins = np.random.default_rng(0).normal(size=(12, 2))
    np.testing.assert_allclose(constraint_scales(margins * [1e6, 1e-6]), constraint_scales(margins) * [1e6, 1e-6])
    np.testing.assert_allclose(constraint_scales(np.full((4, 1), 0.3)), 0.3)


def test_tracker_holds_a_design_to_its_worst_evaluation():
    tracker = IncumbentTracker(L=3, L_pad=3)
    tracker.constraint_scale = np.array([0.1, 10.0])
    upper = np.array([[0.5, 20.0]] * 3)
    seqs = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.int32)
    kwargs = {"sigma_obs": 0.0, "iqr_y": 1.0, "enable_layer2": False}
    raw = np.array([[0.45, 5.0], [0.4, 21.0], [0.6, 5.0]])
    tracker.record(seqs, np.array([1.0, 0.0, -1.0]), start_idx=0, constraints=(raw, upper), **kwargs)
    assert tracker.best_raw()[0] == 1.0
    assert tracker.violation(seqs[1]) == pytest.approx(0.1)  # 1 over, in units of 10
    assert tracker.violation(seqs[2]) == pytest.approx(1.0)  # 0.1 over, in units of 0.1

    # A second evaluation breaks the bound: nothing is feasible, and the smallest violation leads.
    tracker.record(seqs[:1], np.array([1.0]), start_idx=3, constraints=(np.array([[0.7, 4.0]]), upper[:1]), **kwargs)
    assert tracker.constraint_values(seqs[0]) == (0.7, 5.0)
    np.testing.assert_array_equal(tracker.best_raw()[2], seqs[1])
    best, _ = tracker.select_final_winner(seqs, np.array([0.0, 0.0, -9.0]), 0.1)
    np.testing.assert_array_equal(best, seqs[1])


# --- optimization ---


@pytest.mark.parametrize("n_objectives", [1, 2, 3])
def test_constrained_runs_return_the_best_feasible_design(n_objectives):
    problem = Problem(n_objectives, (0.62, 0.95))
    result = problem.run(n_steps=14)
    seen = np.stack(problem.seen)
    x = jax.nn.one_hot(seen, 20)
    ok = (_distance(x, 3) <= 0.62) & (_distance(x, 2) <= 0.95)
    assert ok.any()
    assert not ok[:B].any(), "the start is infeasible, so the search had to find its way"
    assert result.feasible
    totals = sum(_distance(x, k) for k in range(n_objectives))
    assert result.best_loss == pytest.approx(totals[ok].min())
    np.testing.assert_allclose(result.constraint_values, [_distance(result.best_one_hot[None], k)[0] for k in (3, 2)])
    assert result.constraint_upper == (0.62, 0.95)
    assert result.constraint_names == ("constraint[0]", "constraint[1]")

    first = int(np.argmax(ok)) // B
    assert np.isinf(result.history_best[:first]).all()
    assert np.isfinite(result.history_best[first:]).all()
    for point in result.pareto_front:
        assert point.feasible
        assert len(point.objectives) == n_objectives
        assert (np.array(point.constraint_values) <= result.constraint_upper).all()


def test_unreachable_bounds_fall_back_to_the_smallest_violation():
    problem = Problem(2, (-1.0,))
    result = problem.run(n_steps=8)
    raw = _distance(jax.nn.one_hot(np.stack(problem.seen), 20), 3)
    assert not result.feasible
    assert result.constraint_values[0] == pytest.approx(raw.min())
    assert np.isinf(result.history_best).all()
    assert np.isfinite(result.best_loss)
    assert not any(point.feasible for point in result.pareto_front)
    assert min(point.constraint_values[0] for point in result.pareto_front) == pytest.approx(raw.min())
    # The generator chases feasibility: later designs sit well below the random start.
    assert raw[-2 * B :].mean() < raw[: 2 * B].mean() - 2 * raw[: 2 * B].std() / np.sqrt(B)


def test_constraint_gps_see_the_raw_metric(monkeypatch):
    fitted = []
    fit = bo_optimizer.fit_and_sample_scalar_gp

    def spy(**kwargs):
        fitted.append(np.array(kwargs["y_raw_valid"]))
        return fit(**kwargs)

    monkeypatch.setattr(bo_optimizer, "fit_and_sample_scalar_gp", spy)
    problem = Problem(1, (0.8,))
    problem.run(n_steps=3)
    raw = _distance(jax.nn.one_hot(np.stack(problem.seen), 20), 3) - 0.8
    margins = [y for y in fitted if np.allclose(y, raw[: len(y)])]
    assert len(margins) == 2, "one constraint GP per surrogate step"
    assert min(y.min() for y in margins) < 0 < max(y.max() for y in margins)


@pytest.mark.parametrize("n_objectives", [1, 2, 3])
def test_proposals_do_not_depend_on_units(n_objectives):
    runs = []
    for scales in ((1.0, 1.0), (1e3, 1e-3), (2.0**-10, 2.0**12)):
        problem = Problem(n_objectives, (0.75, 0.9), scales=scales)
        result = problem.run(n_steps=6)
        runs.append((np.stack(problem.seen), result.best_tokens))
    for seen, best in runs[1:]:
        np.testing.assert_array_equal(seen, runs[0][0])
        np.testing.assert_array_equal(best, runs[0][1])


@pytest.mark.parametrize("n_objectives", [2, 3])
def test_knee_selection_ignores_the_units_of_each_objective(n_objectives):
    # Noise keeps re-verification and the final tournament busy, which must not fall back on the weighted total.
    def run(units):
        seen, repeats = [], []

        def noisy(x, *, key):
            tokens = np.asarray(x).argmax(-1)
            repeats.extend(any((t == s).all() for s in seen) for t in tokens)
            seen.extend(tokens)
            noise = 0.1 * np.asarray(jax.vmap(lambda k: jax.random.normal(k, (n_objectives,)))(key), dtype=np.float64)
            y = (np.stack([_distance(x, k) for k in range(n_objectives)], 1) + noise) * units
            state = {"interface_total": y[:, 1]} if n_objectives == 2 else {"state_interfaces": y[:, 1:]}
            return TelemetryBatch(
                total=y.sum(1),
                fold_total=y[:, 0],
                constraint_values=_distance(x, 3)[:, None] * units[0],
                constraint_upper=np.array([0.95 * units[0]]),
                **state,
            )

        config = _fast(pareto_select="knee", enable_layer3_tournament=True)
        result = bayesian_optimize(noisy, length=L, n_steps=10, key=jax.random.key(1), config=config)
        return np.stack(seen), result.best_tokens, sum(repeats)

    seen, best, repeats = run(np.ones(n_objectives))
    assert repeats > 1
    for units in (np.geomspace(1e2, 1e-2, n_objectives), np.geomspace(1e-3, 7.0, n_objectives)):
        rescaled = run(units)
        np.testing.assert_array_equal(rescaled[0], seen)
        np.testing.assert_array_equal(rescaled[1], best)


def test_compaction_keeps_constraints_in_step_and_the_best_feasible_design():
    problem = Problem(2, (0.8,))
    runner = bo_optimizer._Runner(
        problem,
        None,
        n_steps=12,
        key=jax.random.key(3),
        length=L,
        batch_size=B,
        fixed_mask=None,
        letter_mask=None,
        cfg=_fast(T_max=16),
        pareto=True,
    )
    result = runner.run(trajectory_fn=None, stop_fn=None, max_wall_s=None)
    assert result.n_evals == 13 * B > runner.T_max == 16
    x = jax.nn.one_hot(runner.seqs_hist_pad[: runner.T, :L], 20)
    np.testing.assert_allclose(runner.constraint_raw_hist[: runner.T, 0], _distance(x, 3))
    np.testing.assert_allclose(runner.objs_hist[: runner.T, 0], _distance(x, 0))
    np.testing.assert_array_equal(runner.constraint_raw_hist[runner.T :], 0)
    seen = jax.nn.one_hot(np.stack(problem.seen), 20)
    ok = _distance(seen, 3) <= 0.8
    assert ok.any()
    assert result.best_loss == pytest.approx((_distance(seen, 0) + _distance(seen, 1))[ok].min())


def test_same_structure_and_cross_state_constraints_run_together():
    on = ConfidentAdapter(
        PLDDTLoss() + WithinBinderContact() + BinderTargetContact() + Constraint(-1.0 * BinderTargetIPTM(), upper=0.9),
        evaluation=ONE_SAMPLE,
    )
    off = ConfidentAdapter(OffTargetIPTM(0.5), evaluation=ONE_SAMPLE)
    result = bayesian_optimize(on + off, n_steps=3, key=jax.random.key(0), config=_fast())
    assert result.mode == "pareto"
    assert result.constraint_names == ("BinderTargetIPTM", "OffTargetIPTM")
    np.testing.assert_allclose(result.constraint_upper, [0.9, 0.5], rtol=1e-6)
    assert {len(point.objectives) for point in result.pareto_front} == {2}
    assert result.feasible


def test_pooled_constraints_run_with_split_gradients():
    member = ConfidentAdapter(PLDDTLoss(), evaluation=ONE_SAMPLE)
    pool = PooledDistogramLoss(
        (member, member),
        names=("a", "b"),
        output_loss=WithinBinderContact() + BinderTargetContact() + Constraint(BinderTargetContact(), upper=0.5),
        member_loss=PLDDTLoss() + OffTargetIPTM(0.02),
    )
    result = bayesian_optimize(
        pool,
        n_steps=5,
        key=jax.random.key(0),
        use_gradients=True,
        config=_fast(grad_channel_split=True, enable_layer3_tournament=True),
    )
    assert result.mode == "pareto"
    assert result.constraint_names == ("BinderTargetContact", "OffTargetIPTM")
    met = np.array(result.constraint_values) <= np.array(result.constraint_upper)
    assert result.feasible == met.all()
    assert {point.feasible for point in result.pareto_front} == {result.feasible}


def test_constraint_only_loss_searches_for_feasibility():
    loss = ConfidentAdapter(OffTargetIPTM(1e-4), evaluation=ONE_SAMPLE)
    metrics = []
    result = bayesian_optimize(
        loss, n_steps=4, key=jax.random.key(0), config=_fast(), trajectory_fn=lambda m, _: metrics.append(m)
    )
    assert result.best_loss == 0.0
    values = np.concatenate([m["constraint_values"][:, 0] for m in metrics])
    assert result.feasible == bool((values <= 1e-4).any())
    if not result.feasible:
        assert result.constraint_values[0] == pytest.approx(values.min())
    assert metrics[-1]["feasible"].shape == (B,)


def test_soft_phase_descends_the_penalized_loss():
    loss = ConfidentAdapter(
        PLDDTLoss() + WithinBinderContact() + Constraint(BinderTargetIPTM(), upper=-0.99), evaluation=ONE_SAMPLE
    )
    phases = []
    result = bayesian_optimize(
        loss,
        n_steps=8,
        key=jax.random.key(0),
        use_gradients=True,
        config=_fast(soft_frac=0.4),
        trajectory_fn=lambda m, _: phases.append(m["phase"]),
    )
    assert "soft" in phases
    assert "discrete" in phases
    assert result.mode == "structured"
    assert np.isfinite(result.best_loss)

    x = jax.nn.softmax(jax.random.normal(jax.random.key(1), (2, 2, 20)), -1)
    _, best, *_ = batched_simplex_APGM(loss_function=loss, x=x, key=jax.random.key(2), n_steps=2, stepsize=0.1)
    assert best.shape == x.shape


def test_evaluators_must_report_constraints_consistently():
    def drop_bound(x, *, key):
        return TelemetryBatch(total=_distance(x, 0), constraint_values=_distance(x, 1)[:, None])

    with pytest.raises(ValueError, match="constraint_upper"):
        bayesian_optimize(drop_bound, length=L, n_steps=1, key=jax.random.key(0), config=_fast())

    calls = []

    def lose_constraint(x, *, key):
        calls.append(1)
        extra = {"constraint_values": _distance(x, 1)[:, None], "constraint_upper": np.ones(1)}
        return TelemetryBatch(total=_distance(x, 0), **(extra if len(calls) == 1 else {}))

    with pytest.raises(ValueError, match="same constraints"):
        bayesian_optimize(lose_constraint, length=L, n_steps=1, key=jax.random.key(0), config=_fast())

    def nonfinite(x, *, key):
        return TelemetryBatch(
            total=_distance(x, 0), constraint_values=np.full((B, 1), np.nan), constraint_upper=np.ones(1)
        )

    with pytest.raises(FloatingPointError, match="constraint"):
        bayesian_optimize(nonfinite, length=L, n_steps=1, key=jax.random.key(0), config=_fast())


def test_fixed_sequences_and_single_slots_still_run():
    problem = Problem(1, (0.8,))
    x = jax.nn.one_hot(jnp.asarray(TARGETS[:1]), 20)
    frozen = bayesian_optimize(
        problem, x, n_steps=3, key=jax.random.key(0), fixed_mask=np.ones(L, bool), config=_fast()
    )
    np.testing.assert_array_equal(frozen.best_tokens, TARGETS[0])
    single = bayesian_optimize(
        Problem(2, (0.8,)), length=L, batch_size=1, n_steps=4, key=jax.random.key(0), config=_fast()
    )
    assert single.n_evals == 5
