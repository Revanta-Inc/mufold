from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_ndtr

from mufold.design import (
    BinderTargetContact,
    BinderTargetIPTM,
    Constraint,
    OffTargetIPTM,
    PLDDTLoss,
    PooledDistogramLoss,
    TelemetryBatch,
    WithinBinderContact,
    bayesian_optimize,
)
from mufold.design.bo import optimizer as bo_optimizer
from mufold.design.bo.acquisition import ConstraintPosterior, _dominated, _log_hvi_2d, _log_hvi_nd, select_batch
from mufold.design.bo.basis import build_aa_basis
from mufold.design.bo.portfolio import (
    IncumbentTracker,
    constrained_merit,
    constraint_scales,
    hypervolume_2d,
    pareto_front_indices,
)
from mufold.tests._design import ONE_SAMPLE, ConfidentAdapter, fast_bo_config, patch_fast_bo_solver

L, B = 10, 4
PHI = build_aa_basis(r_epistasis=3).phi1.astype(np.float64)
TARGETS = np.random.default_rng(5).integers(0, 20, size=(4, L))


@pytest.fixture(autouse=True)
def _fast_bo_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_fast_bo_solver(monkeypatch)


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
        channels: dict[str, Any] = {}
        if self.n_objectives == 2:
            channels = {"fold_total": y[:, 0], "interface_total": y[:, 1]}
        elif self.n_objectives == 3:
            channels = {"fold_total": y[:, 0], "interface_total": y[:, 1:]}
        if self.upper:
            values = np.stack([_distance(x, 3 - k) for k in range(len(self.upper))], 1)
            channels["constraint_values"] = values * self.scales[1]
            channels["constraint_upper"] = np.array(self.upper) * self.scales[1]
        return TelemetryBatch(total=y.sum(1), **channels)

    def run(self, n_steps: int = 8, seed: int = 0, **config: Any):
        return bayesian_optimize(
            self,
            length=L,
            n_steps=n_steps,
            key=jax.random.key(seed),
            config=fast_bo_config(use_gradients=False, **config),
        )


def _runner(loss: Any, n_steps: int = 6, length: int | None = L, seed: int = 0, **config: Any) -> bo_optimizer._Runner:
    return bo_optimizer._Runner(
        loss,
        None,
        n_steps=n_steps,
        key=jax.random.key(seed),
        length=length,
        batch_size=B,
        fixed_mask=None,
        letter_mask=None,
        cfg=fast_bo_config(**({"use_gradients": False} | config)),
        pareto=True,
    )


def _run(runner: bo_optimizer._Runner):
    return runner.run(trajectory_fn=None, stop_fn=None, max_wall_s=None)


def _spy(monkeypatch, owner: Any, name: str) -> list[SimpleNamespace]:
    calls, original = [], getattr(owner, name)

    def spy(*args, **kwargs):
        T = getattr(args[0], "T", None) if args else None
        out = original(*args, **kwargs)
        calls.append(SimpleNamespace(args=args, kwargs=kwargs, out=out, T=T))
        return out

    monkeypatch.setattr(owner, name, spy)
    return calls


# --- batch scorer ---


def test_two_objective_and_nd_log_hvi_match_exact_volumes():
    rng = np.random.default_rng(0)
    front, candidates = rng.random((3, 9, 2)) * 1.5 - 0.1, rng.random((3, 20, 2)) * 1.5 - 0.1
    gains = np.exp(_log_hvi_2d(candidates, front, tau=1e-9))
    one = np.ones(2)
    for s in range(3):
        base = hypervolume_2d(front[s][pareto_front_indices(front[s])], one)
        for p in range(20):
            joined = np.vstack([front[s], candidates[s, p]])
            expected = hypervolume_2d(joined[pareto_front_indices(joined)], one) - base
            assert gains[s, p] == pytest.approx(expected, abs=1e-6)

    front3 = np.array([[[0.5, 0.5, 0.5]]])
    cands3 = np.array([[[0.0, 0.5, 0.5], [0.5, 0.5, 0.5], [0.2, 0.2, 0.2], [0.9, 0.1, 1.1]]])
    probes = np.random.default_rng(1).random((100_000, 3))
    covered = _dominated(cands3, probes)
    open_p = ~_dominated(front3, probes).any(axis=1)
    log_nd = _log_hvi_nd(cands3, front3, covered, open_p)[0]
    np.testing.assert_allclose(np.exp(log_nd[[0, 2]]), [0.125, 0.8**3 - 0.125], atol=5e-3)
    assert log_nd[1] < -np.log(100_000)
    assert log_nd[3] < -np.log(100_000)

    # M=3 candidate missing every probe (even with margin > 1) stays strictly below -log(n_probes).
    vals = _log_hvi_nd(
        np.full((2, 1, 3), -2.0), np.full((2, 1, 3), np.inf), np.zeros((2, 1, 16), bool), np.ones((2, 16), bool)
    )
    assert np.all(vals < -np.log(16.0))


@pytest.mark.parametrize("n_objectives", [1, 2, 3])
def test_batch_picks_complement_each_other(n_objectives):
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


@pytest.mark.parametrize("n_objectives", [2, 3, 4])
def test_a_few_outstanding_candidates_are_told_apart(n_objectives):
    rng = np.random.default_rng(0)
    draws = 0.8 + 0.02 * rng.standard_normal((32, 560, n_objectives))
    for j, level in zip(range(500, 504), (0.45, 0.3, 0.15, 0.0), strict=True):
        draws[:, j] = level + 0.01 * rng.standard_normal((32, n_objectives))
    draws[:, 7] = -3.0
    front = 0.5 + 0.01 * rng.standard_normal((32, 48, n_objectives))
    eligible = np.arange(560) != 7
    picks, _ = select_batch(draws, front, None, eligible=eligible, n_select=1, rng=rng, n_probes=256)
    assert picks == [503]


def test_feasibility_is_summed_in_log_space():
    mean = np.array([[60.0, 50.0, 45.0], [60.0, 55.0, 70.0]])
    posterior = ConstraintPosterior(mean, np.stack([np.eye(3)] * 2), np.zeros(2))
    log_p = posterior.log_met().sum(0)
    np.testing.assert_allclose(log_p, log_ndtr(-mean).sum(0))
    assert (np.exp(log_p) == 0).all()
    picks, scores = select_batch(
        None, None, posterior, eligible=np.array([True, True, True]), n_select=2, rng=np.random.default_rng(0)
    )
    assert picks == [1, 2]
    np.testing.assert_array_equal(np.argsort(-scores), [1, 2, 0])

    draws = np.full((8, 3, 2), 0.5)
    picks, _ = select_batch(
        draws, np.full((8, 1, 2), 0.9), posterior, eligible=np.ones(3, bool), n_select=1, rng=np.random.default_rng(0)
    )
    assert picks == [1]


def test_infeasible_batches_spread_over_uncertain_regions():
    cov = np.array([[[1.0, 0.99, 0.0], [0.99, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    posterior = ConstraintPosterior(np.array([[2.0, 2.01, 2.3]]), cov, np.zeros(1))
    picks, _ = select_batch(None, None, posterior, eligible=np.ones(3, bool), n_select=2, rng=np.random.default_rng(0))
    assert picks == [0, 2]


def test_only_eligible_candidates_are_picked_even_when_every_score_is_zero():
    hopeless = ConstraintPosterior(np.full((1, 5), 1e200), np.eye(5)[None], np.zeros(1))
    eligible = np.array([False, False, True, False, True])
    draws = np.full((4, 5, 2), 0.5)
    for candidates, front in ((None, None), (draws, np.full((4, 1, 2), 0.9))):
        picks, _ = select_batch(
            candidates, front, hopeless, eligible=eligible, n_select=3, rng=np.random.default_rng(0)
        )
        assert sorted(picks) == [2, 4]


def test_select_batch_caps_group_picks_and_falls_back_when_uncapped_exhausted():
    mean = np.array([[0.1, 0.1], [0.12, 0.12], [0.14, 0.14], [0.3, 0.3], [0.35, 0.35]])
    candidates = np.repeat(mean[None], 16, axis=0)
    front = np.full((16, 1, 2), 0.9)
    capped = np.array([True, True, True, False, False])
    picks, _ = select_batch(
        candidates,
        front,
        None,
        eligible=np.ones(5, bool),
        n_select=3,
        rng=np.random.default_rng(0),
        capped=capped,
        max_capped=1,
    )
    assert sum(bool(capped[j]) for j in picks) == 1
    assert set(picks) == {0, 3, 4}

    picks4, _ = select_batch(
        candidates,
        front,
        None,
        eligible=np.ones(5, bool),
        n_select=4,
        rng=np.random.default_rng(0),
        capped=capped,
        max_capped=1,
    )
    assert len(picks4) == 4
    assert {3, 4}.issubset(picks4)


def test_qlognehvi_preserves_variance_when_dominated_and_diversifies_correlated_constraints():
    rng = np.random.default_rng(7)
    S = 64
    front = np.full((S, 1, 2), 0.4)
    cands = np.full((S, 2, 2), 0.8)
    z = rng.standard_normal((S, 2))
    z -= z.mean(axis=0, keepdims=True)
    cands[:, 0] += 0.01 * z
    cands[:, 1] += 0.15 * z
    picks, scores = select_batch(cands, front, None, eligible=np.ones(2, bool), n_select=1, rng=rng)
    assert picks == [1]
    assert scores[1] > scores[0]

    cands_c = np.repeat(np.array([[[0.2, 0.2], [0.2, 0.2], [0.25, 0.25]]]), S, axis=0)
    front_c = np.full((S, 1, 2), 0.9)
    cov_c = np.array([[[1.0, 0.99, 0.0], [0.99, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    post_c = ConstraintPosterior(np.array([[0.0, 0.0, 0.0]]), cov_c, np.zeros(1))
    picks_c, _ = select_batch(cands_c, front_c, post_c, eligible=np.ones(3, bool), n_select=2, rng=rng)
    assert picks_c[0] in (0, 1)
    assert picks_c[1] == 2

    mean_v = np.array([[5.0, 3.0, 4.0, 6.0]])
    post_v = ConstraintPosterior(mean_v, np.eye(4)[None] * 0.25, np.zeros(1))
    picks_v, _ = select_batch(
        None, None, post_v, eligible=np.ones(3, bool), n_select=2, rng=rng, n_inc=1, n_draws=64
    )
    assert picks_v == [0, 1]

    # Constant infeasible constraint in _constraint_posterior produces finite zero-variance upper=-1.
    runner = _runner(Problem(1, (0.5,)), n_steps=2)
    runner.T = 4
    runner.seqs_hist_pad[:4, :L] = np.arange(4)[:, None]
    runner.constraint_raw_hist = np.full((runner.T_max, 1), 1.5)
    runner.constraint_upper_hist = np.full((runner.T_max, 1), 0.5)
    runner.valid_mask_j = jnp.arange(runner.T_max) < 4
    runner.seqs_pad_j = jnp.asarray(runner.seqs_hist_pad, jnp.int32)
    runner.crn_j = jnp.eye(runner.T_max, dtype=jnp.float32)
    runner.d2_global_j, runner.k1_global_j, _ = bo_optimizer.compute_d2_tables(
        runner.seqs_pad_j, runner.phi1_j, runner.dist_aa_j, runner.free_mask_j, runner.valid_mask_j
    )
    runner._fit_constraints(0)
    post_const = runner._constraint_posterior(runner.seqs_hist_pad[:4])
    assert post_const is not None
    np.testing.assert_array_equal(post_const.upper, [-1.0])
    np.testing.assert_array_equal(post_const.cov, 0.0)


# --- feasibility bookkeeping ---


def test_merit_puts_feasible_designs_first_and_keeps_constant_objectives_out():
    objs = np.array([[0.0, 5.0], [9.0, 5.0], [1.0, 5.0], [2.0, 5.0]])
    violation = np.array([3.0, 0.0, 1.0, 0.0])
    merit = constrained_merit(objs, violation)
    np.testing.assert_array_equal(np.argsort(merit[:, 0]), [3, 1, 2, 0])
    np.testing.assert_array_equal(merit[:, 1], 5.0)
    np.testing.assert_allclose(constrained_merit(objs * 1e-3 + 7, violation), merit * 1e-3 + 7)
    assert constrained_merit(objs, np.zeros(4)) is objs
    np.testing.assert_array_equal(
        np.argsort(constrained_merit(np.zeros((3, 1)), np.array([2.0, 0.0, 1.0]))[:, 0]), [1, 2, 0]
    )

    margins = np.random.default_rng(0).normal(size=(12, 2))
    np.testing.assert_allclose(constraint_scales(margins * [1e6, 1e-6]), constraint_scales(margins) * [1e6, 1e-6])
    np.testing.assert_allclose(constraint_scales(np.full((4, 1), 0.3)), 0.3)


def test_tracker_averages_constraint_evaluations():
    tracker = IncumbentTracker(L=3)
    tracker.constraint_scale = np.array([0.1, 10.0])
    upper = np.array([[0.5, 20.0]] * 3)
    seqs = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.int32)
    raw = np.array([[0.45, 5.0], [0.4, 21.0], [0.6, 5.0]])
    tracker.record(seqs, np.array([1.0, 0.0, -1.0]), constraints=(raw, upper))
    assert tracker.best_raw()[0] == 1.0
    np.testing.assert_array_equal(tracker.leader(), seqs[0])
    assert tracker.violation(seqs[1]) == pytest.approx(0.1)
    assert tracker.violation(seqs[2]) == pytest.approx(1.0)

    tracker.record(seqs[:1], np.array([1.0]), constraints=(np.array([[0.7, 4.0]]), upper[:1]))
    assert tracker.constraint_values(seqs[0]) == pytest.approx((0.575, 4.5))
    np.testing.assert_array_equal(tracker.best_raw()[1], seqs[1])

    noisy = np.full((2, 3), 5, dtype=np.int32)
    tracker.record(noisy, np.array([0.5, 0.5]), constraints=(np.array([[0.15, 5.0], [0.55, 5.0]]), upper[:2]))
    assert tracker.violation(noisy[0]) == 0.0
    assert tracker.constraint_values(noisy[0]) == pytest.approx((0.35, 5.0))

    twice, once = np.full((2, 3), 3, dtype=np.int32), np.full((1, 3), 4, dtype=np.int32)
    held = np.array([[0.4, 5.0]] * 2)
    tracker.record(twice, np.array([0.2, 0.2]), constraints=(held, upper[:2]))
    tracker.record(once, np.array([0.1]), constraints=(held[:1], upper[:1]))
    np.testing.assert_array_equal(tracker.best_raw()[1], once[0])
    np.testing.assert_array_equal(tracker.leader(), twice[0])


# --- inside a step ---


def test_bridge_anchor_holds_strong_infeasible_design():
    runner = _runner(Problem(2, (0.5,)), n_steps=4)
    runner.active_mode, runner.n_objs = "pareto", 2
    runner._ensure_channel_buffers(2)
    seqs = np.zeros((3, runner.L_pad), dtype=np.int32)
    seqs[0, :L], seqs[1, :L], seqs[2, :L] = 0, 1, 2
    runner.seqs_hist_pad[:3] = seqs
    runner.objs_hist[:3, :2] = np.array([[0.8, 0.9], [0.9, 0.8], [0.1, 0.1]])
    runner.y_tot_hist[:3] = runner.objs_hist[:3, :2].sum(axis=1)
    runner.constraint_raw_hist = np.array([[0.3], [0.3], [0.8]])
    runner.constraint_upper_hist = np.array([[0.5], [0.5], [0.5]])
    runner.T = 3
    runner.tracker.record(
        seqs, runner.y_tot_hist[:3], constraints=(runner.constraint_raw_hist, runner.constraint_upper_hist)
    )
    judged = runner._judge()
    anchors = runner._select_anchors(judged)
    assert len(anchors) == 3
    np.testing.assert_array_equal(anchors[-1][:L], seqs[2, :L])
    assert runner.tracker.violation(anchors[0]) == 0.0


# --- whole runs ---


@pytest.mark.parametrize("n_objectives", [1, 3])
def test_constrained_runs_return_the_best_feasible_design(n_objectives, monkeypatch):
    fitted = []
    if n_objectives == 1:
        orig_fit = bo_optimizer.fit_and_sample_scalar_gp

        def spy(**kwargs):
            fitted.append(np.array(kwargs["y_raw_valid"]))
            return orig_fit(**kwargs)

        monkeypatch.setattr(bo_optimizer, "fit_and_sample_scalar_gp", spy)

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

    if n_objectives == 1:
        # Constraint GPs see raw margins (raw - upper), both negative and positive, not hinges.
        raw_m = _distance(x, 3) - 0.62
        margins = [y for y in fitted if np.allclose(y, raw_m[: len(y)])]
        assert margins
        assert min(y.min() for y in margins) < 0 < max(y.max() for y in margins)

    first = int(np.argmax(ok)) // B
    assert np.isinf(result.history_best[:first]).all()
    assert np.isfinite(result.history_best[first:]).all()
    for point in result.pareto_front:
        assert point.feasible
        assert len(point.objectives) == n_objectives
        assert (np.array(point.constraint_values) <= result.constraint_upper).all()


def test_unreachable_bounds_fall_back_to_the_smallest_violation():
    problem = Problem(2, (-1.0,))
    result = problem.run(n_steps=7)
    raw = _distance(jax.nn.one_hot(np.stack(problem.seen), 20), 3)
    assert not result.feasible
    assert result.constraint_values[0] == pytest.approx(raw.min())
    assert np.isinf(result.history_best).all()
    assert np.isfinite(result.best_loss)
    assert not any(point.feasible for point in result.pareto_front)
    assert min(point.constraint_values[0] for point in result.pareto_front) == pytest.approx(raw.min())
    assert raw[-2 * B :].mean() < raw[: 2 * B].mean() - 2 * raw[: 2 * B].std() / np.sqrt(B)


@pytest.mark.parametrize(("failing_calls", "noise"), [((11,), 0.1), ((), 0.0)])
def test_a_constrained_winner_is_the_design_that_got_the_last_check(failing_calls, noise):
    seen, keys = [], []

    def evaluate(x, *, key):
        seen.append(np.asarray(x).argmax(-1))
        keys.append(np.asarray(jax.random.key_data(key)))
        raw = _distance(x, 3) + (10.0 if len(seen) in failing_calls else 0.0)
        fold, interface = (_distance(x, k) + noise * np.asarray(jax.vmap(jax.random.normal)(key)) for k in (0, 1))
        return TelemetryBatch(
            total=fold + interface,
            fold_total=fold,
            interface_total=interface,
            constraint_values=raw[:, None],
            constraint_upper=np.array([0.95]),
        )

    result = bayesian_optimize(
        evaluate,
        length=L,
        n_steps=10,
        key=jax.random.key(0),
        use_gradients=False,
        config=fast_bo_config(verify_final=True),
    )
    assert len(seen) == 11
    assert (len(np.unique(keys[-2], axis=0)) == 1) == (noise > 0.0)
    assert len(np.unique(keys[-1], axis=0)) == B
    np.testing.assert_array_equal(seen[-1], np.repeat(result.best_tokens[None], B, axis=0))
    assert any(point.feasible for point in result.pareto_front)
    assert result.feasible == (11 not in failing_calls)
    assert (result.constraint_values[0] <= 0.95) == result.feasible


@pytest.mark.parametrize("shift", [0.0, -5.0])
def test_a_bound_that_varies_by_design_stays_with_its_design(shift):
    def bound(x):
        return 0.5 + shift + _distance(x, 2)

    def evaluate(x, *, key):
        del key
        y = np.stack([_distance(x, 0), _distance(x, 1)], 1)
        return TelemetryBatch(
            total=y.sum(1),
            fold_total=y[:, 0],
            interface_total=y[:, 1],
            constraint_values=_distance(x, 3)[:, None],
            constraint_upper=bound(x)[:, None],
        )

    runner = _runner(evaluate, 3)
    result = _run(runner)
    kept = jax.nn.one_hot(runner.seqs_hist_pad[: runner.T, :L], 20)
    np.testing.assert_allclose(runner.constraint_upper_hist[: runner.T, 0], bound(kept))
    np.testing.assert_allclose(result.constraint_upper, bound(result.best_one_hot[None]))
    assert result.feasible is (shift == 0.0)
    assert result.feasible == (result.constraint_values[0] <= result.constraint_upper[0])


@pytest.mark.parametrize("n_objectives", [1, 2])
def test_proposals_do_not_depend_on_units(n_objectives):
    runs = []
    for scales in ((1.0, 1.0), (1e3, 1e-3)):
        problem = Problem(n_objectives, (0.75, 0.9), scales=scales)
        result = problem.run(n_steps=3)
        runs.append((np.stack(problem.seen), result.best_tokens))
    np.testing.assert_array_equal(runs[1][0], runs[0][0])
    np.testing.assert_array_equal(runs[1][1], runs[0][1])


def test_how_a_constant_objective_is_spread_over_the_sites_changes_nothing():
    flat, uneven = np.full(L, 0.7), np.where(np.arange(L) < 2, 3.5, 0.0)
    runs = []
    for profile, dtype in ((flat, np.float64), (uneven, np.float32)):
        seen = []

        def evaluate(x, *, key, profile=profile, dtype=dtype, seen=seen):
            seen.extend(np.asarray(x).argmax(-1))
            u = np.einsum("bla,ar->blr", np.asarray(x, dtype=np.float64), PHI)
            noise = 0.1 * np.asarray(jax.vmap(jax.random.normal)(key), dtype=np.float64)
            fold = 0.5 * np.sum((u - PHI[TARGETS[0]]) ** 2, axis=-1) + noise[:, None]
            constant = np.tile(profile, (B, 1))
            return TelemetryBatch(
                total=(fold + constant).mean(1).astype(dtype),
                fold_total=fold.mean(1).astype(np.float32),
                fold_per_residue=fold.astype(np.float32),
                interface_total=constant.mean(1).astype(np.float32),
                interface_per_residue=constant.astype(np.float32),
            )

        runner = _runner(evaluate, 3)
        result = _run(runner)
        assert result.mode == "pareto"
        runs.append((np.stack(seen), result.best_tokens))
    np.testing.assert_array_equal(runs[1][0], runs[0][0])
    np.testing.assert_array_equal(runs[1][1], runs[0][1])


def test_compaction_keeps_constraints_in_step_and_the_best_feasible_design():
    problem = Problem(2, (0.8,))
    runner = _runner(problem, 9, seed=3)
    result = _run(runner)
    assert result.n_evals == 10 * B > runner.T_max == 32
    x = jax.nn.one_hot(runner.seqs_hist_pad[: runner.T, :L], 20)
    np.testing.assert_allclose(runner.constraint_raw_hist[: runner.T, 0], _distance(x, 3))
    np.testing.assert_allclose(runner.objs_hist[: runner.T, 0], _distance(x, 0))
    np.testing.assert_array_equal(runner.constraint_raw_hist[runner.T :], 0)
    seen = jax.nn.one_hot(np.stack(problem.seen), 20)
    ok = _distance(seen, 3) <= 0.8
    assert ok.any()
    assert result.best_loss == pytest.approx((_distance(seen, 0) + _distance(seen, 1))[ok].min())


# --- structure losses ---


def test_same_structure_and_cross_state_constraints_run_together():
    on = ConfidentAdapter(
        PLDDTLoss() + WithinBinderContact() + BinderTargetContact() + Constraint(-1.0 * BinderTargetIPTM(), upper=0.9),
        evaluation=ONE_SAMPLE,
    )
    off = ConfidentAdapter(OffTargetIPTM(0.5), evaluation=ONE_SAMPLE)
    result = bayesian_optimize(on + off, n_steps=2, key=jax.random.key(0), config=fast_bo_config())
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
        pool, n_steps=4, key=jax.random.key(0), use_gradients=True, config=fast_bo_config(verify_final=True)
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
        loss, n_steps=2, key=jax.random.key(0), config=fast_bo_config(), trajectory_fn=lambda m, _: metrics.append(m)
    )
    assert result.best_loss == 0.0
    values = np.concatenate([m["constraint_values"][:, 0] for m in metrics])
    assert result.feasible == bool((values <= 1e-4).any())
    if not result.feasible:
        assert result.constraint_values[0] == pytest.approx(values.min())
    assert metrics[-1]["feasible"].shape == (B,)


def test_soft_slots_descend_the_penalty_and_the_discrete_one_does_not(monkeypatch):
    terms = PLDDTLoss() + 2.0 * Constraint(BinderTargetIPTM(), upper=-0.99)
    runner = _runner(
        ConfidentAdapter(terms, evaluation=ONE_SAMPLE), 6, length=None, soft_max_frac=0.4, use_gradients=True
    )
    batches = _spy(monkeypatch, runner, "evaluator")
    updates = _spy(monkeypatch, runner.soft_cont, "update")
    _run(runner)
    assert updates
    for call, update in zip(batches, updates, strict=False):
        np.testing.assert_array_equal(call.kwargs["penalty_weights"], [1, 1, 1, 0])
        assert call.out.penalty.min() > 0
        losses = [*update.args[1], update.kwargs["y_disc"]]
        np.testing.assert_allclose(losses, call.out.total + call.out.penalty)


def test_evaluators_must_report_constraints_consistently():
    def drop_bound(x, *, key):
        del key
        return TelemetryBatch(total=_distance(x, 0), constraint_values=_distance(x, 1)[:, None])

    with pytest.raises(ValueError, match="constraint_upper"):
        bayesian_optimize(drop_bound, length=L, n_steps=1, key=jax.random.key(0), config=fast_bo_config())

    calls = []

    def lose_constraint(x, *, key):
        del key
        calls.append(1)
        extra = {"constraint_values": _distance(x, 1)[:, None], "constraint_upper": np.ones(1)}
        return TelemetryBatch(total=_distance(x, 0), **(extra if len(calls) == 1 else {}))

    with pytest.raises(ValueError, match="same constraints"):
        bayesian_optimize(lose_constraint, length=L, n_steps=1, key=jax.random.key(0), config=fast_bo_config())

    def nonfinite(x, *, key):
        del key
        return TelemetryBatch(
            total=_distance(x, 0), constraint_values=np.full((B, 1), np.nan), constraint_upper=np.ones(1)
        )

    with pytest.raises(FloatingPointError, match="constraint"):
        bayesian_optimize(nonfinite, length=L, n_steps=1, key=jax.random.key(0), config=fast_bo_config())


def test_posterior_confidence_leader_selection(monkeypatch):
    """_pick_leader rejects a low-confidence boundary fluke in favor of a confident feasible design."""
    runner = _runner(Problem(1, (0.4,)), n_steps=6, verify_final=True)
    seqs = np.array([[a] * L for a in range(10)], dtype=np.int32)
    seqs_pad = np.zeros((10, runner.L_pad), dtype=np.int32)
    seqs_pad[:, :L] = seqs
    ys = np.array([0.1, 0.2, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], dtype=np.float64)
    raw = np.array([[0.38], [0.20], *([[0.50]] * 8)], dtype=np.float64)
    upper = np.full((10, 1), 0.40, dtype=np.float64)
    runner.tracker.record(seqs_pad, ys, constraints=(raw, upper))
    runner.constraint_gps = [object()]  # type: ignore[list-item]

    def fake_p_feas(s_pad: np.ndarray) -> np.ndarray:
        return np.array([0.25 if int(row[0]) == 0 else (0.95 if int(row[0]) == 1 else 0.05) for row in s_pad])

    monkeypatch.setattr(runner, "_posterior_feasibility", fake_p_feas)
    assert int(runner._pick_leader()[0]) == 1
