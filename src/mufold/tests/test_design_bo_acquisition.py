"""What the optimizer hands to the pool scorer and to the Potts sampler, step by step."""

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import log_ndtr

from mufold.design import (
    BinderTargetIPTM,
    Constraint,
    PLDDTLoss,
    TelemetryBatch,
    bayesian_optimize,
)
from mufold.design.bo import optimizer as bo_optimizer
from mufold.design.bo.acquisition import ConstraintPosterior, hypervolume_improvement, select_batch
from mufold.design.bo.basis import apply_asinh_warp
from mufold.design.bo.portfolio import IncumbentTracker, compute_objective_scales, pareto_front_indices
from mufold.design.bo.telemetry import ObjectiveStructure
from mufold.tests.test_design_bo_constraints import PHI, TARGETS, B, L, Problem, _distance, _fast
from mufold.tests.test_design_constraints import ONE_SAMPLE, ConfidentAdapter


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
        cfg=_fast(**config),
        pareto=True,
    )


def _run(runner: bo_optimizer._Runner):
    return runner.run(trajectory_fn=None, stop_fn=None, max_wall_s=None)


def _spy(monkeypatch, owner: Any, name: str) -> list[SimpleNamespace]:
    """Record every call to ``owner.name``. A runner's history length is kept too, as it grows after the call."""
    calls, original = [], getattr(owner, name)

    def spy(*args, **kwargs):
        T = getattr(args[0], "T", None) if args else None
        out = original(*args, **kwargs)
        calls.append(SimpleNamespace(args=args, kwargs=kwargs, out=out, T=T))
        return out

    monkeypatch.setattr(owner, name, spy)
    return calls


# --- pool scorer ---


def test_feasibility_counts_evaluation_noise():
    posterior = ConstraintPosterior(np.array([[1.0]]), np.full((1, 1, 1), 3.0), np.array([1.0]), np.zeros(1))
    np.testing.assert_allclose(posterior.log_feasible(), log_ndtr(-0.5))


def test_improvement_reaches_exactly_to_the_reference_point():
    points = np.array([[[0.0, 0.0], [0.6, 0.1], [2.0, 0.0]]])
    np.testing.assert_allclose(hypervolume_improvement(points, np.array([[[0.5, 0.5]]])), [[0.75, 0.16, 0.0]])
    np.testing.assert_allclose(hypervolume_improvement(points, np.array([[[0.5, 3.0]]])), [[1.0, 0.36, 0.0]])


def test_a_pick_that_will_not_be_feasible_leaves_its_region_open():
    # 0 and 1 are copies and 2 improves less. Where feasibility is unlikely, a second try at the best region pays.
    draws = np.repeat(np.array([[[0.1, 0.1], [0.1, 0.1], [0.05, 0.85]]]), 64, axis=0)
    posterior = ConstraintPosterior(np.full((1, 3), 1.0), np.eye(3)[None] * 0.25, np.zeros(1), np.zeros(1))
    picks, _ = select_batch(
        draws, np.full((64, 1, 2), 0.9), posterior, eligible=np.ones(3, bool), n_select=2, rng=np.random.default_rng(0)
    )
    assert set(picks) == {0, 1}


@pytest.mark.parametrize("n_objectives", [2, 3, 4])
def test_a_few_outstanding_candidates_are_told_apart(n_objectives):
    # Four of 560 clear a front that the rest do not, too few to show in a quantile over the whole pool.
    rng = np.random.default_rng(0)
    draws = 0.8 + 0.02 * rng.standard_normal((32, 560, n_objectives))
    for j, level in zip(range(500, 504), (0.45, 0.3, 0.15, 0.0), strict=True):
        draws[:, j] = level + 0.01 * rng.standard_normal((32, n_objectives))
    draws[:, 7] = -3.0
    front = 0.5 + 0.01 * rng.standard_normal((32, 48, n_objectives))
    eligible = np.arange(560) != 7
    picks, _ = select_batch(draws, front, None, eligible=eligible, n_select=1, rng=rng, n_probes=256)
    assert picks == [503]


def test_ties_go_to_the_candidate_nearest_the_front_inside_the_box():
    front, draws = np.full((8, 1, 2), 0.9), np.repeat([[[0.85, 50.0], [0.92, 0.92], [0.99, 0.99]]], 8, axis=0)
    picks, _ = select_batch(draws, front, None, eligible=np.ones(3, bool), n_select=1, rng=np.random.default_rng(0))
    assert picks == [1]


def test_only_eligible_candidates_are_picked_even_when_every_score_is_zero():
    hopeless = ConstraintPosterior(np.full((1, 5), 1e200), np.eye(5)[None], np.zeros(1), np.zeros(1))
    eligible = np.array([False, False, True, False, True])
    draws = np.full((4, 5, 2), 0.5)
    for candidates, front in ((None, None), (draws, np.full((4, 1, 2), 0.9))):
        picks, _ = select_batch(
            candidates, front, hopeless, eligible=eligible, n_select=3, rng=np.random.default_rng(0)
        )
        assert sorted(picks) == [2, 4]


def test_a_pick_that_looks_feasible_does_not_vouch_for_its_neighbours():
    # 0 and 1 are near copies that probably meet the bound. If 0 fails so does 1, and only 2 can still succeed.
    cov = np.array([[[1.0, 0.99, 0.0], [0.99, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    posterior = ConstraintPosterior(np.array([[-1.0, -0.99, -0.9]]), cov, np.zeros(1), np.zeros(1))
    picks, _ = select_batch(None, None, posterior, eligible=np.ones(3, bool), n_select=2, rng=np.random.default_rng(0))
    assert picks == [0, 2]


# --- what the scorer is given ---


def test_every_chain_of_every_basin_and_all_scouts_are_scored(monkeypatch):
    n_steps, restarts, scouts = 6, 3, 40
    scored = _spy(monkeypatch, bo_optimizer, "select_batch")
    generated = _spy(monkeypatch, bo_optimizer._Runner, "_generate_candidates")
    problem = Problem(2, (0.8,))
    _run(_runner(problem, n_steps, n_restarts=restarts, n_scouts=scouts))
    assert len(scored) == len(generated) == n_steps - 1
    most_basins = 0
    for call, scoring in zip(generated, scored, strict=True):
        (pool, origin), eligible = call.out, scoring.kwargs["eligible"]
        assert len(pool) == len(eligible) == bo_optimizer._N_WAVES * B * restarts + scouts
        assert (origin < 0).sum() == scouts
        of_slot = origin[origin >= 0].reshape(-1, B, restarts)
        basins = set(of_slot.ravel())
        most_basins = max(most_basins, len(basins))
        assert all(set(of_slot[:, b].ravel()) == basins for b in range(B)), "each posterior draw meets every basin"
        seen, tokens = {tuple(s) for s in problem.seen[: call.T]}, [tuple(s[:L]) for s in pool]
        allowed = [t for t, ok in zip(tokens, eligible, strict=True) if ok]
        assert not seen & set(allowed)
        assert len(allowed) == len(set(allowed)) == len(set(tokens) - seen)
    assert most_basins > 1


def test_improvement_is_measured_against_feasible_designs_only(monkeypatch):
    calls = _spy(monkeypatch, bo_optimizer._Runner, "_incumbents")
    _run(_runner(Problem(2, (0.8,)), 8))
    judged = [call.args[1] for call in calls]
    assert any(not j.feasible.all() for j in judged)
    assert all(j.feasible[call.out].all() for j, call in zip(judged, calls, strict=True))


@pytest.mark.parametrize("n_objectives", [1, 2, 3])
def test_draws_are_centred_on_the_incumbents_in_a_box_that_ignores_dominated_outliers(monkeypatch, n_objectives):
    class OneBadStart(Problem):
        def __call__(self, x, *, key):
            first, batch = not self.seen, super().__call__(x, key=key)
            if first:
                for name in ("total", "fold_total", "interface_total", "state_interfaces"):
                    if getattr(batch, name) is not None:
                        getattr(batch, name)[0] += 100.0 * (self.n_objectives if name == "total" else 1)
            return batch

    scored = _spy(monkeypatch, bo_optimizer, "select_batch")
    incumbents = _spy(monkeypatch, bo_optimizer._Runner, "_incumbents")
    # Enough designs that the outlier is no longer in the upper decile, which also sets the box.
    _run(_runner(OneBadStart(n_objectives, ()), 7))
    assert len(scored) == len(incumbents) == 6
    targets, rows = incumbents[-1].args[2], incumbents[-1].out
    assert targets.max() > 90
    front = scored[-1].args[1].mean(axis=0)
    keep = pareto_front_indices(targets[rows]) if n_objectives > 1 else [int(np.argmin(targets[rows, 0]))]
    lo, scale, ref = compute_objective_scales(targets)
    ref = np.maximum(ref, targets[rows][keep].max(axis=0) + 0.1 * scale)
    np.testing.assert_allclose(front.mean(0), ((targets[rows] - lo) / (ref - lo)).mean(0), atol=1e-9)
    assert (ref < 10).all()


def test_rounding_in_float32_totals_does_not_revive_a_constant_objective(monkeypatch):
    def evaluate(x, *, key):
        y = np.stack([_distance(x, 0), _distance(x, 1), np.full(len(x), 0.7)], 1).astype(np.float32)
        return TelemetryBatch(total=(y.sum(1) * 3 / 3), fold_total=y[:, 0], state_interfaces=y[:, 1:])

    scored = _spy(monkeypatch, bo_optimizer, "select_batch")
    fitted = _spy(monkeypatch, bo_optimizer, "fit_and_sample_scalar_gp")
    _run(_runner(evaluate, 6))
    assert {call.args[0].shape[2] for call in scored} == {2}
    assert min(np.ptp(call.kwargs["y_raw_valid"]) for call in fitted) > 1e-3


def test_a_constant_objective_changes_nothing_in_any_units():
    # The standard deviation of equal floats is not always zero.
    runs = []
    for units in (1.0, 2.0**-13, 3.7):
        seen = []

        def evaluate(x, *, key, units=units, seen=seen):
            seen.extend(np.asarray(x).argmax(-1))
            y = np.stack([np.full(len(x), 0.7), _distance(x, 1)], 1) * units
            return TelemetryBatch(total=y.sum(1), fold_total=y[:, 0], interface_total=y[:, 1])

        _run(_runner(evaluate, 6))
        runs.append(np.stack(seen))
    np.testing.assert_array_equal(runs[1], runs[0])
    np.testing.assert_array_equal(runs[2], runs[0])


@pytest.mark.parametrize("select", ["total", "knee"])
def test_how_a_constant_objective_is_spread_over_the_sites_changes_nothing(select):
    # A satisfied restraint looks like this: the same for every design, but not for every site.
    flat, uneven = np.full(L, 0.7), np.where(np.arange(L) < 2, 3.5, 0.0)
    runs = []
    for profile, dtype in ((flat, np.float64), (uneven, np.float64), (5e3 * flat, np.float32)):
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

        runner = _runner(evaluate, 8, pareto_select=select, enable_layer3_tournament=True)
        result = _run(runner)
        assert result.mode == "pareto"
        runs.append((np.stack(seen), result.best_tokens))
    for seen, best in runs[1:]:
        np.testing.assert_array_equal(seen, runs[0][0])
        np.testing.assert_array_equal(best, runs[0][1])


def _recovery(x: Any) -> tuple[np.ndarray, np.ndarray]:
    """An inverse-folding target that depends on each site's neighbours, and its log-probabilities."""
    u = np.einsum("bla,ar->blr", np.asarray(x, dtype=np.float64), PHI)
    logits = 1.5 * np.einsum("blr,ar->bla", np.roll(u, 1, 1) + np.roll(u, -1, 1), PHI)
    logits = logits + np.random.default_rng(3).normal(size=(L, 20))
    log_p = np.asarray(jax.nn.log_softmax(logits, axis=-1), dtype=np.float32)
    return np.exp(log_p), log_p


@pytest.mark.parametrize("has_fold", [True, False])
def test_the_recovery_term_is_modelled_once(monkeypatch, has_fold):
    def evaluate(x, *, key):
        y = np.stack([_distance(x, 0), _distance(x, 1)], 1)
        target, log_p = _recovery(x)
        recovery = -3.0 * (np.asarray(x) * target).sum(-1).mean(1)
        channels = {"fold_total": y[:, 0], "interface_total": y[:, 1]} if has_fold else {"state_interfaces": y}
        return TelemetryBatch(
            total=y.sum(1) + recovery, mpnn_target=target, mpnn_log_probs=log_p, mpnn_weight=3.0, **channels
        )

    calls = _spy(monkeypatch, bo_optimizer._Runner, "_score_pool")
    runner = _runner(evaluate, 8, seed=1, n_mc_samples=600, lml_init_steps=6, lml_steps=2)
    slopes = []

    def check(self, surr, pool, eligible, judged, n_select):
        query = self._query(self.seqs_hist_pad[: self.T])
        means = np.zeros((self.T, 2))
        for c, draw in surr.parts:
            means[:, slice(None) if c is None else [c]] += draw(query).mean(0)[:, None]
        targets = self.objs_hist[: self.T, :2]
        targets = targets + (self.y_tot_hist[: self.T] - targets.sum(1))[:, None]
        slopes.append([np.polyfit(targets[:, c], means[:, c], 1)[0] for c in range(2)])
        return original(self, surr, pool, eligible, judged, n_select)

    original = bo_optimizer._Runner._score_pool
    monkeypatch.setattr(bo_optimizer._Runner, "_score_pool", check)
    _run(runner)
    assert calls
    assert runner.pareto_has_fold is has_fold
    assert min(slopes[-1]) > 0.6
    assert max(slopes[-1]) < 1.25


# --- constraints ---


def _stand_in_gp(k: int, n_rff: int = 4, T_max: int = 8, L_pad: int = 16) -> Any:
    rng = np.random.default_rng(k)
    return SimpleNamespace(
        scale=2.0 + k,
        H_slots=jnp.asarray(rng.normal(size=(B, L_pad, 20)), jnp.float32),
        alpha_mat_slots=jnp.asarray(rng.normal(size=(B, T_max)), jnp.float32),
        inv_ell2=jnp.asarray(1.0 + k, jnp.float32),
        rff_w_aa_slots=jnp.asarray(rng.normal(size=(B, L_pad, 20, n_rff)), jnp.float32),
        rff_b_slots=jnp.asarray(rng.normal(size=(B, n_rff)), jnp.float32),
        rff_coef_slots=jnp.asarray(rng.normal(size=(B, n_rff)), jnp.float32),
    )


@pytest.mark.parametrize("any_feasible", [True, False])
def test_violated_constraints_push_every_field_term_towards_feasibility(monkeypatch, any_feasible):
    runner = _runner(Problem(2, (0.8,)))
    violated, met = runner.constraint_gps = [_stand_in_gp(0), _stand_in_gp(1)]
    posterior = ConstraintPosterior(
        np.array([[50.0] * B, [-50.0] * B]), np.stack([np.eye(B)] * 2), np.ones(2), np.zeros(2)
    )
    monkeypatch.setattr(runner, "_constraint_posterior", lambda seqs: posterior)
    surr: Any = SimpleNamespace(
        h_all=jnp.zeros((B, 16, 20)),
        alpha_g_all=jnp.zeros((B, 1, 8)),
        inv_ell2_all=jnp.ones(1),
        rff_w_all=jnp.zeros((B, 1, 16, 20, 4)),
        rff_b_all=jnp.zeros((B, 1, 4)),
        rff_c_all=jnp.zeros((B, 1, 4)),
        h_ch_mean=[np.zeros((16, 20)), np.zeros((16, 20))],
    )
    loss_scale, channel_scales = np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 0.1])
    runner._steer_to_feasible(surr, np.zeros((B, 16), np.int32), loss_scale, channel_scales, any_feasible)

    # Energies are minimized, so a positive multiple of the metric's own draw lowers the metric.
    pull = runner.cfg.constraint_strength * (np.ones(B) if any_feasible else np.array([2.0, 1.0, 2.0, 1.0]))
    weight = (pull * loss_scale / violated.scale)[:, None]
    np.testing.assert_allclose(surr.h_all, weight[..., None] * np.asarray(violated.H_slots), rtol=1e-5)
    np.testing.assert_allclose(surr.alpha_g_all[:, 1], weight * np.asarray(violated.alpha_mat_slots), rtol=1e-5)
    np.testing.assert_allclose(surr.rff_c_all[:, 1], weight * np.asarray(violated.rff_coef_slots), rtol=1e-5)
    np.testing.assert_array_equal(surr.rff_w_all[:, 1], violated.rff_w_aa_slots)
    np.testing.assert_array_equal(surr.rff_w_all[:, 2], met.rff_w_aa_slots)
    np.testing.assert_allclose(surr.alpha_g_all[:, 2], 0, atol=1e-6)
    for field, scale in zip(surr.h_ch_mean, channel_scales, strict=True):
        expected = scale * pull[0] / violated.scale * np.asarray(violated.H_slots[0])
        np.testing.assert_allclose(field, expected, rtol=1e-5)


def test_each_constraint_has_its_own_gp_and_a_bound_in_that_gps_units(monkeypatch):
    posteriors = _spy(monkeypatch, bo_optimizer._Runner, "_constraint_posterior")
    runner = _runner(Problem(1, (0.62, 0.95)), 3)
    _run(runner)
    first, second = runner.constraint_gps
    assert not np.allclose(first.y_warp, second.y_warp)
    expected = [apply_asinh_warp(0.0, gp.q50, gp.scale, gp.kappa) for gp in (first, second)]
    assert np.abs(expected).min() > 1e-3
    np.testing.assert_allclose(posteriors[-1].out.upper, expected)


def test_an_unmet_bound_is_approached_in_steps(monkeypatch):
    scored = _spy(monkeypatch, bo_optimizer, "select_batch")
    runner = _runner(Problem(1, (-1.0, 5.0)), 4)
    _run(runner)
    raw = runner.constraint_raw_hist[: runner.T - B]  # the last batch came after the last fit
    margins = raw[np.argmin(raw[:, 0])] - [-1.0, 5.0]
    bound, best = (
        [
            float(apply_asinh_warp(v, gp.q50, gp.scale, gp.kappa))
            for gp, v in zip(runner.constraint_gps, at, strict=True)
        ]
        for at in (np.zeros(2), margins)
    )
    # One spread below the best design where that is still short of the bound, else the bound itself.
    assert best[0] - 1.0 > bound[0]
    np.testing.assert_allclose(scored[-1].args[2].upper, [best[0] - 1.0, bound[1]])


def test_stuck_basins_restart_from_the_best_scout(monkeypatch):
    scored = _spy(monkeypatch, bo_optimizer, "select_batch")
    restarts = _spy(monkeypatch, bo_optimizer.Portfolio, "maybe_restart_secondary")
    _run(_runner(Problem(1, (0.8,)), 4, n_scouts=40))
    assert len(restarts) == len(scored) > 0
    for call, scoring in zip(restarts, scored, strict=True):
        _, _, badness, _ = call.args
        np.testing.assert_array_equal(
            np.argsort(badness, kind="stable"), np.argsort(-scoring.out[1][-40:], kind="stable")
        )


def test_soft_slots_descend_the_penalty_and_the_discrete_one_does_not(monkeypatch):
    terms = PLDDTLoss() + 2.0 * Constraint(BinderTargetIPTM(), upper=-0.99)
    runner = _runner(ConfidentAdapter(terms, evaluation=ONE_SAMPLE), 8, length=None, soft_frac=0.4, use_gradients=True)
    batches = _spy(monkeypatch, runner, "evaluator")
    updates = _spy(monkeypatch, runner.soft_cont, "update")
    _run(runner)
    assert updates
    for call, update in zip(batches, updates, strict=False):
        np.testing.assert_array_equal(call.kwargs["penalty_weights"], [1, 1, 1, 0])
        assert call.out.penalty.min() > 0
        losses = [*update.args[1], update.kwargs["y_disc"]]
        np.testing.assert_allclose(losses, call.out.total + call.out.penalty)


# --- incumbents ---


def _seqs(*first: int) -> np.ndarray:
    return np.array([[f, 0, 0] for f in first], dtype=np.int32)


def test_an_infeasible_design_is_not_re_verified():
    for margin, expected in ((1.0, False), (-1.0, True)):
        tracker = IncumbentTracker(L=3, L_pad=3)
        met = (np.full((8, 1), -1.0), np.zeros((8, 1)))
        tracker.record(_seqs(*range(8)), np.arange(10.0, 18.0), 0, 1.0, 1.0, enable_layer2=False, constraints=met)
        tracker.record(_seqs(9), np.array([-5.0]), 8, 1.0, 1.0, constraints=(np.array([[margin]]), np.zeros((1, 1))))
        assert (tracker.pending_verify_seq is not None) is expected


def test_with_bounds_designs_rank_by_distance_not_total():
    tracker = IncumbentTracker(L=3, L_pad=3)
    tracker.bounds = (np.zeros(2), np.array([1.0, 100.0]))
    objs = np.array([[0.9, 1.0], [0.1, 20.0]])
    tracker.record(_seqs(1, 2), objs.sum(1), 0, 0.0, 1.0, enable_layer2=False, objs=objs)
    np.testing.assert_array_equal(tracker.best_raw()[2], _seqs(2)[0])


def test_a_tournament_that_fails_every_finalist_still_returns_a_feasible_design():
    calls, metrics = [], []

    def evaluate(x, *, key):
        calls.append(1)
        # The finalists share one key, and it is an unlucky one.
        raw = _distance(x, 3) + (10.0 if len(calls) == 11 else 0.0)
        y = _distance(x, 0) + 0.1 * np.asarray(jax.vmap(jax.random.normal)(key), dtype=np.float64)
        return TelemetryBatch(total=y, constraint_values=raw[:, None], constraint_upper=np.array([0.95]))

    result = bayesian_optimize(
        evaluate,
        length=L,
        n_steps=10,
        key=jax.random.key(0),
        config=_fast(enable_layer3_tournament=True),
        trajectory_fn=lambda m, _: metrics.append(m),
    )
    assert not metrics[-1]["feasible"].any()
    assert metrics[-1]["n_feasible"] > 0
    assert result.feasible
    assert result.constraint_values[0] <= 0.95


def test_the_one_finalist_left_standing_must_still_be_competitive():
    # Every repeat of a design breaks the bound, unless the design is poor. Many good designs were seen only once.
    repeats: dict[bytes, int] = {}

    def evaluate(x, *, key):
        y = _distance(x, 0) + 0.1 * np.asarray(jax.vmap(jax.random.normal)(key), dtype=np.float64)
        raw = np.zeros(len(y))
        for i, tokens in enumerate(np.asarray(x).argmax(-1).astype(np.int8)):
            repeats[tokens.tobytes()] = repeats.get(tokens.tobytes(), 0) + 1
            raw[i] = float(repeats[tokens.tobytes()] > 1 and y[i] < 0.8)
        return TelemetryBatch(total=y, constraint_values=raw[:, None], constraint_upper=np.full(1, 0.5))

    runner = _runner(evaluate, 10, seed=1, enable_layer3_tournament=True)
    result = _run(runner)
    assert max(repeats.values()) > 1
    assert result.feasible
    assert result.best_loss < runner.tracker.best_raw()[0] + 0.2


def test_replicates_report_the_worst_evaluation():
    calls = []

    def evaluate(x, *, key):
        calls.append(1)
        y = np.stack([_distance(x, 0), _distance(x, 1)], 1)
        raw = _distance(x, 3) + 0.05 * (len(calls) % 3)
        return TelemetryBatch(
            total=y.sum(1),
            fold_total=y[:, 0],
            interface_total=y[:, 1],
            constraint_values=raw[:, None],
            constraint_upper=np.array([2.0]),
        )

    x = jax.nn.one_hot(jnp.asarray(TARGETS[2:3].repeat(B, 0)), 20)
    result = bayesian_optimize(
        evaluate, x, n_steps=3, key=jax.random.key(0), fixed_mask=np.ones(L, bool), config=_fast()
    )
    assert result.constraint_values[0] == pytest.approx(float(_distance(x[:1], 3)[0]) + 0.10)
    assert {point.constraint_values for point in result.pareto_front} == {result.constraint_values}


@pytest.mark.parametrize("shift", [0.0, -5.0])
def test_a_bound_that_varies_by_design_stays_with_its_design(shift):
    def bound(x):
        return 0.5 + shift + _distance(x, 2)

    def evaluate(x, *, key):
        y = np.stack([_distance(x, 0), _distance(x, 1)], 1)
        return TelemetryBatch(
            total=y.sum(1),
            fold_total=y[:, 0],
            interface_total=y[:, 1],
            constraint_values=_distance(x, 3)[:, None],
            constraint_upper=bound(x)[:, None],
        )

    runner = _runner(evaluate, 8, T_max=16)
    result = _run(runner)
    kept = jax.nn.one_hot(runner.seqs_hist_pad[: runner.T, :L], 20)
    np.testing.assert_allclose(runner.constraint_upper_hist[: runner.T, 0], bound(kept))
    np.testing.assert_allclose(result.constraint_upper, bound(result.best_one_hot[None]))
    assert result.feasible is (shift == 0.0)
    assert result.feasible == (result.constraint_values[0] <= result.constraint_upper[0])


# --- units ---


@pytest.mark.parametrize("n_objectives", [2, 3])
@pytest.mark.parametrize("telemetry", ["plddt", "mpnn"])
def test_knee_runs_with_structure_telemetry_ignore_the_units_of_each_objective(n_objectives, telemetry):
    def run(units):
        seen = []

        def evaluate(x, *, key):
            tokens = np.asarray(x).argmax(-1)
            seen.extend(tokens)
            u = np.einsum("bla,ar->blr", np.asarray(x, dtype=np.float64), PHI)
            per_site = np.stack(
                [0.5 * np.sum((u - PHI[TARGETS[k]]) ** 2, axis=-1) * units[k] for k in range(n_objectives)], 1
            )
            extra: dict[str, Any] = {}
            total = per_site.mean(-1).sum(1)
            fold = per_site[:, 0]
            if telemetry == "mpnn":
                target, log_p = _recovery(x)
                recovery = -units[0] * (np.asarray(x) * target).sum(-1)
                extra = {"mpnn_target": target, "mpnn_log_probs": log_p, "mpnn_weight": units[0]}
                total, fold = total + recovery.mean(1), fold + recovery
            else:
                extra["plddt"] = (1 / (1 + np.exp(-4 * u[..., 0]))).astype(np.float32)
            if n_objectives == 2:
                extra |= {"interface_total": per_site[:, 1].mean(-1), "interface_per_residue": per_site[:, 1]}
            else:
                extra["state_interfaces"] = per_site[:, 1:].mean(-1)
                extra["state_interface_per_residue"] = per_site[:, 1:]
            return TelemetryBatch(
                total=total,
                fold_total=per_site[:, 0].mean(-1),
                fold_per_residue=fold,
                contacts=np.tile(np.exp(-np.abs(np.subtract.outer(range(L), range(L)))), (B, 1, 1)).astype(np.float32),
                **extra,
            )

        result = _run(_runner(evaluate, 9, pareto_select="knee"))
        assert result.mode == "pareto"
        return np.stack(seen), result.best_tokens

    seen, best = run(np.ones(n_objectives))
    rescaled = run(np.r_[1.0, np.geomspace(64.0, 0.25, n_objectives - 1)])
    np.testing.assert_array_equal(rescaled[0], seen)
    np.testing.assert_array_equal(rescaled[1], best)


def test_knee_runs_with_split_gradients_ignore_the_units_of_each_objective(monkeypatch):
    # Stands in for a structure loss, which declares its objectives and splits its gradient between them.
    structure = ObjectiveStructure(has_per_residue=True, has_fold=True, n_interface_states=1)
    monkeypatch.setattr(bo_optimizer, "infer_objective_structure", lambda evaluator: structure)
    weights = np.random.default_rng(0).normal(size=(2, L, 20))
    runs = []
    for units in ((1.0, 1.0), (1.0, 64.0), (64.0, 1.0)):
        seen, with_grad = [], []

        def evaluate(x, *, key, compute_grad=False, channel_weights=None, units=units, seen=seen, with_grad=with_grad):
            x = np.asarray(x, dtype=np.float64)
            seen.extend(x.argmax(-1))
            with_grad.append(compute_grad)
            per_site = np.einsum("bla,mla->bml", x, weights) * np.array(units)[:, None]
            y = per_site.mean(-1)
            mix = np.ones((B, 2)) if channel_weights is None else np.asarray(channel_weights)
            return TelemetryBatch(
                total=y.sum(1),
                fold_total=y[:, 0],
                interface_total=y[:, 1],
                fold_per_residue=per_site[:, 0],
                interface_per_residue=per_site[:, 1],
                grad=np.einsum("bm,m,mla->bla", mix, np.array(units) / L, weights).astype(np.float32)
                if compute_grad
                else None,
            )

        runner = _runner(evaluate, 12, pareto_select="knee", use_gradients=True, grad_channel_split=True, soft_frac=0.0)
        runner.evaluator, runner.can_split_grad, runner.ev_supports_cg = evaluate, True, True
        _run(runner)
        runs.append((np.stack(seen).tolist(), with_grad))
    assert sum(runs[0][1]) > 2
    # The schedule of gradient steps adapts to how far the best design has moved.
    assert runs[1] == runs[0]
    assert runs[2] == runs[0]


def test_the_best_loss_so_far_survives_compaction_in_knee_mode():
    # The knee need not want the design with the lowest total, which may then leave the history.
    seen: list[np.ndarray] = []

    def evaluate(x, *, key):
        y = np.stack([_distance(x, 0), 30.0 * _distance(x, 1)], 1)
        seen.append(y.sum(1))
        return TelemetryBatch(total=y.sum(1), fold_total=y[:, 0], interface_total=y[:, 1])

    runner = _runner(evaluate, 14, seed=1, T_max=16, pareto_select="knee")
    result = _run(runner)
    lowest = np.min(seen)
    assert lowest < runner.y_tot_hist[: runner.T].min()
    np.testing.assert_allclose(result.history_best, np.minimum.accumulate([y.min() for y in seen]))
