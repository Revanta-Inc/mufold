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
    BOConfig,
    Constraint,
    OffTargetIPTM,
    PLDDTLoss,
    PooledDistogramLoss,
    TelemetryBatch,
    WithinBinderContact,
    bayesian_optimize,
)
from mufold.design.bo import optimizer as bo_optimizer
from mufold.design.bo.acquisition import ConstraintPosterior, hypervolume_improvement, select_batch
from mufold.design.bo.basis import build_aa_basis
from mufold.design.bo.portfolio import (
    IncumbentTracker,
    compute_objective_scales,
    constrained_merit,
    constraint_scales,
    hypervolume_2d,
    pareto_front_indices,
    utopia_distance,
)
from mufold.tests.test_design_constraints import ONE_SAMPLE, ConfidentAdapter

L, B = 10, 4
PHI = build_aa_basis(r_epistasis=3).phi1.astype(np.float64)
TARGETS = np.random.default_rng(5).integers(0, 20, size=(4, L))


@pytest.fixture(autouse=True)
def _fast_bo_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use compact surrogate/Gibbs sizes so BO constraint tests run quickly on CPU."""
    for name, val in (
        ("_D_MAX", 4),
        ("_R_EPISTASIS", 3),
        ("_LML_STEPS", 8),
        ("_LML_INIT_STEPS", 12),
        ("_N_RFF", 16),
        ("_N_RESTARTS", 2),
        ("_N_GIBBS_SWEEPS", 3),
        ("_N_MC_SAMPLES", 32),
        ("_N_SCOUTS", 128),
        ("_N_HV_PROBES", 128),
    ):
        monkeypatch.setattr(bo_optimizer, name, val)


def _fast(**overrides: Any) -> BOConfig:
    return BOConfig(**{"T_max": 64, "verify_final": False} | overrides)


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
        channels: dict[str, Any] = {"fold_total": y[:, 0], "interface_total": y[:, 1]} if self.n_objectives == 2 else {}
        if self.n_objectives == 3:
            channels = {"fold_total": y[:, 0], "state_interfaces": y[:, 1:]}
        if self.upper:
            values = np.stack([_distance(x, 3 - k) for k in range(len(self.upper))], 1)
            channels["constraint_values"] = values * self.scales[1]
            channels["constraint_upper"] = np.array(self.upper) * self.scales[1]
        return TelemetryBatch(total=y.sum(1), **channels)

    def run(self, n_steps: int = 8, seed: int = 0, **config: Any):
        return bayesian_optimize(self, length=L, n_steps=n_steps, key=jax.random.key(seed), config=_fast(**config))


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


def _stand_in_gp(k: int, n_rff: int = 4, T_max: int = 8, L_pad: int = 16) -> Any:
    rng = np.random.default_rng(k)
    return SimpleNamespace(
        scale=2.0 + k,
        y_warp=np.arange(3.0),
        H_slots=jnp.asarray(rng.normal(size=(B, L_pad, 20)), jnp.float32),
        alpha_mat_slots=jnp.asarray(rng.normal(size=(B, T_max)), jnp.float32),
        inv_ell2=jnp.asarray(1.0 + k, jnp.float32),
        rff_w_aa_slots=jnp.asarray(rng.normal(size=(B, L_pad, 20, n_rff)), jnp.float32),
        rff_b_slots=jnp.asarray(rng.normal(size=(B, n_rff)), jnp.float32),
        rff_coef_slots=jnp.asarray(rng.normal(size=(B, n_rff)), jnp.float32),
    )


# --- batch scorer ---


def test_two_objective_improvement_is_exact():
    rng = np.random.default_rng(0)
    front, candidates = rng.random((3, 9, 2)) * 1.5 - 0.1, rng.random((3, 20, 2)) * 1.5 - 0.1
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


def test_feasibility_is_summed_in_log_space():
    # Far enough out that every probability underflows, and so does their product.
    mean = np.array([[60.0, 50.0, 45.0], [60.0, 55.0, 70.0]])
    posterior = ConstraintPosterior(mean, np.stack([np.eye(3) * 0.75] * 2), np.full(2, 0.25), np.zeros(2))
    log_p = posterior.log_feasible()  # of an evaluation, noise included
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


@pytest.mark.parametrize("mean", [[2.0, 2.01, 2.3], [-1.0, -0.99, -0.9]])
def test_infeasible_batches_spread_over_uncertain_regions(mean):
    # Candidates 0 and 1 are near copies; 2 is a little worse but independent of them. If 0 fails, so does 1.
    cov = np.array([[[1.0, 0.99, 0.0], [0.99, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    posterior = ConstraintPosterior(np.array([mean]), cov, np.array([1e-4]), np.zeros(1))
    picks, _ = select_batch(None, None, posterior, eligible=np.ones(3, bool), n_select=2, rng=np.random.default_rng(0))
    assert picks == [0, 2]


def test_only_eligible_candidates_are_picked_even_when_every_score_is_zero():
    hopeless = ConstraintPosterior(np.full((1, 5), 1e200), np.eye(5)[None], np.zeros(1), np.zeros(1))
    eligible = np.array([False, False, True, False, True])
    draws = np.full((4, 5, 2), 0.5)
    for candidates, front in ((None, None), (draws, np.full((4, 1, 2), 0.9))):
        picks, _ = select_batch(
            candidates, front, hopeless, eligible=eligible, n_select=3, rng=np.random.default_rng(0)
        )
        assert sorted(picks) == [2, 4]


def test_select_batch_caps_group_picks_and_falls_back_when_uncapped_exhausted():
    # Three scouts (0, 1, 2) look best; two local candidates (3, 4) are slightly behind.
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

    # Asking for 4 picks falls back to the capped group once uncapped candidates are exhausted.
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
    # 1) Dominated candidates with identical mean (0.8, 0.8) behind front (0.4, 0.4): higher variance must win!
    rng = np.random.default_rng(7)
    S = 64
    front = np.full((S, 1, 2), 0.4)
    cands = np.full((S, 2, 2), 0.8)
    z = rng.standard_normal((S, 2))
    z -= z.mean(axis=0, keepdims=True)
    cands[:, 0] += 0.01 * z  # tiny variance
    cands[:, 1] += 0.15 * z  # larger variance (same mean)
    picks, scores = select_batch(cands, front, None, eligible=np.ones(2, bool), n_select=1, rng=rng)
    assert picks == [1]
    assert scores[1] > scores[0]

    # 2) Correlated constraints + joint draws: candidates 0 and 1 are identical objectives and 0.99-correlated
    #    constraints (50% feasible); candidate 2 has slightly worse objective but independent constraint.
    #    Once 0 is picked, 1 only wins in the draws where 0 already joined the front, so 2 must win pick #2.
    cands_c = np.repeat(np.array([[[0.2, 0.2], [0.2, 0.2], [0.25, 0.25]]]), S, axis=0)
    front_c = np.full((S, 1, 2), 0.9)
    cov_c = np.array([[[1.0, 0.99, 0.0], [0.99, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    post_c = ConstraintPosterior(np.array([[0.0, 0.0, 0.0]]), cov_c, np.array([1e-4]), np.zeros(1))
    picks_c, _ = select_batch(cands_c, front_c, post_c, eligible=np.ones(3, bool), n_select=2, rng=rng)
    assert picks_c[0] in (0, 1)
    assert picks_c[1] == 2

    # 3) SCBO violation qLogNEI ranks smaller violation first even far above an unreachable bound.
    mean_v = np.array([[5.0, 3.0, 4.0, 6.0]])  # incumbent 0 has violation 5; pool [1,2,3] have violations 3,4,6
    post_v = ConstraintPosterior(mean_v, np.eye(4)[None] * 0.25, np.array([1e-4]), np.zeros(1))
    picks_v, _ = select_batch(
        None, None, post_v, eligible=np.ones(3, bool), n_select=2, rng=rng, n_inc=1, n_draws=64
    )
    assert picks_v == [0, 1]

    # 4) Constant infeasible constraint in _constraint_posterior produces finite zero-variance upper=-1 (no -1e12).
    runner = _runner(Problem(1, (0.5,)), n_steps=2)
    runner.T = 4
    runner.seqs_hist_pad[:4, :L] = np.arange(4)[:, None]
    runner.constraint_raw_hist = np.full((runner.T_max, 1), 1.5)
    runner.constraint_upper_hist = np.full((runner.T_max, 1), 0.5)
    runner.valid_mask_j = jnp.arange(runner.T_max) < 4
    d2_g, _ = bo_optimizer.compute_d2_tables(
        jnp.asarray(runner.seqs_hist_pad, jnp.int32),
        runner.phi1_j,
        runner.dist_aa_j,
        runner.free_mask_j,
        runner.valid_mask_j,
    )
    runner._fit_constraints(
        jnp.asarray(runner.seqs_hist_pad, jnp.int32), d2_g, jnp.eye(runner.T_max, dtype=jnp.float32), 0
    )
    post_const = runner._constraint_posterior(runner.seqs_hist_pad[:4])
    assert post_const is not None
    np.testing.assert_array_equal(post_const.upper, [-1.0])
    np.testing.assert_array_equal(post_const.cov, 0.0)
    np.testing.assert_array_equal(post_const.noise_var, 0.0)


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


def test_tracker_averages_constraint_evaluations():
    tracker = IncumbentTracker(L=3, L_pad=3)
    tracker.constraint_scale = np.array([0.1, 10.0])
    upper = np.array([[0.5, 20.0]] * 3)
    seqs = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], dtype=np.int32)
    kwargs = {"sigma_obs": 0.0, "iqr_y": 1.0, "enable_layer2": False}
    raw = np.array([[0.45, 5.0], [0.4, 21.0], [0.6, 5.0]])
    tracker.record(seqs, np.array([1.0, 0.0, -1.0]), start_idx=0, constraints=(raw, upper), **kwargs)
    assert tracker.best_raw()[0] == 1.0
    np.testing.assert_array_equal(tracker.leader(), seqs[0])
    assert tracker.violation(seqs[1]) == pytest.approx(0.1)  # 1 over, in units of 10
    assert tracker.violation(seqs[2]) == pytest.approx(1.0)  # 0.1 over, in units of 0.1

    # A second evaluation pulls the mean over the bound: nothing is feasible, and the smallest violation leads.
    tracker.record(seqs[:1], np.array([1.0]), start_idx=3, constraints=(np.array([[0.7, 4.0]]), upper[:1]), **kwargs)
    assert tracker.constraint_values(seqs[0]) == pytest.approx((0.575, 4.5))
    np.testing.assert_array_equal(tracker.best_raw()[2], seqs[1])

    # A noisy spike on one draw does not disqualify a design whose mean stays within bounds.
    noisy = np.full((2, 3), 5, dtype=np.int32)
    tracker.record(
        noisy,
        np.array([0.5, 0.5]),
        start_idx=4,
        constraints=(np.array([[0.15, 5.0], [0.55, 5.0]]), upper[:2]),
        **kwargs,
    )
    assert tracker.violation(noisy[0]) == 0.0
    assert tracker.constraint_values(noisy[0]) == pytest.approx((0.35, 5.0))

    # Among designs within bounds, one that held up twice leads one that scored better once.
    twice, once = np.full((2, 3), 3, dtype=np.int32), np.full((1, 3), 4, dtype=np.int32)
    held = np.array([[0.4, 5.0]] * 2)
    tracker.record(twice, np.array([0.2, 0.2]), start_idx=6, constraints=(held, upper[:2]), **kwargs)
    tracker.record(once, np.array([0.1]), start_idx=8, constraints=(held[:1], upper[:1]), **kwargs)
    np.testing.assert_array_equal(tracker.best_raw()[2], once[0])
    np.testing.assert_array_equal(tracker.leader(), twice[0])


# --- inside a step ---


def test_constraint_gps_see_the_raw_metric(monkeypatch):
    fitted = []
    fit = bo_optimizer.fit_and_sample_scalar_gp

    def spy(**kwargs):
        fitted.append(np.array(kwargs["y_raw_valid"]))
        return fit(**kwargs)

    monkeypatch.setattr(bo_optimizer, "fit_and_sample_scalar_gp", spy)
    problem = Problem(1, (0.9,))
    problem.run(n_steps=4)
    raw = _distance(jax.nn.one_hot(np.stack(problem.seen), 20), 3) - 0.9
    margins = [y for y in fitted if np.allclose(y, raw[: len(y)])]
    assert len(margins) == 3, "one constraint GP per surrogate step"
    assert min(y.min() for y in margins) < 0 < max(y.max() for y in margins)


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
    pull = (
        bo_optimizer._CONSTRAINT_STRENGTH
        / np.sqrt(2.0)
        * (np.ones(B) if any_feasible else np.array([2.0, 1.0, 2.0, 1.0]))
    )
    weight = (pull * loss_scale / violated.scale)[:, None]
    np.testing.assert_allclose(surr.h_all, weight[..., None] * np.asarray(violated.H_slots), rtol=1e-5)
    np.testing.assert_allclose(surr.alpha_g_all[:, 1], weight * np.asarray(violated.alpha_mat_slots), rtol=1e-5)
    np.testing.assert_allclose(surr.rff_c_all[:, 1], weight * np.asarray(violated.rff_coef_slots), rtol=1e-5)
    np.testing.assert_array_equal(surr.rff_w_all[:, 1], violated.rff_w_aa_slots)
    np.testing.assert_array_equal(surr.rff_w_all[:, 2], met.rff_w_aa_slots)
    np.testing.assert_allclose(surr.alpha_g_all[:, 2], 0, atol=1e-6)
    # Draws around a metric that has never varied are noise.
    before = surr.h_all
    violated.y_warp = met.y_warp = np.zeros(3)
    runner._steer_to_feasible(surr, np.zeros((B, 16), np.int32), loss_scale, channel_scales, any_feasible)
    np.testing.assert_array_equal(surr.h_all, before)
    for field, scale in zip(surr.h_ch_mean, channel_scales, strict=True):
        expected = scale * pull[0] / violated.scale * np.asarray(violated.H_slots[0])
        np.testing.assert_allclose(field, expected, rtol=1e-5)


def test_every_basin_and_all_scouts_reach_the_scorer(monkeypatch):
    scored = _spy(monkeypatch, bo_optimizer, "select_batch")
    generated = _spy(monkeypatch, bo_optimizer._Runner, "_generate_candidates")
    monkeypatch.setattr(bo_optimizer, "_N_RESTARTS", 3)
    monkeypatch.setattr(bo_optimizer, "_N_SCOUTS", 40)
    problem = Problem(2, (0.8,))
    _run(_runner(problem, 6))
    for call, scoring in zip(generated, scored, strict=True):
        (pool, origin), eligible = call.out, scoring.kwargs["eligible"]
        assert (origin < 0).sum() == 40
        assert len(pool) == len(eligible) == bo_optimizer._N_WAVES * B * 3 + 40
        seen, tokens = {tuple(s) for s in problem.seen[: call.T]}, [tuple(s[:L]) for s in pool]
        allowed = [t for t, ok in zip(tokens, eligible, strict=True) if ok]
        assert len(allowed) == len(set(tokens) - seen), "each new sequence once"
        assert set(allowed) == set(tokens) - seen
    assert set(generated[-1].out[1]) == {-1, 0, 1, 2}


def test_bridge_basin_anchors_strong_infeasible_design():
    runner = _runner(Problem(2, (0.5,)), n_steps=4)
    runner.active_mode, runner.n_objs = "pareto", 2
    # Seed history directly: two feasible mediocre designs and one much stronger infeasible design.
    seqs = np.zeros((3, runner.L_pad), dtype=np.int32)
    seqs[0, :L], seqs[1, :L], seqs[2, :L] = 0, 1, 2
    runner.seqs_hist_pad[:3] = seqs
    runner.objs_hist[:3, :2] = np.array([[0.8, 0.9], [0.9, 0.8], [0.1, 0.1]])
    runner.y_tot_hist[:3] = runner.objs_hist[:3, :2].sum(axis=1)
    runner.constraint_raw_hist = np.array([[0.3], [0.3], [0.8]])
    runner.constraint_upper_hist = np.array([[0.5], [0.5], [0.5]])
    runner.T = 3
    runner.tracker.record(
        seqs,
        runner.y_tot_hist[:3],
        start_idx=0,
        sigma_obs=0.0,
        iqr_y=1.0,
        enable_layer2=False,
        constraints=(runner.constraint_raw_hist, runner.constraint_upper_hist),
    )
    judged = runner._judge()
    runner._sync_pareto(judged, step=1)
    assert runner.portfolio.roles[2] == "bridge"
    np.testing.assert_array_equal(runner.portfolio.basins[2].anchor[:L], seqs[2, :L])
    assert runner.tracker.violation(runner.portfolio.basins[0].anchor) == 0.0


# --- whole runs ---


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


@pytest.mark.parametrize("select", ["total", "knee"])
@pytest.mark.parametrize(("failing_calls", "noise"), [((), 0.1), ((10,), 0.1), ((11,), 0.1), ((11,), 0.0)])
def test_a_constrained_winner_is_the_design_that_got_the_last_check(monkeypatch, failing_calls, noise, select):
    seen, keys = [], []
    monkeypatch.setattr(bo_optimizer, "_ENABLE_LAYER2_VERIFY", False)

    def evaluate(x, *, key):
        seen.append(np.asarray(x).argmax(-1))
        keys.append(np.asarray(jax.random.key_data(key)))
        # Call 10 of 11 is the tournament, on one draw for all, and call 11 is the check. A noiseless loss skips the
        # tournament alone, as the constraint may still be noisy.
        raw = _distance(x, 3) + (10.0 if len(seen) in failing_calls else 0.0)
        fold, interface = (_distance(x, k) + noise * np.asarray(jax.vmap(jax.random.normal)(key)) for k in (0, 1))
        return TelemetryBatch(
            total=fold + interface,
            fold_total=fold,
            interface_total=interface,
            constraint_values=raw[:, None],
            constraint_upper=np.array([0.95]),
        )

    config = _fast(verify_final=True, pareto_select=select)
    result = bayesian_optimize(evaluate, length=L, n_steps=10, key=jax.random.key(0), config=config)
    assert len(seen) == 11
    assert (len(np.unique(keys[-2], axis=0)) == 1) == (noise > 0.0)
    assert len(np.unique(keys[-1], axis=0)) == B
    np.testing.assert_array_equal(seen[-1], np.repeat(result.best_tokens[None], B, axis=0))
    # Other designs passed their only evaluation, but the claim is about this one.
    assert any(point.feasible for point in result.pareto_front)
    assert result.feasible == (11 not in failing_calls)
    assert (result.constraint_values[0] <= 0.95) == result.feasible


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

        runner = _runner(evaluate, 8, pareto_select=select, verify_final=True)
        result = _run(runner)
        assert result.mode == "pareto"
        runs.append((np.stack(seen), result.best_tokens))
    for seen, best in runs[1:]:
        np.testing.assert_array_equal(seen, runs[0][0])
        np.testing.assert_array_equal(best, runs[0][1])


def test_the_knee_does_not_depend_on_the_units_of_each_objective():
    runner = _runner(Problem(2, (0.95,)), 8, pareto_select="knee")
    result = _run(runner)
    assert len(result.pareto_front) > 2
    for units in (np.ones(2), np.array([1e3, 1e-3])):
        lo, _, ref = compute_objective_scales(runner.objs_hist[: runner.T, :2] * units)
        distance = utopia_distance(np.array([p.objectives for p in result.pareto_front]) * units, lo, ref)
        np.testing.assert_array_equal(result.pareto_front[int(np.argmin(distance))].tokens, result.best_tokens)


def test_compaction_keeps_constraints_in_step_and_the_best_feasible_design():
    problem = Problem(2, (0.8,))
    runner = _runner(problem, 12, seed=3, T_max=16)
    result = _run(runner)
    assert result.n_evals == 13 * B > runner.T_max == 16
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
        config=_fast(verify_final=True),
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


def test_soft_slots_descend_the_penalty_and_the_discrete_one_does_not(monkeypatch):
    terms = PLDDTLoss() + 2.0 * Constraint(BinderTargetIPTM(), upper=-0.99)
    runner = _runner(
        ConfidentAdapter(terms, evaluation=ONE_SAMPLE), 8, length=None, soft_max_frac=0.4, use_gradients=True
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


def test_posterior_confidence_leader_and_voi_verification(monkeypatch):
    """_pick_leader rejects a low-confidence boundary fluke, and leader_evsi obeys Bayesian decision theory."""
    from mufold.design.bo.acquisition import leader_evsi

    runner = _runner(Problem(1, (0.4,)), n_steps=10, verify_final=True)
    seqs = np.array([[a] * L for a in range(10)], dtype=np.int32)
    seqs_pad = np.zeros((10, runner.L_pad), dtype=np.int32)
    seqs_pad[:, :L] = seqs
    # seq 0 has best loss (0.1) & raw feasible (0.38 <= 0.4), seq 1 has slightly worse loss (0.2) & safe (0.20 <= 0.4).
    ys = np.array([0.1, 0.2, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2], dtype=np.float64)
    raw = np.array([[0.38], [0.20], *([[0.50]] * 8)], dtype=np.float64)
    upper = np.full((10, 1), 0.40, dtype=np.float64)
    runner.tracker.record(
        seqs_pad, ys, start_idx=0, sigma_obs=0.0, iqr_y=1.0, enable_layer2=False, constraints=(raw, upper)
    )
    runner.constraint_gps = [object()]  # type: ignore[list-item]

    # Case 1: GP says seq 0 is a lucky fluke (p_feas = 0.25) while seq 1 is confident safe (p_feas = 0.95).
    def fake_p_feas(s_pad: np.ndarray) -> np.ndarray:
        return np.array([0.25 if int(row[0]) == 0 else (0.95 if int(row[0]) == 1 else 0.05) for row in s_pad])

    monkeypatch.setattr(runner, "_posterior_feasibility", fake_p_feas)
    judged = bo_optimizer._Judgement(
        feasible=np.array([True, True, *([False] * 8)]),
        violation=np.array([0.0, 0.0, *([0.1] * 8)]),
        merit=ys,
    )
    leader = runner._pick_leader(judged)
    assert int(leader[0]) == 1

    # Case 2: EVSI properties — exact 0 when noiseless, near-0 when already safe, positive near decision boundary,
    # and strictly shrinking as posterior variance shrinks with repeat evaluations.
    ev_noiseless = leader_evsi(
        0.8,
        0.6,
        con_mean=np.array([-0.02]),
        con_var=np.array([0.0]),
        con_noise_var=np.array([0.0]),
        con_upper=np.array([0.0]),
    )
    assert ev_noiseless == 0.0

    ev_safe = leader_evsi(
        0.8,
        0.6,
        con_mean=np.array([-1.5]),
        con_var=np.array([0.04]),
        con_noise_var=np.array([0.04]),
        con_upper=np.array([0.0]),
    )
    ev_boundary_n1 = leader_evsi(
        0.8,
        0.6,
        con_mean=np.array([-0.15]),
        con_var=np.array([0.04]),
        con_noise_var=np.array([0.04]),
        con_upper=np.array([0.0]),
    )
    ev_boundary_n3 = leader_evsi(
        0.8,
        0.6,
        con_mean=np.array([-0.15]),
        con_var=np.array([0.01]),
        con_noise_var=np.array([0.04]),
        con_upper=np.array([0.0]),
    )
    assert ev_safe < 1e-4
    assert ev_boundary_n1 > 0.01
    assert ev_boundary_n3 < ev_boundary_n1

    # Objective EVSI is strictly positive when noisy gap is small and vanishes when noise is zero.
    assert leader_evsi(0.8, 0.7, obj_gap=0.02, obj_post_var=0.01, obj_noise_var=0.01) > 0.01
    assert leader_evsi(0.8, 0.7, obj_gap=0.02, obj_post_var=0.0, obj_noise_var=0.0) == 0.0
