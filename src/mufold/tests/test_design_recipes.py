from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.design.recipes as recipes


def quadratic(x, *, key):
    target = jax.nn.one_hot(jnp.arange(x.shape[1]) % 20, 20)
    return ((x - target) ** 2).sum((-2, -1)), {}


def no_new_sequence_flags(soft, rows):
    seen = [{tokens.tobytes()} for tokens in soft.argmax(-1)]
    flags = []
    for p in rows:
        new = False
        for found, tokens in zip(seen, p.argmax(-1), strict=True):
            new |= tokens.tobytes() not in found
            found.add(tokens.tobytes())
        flags.append(new)
    return flags


def test_default_rounding_stop_only_affects_sharpening_and_returns_last_evaluation():
    initial = jnp.full((2, 3, 20), 0.05)
    seen = []
    kwargs: dict[str, Any] = {
        "key": jax.random.key(0),
        "soft_steps": 3,
        "sharpen_steps": 12,
    }
    result = recipes.optimize_then_sharpen(
        quadratic,
        initial,
        **kwargs,
        trajectory_fn=lambda phase, metrics, x: seen.append((phase, metrics, np.asarray(x))),
    )
    soft, sharp = ([row for row in seen if row[0] == phase] for phase in ("soft", "sharpen"))
    assert [row[1]["step"] for row in soft] == [0, 1, 2, 3]
    assert all("stopped_early" not in row[1] for row in soft)
    assert 5 <= len(sharp) < 13
    assert sharp[-1][1]["stopped_early"]
    assert all(not row[1]["stopped_early"] for row in sharp[:-1])
    np.testing.assert_array_equal(result.final, sharp[-1][2])
    np.testing.assert_array_equal(result.soft, sharp[0][2])
    flags = no_new_sequence_flags(np.asarray(result.soft), [row[2] for row in sharp])
    assert not any(flags[-5:])
    assert all(any(flags[i : i + 5]) for i in range(len(flags) - 5))
    for b in range(len(initial)):
        best = min(sharp, key=lambda row: float(row[1]["loss"][b]))
        np.testing.assert_array_equal(result.best[b], best[2][b])
    without_callback = recipes.optimize_then_sharpen(quadratic, initial, **kwargs)
    for actual, expected in zip(without_callback, result, strict=True):
        np.testing.assert_array_equal(actual, expected)

    fixed = []
    recipes.optimize_then_sharpen(
        quadratic,
        initial,
        **kwargs,
        sharpen_patience=None,
        trajectory_fn=lambda phase, metrics, x: fixed.append((phase, metrics)),
    )
    fixed_sharp = [metrics for phase, metrics in fixed if phase == "sharpen"]
    assert [m["step"] for m in fixed_sharp] == list(range(13))
    assert all("stopped_early" not in m for m in fixed_sharp)


def test_patience_resets_on_any_new_sequence_and_revisits_are_not_new(monkeypatch):
    def rounding(*tokens):
        return jax.nn.one_hot(jnp.array(tokens)[:, None], 20)

    soft = rounding(0, 0)
    states = [
        rounding(0, 0),
        rounding(0, 1),
        rounding(0, 1),
        rounding(0, 1),
        rounding(1, 1),
        rounding(0, 1),
        rounding(0, 1),
        rounding(1, 0),
    ]
    decisions = []
    phases = []

    def optimize(*, x, stop_fn=None, **kwargs):
        phases.append(stop_fn is not None)
        if stop_fn is None:
            return x, x
        for step, p in enumerate(states):
            decisions.append(stop_fn({"step": step}, p))
        return states[-1], states[-1]

    monkeypatch.setattr(recipes, "batched_simplex_APGM", optimize)
    recipes.optimize_then_sharpen(quadratic, soft, key=jax.random.key(0), sharpen_patience=3)
    assert phases == [False, True]
    assert decisions == [False, False, False, False, False, False, False, True]


def test_rounding_stop_keeps_step_cap_when_patience_outlasts_it():
    def constant(x, *, key):
        return jnp.zeros(x.shape[0]), {}

    seen = []
    initial = jnp.full((2, 3, 20), 0.05)
    result = recipes.optimize_then_sharpen(
        constant,
        initial,
        key=jax.random.key(0),
        soft_steps=0,
        sharpen_steps=3,
        sharpen_patience=5,
        trajectory_fn=lambda phase, metrics, x: seen.append((phase, metrics)),
    )
    sharp = [metrics for phase, metrics in seen if phase == "sharpen"]
    assert [m["step"] for m in sharp] == [0, 1, 2, 3]
    assert not any(m["stopped_early"] for m in sharp)
    np.testing.assert_allclose(result.final, initial, atol=1e-7)


def test_soft_checkpoint_stop_matches_fixed_schedule_and_keeps_sharpening():
    initial = jnp.full((2, 3, 20), 0.05)
    seen = []
    common: dict[str, Any] = {"key": jax.random.key(12), "sharpen_steps": 10}
    fixed = recipes.optimize_then_sharpen(quadratic, initial, soft_steps=3, **common)
    adaptive = recipes.optimize_then_sharpen(
        quadratic,
        initial,
        soft_steps=8,
        soft_stop_fn=lambda metrics, p: metrics["step"] == 3,
        trajectory_fn=lambda phase, metrics, p: seen.append((phase, metrics, np.asarray(p))),
        **common,
    )
    soft = [metrics for phase, metrics, _ in seen if phase == "soft"]
    assert [m["step"] for m in soft] == [0, 1, 2, 3]
    assert soft[-1]["stopped_early"]
    for actual, expected in zip(adaptive, fixed, strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-7)
    sharp = [row for row in seen if row[0] == "sharpen"]
    np.testing.assert_array_equal(sharp[0][2], adaptive.soft)
    assert sharp[-1][1]["stopped_early"]


def test_backtracking_stall_in_soft_phase_still_runs_sharpening():
    initial = jnp.zeros((1, 1, 20)).at[..., :2].set(0.5)
    target = initial.at[..., :2].set(jnp.array([0.4, 0.6]))

    def curved(p, *, key):
        return ((p - target) ** 2).sum((-2, -1)), {}

    seen = []
    result = recipes.optimize_then_sharpen(
        curved,
        initial,
        key=jax.random.key(0),
        soft_steps=4,
        soft_stepsize=10,
        sharpen_steps=3,
        sharpen_stepsize=0.1,
        scale=1.0,
        sharpen_patience=None,
        backtracking_steps=2,
        trajectory_fn=lambda phase, metrics, p: seen.append((phase, metrics, np.asarray(p))),
    )
    soft, sharp = ([row for row in seen if row[0] == phase] for phase in ("soft", "sharpen"))
    assert [m["step"] for _, m, _ in soft] == [0, 1]
    assert soft[-1][1]["backtracking_stalled"]
    assert soft[-1][1]["stopped_early"]
    np.testing.assert_array_equal(result.soft, initial)
    np.testing.assert_array_equal(sharp[0][2], result.soft)
    assert [m["step"] for _, m, _ in sharp] == [0, 1, 2, 3]
    assert not any(m["backtracking_stalled"] for _, m, _ in sharp)
    assert float(curved(result.final, key=None)[0][0]) < float(curved(result.soft, key=None)[0][0])


@pytest.mark.parametrize("patience", [0, -1])
def test_invalid_stopping_config_rejected_before_model_evaluation(patience):
    def forbidden(*args, **kwargs):
        pytest.fail("evaluated model with invalid stopping settings")

    with pytest.raises(ValueError, match="sharpen_patience"):
        recipes.optimize_then_sharpen(
            forbidden,
            jnp.full((1, 2, 20), 0.05),
            key=jax.random.key(0),
            sharpen_patience=patience,
        )


def test_new_sharpening_objective_has_separate_best_tracking():
    def prefer_a(p, *, key):
        return -p[..., 0].sum(-1), {"objective": jnp.zeros(p.shape[0])}

    def prefer_r(p, *, key):
        return 100 - p[..., 1].sum(-1), {"objective": jnp.ones(p.shape[0])}

    seen = []
    result = recipes.optimize_then_sharpen(
        prefer_a,
        jnp.full((1, 2, 20), 0.05),
        sharpen_loss=prefer_r,
        key=jax.random.key(0),
        soft_steps=4,
        soft_stepsize=0.2,
        sharpen_steps=5,
        sharpen_stepsize=0.4,
        sharpen_patience=None,
        trajectory_fn=lambda phase, m, p: seen.append((phase, m, np.asarray(p))),
    )
    soft, sharp = ([row for row in seen if row[0] == phase] for phase in ("soft", "sharpen"))
    assert all(float(m["aux"]["objective"][0]) == 0 for _, m, _ in soft)
    assert all(float(m["aux"]["objective"][0]) == 1 for _, m, _ in sharp)
    np.testing.assert_allclose(result.soft, sharp[0][2], atol=1e-7)
    assert float(result.best[0, :, 1].min()) > 0.9
    expected_best = min(sharp, key=lambda row: float(row[1]["loss"][0]))
    np.testing.assert_array_equal(result.best, expected_best[2])


def test_minimum_sharpening_steps_delay_the_rounding_stop():
    def constant(p, *, key):
        return jnp.zeros(p.shape[0]), {}

    seen = []
    recipes.optimize_then_sharpen(
        constant,
        jnp.full((1, 2, 20), 0.05),
        key=jax.random.key(0),
        soft_steps=0,
        sharpen_steps=12,
        sharpen_min_steps=6,
        sharpen_patience=3,
        trajectory_fn=lambda phase, m, p: seen.append((phase, m)),
    )
    sharp = [m for phase, m in seen if phase == "sharpen"]
    assert sharp[-1]["step"] == 8
    assert sharp[-1]["stopped_early"]


@pytest.mark.parametrize("minimum", [-1, 4])
def test_invalid_minimum_sharpening_steps(minimum):
    with pytest.raises(ValueError, match="sharpen_min_steps"):
        recipes.optimize_then_sharpen(
            quadratic,
            jnp.full((1, 2, 20), 0.05),
            key=jax.random.key(0),
            sharpen_steps=3,
            sharpen_min_steps=minimum,
        )
