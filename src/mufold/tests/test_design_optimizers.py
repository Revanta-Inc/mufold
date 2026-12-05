from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.design.optimizers as optimizers
from mufold.design import (
    batch_value_and_grad,
    batched_simplex_APGM,
    evaluation_keys,
    simplex_APGM,
)
from mufold.design.optimizers import projection_simplex


def quadratic(x, *, key):
    target = jax.nn.one_hot(jnp.arange(x.shape[1]) % 20, 20)
    values = ((x - target) ** 2).sum(axis=(-2, -1))
    return values, {"squared_error": values}


def test_batch_gradient_has_no_batch_scaling_or_cross_talk():
    x = jax.random.uniform(jax.random.key(1), (3, 4, 20))
    (v, _), g = batch_value_and_grad(quadratic, x, jax.random.split(jax.random.key(2), 3))
    for i in range(3):
        (vi, _), gi = batch_value_and_grad(quadratic, x[i : i + 1], jax.random.split(jax.random.key(2), 1))
        np.testing.assert_allclose(g[i], gi[0])
        np.testing.assert_allclose(v[i], vi[0])


def test_optimization_and_single_wrapper_and_best_are_evaluated():
    x = jnp.full((2, 4, 20), 0.05)
    seen = []

    def record(metrics, p):
        seen.append((np.asarray(metrics["loss"]), np.asarray(p)))

    kwargs: dict[str, Any] = {
        "loss_function": quadratic,
        "n_steps": 8,
        "stepsize": 0.3,
        "momentum": 0.3,
        "key": jax.random.key(3),
    }
    final, best, _ = batched_simplex_APGM(x=x, trajectory_fn=record, **kwargs)
    single, single_best = simplex_APGM(x=x[0], **kwargs)
    np.testing.assert_allclose(final[0], single)
    np.testing.assert_allclose(best[0], single_best)
    for i in range(2):
        winner = min(seen, key=lambda p: p[0][i])
        np.testing.assert_allclose(best[i], winner[1][i])
    np.testing.assert_allclose(final.sum(-1), 1, atol=1e-6)
    assert float(quadratic(best, key=None)[0].max()) < 1e-4


def test_projection_and_nonfinite():
    x = jax.random.normal(jax.random.key(0), (2, 4, 20))
    p = projection_simplex(x)
    assert bool((p >= 0).all())
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)

    def invalid(x, *, key):
        return x.sum((-2, -1)) * jnp.nan, {}

    with pytest.raises(FloatingPointError):
        batched_simplex_APGM(loss_function=invalid, x=p, n_steps=1, stepsize=0.1, key=jax.random.key(0))


def test_loss_composition_differentiates_once_with_correct_weights():
    from mufold.design.losses import BatchLoss

    class Quadratic(BatchLoss):
        def __call__(self, x, *, key):
            return quadratic(x, key=key)

    x = jnp.full((2, 4, 20), 0.05)
    keys = jax.random.split(jax.random.key(0), 2)
    term = Quadratic()
    (v, _), g = batch_value_and_grad(term, x, keys)
    (combined, aux), cg = batch_value_and_grad(2.0 * term - 0.5 * term, x, keys)
    np.testing.assert_allclose(combined, 1.5 * v)
    np.testing.assert_allclose(cg, 1.5 * g)
    assert len(aux) == 2


def test_a_sweep_of_loss_weights_shares_one_program():
    from mufold.design.losses import BatchLoss

    traces = []

    class Quadratic(BatchLoss):
        def __call__(self, x, *, key):
            traces.append(1)
            return quadratic(x, key=key)

    x = jnp.full((2, 4, 20), 0.05)
    keys = jax.random.split(jax.random.key(0), 2)
    values = [batch_value_and_grad(Quadratic() + weight * Quadratic(), x, keys)[0][0] for weight in (0.1, 0.2, 0.5)]
    assert len(traces) == 2
    np.testing.assert_allclose(values[2] / values[0], 1.5 / 1.1, rtol=1e-5)
    with pytest.raises(ValueError, match="scalar"):
        Quadratic().__rmul__(jnp.ones(2))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("n_steps", [3, 20])
def test_early_stop_returns_and_records_evaluated_point_with_momentum(n_steps):
    x = jnp.full((2, 4, 20), 0.05)
    seen = []
    final, best, history = batched_simplex_APGM(
        loss_function=quadratic,
        x=x,
        n_steps=n_steps,
        stepsize=0.1,
        momentum=0.4,
        key=jax.random.key(3),
        stop_fn=lambda metrics, p: metrics["step"] == 3,
        trajectory_fn=lambda metrics, p: seen.append((metrics, np.asarray(p))),
    )
    assert len(history) == len(seen) == 4
    assert [m["stopped_early"] for m, _ in seen] == [False, False, False, n_steps > 3]
    np.testing.assert_array_equal(final, seen[-1][1])
    assert not np.allclose(final, seen[-2][1])
    for b in range(len(x)):
        winner = min(seen, key=lambda item: float(item[0]["loss"][b]))
        np.testing.assert_array_equal(best[b], winner[1][b])
    np.testing.assert_allclose(final.sum(-1), 1, atol=1e-6)


def test_early_stop_cannot_hide_nonfinite_values():
    def invalid(x, *, key):
        return x.sum((-2, -1)) * jnp.nan, {}

    with pytest.raises(FloatingPointError):
        batched_simplex_APGM(
            loss_function=invalid,
            x=jnp.full((1, 2, 20), 0.05),
            n_steps=1,
            stepsize=0.1,
            key=jax.random.key(0),
            stop_fn=lambda *args: pytest.fail("checked stop before finiteness"),
        )


def entropy(p):
    return float(-(p * jnp.log(jnp.maximum(p, 1e-30))).sum(-1).mean())


def test_logspace_step_is_the_exponentiated_gradient_update():
    p = jax.nn.softmax(jax.random.normal(jax.random.key(0), (2, 4, 20)), -1)
    c = jax.random.normal(jax.random.key(1), (4, 20))

    def linear(x, *, key):
        values = (x * c).sum(axis=(-2, -1))
        return values, {}

    stepsize, scale = 0.3, 1.3
    final, best = batched_simplex_APGM(
        loss_function=linear,
        x=p,
        n_steps=1,
        stepsize=stepsize,
        scale=scale,
        max_gradient_norm=1e6,
        logspace=True,
        key=jax.random.key(2),
    )
    centered = c - c.mean(-1, keepdims=True)
    expected = jax.nn.softmax(scale * (jnp.log(p + 1e-5) - stepsize * centered), axis=-1)
    np.testing.assert_allclose(final, expected, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(best.sum(-1), 1, atol=1e-6)


def test_logspace_optimizes_with_probability_inputs_and_outputs():
    x = jnp.full((2, 4, 20), 0.05)
    seen = []
    final, best, _ = batched_simplex_APGM(
        loss_function=quadratic,
        x=x,
        n_steps=40,
        stepsize=1.0,
        momentum=0.3,
        logspace=True,
        key=jax.random.key(3),
        trajectory_fn=lambda metrics, p: seen.append((np.asarray(metrics["loss"]), np.asarray(p))),
    )
    for design in (final, best):
        assert bool((design >= 0).all())
        np.testing.assert_allclose(design.sum(-1), 1, atol=1e-6)
    initial = quadratic(x, key=None)[0]
    assert bool((quadratic(best, key=None)[0] < 0.2 * initial).all())
    for i in range(2):
        winner = min(seen, key=lambda item: item[0][i])
        np.testing.assert_allclose(best[i], winner[1][i])


def test_logspace_scale_above_one_sharpens():
    kwargs: dict[str, Any] = {
        "loss_function": quadratic,
        "x": jnp.full((1, 4, 20), 0.05),
        "n_steps": 10,
        "stepsize": 0.3,
    }
    plain, _ = batched_simplex_APGM(logspace=True, scale=1.0, key=jax.random.key(0), **kwargs)
    sharp, _ = batched_simplex_APGM(logspace=True, scale=1.2, key=jax.random.key(0), **kwargs)
    assert entropy(sharp) < entropy(plain)


def test_logspace_entries_at_zero_can_recover():
    x = jnp.zeros((1, 4, 20)).at[..., 0].set(1.0)
    final, _ = batched_simplex_APGM(
        loss_function=quadratic, x=x, n_steps=30, stepsize=1.0, logspace=True, key=jax.random.key(0)
    )
    for position in (1, 2, 3):
        assert float(final[0, position, position]) > 0.5


def test_logspace_early_stop_and_single_wrapper():
    x = jnp.full((2, 4, 20), 0.05)
    seen = []
    kwargs: dict[str, Any] = {
        "loss_function": quadratic,
        "stepsize": 0.5,
        "momentum": 0.4,
        "logspace": True,
        "key": jax.random.key(3),
    }
    final, _, history = batched_simplex_APGM(
        x=x,
        n_steps=20,
        stop_fn=lambda metrics, p: metrics["step"] == 3,
        trajectory_fn=lambda metrics, p: seen.append((metrics, np.asarray(p))),
        **kwargs,
    )
    assert len(history) == len(seen) == 4
    assert [m["stopped_early"] for m, _ in seen] == [False, False, False, True]
    np.testing.assert_array_equal(final, seen[-1][1])
    for _, p in seen:
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
    single, single_best = simplex_APGM(x=x[0], n_steps=8, **kwargs)
    batched, batched_best = batched_simplex_APGM(x=x, n_steps=8, **kwargs)
    np.testing.assert_allclose(batched[0], single)
    np.testing.assert_allclose(batched_best[0], single_best)


@pytest.mark.parametrize("logspace", [False, True])
def test_backtracking_accepts_each_design_independently_and_preserves_metrics(logspace):
    x = jnp.zeros((2, 2, 20)).at[:, 0, :2].set(0.5).at[:, 1, 6].set(1)
    target = x.at[0, 0, :2].set(jnp.array([0.45, 0.55])).at[1, 0, :2].set(jnp.array([0.2, 0.8]))

    def curved(p, *, key):
        values = ((p - target) ** 2).sum((-2, -1)) * jnp.array([10.0, 1.0])
        return values, {"coordinates": p, "value": values}

    seen = []
    final, best, _ = batched_simplex_APGM(
        loss_function=curved,
        x=x,
        n_steps=3,
        stepsize=2,
        scale=1.1,
        key=jax.random.key(0),
        max_gradient_norm=100,
        logspace=logspace,
        fixed_mask=jnp.array([False, True]),
        backtracking_steps=12,
        trajectory_fn=lambda m, p: seen.append((m, np.asarray(p))),
    )
    assert seen[1][0]["backtracking_fraction"][0] < seen[1][0]["backtracking_fraction"][1]
    for m, p in seen:
        np.testing.assert_array_equal(p[:, 1], x[:, 1])
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
        np.testing.assert_array_equal(m["aux"]["coordinates"], p)
        np.testing.assert_allclose(m["loss"], curved(p, key=None)[0], rtol=1e-5, atol=1e-7)
    assert np.all(np.diff([m["loss"] for m, _ in seen], axis=0) <= 0)
    np.testing.assert_array_equal(final, best)
    np.testing.assert_array_equal(final, seen[-1][1])


@pytest.mark.parametrize("n_steps", [1, 4])
def test_backtracking_exhaustion_stops_and_retains_exact_evaluated_input(n_steps):
    x = jax.nn.one_hot(jnp.zeros((1, 2), jnp.int32), 20)

    def centered(p, *, key):
        return ((p - x) ** 2).sum((-2, -1)), {"point": p}

    seen = []
    final, best, _ = batched_simplex_APGM(
        loss_function=centered,
        x=x,
        n_steps=n_steps,
        stepsize=1,
        key=jax.random.key(0),
        backtracking_steps=3,
        trajectory_fn=lambda m, p: seen.append((m, p)),
    )
    assert len(seen) == 2
    assert not seen[0][0]["backtracking_stalled"]
    assert seen[-1][0]["backtracking_stalled"]
    assert seen[-1][0]["stopped_early"] == (n_steps > 1)
    assert seen[-1][0]["backtracking_fraction"][0] == 0
    assert seen[-1][0]["backtracking_trials"][0] == 3
    np.testing.assert_array_equal(final, seen[0][1])
    np.testing.assert_array_equal(best, seen[0][1])


@pytest.mark.parametrize("backtracking_steps", [0, 2])
def test_every_step_passes_new_keys_and_trials_share_their_steps(monkeypatch, backtracking_steps):
    passed = []
    real = optimizers.batch_value_and_grad

    def evaluate(loss, x, keys):
        passed.append(np.asarray(jax.random.key_data(keys)))
        return real(loss, x, keys)

    monkeypatch.setattr(optimizers, "batch_value_and_grad", evaluate)
    key = jax.random.key(3)
    batched_simplex_APGM(
        loss_function=quadratic,
        x=jnp.full((2, 3, 20), 0.05),
        n_steps=3,
        stepsize=0.1,
        key=key,
        backtracking_steps=backtracking_steps,
    )
    runs = [k for i, k in enumerate(passed) if i == 0 or not np.array_equal(k, passed[i - 1])]
    expected = [np.asarray(jax.random.key_data(evaluation_keys(key, 2, step))) for step in range(4)]
    np.testing.assert_array_equal(np.stack(runs), np.stack(expected))
    assert len(passed) == (4 if backtracking_steps == 0 else 7)
    assert len({k.tobytes() for k in expected}) == 4


def test_a_design_does_not_fit_one_random_draw():
    def drawn(p, *, key):
        target = jax.vmap(lambda k: jax.nn.one_hot(jax.random.randint(k, p.shape[1:2], 0, 20), 20))(key)
        return ((p - target) ** 2).sum((-2, -1)), {}

    key = jax.random.key(0)
    first = evaluation_keys(key, 2, 0)
    kwargs: dict[str, Any] = {"x": jnp.full((2, 6, 20), 0.05), "n_steps": 40, "stepsize": 0.1, "key": key}
    final, _ = batched_simplex_APGM(loss_function=drawn, **kwargs)
    held, _ = batched_simplex_APGM(loss_function=lambda p, *, key: drawn(p, key=first), **kwargs)
    assert float(drawn(held, key=first)[0].max()) < 0.1
    assert float(drawn(final, key=first)[0].min()) > 3.0


def test_backtracking_stalled_design_does_not_stop_improving_batch_members():
    target = jax.nn.one_hot(jnp.arange(2) % 20, 20)
    x = jnp.full((2, 2, 20), 0.05).at[0].set(target)
    seen = []
    final, best, _ = batched_simplex_APGM(
        loss_function=quadratic,
        x=x,
        n_steps=4,
        stepsize=0.1,
        key=jax.random.key(0),
        backtracking_steps=3,
        trajectory_fn=lambda m, p: seen.append(m),
    )
    assert [m["step"] for m in seen] == list(range(5))
    assert not any(m["backtracking_stalled"] or m["stopped_early"] for m in seen)
    assert all(m["backtracking_fraction"][0] == 0 for m in seen[1:])
    assert all(m["backtracking_trials"][0] == 3 for m in seen[1:])
    assert np.all(np.diff([float(m["loss"][1]) for m in seen]) < 0)
    np.testing.assert_array_equal(final[0], x[0])
    np.testing.assert_array_equal(final, best)


def test_backtracking_rejects_invalid_options_and_nonfinite_trial():
    kwargs: dict[str, Any] = {"x": jnp.full((1, 2, 20), 0.05), "n_steps": 1, "stepsize": 1, "key": jax.random.key(0)}
    for steps in (-1, True, 1.5):
        with pytest.raises(ValueError, match="backtracking_steps"):
            batched_simplex_APGM(loss_function=quadratic, backtracking_steps=steps, **kwargs)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="momentum"):
        batched_simplex_APGM(loss_function=quadratic, backtracking_steps=2, momentum=0.1, **kwargs)

    def invalid_trial(p, *, key):
        value = -p[:, 0, 0]
        return jnp.where(p[:, 0, 0] > 0.1, jnp.nan, value), {}

    with pytest.raises(FloatingPointError, match="backtracking"):
        batched_simplex_APGM(loss_function=invalid_trial, backtracking_steps=2, **kwargs)


CYS = 4
FORBID_CYS = jnp.zeros(20, dtype=bool).at[CYS].set(True)


def test_masked_projection_is_exact_and_matches_the_allowed_subspace():
    x = jax.random.normal(jax.random.key(0), (3, 5, 20)) + 2 * jax.nn.one_hot(CYS, 20)
    mask = FORBID_CYS.at[7].set(True)
    p = projection_simplex(x, mask)
    assert bool((p[..., np.asarray(mask)] == 0).all())
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
    allowed = np.flatnonzero(~np.asarray(mask))
    np.testing.assert_allclose(p[..., allowed], projection_simplex(x[..., allowed]), atol=1e-6)
    np.testing.assert_array_equal(projection_simplex(x, jnp.zeros(20, dtype=bool)), projection_simplex(x))


@pytest.mark.parametrize("logspace", [False, True])
@pytest.mark.parametrize("backtracking_steps", [0, 3])
def test_letter_mask_are_exactly_zero_in_every_iterate(logspace, backtracking_steps):
    def toward_cys(p, *, key):
        values = ((p - jax.nn.one_hot(CYS, 20)) ** 2).sum((-2, -1))
        return values, {"point": p}

    x = jnp.full((2, 4, 20), 0.05).at[:, 0].set(jax.nn.one_hot(CYS, 20))
    seen = []
    final, best, _ = batched_simplex_APGM(
        loss_function=toward_cys,
        x=x,
        n_steps=6,
        stepsize=0.5,
        scale=1.1,
        key=jax.random.key(0),
        logspace=logspace,
        backtracking_steps=backtracking_steps,
        letter_mask=FORBID_CYS,
        trajectory_fn=lambda m, p: seen.append((m, np.asarray(p))),
    )
    for m, p in seen:
        assert (p[..., CYS] == 0).all()
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
        np.testing.assert_array_equal(m["aux"]["point"][..., CYS], 0)
    for result in (final, best):
        assert (np.asarray(result)[..., CYS] == 0).all()
    assert seen[0][1][:, 0].argmax(-1).tolist() != [CYS, CYS]


def test_letter_mask_with_momentum_and_fixed_rows_and_gradient_norm():
    x = jnp.full((1, 3, 20), 0.05).at[0, 1].set(jax.nn.one_hot(2, 20))

    def run(mask):
        seen = []
        batched_simplex_APGM(
            loss_function=quadratic,
            x=x,
            n_steps=4,
            stepsize=0.3,
            momentum=0.3,
            key=jax.random.key(0),
            fixed_mask=jnp.array([False, True, False]),
            letter_mask=mask,
            trajectory_fn=lambda m, p: seen.append((np.asarray(m["grad_norm"]), np.asarray(p))),
        )
        return seen

    masked = run(FORBID_CYS)
    for _, p in masked:
        assert (p[..., CYS] == 0).all()
        np.testing.assert_array_equal(p[:, 1], np.asarray(x)[:, 1])
    assert not np.allclose(masked[0][0], run(None)[0][0])


def test_letter_mask_pass_through_optimize_then_sharpen_and_validation():
    from mufold.design import optimize_then_sharpen

    x = jnp.full((2, 4, 20), 0.05)

    def toward_cys(p, *, key):
        return ((p - jax.nn.one_hot(CYS, 20)) ** 2).sum((-2, -1)), {}

    for logspace in (False, True):
        result = optimize_then_sharpen(
            toward_cys,
            x,
            key=jax.random.key(0),
            soft_steps=4,
            sharpen_steps=4,
            logspace=logspace,
            letter_mask=FORBID_CYS,
        )
        for p in result:
            assert (np.asarray(p)[..., CYS] == 0).all()
    kwargs: dict[str, Any] = {"loss_function": quadratic, "n_steps": 1, "stepsize": 1, "key": jax.random.key(0)}
    for bad in (jnp.zeros(19, dtype=bool), jnp.zeros(20), jnp.ones(20, dtype=bool)):
        with pytest.raises(ValueError, match="letter_mask"):
            batched_simplex_APGM(x=x, letter_mask=bad, **kwargs)
    held = jnp.zeros((1, 2, 20)).at[0, 0, CYS].set(1).at[0, 1, 0].set(1)
    with pytest.raises(ValueError, match="forbidden letter"):
        batched_simplex_APGM(x=held, fixed_mask=jnp.array([True, False]), letter_mask=FORBID_CYS, **kwargs)
    nearly_one_hot = jnp.zeros((1, 2, 20)).at[0, 0, 0].set(1.0).at[0, 0, 1].set(3e-7).at[0, 1, 0].set(1.0)
    with pytest.raises(ValueError, match="one-hot"):
        batched_simplex_APGM(x=nearly_one_hot, fixed_mask=jnp.array([True, False]), **kwargs)


def test_async_headless_nonfinite_raises_at_any_step():
    x, root = jnp.full((1, 2, 20), 0.05), jax.random.key(0)
    for n_steps, bad_step in ((0, 0), (2, 0), (2, 1), (2, 2)):
        bad_key = jax.random.key_data(evaluation_keys(root, 1, bad_step))

        def bad_loss(p, *, key, target=bad_key):
            hit = jnp.all(jax.random.key_data(key) == target)
            return jnp.where(hit, jnp.nan, (p**2).sum((-2, -1))), {}

        with pytest.raises(FloatingPointError):
            batched_simplex_APGM(loss_function=bad_loss, x=x, n_steps=n_steps, stepsize=0.1, key=root)


def _linear(scale):
    weights = jax.random.normal(jax.random.key(7), (4, 20))

    def loss(x, *, key):
        return scale * (x * weights).sum((-2, -1)), {}

    return loss


def _moved(scale, **kwargs):
    x = jnp.full((2, 4, 20), 0.05)
    after, _ = batched_simplex_APGM(
        loss_function=_linear(scale),
        x=x,
        n_steps=1,
        stepsize=0.01,
        key=jax.random.key(0),
        max_gradient_norm=1.0,
        **kwargs,
    )
    return np.asarray(jnp.linalg.norm((after - x).reshape(2, -1), axis=-1))


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_a_normalized_gradient_moves_the_same_distance_whatever_its_size(scale):
    np.testing.assert_allclose(_moved(scale, normalize_gradient=True), 0.01, rtol=1e-4)


def test_clipping_only_limits_a_large_gradient():
    np.testing.assert_allclose(_moved(1e3), 0.01, rtol=1e-4)
    assert _moved(1e-3).max() < 1e-4
