from typing import Any

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.recycling import RecyclingState, initial_carry, recycle

TOLERANCE: dict[str, Any] = {"rtol": 1e-6, "atol": 1e-6}


def problem(steps: int, with_xs: bool):
    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    w = jax.random.normal(k1, (6, 6)) * 0.4
    u = jax.random.normal(k2, (6,))
    xs = jax.random.normal(k3, (steps, 6)) if with_xs else None
    return w, u, xs


def split_loss(w, u, xs, steps, stop):
    def step(carry, x):
        return jnp.tanh(carry @ w + u + (0 if x is None else x))

    return recycle(step, jnp.zeros(6), steps, xs, stop_gradient=stop).sum()


def in_body_loss(w, u, xs, steps, stop):
    def body(carry, x):
        carry = jax.lax.stop_gradient(carry) if stop else carry
        return jnp.tanh(carry @ w + u + (0 if x is None else x)), None

    if steps <= 0:
        return jnp.zeros(6).sum()
    return jax.lax.scan(body, jnp.zeros(6), xs, length=steps)[0].sum()


@pytest.mark.parametrize("steps", [0, 1, 2, 3, 7])
@pytest.mark.parametrize("with_xs", [False, True])
@pytest.mark.parametrize("stop", [False, True])
def test_the_split_loop_has_the_value_and_gradient_of_the_in_body_stop(steps, with_xs, stop):
    w, u, xs = problem(steps, with_xs)
    got = jax.value_and_grad(split_loss, argnums=(0, 1))(w, u, xs, steps, stop)
    want = jax.value_and_grad(in_body_loss, argnums=(0, 1))(w, u, xs, steps, stop)
    np.testing.assert_allclose(got[0], want[0], **TOLERANCE)
    for g, h in zip(got[1], want[1], strict=True):
        np.testing.assert_allclose(g, h, **TOLERANCE)


def test_stopping_the_carry_changes_the_gradient_when_there_is_a_pass_to_stop():
    w, u, xs = problem(4, True)
    stopped = jax.grad(split_loss)(w, u, xs, 4, True)
    full = jax.grad(split_loss)(w, u, xs, 4, False)
    assert np.abs(np.asarray(stopped) - np.asarray(full)).max() > 1e-2
    w, u, xs = problem(1, True)
    np.testing.assert_array_equal(jax.grad(split_loss)(w, u, xs, 1, True), jax.grad(split_loss)(w, u, xs, 1, False))


def reverse_scans(jaxpr) -> int:
    count = 0
    for eqn in jaxpr.eqns:
        count += eqn.primitive.name == "scan" and bool(eqn.params["reverse"])
        for param in eqn.params.values():
            for sub in jax.tree.leaves(param, is_leaf=lambda x: isinstance(x, jax_core.Jaxpr | jax_core.ClosedJaxpr)):
                if isinstance(sub, jax_core.ClosedJaxpr):
                    count += reverse_scans(sub.jaxpr)
                elif isinstance(sub, jax_core.Jaxpr):
                    count += reverse_scans(sub)
    return count


def test_the_earlier_passes_leave_no_backward_loop():
    w, u, xs = problem(5, True)
    split = jax.make_jaxpr(jax.grad(split_loss), static_argnums=(3, 4))(w, u, xs, 5, True).jaxpr
    full = jax.make_jaxpr(jax.grad(split_loss), static_argnums=(3, 4))(w, u, xs, 5, False).jaxpr
    in_body = jax.make_jaxpr(jax.grad(in_body_loss), static_argnums=(3, 4))(w, u, xs, 5, True).jaxpr
    assert reverse_scans(split) == 0
    assert reverse_scans(full) == 1
    assert reverse_scans(in_body) == 1
    w1, u1, xs1 = problem(1, True)
    single = jax.make_jaxpr(jax.grad(split_loss), static_argnums=(3, 4))(w1, u1, xs1, 1, False).jaxpr
    assert not any(eqn.primitive.name == "scan" for eqn in single.eqns)


def test_per_pass_inputs_reach_the_right_pass():
    seen = []

    def step(carry, x):
        seen.append(x)
        return carry + x

    out = recycle(step, jnp.zeros(()), 4, jnp.arange(4.0), stop_gradient=True)
    assert float(out) == 0 + 1 + 2 + 3
    assert len(seen) == 2


def test_initial_carry_starts_from_zeros_or_a_checked_state():
    s_like, z_like = jnp.zeros((4, 3), jnp.bfloat16), jnp.zeros((4, 4, 2), jnp.bfloat16)
    s, z = initial_carry(None, s_like, z_like)
    assert (s.dtype, z.dtype) == (jnp.bfloat16, jnp.bfloat16)
    assert not np.any(np.asarray(s, np.float32))
    assert not np.any(np.asarray(z, np.float32))
    s, z = initial_carry(None, s_like, z_like, jnp.float32)
    assert (s.dtype, z.dtype) == (jnp.float32, jnp.float32)
    state = RecyclingState(jnp.ones((4, 3)), jnp.full((4, 4, 2), 2.0))
    s, z = initial_carry(state, s_like, z_like, jnp.float32)
    np.testing.assert_array_equal(s, 1)
    np.testing.assert_array_equal(z, 2)
    with pytest.raises(ValueError, match="initial_state has shapes"):
        initial_carry(RecyclingState(jnp.ones((5, 3)), jnp.ones((5, 5, 2))), s_like, z_like)
    with pytest.raises(ValueError, match="the initial_state has none"):
        initial_carry(RecyclingState(None, jnp.ones((4, 4, 2))), s_like, z_like)
