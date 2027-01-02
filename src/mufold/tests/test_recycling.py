from typing import Any

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.design.evaluation import EvaluationOptions, GradientPolicy, StructureDesignLoss
from mufold.design.outputs import OutputCapabilities, OutputRequirements
from mufold.design.structure import OutputLoss, StructureOutput
from mufold.nn.recycling import (
    RecyclingState,
    initial_carry,
    recycle,
    split_recycling,
    stop_gradient_call,
)
from mufold.progress import ProgressObserver, track_progress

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


def test_stop_gradient_call_drops_ad_and_zeroes_tangents():
    seen: list[tuple[bool, bool, bool]] = []

    def stopped_fn(x: jax.Array, key: jax.Array, scale: float) -> jax.Array:
        seen.append((hpf_jax.is_differentiating(), hpf_jax.fp8_allowed()))
        noise = jax.random.normal(key, x.shape, dtype=x.dtype) * 0.01
        return jnp.tanh(x * scale) + noise

    def loss(x: jax.Array, key: jax.Array) -> jax.Array:
        stopped = stop_gradient_call(stopped_fn, x, key, 2.0)
        return (x * stopped).sum()

    x = jnp.linspace(-1.0, 1.0, 6)
    key = jax.random.key(7)
    val, grad = jax.value_and_grad(loss)(x, key)
    assert seen == [(False, True)]
    expected_stopped = stopped_fn(x, key, 2.0)
    np.testing.assert_allclose(val, (x * expected_stopped).sum(), **TOLERANCE)
    np.testing.assert_allclose(grad, expected_stopped, **TOLERANCE)

    # Explicit allow_fp8(False) is preserved inside stop_gradient_call.
    seen.clear()
    with hpf_jax.allow_fp8(False):
        jax.value_and_grad(loss)(x, key)
    assert seen == [(False, False)]

    # Composes cleanly with vmap(value_and_grad), value_and_grad(vmap), and jvp.
    xb = jnp.stack([x, x * 0.5])
    kb = jax.random.split(key, 2)
    vb, gb = jax.vmap(jax.value_and_grad(loss))(xb, kb)
    v2, g2 = jax.value_and_grad(lambda z: jax.vmap(loss)(z, kb).sum())(xb)
    np.testing.assert_allclose(vb.sum(), v2, **TOLERANCE)
    np.testing.assert_allclose(gb, g2, **TOLERANCE)
    p, t = jax.jvp(lambda z: loss(z, key), (x,), (jnp.ones_like(x),))
    np.testing.assert_allclose(p, val, **TOLERANCE)
    np.testing.assert_allclose(t, grad.sum(), **TOLERANCE)


def _split_passes_loss(w, u, xs, steps, stop, log=None):
    def _run(c0, xs_, n_steps, w_, u_):
        if log is not None:
            log.append((n_steps, hpf_jax.is_differentiating()))
        return recycle(lambda c, x: jnp.tanh(c @ w_ + u_ + (0 if x is None else x)), c0, n_steps, xs_)

    c_init = jnp.zeros(6)
    if stop and steps > 1 and hpf_jax.is_differentiating():
        head = None if xs is None else xs[:-1]
        tail = None if xs is None else xs[-1:]
        return split_recycling(
            lambda c, h, w_, u_: _run(c, h, steps - 1, w_, u_),
            lambda c: _run(c, tail, 1, w, u),
            steps,
            c_init,
            head,
            w,
            u,
        ).sum()
    return _run(c_init, xs, steps, w, u).sum()


@pytest.mark.parametrize("steps", [0, 1, 2, 4])
@pytest.mark.parametrize("with_xs", [False, True])
@pytest.mark.parametrize("stop", [False, True])
def test_split_recycling_matches_in_body_stop(steps, with_xs, stop):
    w, u, xs = problem(steps, with_xs)
    got = jax.value_and_grad(_split_passes_loss, argnums=(0, 1))(w, u, xs, steps, stop)
    want = jax.value_and_grad(in_body_loss, argnums=(0, 1))(w, u, xs, steps, stop)
    np.testing.assert_allclose(got[0], want[0], **TOLERANCE)
    for g, h in zip(got[1], want[1], strict=True):
        np.testing.assert_allclose(g, h, **TOLERANCE)


def test_split_recycling_isolates_early_passes_under_ad():
    w, u, xs = problem(4, True)

    log: list[tuple[int, bool]] = []
    jax.value_and_grad(lambda w_, u_: _split_passes_loss(w_, u_, xs, 4, True, log), argnums=(0, 1))(w, u)
    assert log == [(3, False), (1, True)]
    jaxpr = jax.make_jaxpr(jax.grad(lambda w_, u_: _split_passes_loss(w_, u_, xs, 4, True)))(w, u).jaxpr
    assert reverse_scans(jaxpr) == 0


def test_split_recycling_progress_indices_stay_continuous():
    w, u, xs = problem(4, True)
    seen: list[tuple[int | float, int]] = []

    class _Observer(ProgressObserver):
        def on_stage_step(self, stage: str, completed: int | float, total: int) -> None:
            if stage == "trunk":
                seen.append((completed, total))

    with track_progress(_Observer()):
        jax.value_and_grad(lambda w_, u_: _split_passes_loss(w_, u_, xs, 4, True), argnums=(0, 1))(w, u)
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_structure_design_loss_isolates_sampling_when_coordinate_gradients_false():
    seen: dict[str, list[bool]] = {"trunk": [], "sample": []}

    class _DummyOutputLoss(OutputLoss):
        needs_coord_grad: bool

        @property
        def requires_structure(self) -> bool:
            return True

        @property
        def requirements(self) -> OutputRequirements:
            return OutputRequirements(
                distogram=False,
                backbone=False,
                coordinates=True,
                plddt_token=True,
                coordinate_gradients=self.needs_coord_grad,
            )

        def __call__(self, sequence, output, *, key):
            del sequence, key
            assert output.plddt_token is not None
            assert output.structure_coordinates is not None
            return (output.plddt_token.sum() + 0.5 * output.structure_coordinates.sum()), {}

    class _DummyDesignLoss(StructureDesignLoss):
        output_loss: OutputLoss
        weight: jax.Array

        @property
        def design_length(self) -> int:
            return 3

        @property
        def capabilities(self) -> OutputCapabilities:
            return OutputCapabilities(
                OutputRequirements(distogram=False, backbone=False, coordinates=True, plddt_token=True)
            )

        def trunk(self, sequence: jax.Array, /, *, key: jax.Array) -> jax.Array:
            del key
            seen["trunk"].append(hpf_jax.is_differentiating())
            return sequence @ self.weight

        def sample(self, state: jax.Array, *, key: jax.Array) -> jax.Array:
            seen["sample"].append(hpf_jax.is_differentiating())
            return jnp.broadcast_to(state[None, :, :3], (1, 3, 3)) + jax.random.normal(key, (1, 3, 3)) * 0.01

        def output(
            self, state: jax.Array, coordinates: jax.Array | None, *, requirements: OutputRequirements
        ) -> StructureOutput:
            del requirements
            assert coordinates is not None
            return StructureOutput(
                distogram_logits=None,
                distogram_bins=None,
                full_sequence=jnp.zeros((3, 20)),
                residue_idx=jnp.arange(3, dtype=jnp.int32),
                asym_id=jnp.zeros((3,), dtype=jnp.int32),
                token_mask=jnp.ones((3,), dtype=jnp.float32),
                binder_rows=jnp.arange(3, dtype=jnp.int32),
                target_rows=jnp.zeros((0,), dtype=jnp.int32),
                structure_coordinates=coordinates,
                structure_mask=jnp.ones((3,), dtype=jnp.float32),
                plddt_token=(state * (coordinates.mean(axis=-1, keepdims=True) + 1.0)).mean(axis=-1),
            )

    w = jax.random.normal(jax.random.key(0), (20, 4))
    seq = jax.nn.softmax(jax.random.normal(jax.random.key(1), (3, 20)), axis=-1)
    key = jax.random.key(2)

    loss_stopped = _DummyDesignLoss(
        evaluation=EvaluationOptions(num_samples=1, batch_size=1),
        gradients=GradientPolicy(coordinate_gradients=False),
        output_loss=_DummyOutputLoss(needs_coord_grad=False),
        weight=w,
    )
    (_, _), g_stopped = jax.value_and_grad(lambda p: loss_stopped.evaluate_one(p, key=key), has_aux=True)(seq)
    assert seen == {"trunk": [True], "sample": [False]}
    assert float(jnp.linalg.norm(g_stopped)) > 0

    seen["trunk"].clear()
    seen["sample"].clear()
    loss_live = _DummyDesignLoss(
        evaluation=EvaluationOptions(num_samples=1, batch_size=1),
        gradients=GradientPolicy(coordinate_gradients=True),
        output_loss=_DummyOutputLoss(needs_coord_grad=True),
        weight=w,
    )
    (_, _), g_live = jax.value_and_grad(lambda p: loss_live.evaluate_one(p, key=key), has_aux=True)(seq)
    assert seen == {"trunk": [True], "sample": [True]}
    assert np.abs(np.asarray(g_live) - np.asarray(g_stopped)).max() > 1e-2
