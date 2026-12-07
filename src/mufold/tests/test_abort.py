import threading
import time
from typing import Any

import equinox as eqx
import httpx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from equinox.nn import Linear

import mufold.msa_server as msa_server
from mufold.design import PairContacts
from mufold.distributions import DistanceDistribution
from mufold.nn.recycling import RecyclingState, recycle
from mufold.nn.scan import scan_blocks
from mufold.nn.stages import StageCache, staged_executables
from mufold.progress import (
    AbortController,
    Aborted,
    AbortSignal,
    ProgressObserver,
    active_progress,
    active_signal,
    check_aborted,
    emit_trunk_block,
    run_stage,
    stage_scope,
    step_callbacks_enabled,
    track_progress,
)
from mufold.sampling import StepDraws, edm_schedule, integrate, karras_schedule
from mufold.steering import SteeringConfig, TrunkState, steer


def test_abort_controller_and_signal_basics() -> None:
    controller = AbortController()
    signal = controller.signal

    assert not signal.aborted
    assert signal.reason is None
    signal.raise_if_aborted()
    assert not signal.wait(0.0)

    seen: list[Any] = []
    removed: list[Any] = []
    signal.on_abort(seen.append)
    unsub = signal.on_abort(removed.append)
    unsub()
    unsub()  # idempotent unsubscribe

    controller.abort("stop now")
    assert signal.aborted
    assert signal.reason == "stop now"
    assert signal.wait(0.0)
    assert seen == ["stop now"]
    assert removed == []

    # Idempotent: subsequent abort calls are ignored.
    controller.abort("ignored")
    assert signal.reason == "stop now"
    assert seen == ["stop now"]

    with pytest.raises(Aborted) as exc_info:
        signal.raise_if_aborted()
    assert exc_info.value.reason == "stop now"
    assert str(exc_info.value) == "stop now"

    # Listener attached after abort fires immediately.
    late: list[Any] = []
    signal.on_abort(late.append)
    assert late == ["stop now"]

    # Default reason=None formats cleanly.
    c2 = AbortController()
    c2.abort()
    with pytest.raises(Aborted) as exc_info2:
        c2.signal.raise_if_aborted()
    assert exc_info2.value.reason is None
    assert str(exc_info2.value) == "aborted"


def test_abort_signal_timeout_and_any() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        AbortSignal.timeout(-0.1)
    with pytest.raises(ValueError, match="nonnegative"):
        AbortSignal.timeout(float("nan"))

    immediate = AbortSignal.timeout(0)
    assert immediate.aborted
    assert isinstance(immediate.reason, TimeoutError)

    never = AbortSignal.timeout(float("inf"))
    assert not never.aborted

    timed = AbortSignal.timeout(0.05)
    assert timed.wait(1.0)
    assert timed.aborted
    assert isinstance(timed.reason, TimeoutError)

    c1, c2 = AbortController(), AbortController()
    combined = AbortSignal.any(c1.signal, c2.signal)
    assert not combined.aborted
    c2.abort("second")
    assert combined.aborted
    assert combined.reason == "second"
    # Listener on c1 was cleaned up when c2 triggered.
    assert c1.signal._listeners == []

    # Pre-aborted input resolves immediately without leaking listeners.
    c3 = AbortController()
    combined2 = AbortSignal.any(c2.signal, c3.signal)
    assert combined2.aborted
    assert combined2.reason == "second"
    assert c3.signal._listeners == []


def test_track_progress_signal_nesting_and_cleanup() -> None:
    outer = AbortController()
    inner = AbortController()
    obs = ProgressObserver()

    assert active_signal() is None
    assert not step_callbacks_enabled()

    with track_progress(signal=outer.signal):
        assert active_progress() is None
        assert active_signal() is outer.signal
        assert step_callbacks_enabled()

        with track_progress(obs):
            assert active_progress() is obs
            assert active_signal() is outer.signal

            with track_progress(signal=inner.signal):
                assert active_progress() is obs
                composed = active_signal()
                assert composed is not None
                assert not composed.aborted
                inner.abort("inner")
                assert composed.aborted
                assert composed.reason == "inner"
                assert not outer.signal.aborted

            # Exiting inner composed scope removes composed listener from outer.
            assert outer.signal._listeners == []
            assert active_signal() is outer.signal

        with track_progress(None):
            assert active_progress() is None
            assert active_signal() is outer.signal

    assert active_signal() is None
    assert not step_callbacks_enabled()

    # stage_scope honors abort checks even without an observer.
    c = AbortController()
    with track_progress(signal=c.signal), stage_scope("confidence", total=3) as step:
        step(1)
        c.abort("mid-confidence")
        with pytest.raises(Aborted) as exc_info:
            step(2)
        assert exc_info.value.reason == "mid-confidence"


@pytest.mark.parametrize("use_mlx", [False, True])
def test_mid_trunk_and_mid_diffusion_abort(monkeypatch: pytest.MonkeyPatch, use_mlx: bool) -> None:
    from mufold.nn.kernels import mlx_available

    if not use_mlx:
        monkeypatch.setenv("HIGHPAIRFORMER_MLX", "0")
    elif not mlx_available():
        pytest.skip("requires Apple Silicon MLX backend")

    class Toy(eqx.Module):
        layers: list[Linear]

    model = Toy([Linear(3, 3, key=k) for k in jax.random.split(jax.random.key(0), 4)])
    cache = StageCache()
    x = jnp.ones((3,), jnp.float32)

    def bind(static: Any, _statics: Any):
        def trunk(params: Any, inp: jax.Array) -> jax.Array:
            m = eqx.combine(params, static)
            return recycle(
                lambda c, _: scan_blocks(
                    m.layers,
                    c,
                    lambda layer, y: layer(y),
                    on_step=lambda idx, y: emit_trunk_block(idx, len(m.layers), y),
                ),
                inp,
                3,
                stop_gradient=True,
            )

        def diffusion(_params: Any, inp: jax.Array) -> jax.Array:
            sched = edm_schedule(karras_schedule(6))
            draws = StepDraws(
                jnp.zeros((6, 3), jnp.float32),
                jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (6, 3, 3)),
                jnp.zeros((6, 3), jnp.float32),
            )
            (coords, _), _ = integrate(
                lambda noisy, _level: noisy,
                inp,
                sched,
                draws,
                augment=lambda c, s, _: (c, s),
            )
            return coords

        return trunk, diffusion

    def plan(params: Any, arrays: tuple[jax.Array, ...]):
        (inp,) = arrays
        return (lambda _outs: (params, inp), lambda outs: (params, outs[0]))

    params = eqx.filter(model, eqx.is_array)

    # 1. Abort mid-trunk via AbortController inside on_stage_step (stops scan before completion).
    controller = AbortController()
    seen_trunk: list[int | float] = []

    class AbortAfterTwoBlocks(ProgressObserver):
        def on_stage_step(self, stage: str, completed: int | float, total: int) -> None:
            if stage == "trunk":
                seen_trunk.append(completed)
                if len(seen_trunk) >= 2:
                    controller.abort("stop mid-trunk")

    with track_progress(AbortAfterTwoBlocks(), signal=controller.signal):
        trunk_fn, diff_fn = staged_executables(cache, model, (x,), {}, bind=bind, options=(None, None), plan=plan)
        assert len(cache) == 1
        with pytest.raises(Aborted) as exc_info:
            run_stage("trunk", trunk_fn, params, x, total=3, unit="passes")
        assert exc_info.value.reason == "stop mid-trunk"

    # 3 passes x 4 blocks + 3 pass ticks = 15 callbacks if completed; must stop early.
    assert 2 <= len(seen_trunk) < 12

    # 2. Signal-only track_progress reuses the exact same compiled cache entry (zero recompiles)
    #    and recovers cleanly for subsequent non-aborted runs.
    fresh = AbortController()
    with track_progress(signal=fresh.signal):
        trunk_fn2, diff_fn2 = staged_executables(cache, model, (x,), {}, bind=bind, options=(None, None), plan=plan)
        assert len(cache) == 1
        out = run_stage("trunk", trunk_fn2, params, x, total=3, unit="passes")
        coords = run_stage("diffusion", diff_fn2, params, out, total=6, unit="steps")
        assert coords.shape == (3,)

    # 3. Pre-aborted signal prevents compilation and stage execution immediately.
    pre = AbortController()
    pre.abort("already canceled")
    with track_progress(signal=pre.signal):
        with pytest.raises(Aborted) as exc_info:
            staged_executables(cache, model, (x,), {}, bind=bind, options=(None, None), plan=plan)
        assert exc_info.value.reason == "already canceled"

    # 4. Observer-raised Aborted without an AbortSignal still unwraps cleanly on XLA and MLX,
    #    and leaves no stale abort state for subsequent unrelated errors.
    seen_diff: list[int | float] = []

    class RaiseOnSecondDiffStep(ProgressObserver):
        def on_stage_step(self, stage: str, completed: int | float, total: int) -> None:
            if stage == "diffusion":
                seen_diff.append(completed)
                if len(seen_diff) >= 2:
                    raise Aborted("observer stop")

    with track_progress(RaiseOnSecondDiffStep()):
        with pytest.raises(Aborted) as exc_info:
            run_stage("diffusion", diff_fn, params, out, total=6, unit="steps")
        assert exc_info.value.reason == "observer stop"
        assert 2 <= len(seen_diff) < 6

        # Subsequent unrelated exception is NOT misclassified as Aborted.
        def fail_value() -> None:
            raise ValueError("not an abort")

        with pytest.raises(ValueError, match="not an abort"):
            run_stage("other", fail_value)


def test_msa_polling_wakes_immediately_on_abort() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"id": "job-1", "status": "RUNNING"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    controller = AbortController()
    timer = threading.Timer(0.05, controller.abort, args=("cancel msa",))
    timer.start()
    started = time.monotonic()
    try:
        with track_progress(signal=controller.signal), pytest.raises(Aborted) as exc_info:
            msa_server.run_mmseqs2(["ACDEFGH"], host_url="https://msa.example", client=client)
        elapsed = time.monotonic() - started
    finally:
        timer.cancel()
        client.close()

    assert exc_info.value.reason == "cancel msa"
    assert calls >= 1
    assert elapsed < 1.0


def test_steering_aborts_between_steps() -> None:
    controller = AbortController()
    advance_calls = 0

    class CountingAdapter(eqx.Module):
        mask: jax.Array

        def state(self, carry: RecyclingState) -> TrunkState:
            logits = jnp.stack([carry.z[..., 0], -carry.z[..., 0]], axis=-1)
            distribution = DistanceDistribution(
                logits,
                representation="logits",
                bins=jnp.array([3.0, 8.0]),
                boundaries=jnp.array([5.0]),
                token_mask=self.mask,
            )
            return TrunkState({"s": carry.s, "z": carry.z}, carry, distribution)

        def advance(self, carry: RecyclingState, *, key: jax.Array) -> TrunkState:
            nonlocal advance_calls
            advance_calls += 1
            return self.state(RecyclingState(carry.s + 1, 0.8 * carry.z + 0.1))

    z = np.linspace(-1, 1, 18, dtype=np.float32).reshape(3, 3, 2)
    mask = jnp.ones((3,), bool)
    adapter = CountingAdapter(mask)
    initial = adapter.state(RecyclingState(jnp.zeros((3, 2)), jnp.asarray(z)))

    # Pre-aborted signal aborts before running any optimization steps.
    controller.abort("stop steering")
    with track_progress(signal=controller.signal), pytest.raises(Aborted) as exc_info:
        steer(
            adapter,
            initial,
            PairContacts([[0, 2]], cutoff=5.0),
            key=jax.random.key(0),
            config=SteeringConfig(steps=8),
        )
    assert exc_info.value.reason == "stop steering"
    assert advance_calls == 0

    # Active signal check works directly via check_aborted().
    with track_progress(signal=controller.signal), pytest.raises(Aborted):
        check_aborted()
