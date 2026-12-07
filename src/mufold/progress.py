"""Context-scoped progress observer and abort signal for MuFold prediction stages.

Modeled on ``tensorferry.progress``: callers wrap prediction work in
``with track_progress(observer, signal=controller.signal):`` without changing model or
inference signatures. When neither an observer nor an abort signal is active, every
helper is a zero-overhead no-op.
"""

import math
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from threading import Event, Lock, Timer
from typing import Any

__all__ = [
    "AbortController",
    "AbortSignal",
    "Aborted",
    "ProgressObserver",
    "active_progress",
    "active_recycle",
    "active_signal",
    "check_aborted",
    "emit_step",
    "emit_trunk_block",
    "progress_observer",
    "recycle_progress",
    "run_stage",
    "stage_scope",
    "step_callbacks_enabled",
    "track_progress",
]


class Aborted(Exception):  # noqa: N818
    """Raised when an in-flight prediction or workflow is aborted via an ``AbortSignal``."""

    def __init__(self, reason: Any = None) -> None:
        self.reason = reason
        super().__init__("aborted" if reason is None else str(reason))


class AbortSignal:
    """Read-only cancellation signal created by an ``AbortController``."""

    def __init__(self) -> None:
        self._event = Event()
        self._lock = Lock()
        self._reason: Any = None
        self._listeners: list[Callable[[Any], None]] = []

    @property
    def aborted(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> Any:
        return self._reason

    def raise_if_aborted(self) -> None:
        if self._event.is_set():
            raise Aborted(self._reason)

    def wait(self, timeout: float | None = None) -> bool:
        """Block until aborted or ``timeout`` seconds elapse; returns ``True`` if aborted."""
        return self._event.wait(timeout)

    def _remove_listener(self, callback: Callable[[Any], None]) -> None:
        with self._lock, suppress(ValueError):
            self._listeners.remove(callback)

    def on_abort(self, callback: Callable[[Any], None]) -> Callable[[], None]:
        """Register a one-shot abort listener and return an unsubscribe callable.

        If already aborted, ``callback(self.reason)`` runs immediately.
        """
        with self._lock:
            if not self._event.is_set():
                self._listeners.append(callback)
                return lambda: self._remove_listener(callback)
            reason = self._reason
        callback(reason)
        return lambda: None

    def _trigger(self, reason: Any) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._reason = reason
            self._event.set()
            listeners = tuple(self._listeners)
            self._listeners.clear()
        for callback in listeners:
            callback(reason)

    @classmethod
    def timeout(cls, seconds: float) -> "AbortSignal":
        """Return a signal that aborts automatically with ``TimeoutError`` after ``seconds``."""
        if math.isnan(seconds) or seconds < 0:
            raise ValueError("timeout must be nonnegative")
        if math.isinf(seconds):
            return cls()
        controller = AbortController()
        reason = TimeoutError(f"aborted after {seconds:g}s timeout")
        if seconds == 0:
            controller.abort(reason)
        else:
            timer = Timer(seconds, controller.abort, args=(reason,))
            timer.daemon = True
            timer.start()
        return controller.signal

    @classmethod
    def any(cls, *signals: "AbortSignal") -> "AbortSignal":
        """Return a signal that aborts as soon as any input signal aborts."""
        return _compose_signals(signals)[0]


def _compose_signals(signals: Sequence[AbortSignal]) -> tuple[AbortSignal, Callable[[], None]]:
    controller = AbortController()
    lock = Lock()
    unsubs: list[Callable[[], None]] = []

    def cleanup() -> None:
        with lock:
            to_unsub = tuple(unsubs)
            unsubs.clear()
        for unsub in to_unsub:
            unsub()

    def forward(reason: Any) -> None:
        cleanup()
        controller.abort(reason)

    for sig in signals:
        if controller.signal.aborted:
            break
        unsub = sig.on_abort(forward)
        with lock:
            if controller.signal.aborted:
                unsub()
                break
            unsubs.append(unsub)
    return controller.signal, cleanup


class AbortController:
    """Owner of a read-only ``AbortSignal``; call ``abort(reason)`` from any thread to cancel work."""

    def __init__(self) -> None:
        self._signal = AbortSignal()

    @property
    def signal(self) -> AbortSignal:
        return self._signal

    def abort(self, reason: Any = None) -> None:
        """Trigger the signal with an optional reason. Idempotent and thread-safe."""
        self._signal._trigger(reason)


class ProgressObserver:
    """Base receiver for lifecycle events. Subclasses override the hooks they need."""

    def on_msa_status(self, status: str, *, detail: str = "") -> None:
        pass

    def on_msa_download(self, received: int, total: int | None) -> None:
        pass

    def on_msa_complete(
        self, num_sequences: int | None = None, *, cached: bool = False, skipped: bool = False
    ) -> None:
        pass

    def on_compile_start(self, stage_names: Sequence[str], *, cached: bool = False, lazy: bool = False) -> None:
        pass

    def on_compile_stage_start(self, index: int, name: str) -> None:
        pass

    def on_compile_stage_done(self, index: int, name: str, seconds: float) -> None:
        pass

    def on_compile_done(self, *, cached: bool = False) -> None:
        pass

    def on_stage_start(self, stage: str, *, total: int | None = None, unit: str = "") -> None:
        pass

    def on_stage_step(self, stage: str, completed: int | float, total: int) -> None:
        pass

    def on_stage_done(self, stage: str) -> None:
        pass


_NOOP = ProgressObserver()
_observer: ContextVar[ProgressObserver | None] = ContextVar("mufold_progress", default=None)
_signal: ContextVar[AbortSignal | None] = ContextVar("mufold_abort_signal", default=None)
_recycle_context: ContextVar[tuple[Any, int] | None] = ContextVar("mufold_recycle", default=None)
# Fallback stacks for XLA host-callback threads that do not inherit the caller's ContextVar.
_host_lock = Lock()
_host_stack: list[ProgressObserver] = []
_signal_stack: list[AbortSignal] = []
_pending_abort: Aborted | None = None


def active_progress() -> ProgressObserver | None:
    """Return the active observer for the current context, if any."""
    return _observer.get()


def active_signal() -> AbortSignal | None:
    """Return the active ``AbortSignal`` for the current context, if any."""
    return _signal.get()


def progress_observer() -> ProgressObserver:
    """Return the active observer, or a no-op observer when none is active."""
    return _observer.get() or _NOOP


def _active_or_stack[T](var: ContextVar[T | None], stack: list[T]) -> T | None:
    val = var.get()
    if val is not None:
        return val
    with _host_lock:
        return stack[-1] if stack else None


def _pop_last[T](stack: list[T], item: T) -> None:
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx] is item:
            del stack[idx]
            return


def check_aborted() -> None:
    """Raise ``Aborted`` if the active ``AbortSignal`` has been triggered."""
    sig = _active_or_stack(_signal, _signal_stack)
    if sig is not None:
        sig.raise_if_aborted()


def _unwrap_abort(exc: BaseException) -> Aborted | None:
    global _pending_abort
    with _host_lock:
        recorded, _pending_abort = _pending_abort, None
    if isinstance(exc, Aborted):
        return exc
    sig = _active_or_stack(_signal, _signal_stack)
    if sig is not None and sig.aborted:
        return Aborted(sig.reason)
    return recorded


@contextmanager
def track_progress(
    observer: ProgressObserver | None = None,
    *,
    signal: AbortSignal | None = None,
) -> Generator[ProgressObserver | None]:
    """Activate ``observer`` and/or an ``AbortSignal`` for events inside this scope."""
    global _pending_abort
    prev_obs = _observer.get()
    prev_sig = _signal.get()
    effective_obs = prev_obs if (observer is None and signal is not None) else observer
    cleanup_composed: Callable[[], None] | None = None
    if signal is None:
        effective_sig = prev_sig
    elif prev_sig is None:
        effective_sig = signal
    else:
        effective_sig, cleanup_composed = _compose_signals((prev_sig, signal))

    obs_token = _observer.set(effective_obs)
    sig_token = _signal.set(effective_sig)
    if effective_obs is not None or effective_sig is not None:
        with _host_lock:
            if effective_obs is not None:
                _host_stack.append(effective_obs)
            if effective_sig is not None:
                _signal_stack.append(effective_sig)
    try:
        yield effective_obs
    finally:
        if cleanup_composed is not None:
            cleanup_composed()
        with _host_lock:
            if effective_obs is not None:
                _pop_last(_host_stack, effective_obs)
            if effective_sig is not None:
                _pop_last(_signal_stack, effective_sig)
            if not _host_stack and not _signal_stack:
                _pending_abort = None
        _signal.reset(sig_token)
        _observer.reset(obs_token)


def step_callbacks_enabled() -> bool:
    """Whether JAX intra-stage host callbacks should be traced for the current context."""
    return _observer.get() is not None or _signal.get() is not None


@contextmanager
def recycle_progress(pass_index: Any, total_passes: int) -> Generator[None]:
    """Expose the enclosing recycle pass index and count while tracing a trunk pass."""
    token = _recycle_context.set((pass_index, total_passes))
    try:
        yield
    finally:
        _recycle_context.reset(token)


def active_recycle() -> tuple[Any, int] | None:
    """Return ``(pass_index, total_passes)`` when tracing inside ``recycle()`` with progress enabled."""
    return _recycle_context.get() if step_callbacks_enabled() else None


def _dispatch_step(stage: str, completed: int | float, total: int) -> None:
    global _pending_abort
    obs = _active_or_stack(_observer, _host_stack)
    if obs is None:
        return
    try:
        obs.on_stage_step(stage, completed, total)
    except Aborted as exc:
        with _host_lock:
            if _pending_abort is None:
                _pending_abort = exc
        raise


def _notify_step(stage: str, index: Any, total: int) -> None:
    check_aborted()
    if _active_or_stack(_observer, _host_stack) is None:
        return
    import numpy as np

    _dispatch_step(stage, int(np.asarray(index).flat[0]) + 1, total)


def _notify_trunk_block(pass_index: Any, block_index: Any, offset: int, total_blocks: int, total_passes: int) -> None:
    check_aborted()
    if _active_or_stack(_observer, _host_stack) is None:
        return
    import numpy as np

    p = int(np.asarray(pass_index).flat[0])
    b = int(np.asarray(block_index).flat[0]) + offset + 1
    _dispatch_step("trunk", p + b / max(total_blocks, 1), total_passes)


def _step_dependency(tree: Any) -> Any | None:
    import jax

    for leaf in jax.tree.leaves(tree):
        if hasattr(leaf, "shape") and getattr(leaf, "size", 0) > 0:
            return jax.lax.stop_gradient(leaf.reshape(-1)[0])
    return None


def emit_step(stage: str, step_index: Any, total: int, dep: Any = None) -> None:
    """Emit a per-step progress callback from inside a traced JAX loop when observed.

    Passing ``dep`` (the step's output pytree) anchors the callback to a scalar
    leaf of that output so XLA cannot hoist the callback ahead of the step work.
    """
    if not step_callbacks_enabled():
        return
    import jax

    wait = None if dep is None else _step_dependency(dep)
    if wait is None:
        jax.debug.callback(lambda index: _notify_step(stage, index, total), step_index)
    else:
        jax.debug.callback(lambda index, _wait: _notify_step(stage, index, total), step_index, wait)


def emit_trunk_block(block_index: Any, total_blocks: int, dep: Any = None, *, offset: int = 0) -> None:
    """Emit fractional trunk progress from inside a pairformer scan when tracing inside ``recycle()``."""
    ctx = active_recycle()
    if ctx is None or total_blocks <= 0:
        return
    import jax

    pass_index, total_passes = ctx
    wait = None if dep is None else _step_dependency(dep)
    if wait is None:
        jax.debug.callback(
            lambda p, b: _notify_trunk_block(p, b, offset, total_blocks, total_passes),
            pass_index,
            block_index,
        )
    else:
        jax.debug.callback(
            lambda p, b, _wait: _notify_trunk_block(p, b, offset, total_blocks, total_passes),
            pass_index,
            block_index,
            wait,
        )


@contextmanager
def stage_scope(stage: str, *, total: int | None = None, unit: str = "") -> Generator[Callable[[int], None]]:
    """Bracket a host-driven loop with stage start/done events and yield a step callback."""
    check_aborted()
    obs = active_progress()
    if obs is None:
        yield lambda _completed: check_aborted()
        return
    obs.on_stage_start(stage, total=total, unit=unit)

    def step(completed: int) -> None:
        check_aborted()
        obs.on_stage_step(stage, completed, total or completed)

    yield step
    obs.on_stage_done(stage)


def run_stage[T](stage: str, fn: Callable[..., T], *args: Any, total: int | None = None, unit: str = "") -> T:
    """Run one inference stage, bracketing with progress events and synchronization when observed."""
    obs = active_progress()
    if obs is None and active_signal() is None:
        return fn(*args)
    check_aborted()
    import jax

    if obs is not None:
        obs.on_stage_start(stage, total=total, unit=unit)
    try:
        result = fn(*args)
        jax.block_until_ready(result)
    except Exception as exc:
        aborted = _unwrap_abort(exc)
        if aborted is not None:
            raise aborted from (None if aborted is exc else exc)
        raise
    check_aborted()
    if obs is not None:
        obs.on_stage_done(stage)
    return result
