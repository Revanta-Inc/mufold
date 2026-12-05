"""Context-scoped progress observer for MuFold prediction stages.

Modeled on ``tensorferry.progress``: callers wrap prediction work in
``with track_progress(observer):`` without changing model or inference
signatures. When no observer is active, every helper is a zero-overhead no-op.
"""

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import Any

__all__ = [
    "ProgressObserver",
    "active_progress",
    "active_recycle",
    "emit_step",
    "emit_trunk_block",
    "progress_observer",
    "recycle_progress",
    "run_stage",
    "stage_scope",
    "step_callbacks_enabled",
    "track_progress",
]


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
_recycle_context: ContextVar[tuple[Any, int] | None] = ContextVar("mufold_recycle", default=None)
# Fallback stack for XLA host-callback threads that do not inherit the caller's ContextVar.
_host_lock = Lock()
_host_stack: list[ProgressObserver] = []


def active_progress() -> ProgressObserver | None:
    """Return the active observer for the current context, if any."""
    return _observer.get()


def progress_observer() -> ProgressObserver:
    """Return the active observer, or a no-op observer when none is active."""
    return _observer.get() or _NOOP


def _callback_observer() -> ProgressObserver | None:
    obs = _observer.get()
    if obs is not None:
        return obs
    with _host_lock:
        return _host_stack[-1] if _host_stack else None


@contextmanager
def track_progress(observer: ProgressObserver | None) -> Generator[ProgressObserver | None]:
    """Activate ``observer`` for progress events inside this scope."""
    token = _observer.set(observer)
    if observer is not None:
        with _host_lock:
            _host_stack.append(observer)
    try:
        yield observer
    finally:
        if observer is not None:
            with _host_lock:
                for idx in range(len(_host_stack) - 1, -1, -1):
                    if _host_stack[idx] is observer:
                        del _host_stack[idx]
                        break
        _observer.reset(token)


def step_callbacks_enabled() -> bool:
    """Whether JAX intra-stage host callbacks should be traced for the current context."""
    return _observer.get() is not None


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


def _notify_step(stage: str, index: Any, total: int) -> None:
    obs = _callback_observer()
    if obs is None:
        return
    import numpy as np

    obs.on_stage_step(stage, int(np.asarray(index).flat[0]) + 1, total)


def _notify_trunk_block(pass_index: Any, block_index: Any, offset: int, total_blocks: int, total_passes: int) -> None:
    obs = _callback_observer()
    if obs is None:
        return
    import numpy as np

    p = int(np.asarray(pass_index).flat[0])
    b = int(np.asarray(block_index).flat[0]) + offset + 1
    obs.on_stage_step("trunk", p + b / max(total_blocks, 1), total_passes)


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
    obs = active_progress()
    if obs is None:
        yield lambda _completed: None
        return
    obs.on_stage_start(stage, total=total, unit=unit)
    yield lambda completed: obs.on_stage_step(stage, completed, total or completed)
    obs.on_stage_done(stage)


def run_stage[T](stage: str, fn: Callable[..., T], *args: Any, total: int | None = None, unit: str = "") -> T:
    """Run one inference stage, bracketing with progress events and synchronization when observed."""
    obs = active_progress()
    if obs is None:
        return fn(*args)
    import jax

    obs.on_stage_start(stage, total=total, unit=unit)
    result = fn(*args)
    jax.block_until_ready(result)
    obs.on_stage_done(stage)
    return result
