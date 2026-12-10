import itertools
import threading
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

_LOCK = threading.Lock()
_STASHES: dict[int, dict[str, np.ndarray]] = {}
_SEQ = itertools.count(1)
_ACTIVE_SCOPES = 0
_LOCAL = threading.local()


def _current_scope_ids() -> set[int] | None:
    stack: list[set[int]] | None = getattr(_LOCAL, "scopes", None)
    return stack[-1] if stack else None


@contextmanager
def host_stash_scope() -> Generator[None]:
    """Ensure any host-stashed pair slabs created during a stage call are freed even on abort/error."""
    global _ACTIVE_SCOPES
    ids: set[int] = set()
    stack: list[set[int]] | None = getattr(_LOCAL, "scopes", None)
    if stack is None:
        stack = []
        _LOCAL.scopes = stack
    stack.append(ids)
    with _LOCK:
        _ACTIVE_SCOPES += 1
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        stack.pop()
        with _LOCK:
            _ACTIVE_SCOPES = max(0, _ACTIVE_SCOPES - 1)
            for sid in ids:
                _STASHES.pop(sid, None)
            if failed and _ACTIVE_SCOPES == 0:
                _STASHES.clear()


def alloc_host_stash(dep: Array) -> Array:
    """Allocate a fresh per-execution host stash ID (no closure-trapped dict in cached HLO)."""

    def _alloc(_dep: np.ndarray) -> np.ndarray:
        with _LOCK:
            sid = next(_SEQ)
            _STASHES[sid] = {}
        scope_ids = _current_scope_ids()
        if scope_ids is not None:
            scope_ids.add(sid)
        return np.asarray(sid, dtype=np.int32)

    return jax.pure_callback(_alloc, jax.ShapeDtypeStruct((), jnp.int32), jax.lax.stop_gradient(dep))


def stash_pair_to_host(arr: Array, stash_id: Array, slot: str, row_chunk: int = 256) -> Array:
    """Stream ``arr`` in row slabs to a per-execution host NumPy slot; returns ``stash_id`` ordered after all writes."""
    n, _, c = arr.shape
    rc = min(n, row_chunk)

    def put_slab(sid_np: np.ndarray, sl_np: np.ndarray, i0_np: np.ndarray) -> np.ndarray:
        sid = int(sid_np)
        with _LOCK:
            state = _STASHES.setdefault(sid, {})
        buf = state.get(slot)
        if buf is None or buf.shape != (n, n, c) or buf.dtype != sl_np.dtype:
            buf = np.empty((n, n, c), dtype=sl_np.dtype)
            state[slot] = buf
        start_i = int(i0_np)
        buf[start_i : start_i + sl_np.shape[0]] = sl_np
        return np.asarray(0, dtype=np.int32)

    if n <= rc:
        return stash_id + jax.pure_callback(put_slab, jax.ShapeDtypeStruct((), jnp.int32), stash_id, arr, jnp.int32(0))
    full = (n // rc) * rc

    def stash_step(tok: Array, i0: Array) -> tuple[Array, None]:
        sl = jax.lax.dynamic_slice_in_dim(arr, i0, rc, axis=0)
        t = jax.pure_callback(put_slab, jax.ShapeDtypeStruct((), jnp.int32), tok, sl, i0)
        return tok + t, None

    tok, _ = jax.lax.scan(stash_step, stash_id, jnp.arange(0, full, rc, dtype=jnp.int32))
    if full != n:
        tok = tok + jax.pure_callback(put_slab, jax.ShapeDtypeStruct((), jnp.int32), tok, arr[full:], jnp.int32(full))
    return tok


def load_host_slab(
    tok: Array,
    i0: Array | int,
    size: int,
    n: int,
    c: int,
    dtype: Any,
    slot: str,
) -> Array:
    def get_slab(sid_np: np.ndarray, i0_np: np.ndarray) -> np.ndarray:
        sid = int(sid_np)
        start_i = int(i0_np)
        with _LOCK:
            buf = _STASHES[sid][slot]
        return buf[start_i : start_i + size]

    return jax.pure_callback(get_slab, jax.ShapeDtypeStruct((size, n, c), dtype), tok, jnp.asarray(i0, jnp.int32))


def release_host_state(arr: Array, tok: Array) -> Array:
    """Free the per-execution host stash ordered strictly after both the scan and any tail-slab update."""

    def clear(sid_np: np.ndarray, _dep: np.ndarray) -> np.ndarray:
        sid = int(sid_np)
        with _LOCK:
            _STASHES.pop(sid, None)
        return np.asarray(0, dtype=np.int32)

    # Depend on BOTH first and last rows so XLA AlgebraicSimplifier cannot hoist `clear`
    # ahead of `dynamic_update_slice_in_dim` for the non-multiple-of-chunk tail slab.
    dep = jax.lax.stop_gradient(arr[0, 0, 0] + arr[-1, 0, 0])
    done = jax.pure_callback(clear, jax.ShapeDtypeStruct((), jnp.int32), tok, dep)
    return jax.lax.optimization_barrier((done, arr))[1]
