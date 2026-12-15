"""Keep a large tensor on the host while a staged graph computes something that does not need it on device.

Large-N pair tensors (``[n, n, c]``) are tens of GiB; a residual ``combine(x, fn(x))`` would otherwise keep ``x``
alive on device for all of ``fn``. :func:`host_residual` streams ``x`` to host row slabs, runs ``fn``, and reads
``x`` back one slab at a time while writing the result into ``fn``'s output buffer. Drivers run their stages inside
:func:`host_stash_scope` so an aborted or failed execution still frees its host buffers.

Callers stash when :func:`host_stash_needed` says the pairs a step keeps live, its weights and a triangle update's
workspace exceed the device's capacity. That is computed from shapes and total device memory, never from what happens
to be free at trace time, so compiled graphs stay cacheable.
"""

import itertools
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from threading import Lock
from typing import Any

import highpairformer.jax as hpf_jax
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import io_callback
from jaxtyping import Array

from mufold.nn.chunk import update_rows_inplace
from mufold.nn.kernels import cuda_rt_available, is_differentiating

__all__ = ["host_residual", "host_stash_needed", "host_stash_scope"]

_LOCK = Lock()
_STASHES: dict[int, list[np.ndarray]] = {}
_SCOPES: list[set[int]] = []
_IDS = itertools.count(1)


def _device_capacity() -> int | None:
    """Total memory of the GPU running the stage; None off discrete-memory GPUs and inside autodiff."""
    if is_differentiating():  # host callbacks are not differentiable
        return None
    if cuda_rt_available():
        info = hpf_jax.device_mem_info()
        return None if info is None else info[1]
    if jax.default_backend() == "gpu":
        return (jax.local_devices()[0].memory_stats() or {}).get("bytes_limit")
    return None


def _nbytes(x: Any) -> int:
    return math.prod(x.shape) * jnp.dtype(x.dtype).itemsize


def host_stash_needed(pair: Array | jax.ShapeDtypeStruct, *, live_pairs: int, weights: Any = None) -> bool:
    """Whether ``live_pairs`` arrays like ``pair`` (``[N, N, C]``) overflow the device beside a triangle update.

    Counts the arrays in ``weights`` and the workspace the backend's triangle multiplicative update needs
    (``highpairformer.jax.trimul_workspace_bytes``); when the sum exceeds the device's total memory, one of the pairs
    should wait on the host.
    """
    capacity = _device_capacity()
    if capacity is None:
        return False
    n, c = pair.shape[-2], pair.shape[-1]
    resident = sum(_nbytes(x) for x in jax.tree.leaves(weights) if hasattr(x, "dtype"))
    workspace = hpf_jax.trimul_workspace_bytes(n, c, pair.dtype) or 0
    return live_pairs * _nbytes(pair) + resident + workspace > capacity


@contextmanager
def host_stash_scope() -> Generator[None]:
    """Free the stashes of a call that raised (a completed graph frees its own as its last step)."""
    ids: set[int] = set()
    with _LOCK:
        _SCOPES.append(ids)
    try:
        yield
    except BaseException:
        with _LOCK:
            for sid in ids:
                _STASHES.pop(sid, None)
        raise
    finally:
        with _LOCK:
            _SCOPES.remove(ids)


_TOKEN = jax.ShapeDtypeStruct((), jnp.int32)


def _put(leaves: list[Array], chunk_size: int) -> Array:
    """Stream ``leaves`` to fresh host buffers in row slabs; the returned id is ordered after every write."""
    specs = [(x.shape, x.dtype) for x in leaves]

    def alloc(_dep: np.ndarray) -> np.ndarray:
        sid = next(_IDS)
        with _LOCK:
            _STASHES[sid] = [np.empty(shape, dtype) for shape, dtype in specs]
            for ids in _SCOPES:
                ids.add(sid)
        return np.asarray(sid, np.int32)

    def put(sid: np.ndarray, i0: np.ndarray, *rows: np.ndarray) -> np.ndarray:
        for buf, r in zip(_STASHES[int(sid)], rows, strict=True):
            buf[int(i0) : int(i0) + r.shape[0]] = r
        return np.asarray(0, np.int32)

    def write(sid: Array, i0: Array, size: int) -> Array:
        rows = [jax.lax.dynamic_slice_in_dim(x, i0, size, axis=0) for x in leaves]
        return sid + jax.pure_callback(put, _TOKEN, sid, i0, *rows)

    # Effectful, so two stashes in one graph never share an id and none is dropped as dead code.
    sid = io_callback(alloc, _TOKEN, jax.lax.stop_gradient(leaves[0].ravel()[0]))
    n = int(leaves[0].shape[0])
    rc = min(n, chunk_size)
    full = (n // rc) * rc
    sid, _ = jax.lax.scan(lambda s, i0: (write(s, i0, rc), None), sid, jnp.arange(0, full, rc, dtype=jnp.int32))
    return sid if full == n else write(sid, jnp.int32(full), n - full)


def _get(leaves: list[Array], tok: Array, i0: Array | int, size: int) -> list[Array]:
    def get(sid: np.ndarray, start: np.ndarray) -> list[np.ndarray]:
        return [buf[int(start) : int(start) + size] for buf in _STASHES[int(sid)]]

    specs = [jax.ShapeDtypeStruct((size, *x.shape[1:]), x.dtype) for x in leaves]
    return jax.pure_callback(get, specs, tok, jnp.asarray(i0, jnp.int32))


def _release(out: Array, tok: Array) -> None:
    """Free the stash once ``out`` is complete (depends on its first and last rows, so it cannot be hoisted)."""

    def release(sid: np.ndarray, _dep: np.ndarray) -> None:
        with _LOCK:
            _STASHES.pop(int(sid), None)

    io_callback(release, None, tok, jax.lax.stop_gradient(out[0].ravel()[0] + out[-1].ravel()[0]))


def host_residual[T](
    x: T,
    fn: Callable[..., Array],
    combine: Callable[[T, Array, Array | int, int], Array],
    *args: Any,
    chunk_size: int = 128,
) -> Array:
    """``combine(x[r], y[r], i0, size)`` for every row slab ``r`` of ``y = fn(*args)``, with ``x`` on host meanwhile.

    ``x`` is an array or pytree of arrays sharing the leading dimension of ``y``. ``fn`` runs after ``x`` reached the
    host; the device ``x`` is dead from then on unless it is also one of ``args`` (``fn`` may then consume it). The
    result is written into ``y``'s buffer.
    """
    leaves, treedef = jax.tree.flatten(x)
    # Only the token and `args` pass the barrier: an unread barrier output would keep its buffer alive.
    tok, args = jax.lax.optimization_barrier((_put(leaves, chunk_size), args))
    y = fn(*args)

    def slab(y_rows: Array, i0: Array | int, size: int) -> Array:
        return combine(jax.tree.unflatten(treedef, _get(leaves, tok, i0, size)), y_rows, i0, size)

    out = update_rows_inplace(y, slab, chunk_size=chunk_size, remat=False)
    _release(out, tok)
    return out
