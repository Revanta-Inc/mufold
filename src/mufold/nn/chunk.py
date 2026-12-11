from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array

__all__ = [
    "map_flat_rows",
    "map_rows",
    "row_chunk_size",
    "update_rows_inplace",
]


def row_chunk_size(
    n: int,
    bytes_per_row: int,
    *,
    budget: int = 128 << 20,
    max_chunk: int | None = 256,
    chunk_size: int | None = None,
) -> int:
    """Largest power-of-2 chunk fitting in ``budget`` bytes, capped at ``min(n, max_chunk)``."""
    if chunk_size is not None:
        if chunk_size < 0:
            raise ValueError("chunk_size must be non-negative")
        return n if chunk_size == 0 else chunk_size
    raw = max(1, budget // max(1, bytes_per_row))
    cap = n if max_chunk is None else min(n, max_chunk)
    return min(cap, 1 << (raw.bit_length() - 1))


def map_flat_rows(
    x: Array,
    fn: Callable[[Array], Array],
    *,
    bytes_per_row: int,
    chunk_size: int | None = None,
    budget: int = 64 << 20,
) -> Array:
    """Apply ``fn`` over flattened leading rows of ``x`` in power-of-2 chunks with rematerialization."""
    rows = x.size // x.shape[-1]
    rc = row_chunk_size(rows, bytes_per_row, budget=budget, max_chunk=None, chunk_size=chunk_size)
    if rows <= rc:
        return fn(x)
    flat = x.reshape(rows, x.shape[-1])
    full = (rows // rc) * rc
    chunks = flat[:full].reshape(-1, rc, x.shape[-1])
    body = jax.checkpoint(lambda a: fn(a), prevent_cse=False)
    out = jax.lax.map(body, chunks).reshape(full, -1)
    if full != rows:
        out = jnp.concatenate((out, body(flat[full:])), axis=0)
    return out.reshape(*x.shape[:-1], out.shape[-1])


def map_rows[T](
    n: int,
    slab_fn: Callable[[Any, int], T],
    *,
    chunk_size: int,
    threshold: int | None = None,
    remat: bool = True,
    axis: int = 0,
) -> T:
    """Apply ``slab_fn(i0, size)`` across length-``n`` slabs along ``axis``, concatenating the result.

    Runs unchunked when ``n <= chunk_size`` or ``threshold`` is given and ``n <= threshold``.
    Supports both single-array and pytree outputs (leaving ``None`` leaves untouched).
    """
    if (threshold is not None and n <= threshold) or n <= chunk_size:
        return slab_fn(0, n)
    rc = min(n, chunk_size)
    full = (n // rc) * rc
    starts = jnp.arange(0, full, rc, dtype=jnp.int32)
    body: Callable[[Any], T] = (
        jax.checkpoint(lambda i0: slab_fn(i0, rc), prevent_cse=False) if remat else (lambda i0: slab_fn(i0, rc))
    )
    slabs = jax.lax.map(body, starts)

    def _merge(leaf: Array) -> Array:
        ax = axis % (leaf.ndim - 1)
        if ax:
            leaf = jnp.moveaxis(leaf, 0, ax)
        return leaf.reshape(*leaf.shape[:ax], full, *leaf.shape[ax + 2 :])

    out = jax.tree.map(_merge, slabs)
    if full != n:
        tail = slab_fn(full, n - full)
        out = jax.tree.map(lambda a, b: jnp.concatenate((a, b), axis=axis), out, tail)
    return out


def update_rows_inplace(
    buf: Array,
    slab_fn: Callable[[Array, Any, int], Array],
    *,
    chunk_size: int,
    threshold: int | None = None,
    remat: bool = True,
    axis: int = 0,
) -> Array:
    """Update ``buf`` along ``axis`` in row slabs via ``lax.scan`` + ``dynamic_update_slice_in_dim``."""
    n = int(buf.shape[axis])
    if (threshold is not None and n <= threshold) or n <= chunk_size:
        return slab_fn(buf, 0, n).astype(buf.dtype)
    rc = min(n, chunk_size)
    full = (n // rc) * rc
    starts = jnp.arange(0, full, rc, dtype=jnp.int32)
    step: Callable[[Array, Any], Array] = (
        jax.checkpoint(lambda s, i0: slab_fn(s, i0, rc).astype(buf.dtype), prevent_cse=False)
        if remat
        else (lambda s, i0: slab_fn(s, i0, rc).astype(buf.dtype))
    )

    def body(acc: Array, i0: Array) -> tuple[Array, None]:
        slab = jax.lax.dynamic_slice_in_dim(acc, i0, rc, axis=axis)
        return jax.lax.dynamic_update_slice_in_dim(acc, step(slab, i0), i0, axis=axis), None

    buf, _ = jax.lax.scan(body, buf, starts)
    if full != n:
        tail = jax.lax.dynamic_slice_in_dim(buf, full, n - full, axis=axis)
        updated = slab_fn(tail, full, n - full).astype(buf.dtype)
        buf = jax.lax.dynamic_update_slice_in_dim(buf, updated, full, axis=axis)
    return buf
