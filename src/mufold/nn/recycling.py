from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike

from mufold.progress import emit_step, recycle_progress, step_callbacks_enabled

__all__ = ["EmbeddedInputs", "RecyclingState", "initial_carry", "recycle", "resolve_recycling_steps"]


def resolve_recycling_steps(value: int | None, *, default: int) -> int:
    steps = default if value is None else value
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("recycling_steps must be a nonnegative integer")
    return steps


class EmbeddedInputs(eqx.Module):
    """Precomputed trunk input embeddings shared across steering passes."""

    s_inputs: Array
    s_init: Array | None
    z_init: Array | None
    relpos: Array | None = None
    token_bonds: Array | None = None
    token_mask: Array | None = None
    pair_mask: Array | None = None
    msa_num_mask: Array | None = None


class RecyclingState[T: Array | jax.ShapeDtypeStruct](eqx.Module):
    """A trunk's recycled carry. ``s`` is None for a trunk that carries only the pair stream."""

    s: T | None
    z: T


def initial_carry(
    initial: RecyclingState | None,
    s_like: Array,
    z_like: Array,
    dtype: DTypeLike | None = None,
    *,
    z_dtype: DTypeLike | None = None,
) -> tuple[Array, Array]:
    """The `(s, z)` a recycling loop starts from: zeros, or `initial` checked against the trunk's shapes."""
    s_dt = s_like.dtype if dtype is None else dtype
    z_dt = z_dtype if z_dtype is not None else (z_like.dtype if dtype is None else dtype)
    if initial is None:
        return jnp.zeros(s_like.shape, s_dt), jnp.zeros(z_like.shape, z_dt)
    if initial.s is None:
        raise ValueError("this trunk carries a single representation; the initial_state has none")
    if initial.s.shape != s_like.shape or initial.z.shape != z_like.shape:
        raise ValueError(
            f"initial_state has shapes {initial.s.shape}, {initial.z.shape}; "
            f"the trunk carries {s_like.shape}, {z_like.shape}"
        )
    return initial.s.astype(s_dt), initial.z.astype(z_dt)


def recycle[T](step: Callable[[T, Any], T], carry: T, steps: int, xs: Any = None, *, stop_gradient: bool = False) -> T:
    """`steps` passes of `step(carry, x) -> carry` as one `lax.scan`; the final carry."""
    if steps <= 0:
        return carry

    tracked = step_callbacks_enabled()
    indices = jnp.arange(steps) if tracked else None
    scan_xs = xs if not tracked else (indices if xs is None else (xs, indices))

    def run_step(c: T, item: Any) -> T:
        if not tracked:
            return step(c, item)
        x, idx = (None, item) if xs is None else item
        with recycle_progress(idx, steps):
            out = step(c, x)
        emit_step("trunk", idx, steps, out)
        return out

    def body(c: T, item: Any) -> tuple[T, None]:
        return run_step(c, item), None

    if steps == 1:
        first = None if scan_xs is None else jax.tree.map(lambda a: a[0], scan_xs)
        return run_step(jax.lax.stop_gradient(carry) if stop_gradient else carry, first)
    if stop_gradient:
        head = None if scan_xs is None else jax.tree.map(lambda a: a[:-1], scan_xs)
        carry, _ = jax.lax.scan(body, carry, head, length=steps - 1)
        last = None if scan_xs is None else jax.tree.map(lambda a: a[-1], scan_xs)
        return run_step(jax.lax.stop_gradient(carry), last)
    return jax.lax.scan(body, carry, scan_xs, length=steps)[0]
