from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import equinox as eqx
import jax
import jax.ad_checkpoint
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jax.custom_derivatives import SymbolicZero
from jaxtyping import Array, DTypeLike, PRNGKeyArray

from mufold.progress import emit_step, recycle_progress, step_callbacks_enabled

__all__ = [
    "EmbeddedInputs",
    "RecyclingState",
    "initial_carry",
    "recycle",
    "resolve_recycling_steps",
    "split_recycling",
    "split_step_keys",
    "stop_gradient_call",
]


def stop_gradient_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Evaluate ``fn(*args, **kwargs)`` as a gradient-stopped subgraph with forward-only inference kernels enabled."""
    impl = getattr(hpf_jax, "stop_gradient_call", None)
    if callable(impl):
        return impl(fn, *args, **kwargs)
    stopped = jax.tree.map(lambda x: jax.lax.stop_gradient(x) if eqx.is_inexact_array(x) else x, (args, kwargs))
    if not hpf_jax.is_differentiating():
        return fn(*stopped[0], **stopped[1])
    dyn, static = eqx.partition(stopped, eqx.is_array)

    @jax.custom_jvp
    def _op(d: Any) -> Any:
        a, kw = eqx.combine(d, static)
        return fn(*a, **kw)

    _op.defjvp(
        lambda p, _t: ((out := _op(*p)), jax.tree.map(lambda o: SymbolicZero(o.aval), out)),
        symbolic_zeros=True,
    )
    return _op(dyn)


_RECYCLE_WINDOW: ContextVar[tuple[int, int] | None] = ContextVar("mufold_recycle_window", default=None)


@contextmanager
def _recycle_window(offset: int, total: int) -> Generator[None]:
    tok = _RECYCLE_WINDOW.set((offset, total))
    try:
        yield
    finally:
        _RECYCLE_WINDOW.reset(tok)


def split_recycling[T](early: Callable[..., Any], final: Callable[[Any], T], steps: int, *args: Any) -> T:
    """Run ``steps - 1`` early passes in ``stop_gradient_call``, then the final live pass with continuous progress."""
    with _recycle_window(0, steps):
        state = stop_gradient_call(early, *args)
        state = jax.tree.map(
            lambda x: jax.ad_checkpoint.checkpoint_name(x, "detached_recycle") if eqx.is_array(x) else x,
            state,
        )
    with _recycle_window(steps - 1, steps):
        return final(state)


def split_step_keys(key: PRNGKeyArray, steps: int) -> Array:
    """Split a single PRNG key into ``steps`` keys, or pass through an already-split ``[steps, ...]`` key array."""
    expected_ndim = 1 if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key) else 2
    return key if key.ndim == expected_ndim else jax.random.split(key, steps)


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
    window = _RECYCLE_WINDOW.get() if tracked else None
    step_offset, total = (0, steps) if window is None else window
    indices = jnp.arange(step_offset, step_offset + steps) if tracked else None
    scan_xs = xs if not tracked else (indices if xs is None else (xs, indices))

    def run_step(c: T, item: Any) -> T:
        if not tracked:
            return step(c, item)
        x, idx = (None, item) if xs is None else item
        with recycle_progress(idx, total):
            out = step(c, x)
        emit_step("trunk", idx, total, out)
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
