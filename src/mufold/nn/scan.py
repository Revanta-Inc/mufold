from collections.abc import Callable, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.nn.precision import compute_dtype

__all__ = [
    "Grouped",
    "Stacked",
    "cast_stacked_bf16",
    "group_blocks",
    "prestack",
    "scan_blocks",
    "scan_stacked",
    "scan_steps",
    "stack_blocks",
]


def cast_stacked_bf16[B: eqx.Module](stacked: B, *attrs: str) -> B:
    """Cast 2D+ stacked linear weights (``ndim >= 3`` with block axis) to bf16 once ahead of a scan."""
    if compute_dtype() != jnp.bfloat16:
        return stacked

    def _to_bf16(x: Any) -> Any:
        return x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) and x.ndim >= 3 and x.dtype != jnp.bfloat16 else x

    if not attrs:
        return jax.tree.map(_to_bf16, stacked)
    return eqx.tree_at(
        lambda b: tuple(getattr(b, name) for name in attrs),
        stacked,
        tuple(jax.tree.map(_to_bf16, getattr(stacked, name)) for name in attrs),
    )


class Stacked(eqx.Module):
    """A list of identical blocks, held as one stacked parameter view."""

    params: Any
    static: Any
    checkpoint_indices: tuple[int, ...] | None = eqx.field(static=True, default=None)

    def __len__(self) -> int:
        return jax.tree.leaves(self.params)[0].shape[0]

    def map(self, fn: Callable[[Any], Any]) -> Any:
        """`jnp.stack([fn(block) for block in blocks])`, one block at a time."""
        return jax.lax.map(lambda p: fn(eqx.combine(p, self.static)), self.params)

    def transform(self, fn: Callable[[Any], Any]) -> "Stacked":
        """Apply a structural/dtype transform to the combined block view, preserving `checkpoint_indices`."""
        combined = fn(eqx.combine(self.params, self.static))
        params, static = eqx.partition(
            combined,
            lambda leaf: eqx.is_array(leaf) or isinstance(leaf, jax.ShapeDtypeStruct) or hpf_jax.is_stage_array(leaf),
        )
        return Stacked(params, static, self.checkpoint_indices)


class Grouped(eqx.Module):
    """Adjacent homogeneous stacks retaining a heterogeneous list's checkpoint indices."""

    groups: tuple[Stacked, ...]

    def __len__(self) -> int:
        return sum(len(group) for group in self.groups)


def _block_shape(block: eqx.Module) -> Any:
    return jax.tree.map(
        lambda x: x.shape if isinstance(x, jax.ShapeDtypeStruct) else x,
        eqx.filter_eval_shape(lambda b: b, block),
    )


def group_blocks(blocks: Sequence[eqx.Module] | Stacked | Grouped) -> Stacked | Grouped:
    """Stack adjacent blocks with identical structure, static fields and array shapes."""
    if isinstance(blocks, (Stacked, Grouped)):
        return blocks
    groups: list[Stacked] = []
    start = 0
    while start < len(blocks):
        shape = _block_shape(blocks[start])
        end = start + 1
        while end < len(blocks) and eqx.tree_equal(shape, _block_shape(blocks[end])):
            end += 1
        groups.append(Stacked(*stack_blocks(blocks[start:end], "group"), checkpoint_indices=tuple(range(start, end))))
        start = end
    if len(groups) == 1:
        return groups[0]
    return Grouped(tuple(groups))


def prestack(tree: Any, where: Callable[[Any], Sequence[Any]]) -> Any:
    """Replace each block list with its :class:`Stacked` or heterogeneous :class:`Grouped` view."""
    return eqx.tree_at(
        where,
        tree,
        replace_fn=lambda blocks: blocks if not blocks else group_blocks(blocks),
    )


def stack_blocks[B](blocks: Sequence[B] | Stacked, what: str) -> tuple[B, B]:
    """A stacked parameter view of identical blocks, and their shared static part (a `Stacked`'s own)."""
    if isinstance(blocks, Stacked):
        return blocks.params, blocks.static
    arrays, static = zip(*(eqx.partition(block, eqx.is_array) for block in blocks), strict=True)
    if any(not eqx.tree_equal(static[0], other) for other in static[1:]):
        raise ValueError(f"{what} scan requires blocks with identical static configuration")
    # tree.map/stack also enforce identical array structures, shapes and dtypes
    # (the latter is checked explicitly to avoid implicit parameter promotion).
    first = jax.tree.leaves(arrays[0])
    for block in arrays[1:]:
        if any(a.dtype != b.dtype for a, b in zip(first, jax.tree.leaves(block), strict=True)):
            raise ValueError(f"{what} scan requires matching parameter dtypes across blocks")
    # Host (numpy) blocks stack on the host: no per-shape device kernels to
    # compile, and the result is transferred once by the caller.
    xp = np if all(isinstance(leaf, np.ndarray) for leaf in first) else jnp
    return jax.tree.map(lambda *leaves: xp.stack(leaves), *arrays), static[0]


def scan_steps[C](
    step_fn: Callable[[C, Any], C],
    carry: C,
    xs: Any,
    *,
    remat: bool = False,
    unroll: int = 1,
    on_step: Callable[[Any, C], None] | None = None,
    n_steps: int | None = None,
) -> C:
    """Scan ``carry = step_fn(carry, x)`` over ``xs`` with optional rematerialization and per-step callback."""
    if on_step is None:

        def body(c: C, x: Any) -> tuple[C, None]:
            return step_fn(c, x), None

        out, _ = jax.lax.scan(jax.checkpoint(body) if remat else body, carry, xs, unroll=unroll)
        return out

    n = jax.tree.leaves(xs)[0].shape[0] if n_steps is None else n_steps

    def tracked_body(c: C, item: tuple[Any, Any]) -> tuple[C, None]:
        x, idx = item
        out = step_fn(c, x)
        on_step(idx, out)
        return out, None

    out, _ = jax.lax.scan(
        jax.checkpoint(tracked_body) if remat else tracked_body, carry, (xs, jnp.arange(n)), unroll=unroll
    )
    return out


def scan_blocks[B: eqx.Module, C](
    blocks: Sequence[B] | Stacked,
    carry: C,
    apply: Callable[[B, C], C],
    *,
    what: str = "block",
    remat: bool = False,
    unroll: int = 1,
    on_step: Callable[[Any, C], None] | None = None,
) -> C:
    """`for block in blocks: carry = apply(block, carry)`, traced once."""
    if not blocks:
        return carry
    stacked, static = stack_blocks(blocks, what)
    return scan_steps(
        lambda c, params: apply(eqx.combine(params, static), c),
        carry,
        stacked,
        remat=remat,
        unroll=unroll,
        on_step=on_step,
    )


def scan_stacked[B: eqx.Module, C](stacked: B, carry: C, apply: Callable[[B, C], C], *, unroll: int = 1) -> C:
    """`for block in stacked: carry = apply(block, carry)` over a pre-stacked block."""
    params, static = eqx.partition(stacked, eqx.is_array)

    def step(c: C, block: B) -> tuple[C, None]:
        return apply(eqx.combine(block, static), c), None

    carry, _ = jax.lax.scan(step, carry, params, unroll=unroll)
    return carry
