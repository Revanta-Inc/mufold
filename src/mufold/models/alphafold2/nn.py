import functools
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import GetAttrKey, SequenceKey
from jaxtyping import Array, DTypeLike, Float, PRNGKeyArray, PyTree

from mufold.convert import load_weights
from mufold.nn.precision import cast as cast_projection

__all__ = [
    "CHUNK_BUDGET_BYTES",
    "HAIKU_ALIASES",
    "LayerNorm",
    "Linear",
    "bfloat16_params",
    "chunk_size",
    "chunked",
    "haiku_key",
    "load_params",
    "stacked",
]

# Haiku scope names that are not Python identifiers, keyed by the field name
# that stands in for them. `~_relative_encoding` is the multimer's relative
# position encoding (a Haiku method scope); `__layer_stack_no_state` is the
# scope `layer_stack` opens around the monomer's template pair stack, which
# Python would name-mangle if it were written as a field.
HAIKU_ALIASES = {
    "relative_encoding": "~_relative_encoding",
    "layer_stack_no_state": "__layer_stack_no_state",
}


def haiku_key(path: tuple[Any, ...], scope: str = "alphafold") -> str:
    """Render a key path as a Haiku parameter name, `<scope>/<modules>//<param>`."""
    parts = [scope] if scope else []
    for entry in path:
        match entry:
            case GetAttrKey(name=name):
                parts.append(HAIKU_ALIASES.get(name, name))
            case SequenceKey(idx=idx):
                parts[-1] = f"{parts[-1]}_{idx}"
            case _:
                raise TypeError(f"unsupported key path entry {entry!r}")
    *modules, param = parts
    return "/".join(modules) + "//" + param


def load_params(
    model: PyTree,
    source: Path | str | Mapping[str, np.ndarray],
    *,
    scope: str = "alphafold",
    **kwargs: Any,
) -> PyTree:
    return load_weights(model, source, key_fn=functools.partial(haiku_key, scope=scope), prefix=scope, **kwargs)


type Initializer = Literal["linear", "relu", "glorot", "zeros"]


def _init(name: Initializer, key: PRNGKeyArray, in_shape: tuple[int, ...], out_shape: tuple[int, ...]) -> Array:
    shape = (*in_shape, *out_shape)
    if name == "zeros":
        return jnp.zeros(shape)
    axes = {
        "in_axis": tuple(range(len(in_shape))),
        "out_axis": tuple(range(len(in_shape), len(shape))),
    }
    initializer = {
        "linear": jax.nn.initializers.variance_scaling(1.0, "fan_in", "truncated_normal", **axes),
        "relu": jax.nn.initializers.variance_scaling(2.0, "fan_in", "truncated_normal", **axes),
        "glorot": jax.nn.initializers.variance_scaling(1.0, "fan_avg", "uniform", **axes),
    }[name]
    return initializer(key, shape)


class Linear(eqx.Module):
    """An einsum over the trailing `num_input_dims` axes."""

    weights: Float[Array, "..."]
    bias: Float[Array, "..."] | None
    num_input_dims: int = eqx.field(static=True)
    precision: Any = eqx.field(static=True)

    def __init__(
        self,
        in_shape: int | tuple[int, ...],
        out_shape: int | tuple[int, ...],
        *,
        key: PRNGKeyArray,
        use_bias: bool = True,
        initializer: Initializer = "linear",
        bias_init: float = 0.0,
        precision: jax.lax.Precision | None = None,
    ) -> None:
        in_shape = (in_shape,) if isinstance(in_shape, int) else tuple(in_shape)
        out_shape = (out_shape,) if isinstance(out_shape, int) else tuple(out_shape)
        self.weights = _init(initializer, key, in_shape, out_shape)
        self.bias = jnp.full(out_shape, bias_init) if use_bias else None
        self.num_input_dims = len(in_shape)
        self.precision = precision

    def __call__(self, x: Float[Array, "..."]) -> Float[Array, "..."]:
        n_out = self.weights.ndim - self.num_input_dims
        ins, outs = "abcde"[: self.num_input_dims], "hijkl"[:n_out]
        dtype = jnp.result_type(x, self.weights)
        x, weight, bias = cast_projection(x, self.weights, self.bias)
        out = jnp.einsum(f"...{ins},{ins}{outs}->...{outs}", x, weight, precision=self.precision)
        return (out if bias is None else out + bias).astype(dtype)


class LayerNorm(eqx.Module):
    """`common_modules.LayerNorm` over the last axis, in Haiku's arithmetic order."""

    scale: Float[Array, " c"] | None
    offset: Float[Array, " c"] | None
    eps: float = eqx.field(static=True)
    fast_variance: bool = eqx.field(static=True)

    def __init__(
        self,
        c: int,
        *,
        create_scale: bool = True,
        create_offset: bool = True,
        eps: float = 1e-5,
        fast_variance: bool = False,
    ) -> None:
        self.scale = jnp.ones((c,)) if create_scale else None
        self.offset = jnp.zeros((c,)) if create_offset else None
        self.eps = eps
        self.fast_variance = fast_variance

    def __call__(self, x: Float[Array, "... c"]) -> Float[Array, "... c"]:
        dtype = x.dtype
        if dtype == jnp.bfloat16:
            x = x.astype(jnp.float32)
        mean = jnp.mean(x, axis=-1, keepdims=True)
        if self.fast_variance:
            variance = jnp.mean(jnp.square(x), axis=-1, keepdims=True) - jnp.square(mean)
        else:
            variance = jnp.var(x, axis=-1, keepdims=True)
        inv = jax.lax.rsqrt(variance + self.eps)
        if self.scale is not None:
            inv = self.scale.astype(x.dtype) * inv
        out = inv * (x - mean)
        if self.offset is not None:
            out = out + self.offset.astype(x.dtype)
        return out.astype(dtype)


def stacked[M: eqx.Module](n: int, make: Callable[[PRNGKeyArray], M], key: PRNGKeyArray) -> M:
    """`n` copies of a block as ONE block whose every array leaf has a leading layer axis."""
    return eqx.filter_vmap(make)(jax.random.split(key, n))


def bfloat16_params(tree: PyTree, dtype: DTypeLike = jnp.bfloat16) -> PyTree:
    """Cast every floating parameter to `dtype`, except LayerNorms'."""

    def cast(x: Any) -> Any:
        if isinstance(x, LayerNorm):
            return x
        return x.astype(dtype) if eqx.is_inexact_array(x) else x

    return jax.tree.map(cast, tree, is_leaf=lambda x: isinstance(x, LayerNorm))


# Maximum bytes per chunked attention, transition, or outer-product intermediate.
CHUNK_BUDGET_BYTES = 1 << 25  # 32 MiB


def chunk_size(n: int, bytes_per_item: int, budget: int | None = None) -> int | None:
    """Items per chunk so each chunk stays within `budget`, or None when all `n` fit."""
    budget = CHUNK_BUDGET_BYTES if budget is None else budget
    if n * bytes_per_item <= budget:
        return None
    return max(1, budget // bytes_per_item)


def chunked(fn: Callable[..., Any], args: tuple[Any, ...], axes: tuple[int | None, ...], chunk: int | None) -> Any:
    """`fn(*args)`, evaluated over chunks of the mapped axes one at a time."""
    if chunk is None:
        return fn(*args)
    n = next(a.shape[ax] for a, ax in zip(args, axes, strict=True) if ax is not None)
    if n <= chunk:
        return fn(*args)
    num_full, remainder = divmod(n, chunk)

    def call(start: Any, size: int) -> Any:
        sliced = [
            a if ax is None else jax.lax.dynamic_slice_in_dim(a, start, size, ax)
            for a, ax in zip(args, axes, strict=True)
        ]
        return fn(*sliced)

    shapes = jax.eval_shape(lambda: call(0, chunk))
    buffers = jax.tree.map(lambda s: jnp.zeros((n, *s.shape[1:]), s.dtype), shapes)

    def body(buffers: Any, i: Array) -> tuple[Any, None]:
        start = i * chunk
        out = call(start, chunk)
        update = jax.tree.map(lambda b, o: jax.lax.dynamic_update_slice_in_dim(b, o, start, 0), buffers, out)
        return update, None

    buffers, _ = jax.lax.scan(body, buffers, jnp.arange(num_full))
    if remainder:
        start = num_full * chunk
        out = call(start, remainder)
        buffers = jax.tree.map(lambda b, o: jax.lax.dynamic_update_slice_in_dim(b, o, start, 0), buffers, out)
    return buffers
