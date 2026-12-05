"""Weight matrices use (out_features, in_features) order."""

from typing import Literal

import jax.numpy as jnp
from jax.nn.initializers import Initializer, variance_scaling
from jaxtyping import Array, DTypeLike, Float, PRNGKeyArray

__all__ = ["InitName", "init_weight"]

type InitName = Literal["default", "relu", "zeros", "glorot", "gating", "final", "normal"]

# torch stores weights as (out, in); JAX initializers assume (in, out).
_FAN_AXES = {"in_axis": -1, "out_axis": -2}

# JAX already rescales the truncated normal to the requested standard deviation.
_INITIALIZERS: dict[str, Initializer] = {
    "default": variance_scaling(1.0, "fan_in", "truncated_normal", **_FAN_AXES),
    "relu": variance_scaling(2.0, "fan_in", "truncated_normal", **_FAN_AXES),
    "glorot": variance_scaling(1.0, "fan_avg", "uniform", **_FAN_AXES),
    "normal": variance_scaling(1.0, "fan_in", "normal", **_FAN_AXES),
}


def init_weight(
    name: InitName,
    shape: tuple[int, ...],
    key: PRNGKeyArray,
    dtype: DTypeLike = jnp.float32,
) -> Float[Array, "..."]:
    """Draw a weight matrix of `shape` under the named scheme."""
    if name in ("zeros", "gating", "final"):
        return jnp.zeros(shape, dtype)
    try:
        return _INITIALIZERS[name](key, shape, dtype)
    except KeyError:
        raise ValueError(f"unknown initializer {name!r}") from None
