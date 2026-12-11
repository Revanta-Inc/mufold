import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float

__all__ = ["LayerNorm", "layer_norm"]


def layer_norm(
    x: Float[Array, "... c"],
    weight: Float[Array, " c"] | None,
    bias: Float[Array, " c"] | None,
    eps: float = 1e-5,
    *,
    fast_variance: bool = False,
    axis: int = -1,
) -> Float[Array, "... c"]:
    """Functional form of ``LayerNorm``, float32 statistics included."""
    x32 = x.astype(jnp.float32)
    mean = x32.mean(axis=axis, keepdims=True)
    centered = x32 - mean
    if fast_variance:
        variance = jnp.mean(jnp.square(x32), axis, keepdims=True) - jnp.square(mean)
    else:
        variance = jnp.mean(jnp.square(centered), axis, keepdims=True)
    out = centered * jax.lax.rsqrt(variance + eps)
    shape = [1] * x.ndim
    shape[axis] = -1
    if weight is not None:
        out = out * weight.astype(jnp.float32).reshape(shape)
    if bias is not None:
        out = out + bias.astype(jnp.float32).reshape(shape)
    return out.astype(x.dtype)


class LayerNorm(eqx.Module):
    """Layer norm over the final axis, with independently optional scale and offset."""

    weight: Float[Array, " c"] | None
    bias: Float[Array, " c"] | None
    eps: float = eqx.field(static=True)

    def __init__(
        self,
        c_in: int,
        *,
        create_scale: bool = True,
        create_offset: bool = True,
        eps: float = 1e-5,
        dtype: DTypeLike = jnp.float32,
    ) -> None:
        self.weight = jnp.ones((c_in,), dtype) if create_scale else None
        self.bias = jnp.zeros((c_in,), dtype) if create_offset else None
        self.eps = eps

    def __call__(self, x: Float[Array, "... c"]) -> Float[Array, "... c"]:
        return layer_norm(x, self.weight, self.bias, self.eps)
