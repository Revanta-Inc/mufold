import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float

__all__ = ["LayerNorm"]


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
        x32 = x.astype(jnp.float32)
        mean = x32.mean(axis=-1, keepdims=True)
        centered = x32 - mean
        variance = jnp.mean(jnp.square(centered), axis=-1, keepdims=True)
        out = centered * jax.lax.rsqrt(variance + self.eps)
        if self.weight is not None:
            out = out * self.weight.astype(jnp.float32)
        if self.bias is not None:
            out = out + self.bias.astype(jnp.float32)
        return out.astype(x.dtype)
