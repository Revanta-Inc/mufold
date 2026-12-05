import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, Int, PRNGKeyArray

__all__ = ["Embedding", "wrap_cyclic_offset"]


def wrap_cyclic_offset(diff: Array, cyclic_period: Int[Array, "... m"]) -> Array:
    """Wrap same-chain residue offsets modulo ``cyclic_period`` into ``[-P/2, P/2]`` where ``cyclic_period > 0``."""
    period = cyclic_period[..., :, None]
    safe_p = jnp.where(period > 0, period, 1).astype(jnp.float32)
    d = diff.astype(jnp.float32)
    wrapped = (d - safe_p * jnp.round(d / safe_p)).astype(diff.dtype)
    return jnp.where(period > 0, wrapped, diff)


class Embedding(eqx.Module):
    """A `[num_embeddings, features]` table, indexed by arbitrary-shaped ints."""

    weight: Float[Array, "num_embeddings features"]

    def __init__(
        self,
        num_embeddings: int,
        features: int,
        *,
        key: PRNGKeyArray,
        zero_init: bool = False,
        dtype: DTypeLike = jnp.float32,
    ) -> None:
        self.weight = (
            jnp.zeros((num_embeddings, features), dtype)
            if zero_init
            else jax.random.normal(key, (num_embeddings, features), dtype)
        )

    @property
    def num_embeddings(self) -> int:
        return self.weight.shape[0]

    def __call__(self, idx: Int[Array, "..."]) -> Float[Array, "... features"]:
        return self.weight[idx]
