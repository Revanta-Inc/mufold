import equinox as eqx
import jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm

__all__ = ["AdaptiveLayerNorm"]


class AdaptiveLayerNorm(eqx.Module):
    layernorm_a: LayerNorm
    layernorm_s: LayerNorm
    linear_s: Linear
    linear_nobias_s: Linear

    def __init__(self, c_a: int = 768, c_s: int = 384, *, key: PRNGKeyArray) -> None:
        key_scale, key_shift = jax.random.split(key)
        self.layernorm_a = LayerNorm(c_a, create_scale=False, create_offset=False)
        self.layernorm_s = LayerNorm(c_s, create_offset=False)
        self.linear_s = Linear(c_s, c_a, key=key_scale, initializer="zeros")
        self.linear_nobias_s = Linear(c_s, c_a, key=key_shift, use_bias=False, initializer="zeros")

    def condition(self, s: Float[Array, "... n c_s"]) -> tuple[Float[Array, "... n c_a"], Float[Array, "... n c_a"]]:
        """The `(scale, shift)` that `s` contributes, which depends on `s` alone."""
        s = self.layernorm_s(s)
        return jax.nn.sigmoid(self.linear_s(s)), self.linear_nobias_s(s)

    def modulate(
        self,
        a: Float[Array, "... n c_a"],
        condition: tuple[Float[Array, "... n c_a"], Float[Array, "... n c_a"]],
    ) -> Float[Array, "... n c_a"]:
        scale, shift = condition
        return scale * self.layernorm_a(a) + shift

    def __call__(
        self,
        a: Float[Array, "... n c_a"],
        s: Float[Array, "... n c_s"],
    ) -> Float[Array, "... n c_a"]:
        return self.modulate(a, self.condition(s))
