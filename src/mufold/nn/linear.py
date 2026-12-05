import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, PRNGKeyArray

from mufold.nn._init import InitName, init_weight
from mufold.nn.precision import cast

__all__ = ["Linear", "linear"]


class Linear(eqx.Module):
    weight: Float[Array, "out_features in_features"]
    bias: Float[Array, " out_features"] | None
    precision: DTypeLike | None = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        key: PRNGKeyArray,
        use_bias: bool = True,
        initializer: InitName = "default",
        bias_init: float | None = None,
        precision: DTypeLike | None = None,
        dtype: DTypeLike = jnp.float32,
    ) -> None:
        self.weight = init_weight(initializer, (out_features, in_features), key, dtype)
        if bias_init is None:
            bias_init = 1.0 if initializer == "gating" else 0.0
        self.bias = jnp.full((out_features,), bias_init, dtype) if use_bias else None
        self.precision = precision

    @property
    def in_features(self) -> int:
        return self.weight.shape[-1]

    @property
    def out_features(self) -> int:
        return self.weight.shape[-2]

    def __call__(self, x: Float[Array, "... in_features"]) -> Float[Array, "... out_features"]:
        if self.precision is None:
            # Under mufold.nn.precision.autocast, inputs and weights go to the
            # compute dtype, like a torch.nn.Linear under torch.autocast.
            return self._apply(*cast(x, self.weight, self.bias))
        bias = None if self.bias is None else self.bias.astype(self.precision)
        out = self._apply(x.astype(self.precision), self.weight.astype(self.precision), bias)
        return out.astype(x.dtype)

    @staticmethod
    def _apply(
        x: Float[Array, "... c_in"],
        weight: Float[Array, "c_out c_in"],
        bias: Float[Array, " c_out"] | None,
    ) -> Float[Array, "... c_out"]:
        out = x @ weight.T
        return out if bias is None else out + bias


def linear(c_in: int, c_out: int, key: PRNGKeyArray, *, bias: bool = False, init: InitName = "default") -> Linear:
    return Linear(c_in, c_out, key=key, use_bias=bias, initializer=init)
