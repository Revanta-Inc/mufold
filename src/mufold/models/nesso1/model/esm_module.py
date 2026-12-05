import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.nesso1.config import EsmConfig
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm

__all__ = ["ESMModule"]


def _relu(x: Array) -> Array:
    return jax.nn.relu(x)


def _identity(x: Array) -> Array:
    return x


class ESMModule(eqx.Module):
    """`z + (esm_z_1(s)[:, None] + esm_z_2(s)[None, :]) * pair_mask`."""

    esm_layer_weights: Float[Array, " esm_num_layers"] | None
    esm_mlp: list  # nn.Sequential(LayerNorm, Linear, ReLU, Dropout, Linear)
    s_inputs_proj: Linear
    esm_z_1: Linear
    esm_z_2: Linear

    def __init__(self, token_s: int, token_z: int, cfg: EsmConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 5)
        self.esm_layer_weights = jnp.zeros((cfg.esm_num_layers,)) if cfg.use_esm_all_layers else None
        self.esm_mlp = [
            LayerNorm(cfg.esm_embed_dim),
            linear(cfg.esm_embed_dim, token_s, keys[0], bias=True),
            eqx.nn.Lambda(_relu),
            eqx.nn.Lambda(_identity),
            linear(token_s, token_s, keys[1], bias=True),
        ]
        self.s_inputs_proj = linear(token_s, token_s, keys[2], bias=True, init="zeros")
        self.esm_z_1 = linear(token_s, token_z, keys[3], init="gating")
        self.esm_z_2 = linear(token_s, token_z, keys[4], init="gating")

    def __call__(
        self,
        z: Float[Array, "n n token_z"],
        s_inputs: Float[Array, "n token_s"],
        s_esm: Float[Array, "n esm_embed_dim"] | Float[Array, "n L esm_embed_dim"],
        pair_mask: Float[Array, "n n"],
    ) -> Float[Array, "n n token_z"]:
        if s_esm.ndim == 3 and self.esm_layer_weights is not None:
            weights = jax.nn.softmax(self.esm_layer_weights, axis=0)
            s_esm = jnp.einsum("nld,l->nd", s_esm, weights)

        s_esm_proj = s_esm
        for layer in self.esm_mlp:
            s_esm_proj = layer(s_esm_proj)
        s = self.s_inputs_proj(s_inputs) + s_esm_proj

        left = self.esm_z_1(s)
        right = self.esm_z_2(s)
        delta_z = left[:, None, :] + right[None, :, :]
        return z + delta_z * pair_mask[..., None]
