"""ESM-C sequence conditioning shim for Promera-2 (matching ESMFold2's LanguageModelShim)."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.esmfold2.model.embedders import SingleToPair
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm

__all__ = ["ESMCPairEmbedder", "ESMFold2LanguageModelShim", "SingleToPair"]


class ESMFold2LanguageModelShim(eqx.Module):
    """Learn an ESM-C layer mixture and project it to directed pair features."""

    base_z_mlp: list[SingleToPair | LayerNorm]
    base_z_linear: list[LayerNorm | Linear]
    base_z_combine: Float[Array, " num_layers_plus_1"]

    def __init__(self, pair_dim: int = 256, lm_dim: int = 2560, num_layers: int = 80, *, key: PRNGKeyArray) -> None:
        k_pair, k_linear = jax.random.split(key)
        self.base_z_mlp = [SingleToPair(pair_dim, pair_dim, pair_dim, key=k_pair), LayerNorm(pair_dim)]
        self.base_z_linear = [LayerNorm(lm_dim), Linear(lm_dim, pair_dim, key=k_linear, use_bias=False)]
        self.base_z_combine = jnp.zeros((num_layers + 1,), jnp.float32)

    def _combine_single(self, hidden_states: Float[Array, "n layers d_model"]) -> Float[Array, "n pair_dim"]:
        weights = jax.nn.softmax(self.base_z_combine.astype(jnp.float32))
        norm, proj = self.base_z_linear
        assert isinstance(norm, LayerNorm)
        assert isinstance(proj, Linear)
        # Linear has no bias, so combining layers before the projection avoids materializing [n, layers, pair_dim].
        normed = norm(hidden_states)
        combined = jnp.einsum("l,nld->nd", weights.astype(normed.dtype), normed)
        return proj(combined)

    def __call__(
        self,
        hidden_states: Float[Array, "n layers d_model"],
        *,
        lm_dropout: float = 0.0,
        dropout_key: PRNGKeyArray | None = None,
    ) -> Float[Array, "n n pair_dim"]:
        if lm_dropout > 0.0 and dropout_key is None:
            raise ValueError("lm_dropout > 0 requires dropout_key")
        lm_1d = self._combine_single(hidden_states)
        s2p = self.base_z_mlp[0]
        assert isinstance(s2p, SingleToPair)
        return s2p(
            lm_1d,
            post_layers=self.base_z_mlp[1:],
            dropout_key=dropout_key if lm_dropout > 0.0 else None,
            dropout_rate=lm_dropout,
        )


class ESMCPairEmbedder(eqx.Module):
    """Parameter-bearing wrapper matching checkpoint prefix ``esmc_pair_embedder.language_model.*``."""

    language_model: ESMFold2LanguageModelShim

    def __init__(self, pair_dim: int = 256, lm_dim: int = 2560, num_layers: int = 80, *, key: PRNGKeyArray) -> None:
        self.language_model = ESMFold2LanguageModelShim(pair_dim, lm_dim, num_layers, key=key)

    def __call__(
        self,
        hidden_states: Float[Array, "n layers d_model"],
        *,
        lm_dropout: float = 0.0,
        dropout_key: PRNGKeyArray | None = None,
    ) -> Float[Array, "n n pair_dim"]:
        return self.language_model(hidden_states, lm_dropout=lm_dropout, dropout_key=dropout_key)
