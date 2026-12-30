import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.esmfold2.model import embedders as esmfold2
from mufold.models.promera.config import Dims
from mufold.models.promera.model import trunk as promera
from mufold.models.promera2.config import ESMCConfig
from mufold.models.promera2.model.encoders import AtomAttentionEncoder
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm

__all__ = ["ESMCPairEmbedder", "InputEmbedder", "LanguageModelShim"]


class InputEmbedder(promera.InputEmbedder):
    anti_epitope_embedding: Embedding

    def __init__(self, dims: Dims, *, key: PRNGKeyArray) -> None:
        k_atom, k_anti = jax.random.split(key)
        self.atom_attention_encoder = AtomAttentionEncoder(dims, 0, 4, key=k_atom)
        self.anti_epitope_embedding = Embedding(2, dims.token_s, key=k_anti)
        self.mask_std_feats = True

    def __call__(self, feats: dict[str, Array]) -> Float[Array, "n s_in"]:
        s = super().__call__(feats)
        anti = self.anti_epitope_embedding(feats["is_anti_epitope"])
        return s.at[:, : anti.shape[-1]].add(anti.astype(s.dtype))


class LanguageModelShim(esmfold2.LanguageModelShim):
    """ESMFold2's ESM-C pair embedding, except that a one-token input is valid."""

    def __init__(self, dims: Dims, cfg: ESMCConfig, *, key: PRNGKeyArray) -> None:
        super().__init__(dims.token_z, cfg.lm_dim, cfg.num_layers, key=key)

    def _combine_single(self, hidden_states: Float[Array, "n layers d_model"]) -> Float[Array, "n d_z"]:
        norm, project = self.base_z_linear
        assert isinstance(norm, LayerNorm)
        assert isinstance(project, Linear)
        normed = norm(hidden_states)
        weights = jax.nn.softmax(self.base_z_combine).astype(normed.dtype)
        return project(jnp.einsum("l,nld->nd", weights, normed))


class ESMCPairEmbedder(eqx.Module):
    """Holds the `esmc_pair_embedder.language_model.*` checkpoint prefix."""

    language_model: LanguageModelShim

    def __init__(self, dims: Dims, cfg: ESMCConfig, *, key: PRNGKeyArray) -> None:
        self.language_model = LanguageModelShim(dims, cfg, key=key)
