import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.model.encoders import AtomAttentionEncoder, AtomEncoder
from mufold.models.nesso1.config import Dims, EmbedderConfig
from mufold.models.nesso1.model.encoders import NUM_CHAIN_TYPES, NUM_TOKENS, atom_encoder, atom_index
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm

__all__ = ["InputEmbedder"]

type Feats = dict[str, Array]


def _run(layers: list, x: Array) -> Array:
    for layer in layers:
        x = layer(x)
    return x


class InputEmbedder(eqx.Module):
    """Atom encoder -> atom attention -> `+ res_type`."""

    atom_encoder: AtomEncoder
    atom_enc_proj_z: list  # nn.Sequential(LayerNorm, Linear(bias=False))
    atom_attention_encoder: AtomAttentionEncoder
    res_type_encoding: Linear
    cyclic_conditioning_init: Linear | None
    mol_type_conditioning_init: Embedding | None

    def __init__(self, dims: Dims, cfg: EmbedderConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 6)
        self.atom_encoder = atom_encoder(dims, cfg, key=keys[0])
        self.atom_enc_proj_z = [
            LayerNorm(dims.atom_z),
            linear(dims.atom_z, cfg.atom_encoder_depth * cfg.atom_encoder_heads, keys[1]),
        ]
        self.atom_attention_encoder = AtomAttentionEncoder(
            dims.atom_s,
            dims.token_s,
            dims.atoms_per_window_queries,
            dims.atoms_per_window_keys,
            cfg.atom_encoder_depth,
            cfg.atom_encoder_heads,
            structure_prediction=False,
            key=keys[2],
        )
        self.res_type_encoding = linear(NUM_TOKENS, dims.token_s, keys[3])
        # Both off in the release, so neither tensor is in the checkpoint.
        self.cyclic_conditioning_init = linear(1, dims.token_s, keys[4], init="zeros") if cfg.add_cyclic_flag else None
        self.mol_type_conditioning_init = (
            Embedding(NUM_CHAIN_TYPES, dims.token_s, key=keys[5], zero_init=True) if cfg.add_mol_type_feat else None
        )

    def __call__(self, feats: Feats) -> Float[Array, "n token_s"]:
        enc = self.atom_encoder(feats)
        biases = self.atom_attention_encoder.atom_encoder.pair_biases(_run(self.atom_enc_proj_z, enc.p))
        a, _ = self.atom_attention_encoder(atom_index(feats), enc.q, enc.c, biases)

        s = a + self.res_type_encoding(feats["res_type"].astype(jnp.float32))
        if self.cyclic_conditioning_init is not None:
            cyclic = jnp.minimum(feats["cyclic_period"].astype(jnp.float32), 1.0)[:, None]
            s = s + self.cyclic_conditioning_init(cyclic)
        if self.mol_type_conditioning_init is not None:
            s = s + self.mol_type_conditioning_init(feats["mol_type"])
        return s
