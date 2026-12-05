import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.model.encoders import (
    AtomAttentionEncoder,
    AtomEncoder,
    AtomEncoding,
    AtomIndex,
    atom_index,
    token_atom_features,
)
from mufold.models.boltz2.model.trunk import RelativePositionEncoder
from mufold.models.nesso1.config import Dims, EmbedderConfig
from mufold.nn.conditioning import PairwiseConditioning

__all__ = [
    "ATOM_FEATURE_DIM",
    "NUM_CHAIN_TYPES",
    "NUM_TOKENS",
    "AtomAttentionEncoder",
    "AtomEncoder",
    "AtomEncoding",
    "AtomIndex",
    "PairwiseConditioning",
    "RelativePositionEncoder",
    "atom_encoder",
    "atom_features",
    "atom_index",
    "relative_position_encoder",
    "token_atom_features",
]

type Feats = dict[str, Array]

NUM_TOKENS = 33  # const.num_tokens
NUM_CHAIN_TYPES = 4  # len(const.chain_type_ids)
ATOM_FEATURE_DIM = 390  # what embed_atom_features.weight's second axis must be


def atom_features(feats: Feats) -> Float[Array, "N 390"]:
    n = feats["ref_pos"].shape[0]
    f32 = jnp.float32
    return jnp.concatenate(
        [
            feats["ref_pos"].astype(f32),
            feats["ref_element"].astype(f32),
            feats["ref_atom_name_chars"].reshape(n, 4 * 64).astype(f32),
            feats["ref_charge"][:, None].astype(f32),
            feats["ref_chirality"][:, None].astype(f32),
            feats["ref_hybridization"][:, None].astype(f32),
        ],
        axis=-1,
    )


def atom_encoder(dims: Dims, cfg: EmbedderConfig, *, key: PRNGKeyArray) -> AtomEncoder:
    if cfg.use_no_atom_char or not cfg.add_additional_atom_features:
        raise ValueError(
            "the released checkpoint fixes the 390-column layout "
            "(use_no_atom_char=False, add_additional_atom_features=True); "
            f"got {cfg.use_no_atom_char=}, {cfg.add_additional_atom_features=}"
        )
    return AtomEncoder(
        dims.atom_s,
        dims.atom_z,
        dims.token_s,
        dims.token_z,
        dims.atoms_per_window_queries,
        dims.atoms_per_window_keys,
        dims.atom_feature_dim,
        structure_prediction=False,
        features=atom_features,
        key=key,
    )


def relative_position_encoder(token_z: int, *, key: PRNGKeyArray) -> RelativePositionEncoder:
    """`RelativePositionEncoder(token_z)` with Nesso's defaults."""
    return RelativePositionEncoder(token_z, fix_sym_check=False, cyclic_pos_enc=False, key=key)
