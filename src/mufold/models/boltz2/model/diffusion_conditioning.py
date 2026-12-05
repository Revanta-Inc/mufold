from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.config import Dims, ScoreModelConfig
from mufold.models.boltz2.model.encoders import AtomEncoder
from mufold.nn.conditioning import PairwiseConditioning
from mufold.nn.linear import linear
from mufold.nn.norm import LayerNorm

__all__ = ["DiffusionConditioning", "DiffusionConditioningOutput"]

type Feats = dict[str, Array]


class DiffusionConditioningOutput(NamedTuple):
    q: Float[Array, "N atom_s"]
    c: Float[Array, "N atom_s"]
    atom_enc_bias: Float[Array, "K W H enc"]  # enc = atom_encoder_depth * heads
    atom_dec_bias: Float[Array, "K W H dec"]
    token_trans_bias: Float[Array, "M M tok"]  # tok = token_transformer_depth * heads


def _heads(c_in: int, n_heads: int, depth: int, key: PRNGKeyArray) -> list[list]:
    """``depth`` x ``nn.Sequential(LayerNorm(c_in), Linear(c_in, n_heads, bias=False))``."""
    return [[LayerNorm(c_in), linear(c_in, n_heads, k)] for k in jax.random.split(key, depth)]


def _project(heads: list[list], x: Array) -> Array:
    if not heads:
        return jnp.zeros((*x.shape[:-1], 0), x.dtype)
    if len(heads) == 1:
        norm, proj = heads[0]
        return proj(norm(x))
    # Map sequentially over stacked (LayerNorm, Linear) heads so XLA never materializes
    # all 24 [M, M, 128] LayerNorm copies simultaneously (up to 75 GiB at M=2560).
    norms, projs = zip(*heads, strict=True)
    _, norm_static = eqx.partition(norms[0], eqx.is_array)
    _, proj_static = eqx.partition(projs[0], eqx.is_array)
    stacked_norms = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *(eqx.filter(n, eqx.is_array) for n in norms))
    stacked_projs = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *(eqx.filter(p, eqx.is_array) for p in projs))
    body = jax.checkpoint(
        lambda pair: eqx.combine(pair[1], proj_static)(eqx.combine(pair[0], norm_static)(x)),
        prevent_cse=False,
    )
    out = jax.lax.map(body, (stacked_norms, stacked_projs))
    return jnp.moveaxis(out, 0, -2).reshape(*x.shape[:-1], -1)


class DiffusionConditioning(eqx.Module):
    pairwise_conditioner: PairwiseConditioning
    atom_encoder: AtomEncoder
    atom_enc_proj_z: list[list]
    atom_dec_proj_z: list[list]
    token_trans_proj_z: list[list]

    def __init__(self, dims: Dims, cfg: ScoreModelConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 5)
        self.pairwise_conditioner = PairwiseConditioning(
            dims.token_z, dims.token_z, cfg.conditioning_transition_layers, key=keys[0]
        )
        self.atom_encoder = AtomEncoder(
            dims.atom_s,
            dims.atom_z,
            dims.token_s,
            dims.token_z,
            dims.atoms_per_window_queries,
            dims.atoms_per_window_keys,
            dims.atom_feature_dim,
            structure_prediction=True,
            key=keys[1],
        )
        self.atom_enc_proj_z = _heads(dims.atom_z, cfg.atom_encoder_heads, cfg.atom_encoder_depth, keys[2])
        self.atom_dec_proj_z = _heads(dims.atom_z, cfg.atom_decoder_heads, cfg.atom_decoder_depth, keys[3])
        self.token_trans_proj_z = _heads(
            dims.token_z, cfg.token_transformer_heads, cfg.token_transformer_depth, keys[4]
        )

    def __call__(
        self,
        s_trunk: Float[Array, "M token_s"],
        z_trunk: Float[Array, "M M token_z"],
        relative_position_encoding: Float[Array, "M M token_z"],
        feats: Feats,
    ) -> DiffusionConditioningOutput:
        z = self.pairwise_conditioner(z_trunk, relative_position_encoding)
        enc = self.atom_encoder(feats, s_trunk, z)
        return DiffusionConditioningOutput(
            q=enc.q,
            c=enc.c,
            atom_enc_bias=_project(self.atom_enc_proj_z, enc.p),
            atom_dec_bias=_project(self.atom_dec_proj_z, enc.p),
            token_trans_bias=_project(self.token_trans_proj_z, z),
        )
