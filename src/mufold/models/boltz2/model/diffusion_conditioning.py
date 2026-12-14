from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.config import Dims, ScoreModelConfig
from mufold.models.boltz2.model.encoders import AtomEncoder
from mufold.nn.attention import project_pair_bias
from mufold.nn.conditioning import PairwiseConditioning
from mufold.nn.linear import linear
from mufold.nn.norm import LayerNorm
from mufold.nn.scan import Stacked, stack_blocks

__all__ = ["DiffusionConditioning", "DiffusionConditioningOutput", "project_pair_biases_heads_first"]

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


def _project(
    heads: list[list] | Stacked, x: Array, *, heads_first: bool = False, out_dtype: Any | None = None
) -> Array:
    if not heads:
        return jnp.zeros((0,) if heads_first else (*x.shape[:-1], 0), x.dtype if out_dtype is None else out_dtype)
    params, static = stack_blocks(heads, "diffusion_conditioning")

    # Map sequentially over stacked (LayerNorm, Linear) heads so XLA never materializes
    # all 24 [M, M, 128] LayerNorm copies simultaneously (up to 75 GiB at M=2560).
    def _apply(pair: Any) -> Array:
        norm, proj = eqx.combine(pair, static)
        return project_pair_bias(x, norm, proj, out_dtype=out_dtype, heads_first=heads_first)

    if len(heads) == 1:
        out = _apply(jax.tree.map(lambda a: a[0], params))
        return out[None] if heads_first else out
    out = jax.lax.map(jax.checkpoint(_apply, prevent_cse=False), params)
    return out if heads_first else jnp.moveaxis(out, 0, -2).reshape(*x.shape[:-1], -1)


def project_pair_biases_heads_first(heads: list[list] | Stacked, x: Array, *, out_dtype: Any | None = None) -> Array:
    """Project every layer's pair bias directly into `[depth, ..., h, q, k]`."""
    return _project(heads, x, heads_first=True, out_dtype=out_dtype)


class DiffusionConditioning(eqx.Module):
    pairwise_conditioner: PairwiseConditioning
    atom_encoder: AtomEncoder
    atom_enc_proj_z: list[list] | Stacked
    atom_dec_proj_z: list[list] | Stacked
    token_trans_proj_z: list[list] | Stacked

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

    def encode_pair_and_atoms(
        self,
        s_trunk: Float[Array, "M token_s"],
        z_trunk: Float[Array, "M M token_z"],
        relative_position_encoding: Float[Array, "M M token_z"] | None,
        feats: Feats,
        *,
        rel_pos: Any = None,
        project_token_bias: bool = True,
    ) -> tuple[DiffusionConditioningOutput, Float[Array, "M M token_z"]]:
        if relative_position_encoding is None:
            if rel_pos is None:
                raise ValueError("either relative_position_encoding or rel_pos must be provided")
            z = self.pairwise_conditioner(
                z_trunk, None, relpos_slice=lambda i0, size: rel_pos.row_slice(feats, i0, size)
            )
        else:
            z = self.pairwise_conditioner(z_trunk, relative_position_encoding)
        enc = self.atom_encoder(feats, s_trunk, z)
        token_bias = _project(self.token_trans_proj_z, z) if project_token_bias else jnp.empty((0,), z.dtype)
        return (
            DiffusionConditioningOutput(
                q=enc.q,
                c=enc.c,
                atom_enc_bias=_project(self.atom_enc_proj_z, enc.p),
                atom_dec_bias=_project(self.atom_dec_proj_z, enc.p),
                token_trans_bias=token_bias,
            ),
            z,
        )

    def __call__(
        self,
        s_trunk: Float[Array, "M token_s"],
        z_trunk: Float[Array, "M M token_z"],
        relative_position_encoding: Float[Array, "M M token_z"] | None,
        feats: Feats,
        *,
        rel_pos: Any = None,
    ) -> DiffusionConditioningOutput:
        return self.encode_pair_and_atoms(
            s_trunk, z_trunk, relative_position_encoding, feats, rel_pos=rel_pos, project_token_bias=True
        )[0]
