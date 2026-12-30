from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera.config import Dims
from mufold.models.promera.model import encoders as promera
from mufold.models.promera.model.encoders import AtomContext, Feats, _run
from mufold.models.promera2.model.rope import Rope
from mufold.models.promera2.model.transformers import AtomTransformer, Conditions
from mufold.nn.atoms import broadcast_to_atoms, mean_over_atoms, mean_over_token_atoms
from mufold.nn.precision import autocast

__all__ = ["AtomAttentionDecoder", "AtomAttentionEncoder"]


class AtomAttentionEncoder(promera.AtomAttentionEncoder):
    """Promera's atom encoder without single trunk conditioning (`s_to_c_trans`) and with 3D RoPE."""

    atom_encoder: AtomTransformer  # ty: ignore[incompatible-attribute-override]
    _transformer = AtomTransformer

    def __init__(self, dims: Dims, depth: int, heads: int, *, key: PRNGKeyArray) -> None:
        super().__init__(
            dims.atom_s,
            dims.atom_z,
            dims.token_s,
            dims.token_z,
            dims.atoms_per_window_queries,
            dims.atoms_per_window_keys,
            dims.atom_feature_dim,
            depth,
            heads,
            structure_prediction=depth > 0,
            key=key,
        )
        self.s_to_c_trans = None

    def __call__(  # ty: ignore[incompatible-method-override]
        self,
        feats: Feats,
        ctx: AtomContext,
        biases: Array | None = None,
        r: Float[Array, "S N 3"] | None = None,
        rope: Rope | None = None,
        conditions: Conditions | None = None,
    ) -> tuple[Array, Array]:
        q = ctx.q[None]
        atom_mask = feats["atom_pad_mask"]
        if self.structure_prediction:
            assert r is not None
            assert rope is not None
            assert biases is not None
            assert conditions is not None
            assert self.r_to_q_trans is not None
            with autocast(None):
                r_to_q = self.r_to_q_trans(r.astype(jnp.float32))
                q = q.astype(jnp.float32) + r_to_q * atom_mask.astype(jnp.float32)[:, None]
            q = self.atom_encoder(q, biases, atom_mask, rope, conditions)

        with autocast(None):
            q_to_a = _run(self.atom_to_token_trans, q.astype(jnp.float32))
            if "token_atom_index" in feats:
                a = mean_over_token_atoms(q_to_a, feats["token_atom_index"], feats["token_atom_mask"])
            else:
                a = mean_over_atoms(q_to_a, feats["atom_to_token"], atom_mask, feats["restype"].shape[0])
        return a, q

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (*super()._fp32_subtrees(), self.atom_to_token_trans)


class AtomAttentionDecoder(promera.AtomAttentionDecoder):
    """Promera's atom decoder with 3D RoPE."""

    atom_decoder: AtomTransformer  # ty: ignore[incompatible-attribute-override]
    _transformer = AtomTransformer

    def __init__(self, dims: Dims, depth: int, heads: int, *, key: PRNGKeyArray) -> None:
        super().__init__(
            dims.atom_s,
            dims.atom_z,
            dims.token_s,
            dims.atoms_per_window_queries,
            dims.atoms_per_window_keys,
            depth,
            heads,
            key=key,
        )

    def __call__(  # ty: ignore[incompatible-method-override]
        self, a: Array, q: Array, biases: Array, feats: Feats, rope: Rope, conditions: Conditions
    ) -> Float[Array, "S N 3"]:
        atom_mask = feats["atom_pad_mask"]
        with autocast(None):
            a_to_q = self.a_to_q_trans(a.astype(jnp.float32))
            q = q.astype(jnp.float32) + broadcast_to_atoms(a_to_q, feats["atom_to_token"], atom_mask)
        q = self.atom_decoder(q, biases, atom_mask, rope, conditions)
        with autocast(None):
            return _run(self.atom_feat_to_atom_pos_update, q.astype(jnp.float32))
