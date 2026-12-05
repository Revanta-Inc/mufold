from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype

__all__ = [
    "STRUCTURAL_TOKEN_ROLES",
    "StructuralPairFeatures",
    "StructuralTokenExpander",
    "present_role_pairs",
]

type MlpLayer = LayerNorm | Linear | eqx.nn.Lambda

STRUCTURAL_TOKEN_ROLES = {
    "atom": 0,
    "protein_bb": 1,
    "protein_sc": 2,
    "dna_bb": 3,
    "dna_base": 4,
    "rna_bb": 5,
    "rna_base": 6,
}
BACKBONE_ROLES = (
    STRUCTURAL_TOKEN_ROLES["protein_bb"],
    STRUCTURAL_TOKEN_ROLES["dna_bb"],
    STRUCTURAL_TOKEN_ROLES["rna_bb"],
)
SIDECHAIN_ROLE = STRUCTURAL_TOKEN_ROLES["protein_sc"]
BASE_ROLES = (STRUCTURAL_TOKEN_ROLES["dna_base"], STRUCTURAL_TOKEN_ROLES["rna_base"])

# Role-pair categories, in the order the embedding tables index them. 7 is the
# catch-all for any pair not covered below.
N_ROLE_PAIR_TYPES = 8


class StructuralPairFeatures(eqx.Module):
    same_parent_residue: Bool[Array, "n n"]
    same_residue_twin: Bool[Array, "n n"]
    prev_bb_chain: Bool[Array, "n n"]
    next_bb_chain: Bool[Array, "n n"]
    role_pair_type: Int[Array, "n n"]
    same_chain: Bool[Array, "n n"]
    same_polymer_type: Bool[Array, "n n"]


def build_pair_features(
    role: Int[Array, " n"],
    parent: Int[Array, " n"],
    asym_id: Int[Array, " n"],
    polymer_type: Int[Array, " n"],
    prev_parent: Int[Array, " n"],
    next_parent: Int[Array, " n"],
) -> StructuralPairFeatures:
    is_backbone = jnp.isin(role, jnp.array(BACKBONE_ROLES))
    is_sidechain = role == SIDECHAIN_ROLE
    is_base = jnp.isin(role, jnp.array(BASE_ROLES))

    def outer(a: Array, b: Array) -> Array:
        return a[:, None] & b[None, :]

    same_parent_residue = parent[:, None] == parent[None, :]
    same_chain = asym_id[:, None] == asym_id[None, :]
    same_polymer_type = (polymer_type[:, None] == polymer_type[None, :]) & (polymer_type[:, None] > 0)
    # A backbone token and a sidechain/base token of the same residue.
    same_residue_twin = same_parent_residue & (
        outer(is_backbone, is_sidechain | is_base) | outer(is_sidechain | is_base, is_backbone)
    )
    backbone_pair = outer(is_backbone, is_backbone) & same_chain
    prev_bb_chain = backbone_pair & (prev_parent[:, None] == parent[None, :])
    next_bb_chain = backbone_pair & (next_parent[:, None] == parent[None, :])

    # The categories are mutually exclusive, so the order of these writes is
    # immaterial; 7 covers everything involving an unclassified role.
    role_pair_type = jnp.full(same_chain.shape, 7, dtype=jnp.int32)
    for value, (lhs, rhs) in enumerate(
        [
            (is_backbone, is_backbone),
            (is_backbone, is_sidechain),
            (is_sidechain, is_backbone),
            (is_sidechain, is_sidechain),
            (is_backbone, is_base),
            (is_base, is_backbone),
            (is_base, is_base),
        ]
    ):
        role_pair_type = jnp.where(outer(lhs, rhs), value, role_pair_type)

    return StructuralPairFeatures(
        same_parent_residue=same_parent_residue,
        same_residue_twin=same_residue_twin,
        prev_bb_chain=prev_bb_chain,
        next_bb_chain=next_bb_chain,
        role_pair_type=role_pair_type,
        same_chain=same_chain,
        same_polymer_type=same_polymer_type,
    )


def present_role_pairs(role: Any, n_roles: int = 7) -> tuple[int, ...]:
    """Flat indices of the role-pair projections a job can actually select."""
    roles = sorted(int(r) for r in np.unique(np.asarray(role)))
    if roles and not 0 <= roles[0] <= roles[-1] < n_roles:
        raise ValueError(f"role ids {roles} are outside [0, {n_roles})")
    return tuple(a * n_roles + b for a in roles for b in roles)


class StructuralTokenExpander(eqx.Module):
    single_split_mlp: list[MlpLayer]
    single_input_role_embedding: Embedding
    single_role_embedding: Embedding
    pair_block_proj: list[Linear]
    same_parent_embedding: Embedding
    same_residue_twin_embedding: Embedding
    prev_bb_chain_embedding: Embedding
    next_bb_chain_embedding: Embedding
    role_pair_type_embedding: Embedding
    attn_bias_same_parent: Float[Array, ""]
    attn_bias_same_residue_twin: Float[Array, ""]
    attn_bias_prev_bb_chain: Float[Array, ""]
    attn_bias_next_bb_chain: Float[Array, ""]
    attn_bias_role_pair_type: Float[Array, " 8"]
    n_roles: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        c_s: int = 384,
        c_z: int = 128,
        c_s_inputs: int = 449,
        n_roles: int = 7,
    ) -> None:
        required = max(STRUCTURAL_TOKEN_ROLES.values()) + 1
        if n_roles < required:
            raise ValueError(f"{n_roles=} is too small for the role table ({required})")
        keys = jax.random.split(key, 5 + n_roles * n_roles)

        self.single_split_mlp = [
            LayerNorm(c_s),
            Linear(c_s, 2 * c_s, key=keys[0], use_bias=False, initializer="relu"),
            eqx.nn.Lambda(jax.nn.silu),
            Linear(2 * c_s, c_s, key=keys[1], use_bias=False, initializer="zeros"),
        ]
        self.single_input_role_embedding = Embedding(n_roles, c_s_inputs, key=keys[2])
        self.single_role_embedding = Embedding(n_roles, c_s, key=keys[3])
        # One projection per ordered pair of roles.
        self.pair_block_proj = [
            Linear(c_z, c_z, key=keys[5 + i], use_bias=False, initializer="zeros") for i in range(n_roles * n_roles)
        ]

        # Zero initialization gives the fresh model no structural bias.
        self.same_parent_embedding = Embedding(2, c_z, key=keys[4], zero_init=True)
        self.same_residue_twin_embedding = Embedding(2, c_z, key=keys[4], zero_init=True)
        self.prev_bb_chain_embedding = Embedding(2, c_z, key=keys[4], zero_init=True)
        self.next_bb_chain_embedding = Embedding(2, c_z, key=keys[4], zero_init=True)
        self.role_pair_type_embedding = Embedding(N_ROLE_PAIR_TYPES, c_z, key=keys[4], zero_init=True)

        self.attn_bias_same_parent = jnp.zeros(())
        self.attn_bias_same_residue_twin = jnp.zeros(())
        self.attn_bias_prev_bb_chain = jnp.zeros(())
        self.attn_bias_next_bb_chain = jnp.zeros(())
        self.attn_bias_role_pair_type = jnp.zeros((N_ROLE_PAIR_TYPES,))
        self.n_roles = n_roles

    def pair_init_bias(self, features: StructuralPairFeatures, dtype: jnp.dtype) -> Float[Array, "n n c_z"]:
        # Cast the tiny [2, c_z] / [8, c_z] tables before gathering so large [n, n, c_z] tensors stay in `dtype`.
        total = self.same_parent_embedding.weight.astype(dtype)[features.same_parent_residue.astype(jnp.int32)]
        total = (
            total + self.same_residue_twin_embedding.weight.astype(dtype)[features.same_residue_twin.astype(jnp.int32)]
        )
        total = total + self.prev_bb_chain_embedding.weight.astype(dtype)[features.prev_bb_chain.astype(jnp.int32)]
        total = total + self.next_bb_chain_embedding.weight.astype(dtype)[features.next_bb_chain.astype(jnp.int32)]
        return total + self.role_pair_type_embedding.weight.astype(dtype)[features.role_pair_type]

    def attention_bias(self, features: StructuralPairFeatures, dtype: jnp.dtype) -> Float[Array, "n n"]:
        pairs = [
            (self.attn_bias_same_parent, features.same_parent_residue),
            (self.attn_bias_same_residue_twin, features.same_residue_twin),
            (self.attn_bias_prev_bb_chain, features.prev_bb_chain),
            (self.attn_bias_next_bb_chain, features.next_bb_chain),
        ]
        bias = self.attn_bias_role_pair_type[features.role_pair_type].astype(dtype)
        for weight, feature in pairs:
            bias = bias + weight.astype(dtype) * feature.astype(dtype)
        return bias

    def _prepare_role_proj(
        self, z_dtype: jnp.dtype, pairs: Sequence[int] | None
    ) -> tuple[Array, Array, Any, jnp.dtype] | None:
        selected = tuple(range(len(self.pair_block_proj))) if pairs is None else tuple(pairs)
        if not selected:
            return None
        weights = jnp.stack([self.pair_block_proj[k].weight for k in selected], axis=0)
        ids = jnp.asarray(selected, dtype=jnp.int32)
        precision = self.pair_block_proj[selected[0]].precision
        out_dtype = jnp.dtype(
            z_dtype if precision is not None else (compute_dtype() or jnp.result_type(z_dtype, weights.dtype))
        )
        return ids, weights, precision, out_dtype

    @staticmethod
    def _project_slab(
        z_slab: Array, idx_slab: Array, ids: Array, weights: Array, precision: Any, out_dtype: jnp.dtype
    ) -> Array:
        def step(acc: Array, xs: tuple[Array, Array]) -> tuple[Array, None]:
            k, w = xs
            mask_k = idx_slab == k

            def do_proj(cur: Array) -> Array:
                if precision is None:
                    zc, wc = cast(z_slab, w)
                    proj = zc @ wc.T
                else:
                    proj = (z_slab.astype(precision) @ w.astype(precision).T).astype(z_slab.dtype)
                return jnp.where(mask_k[..., None], proj.astype(cur.dtype), cur)

            return jax.lax.cond(jnp.any(mask_k), do_proj, lambda cur: cur, acc), None

        init = jnp.zeros(z_slab.shape, dtype=out_dtype)
        out, _ = jax.lax.scan(step, init, (ids, weights))
        return out

    def project_pair_by_role(
        self,
        z: Float[Array, "... n n c_z"],
        role: Int[Array, " n"],
        *,
        pairs: Sequence[int] | None = None,
        row_chunk: int | None = None,
    ) -> Float[Array, "... n n c_z"]:
        """Apply the projection selected by each pair's ordered role pair."""
        prep = self._prepare_role_proj(z.dtype, pairs)
        if prep is None:
            return jnp.zeros_like(z)
        ids, weights, precision, out_dtype = prep
        proj_idx = (role[:, None] * self.n_roles + role[None, :]).astype(jnp.int32)

        def project_slab(z_slab: Array, idx_slab: Array) -> Array:
            return self._project_slab(z_slab, idx_slab, ids, weights, precision, out_dtype)

        n = z.shape[-2]
        if row_chunk is None:
            per_row = int(np.prod(z.shape[:-3], dtype=int)) * n * z.shape[-1] * max(z.dtype.itemsize, 2)
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return project_slab(z, proj_idx)

        lead = z.shape[:-3]
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: project_slab(
                jax.lax.dynamic_slice_in_dim(z, i0, row_chunk, axis=-3),
                jax.lax.dynamic_slice_in_dim(proj_idx, i0, row_chunk, axis=0),
            ),
            prevent_cse=False,
        )
        slabs = jax.lax.map(body, starts)
        if lead:
            slabs = jnp.moveaxis(slabs, 0, -4)
        out = slabs.reshape(*lead, full, n, z.shape[-1])
        if full != n:
            tail = project_slab(z[..., full:, :, :], proj_idx[full:])
            out = jnp.concatenate((out, tail), axis=-3)
        return out

    def _expand_pair(
        self,
        z_res: Float[Array, "... n_res n_res c_z"],
        parent: Int[Array, " n"],
        role: Int[Array, " n"],
        features: StructuralPairFeatures,
        *,
        pairs: Sequence[int] | None = None,
        row_chunk: int | None = None,
    ) -> Float[Array, "... n n c_z"]:
        n = role.shape[-1]
        c_z = z_res.shape[-1]
        lead = z_res.shape[:-3]
        prep = self._prepare_role_proj(z_res.dtype, pairs)
        proj_idx = (role[:, None] * self.n_roles + role[None, :]).astype(jnp.int32)

        def expand_slab(p_slab: Array, idx_slab: Array, feat_slab: StructuralPairFeatures) -> Array:
            z_p = z_res[..., p_slab, :, :][..., :, parent, :]
            if prep is not None:
                ids, weights, precision, out_dtype = prep
                z_s = z_p + self._project_slab(z_p, idx_slab, ids, weights, precision, out_dtype)
            else:
                z_s = z_p
            return z_s + self.pair_init_bias(feat_slab, z_p.dtype)

        if row_chunk is None:
            per_row = int(np.prod(lead, dtype=int)) * n * c_z * max(z_res.dtype.itemsize, 2)
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return expand_slab(parent, proj_idx, features)

        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

        def body(i0: Array) -> Array:
            p_sl = jax.lax.dynamic_slice_in_dim(parent, i0, row_chunk, axis=0)
            idx_sl = jax.lax.dynamic_slice_in_dim(proj_idx, i0, row_chunk, axis=0)
            feat_sl = jax.tree.map(lambda a: jax.lax.dynamic_slice_in_dim(a, i0, row_chunk, axis=0), features)
            return expand_slab(p_sl, idx_sl, feat_sl)

        slabs = jax.lax.map(jax.checkpoint(body, prevent_cse=False), starts)
        if lead:
            slabs = jnp.moveaxis(slabs, 0, -4)
        out = slabs.reshape(*lead, full, n, c_z)
        if full != n:
            feat_tail = jax.tree.map(lambda a: a[full:], features)
            tail = expand_slab(parent[full:], proj_idx[full:], feat_tail)
            out = jnp.concatenate((out, tail), axis=-3)
        return out

    def __call__(
        self,
        s_inputs_res: Float[Array, "... n_res c_s_inputs"],
        s_res: Float[Array, "... n_res c_s"],
        z_res: Float[Array, "... n_res n_res c_z"],
        batch: dict[str, Any],
        *,
        role_pairs: Sequence[int] | None = None,
        row_chunk: int | None = None,
    ) -> tuple[
        Float[Array, "... n c_s_inputs"],
        Float[Array, "... n c_s"],
        Float[Array, "... n n c_z"],
        Float[Array, "n n"],
    ]:
        """Returns `(s_inputs, s, z, attention_bias)` on the structural tokens."""
        parent = batch["parent_residue_idx"]
        role = batch["subtoken_role_id"]
        n = role.shape[-1]

        s_inputs_struct = s_inputs_res[..., parent, :] + self.single_input_role_embedding(role).astype(
            s_inputs_res.dtype
        )

        s_parent = s_res[..., parent, :]
        split = s_parent
        for layer in self.single_split_mlp:
            split = layer(split)
        s_struct = s_parent + split + self.single_role_embedding(role).astype(s_parent.dtype)

        features = build_pair_features(
            role=role,
            parent=parent,
            asym_id=batch["asym_id"][..., parent],
            polymer_type=batch.get("structural_polymer_type", jnp.zeros_like(role)),
            prev_parent=batch.get("prev_parent_residue_idx", jnp.full((n,), -1)),
            next_parent=batch.get("next_parent_residue_idx", jnp.full((n,), -1)),
        )

        z_struct = self._expand_pair(z_res, parent, role, features, pairs=role_pairs, row_chunk=row_chunk)
        return (
            s_inputs_struct,
            s_struct,
            z_struct,
            self.attention_bias(features, z_res.dtype),
        )
