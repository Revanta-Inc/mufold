from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera.model.transformers import (
    AtomTransformer,
    LayerCondition,
    indexing_matrix,
    single_to_keys,
)
from mufold.models.promera.nn import linear
from mufold.nn.atoms import broadcast_to_atoms, mean_over_atoms, mean_over_token_atoms
from mufold.nn.conditioning import FourierEmbedding, PairwiseConditioning, SingleConditioning
from mufold.nn.embedding import wrap_cyclic_offset
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast

__all__ = [
    "AtomAttentionDecoder",
    "AtomAttentionEncoder",
    "AtomContext",
    "FourierEmbedding",
    "PairwiseConditioning",
    "RelativePositionEncoder",
    "SingleConditioning",
    "atom_features",
]

type Feats = dict[str, Array]


def _relu(x: Array) -> Array:
    return jax.nn.relu(x)


def _seq(*layers: eqx.Module) -> list:
    return list(layers)


def _run(layers: list, x: Array) -> Array:
    for layer in layers:
        x = layer(x)
    return x


class RelativePositionEncoder(eqx.Module):
    linear_layer: Linear
    r_max: int = eqx.field(static=True)
    s_max: int = eqx.field(static=True)

    def __init__(self, token_z: int, r_max: int = 32, s_max: int = 2, *, key: PRNGKeyArray) -> None:
        self.r_max = r_max
        self.s_max = s_max
        self.linear_layer = linear(4 * (r_max + 1) + 2 * (s_max + 1) + 1, token_z, key)

    def __call__(self, feats: Feats) -> Float[Array, "n n c"]:
        r, s = self.r_max, self.s_max

        def pair(name: str) -> tuple[Array, Array]:
            v = feats[name]
            return v[:, None], v[None, :]

        same_chain = jnp.equal(*pair("asym_id"))
        same_residue = jnp.equal(*pair("residue_index"))
        same_entity = jnp.equal(*pair("entity_id"))

        ri, rj = pair("residue_index")
        res_diff = ri - rj
        if "cyclic_period" in feats:
            res_diff = wrap_cyclic_offset(res_diff, feats["cyclic_period"])
        d_residue = jnp.where(same_chain, jnp.clip(res_diff + r, 0, 2 * r), 2 * r + 1)
        ti, tj = pair("token_index")
        d_token = jnp.where(same_chain & same_residue, jnp.clip(ti - tj + r, 0, 2 * r), 2 * r + 1)
        si, sj = pair("sym_id")
        d_chain = jnp.where(same_chain, 2 * s + 1, jnp.clip(si - sj + s, 0, 2 * s))

        p = jnp.concatenate(
            [
                jax.nn.one_hot(d_residue, 2 * r + 2),
                jax.nn.one_hot(d_token, 2 * r + 2),
                same_entity[..., None].astype(jnp.float32),
                jax.nn.one_hot(d_chain, 2 * s + 2),
            ],
            axis=-1,
        )
        return self.linear_layer(p)


def atom_features(feats: Feats) -> Float[Array, "N 397"]:
    """The per-atom input vector: position, charge, mask, element, name, hydrogens."""
    n_atoms = feats["ref_pos"].shape[0]
    name_chars = jax.nn.one_hot(feats["ref_atom_name_chars"], 64).reshape(n_atoms, 4 * 64)
    name_chars = name_chars * feats["atom_is_std"][:, None]  # only use name chars if std
    return jnp.concatenate(
        [
            feats["ref_pos"],
            feats["ref_charge"][:, None],
            feats["atom_pad_mask"][:, None],
            jax.nn.one_hot(feats["ref_element"], 128),
            name_chars,
            jax.nn.one_hot(feats["ref_hydrogens"], 8),
        ],
        axis=-1,
    ).astype(jnp.float32)


class AtomContext(eqx.Module):
    """What the atom encoder computes once per rollout and reuses every step."""

    q: Array  # [N, atom_s] initial queries
    c: Array  # [N, atom_s] single conditioning
    p: Array | None  # [K, W, H, atom_z] windowed pair conditioning; absent without encoder blocks
    matrix: Array  # key indexing matrix


class AtomAttentionEncoder(eqx.Module):
    embed_atom_features: Linear
    embed_atompair_ref_pos: Linear | None
    embed_atompair_ref_dist: Linear | None
    embed_atompair_mask: Linear | None
    s_to_c_trans: list | None
    z_to_p_trans: list | None
    r_to_q_trans: Linear | None
    c_to_p_trans_k: list | None
    c_to_p_trans_q: list | None
    p_mlp: list | None
    atom_encoder: AtomTransformer
    atom_to_token_trans: list
    atom_encoder_depth: int = eqx.field(static=True)
    atoms_per_window_queries: int = eqx.field(static=True)
    atoms_per_window_keys: int = eqx.field(static=True)
    structure_prediction: bool = eqx.field(static=True)

    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        atoms_per_window_queries: int,
        atoms_per_window_keys: int,
        atom_feature_dim: int,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
        structure_prediction: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 14)
        atom_feature_dim += 8  # hydrogens
        self.embed_atom_features = linear(atom_feature_dim, atom_s, keys[0])
        self.atom_encoder_depth = atom_encoder_depth
        self.atoms_per_window_queries = atoms_per_window_queries
        self.atoms_per_window_keys = atoms_per_window_keys
        self.structure_prediction = structure_prediction
        deep = atom_encoder_depth > 0
        self.embed_atompair_ref_pos = linear(3, atom_z, keys[1]) if deep else None
        self.embed_atompair_ref_dist = linear(1, atom_z, keys[2]) if deep else None
        self.embed_atompair_mask = linear(1, atom_z, keys[3]) if deep else None
        if structure_prediction:
            self.s_to_c_trans = _seq(LayerNorm(token_s), linear(token_s, atom_s, keys[4]))
            self.z_to_p_trans = _seq(LayerNorm(token_z), linear(token_z, atom_z, keys[5]))
            self.r_to_q_trans = linear(3, atom_s, keys[6])
        else:
            self.s_to_c_trans = self.z_to_p_trans = self.r_to_q_trans = None
        if deep:
            relu = eqx.nn.Lambda(_relu)
            self.c_to_p_trans_k = _seq(relu, linear(atom_s, atom_z, keys[7]))
            self.c_to_p_trans_q = _seq(relu, linear(atom_s, atom_z, keys[8]))
            self.p_mlp = _seq(
                relu,
                linear(atom_z, atom_z, keys[9]),
                relu,
                linear(atom_z, atom_z, keys[10]),
                relu,
                linear(atom_z, atom_z, keys[11]),
            )
        else:
            self.c_to_p_trans_k = self.c_to_p_trans_q = self.p_mlp = None
        self.atom_encoder = AtomTransformer(
            atoms_per_window_queries,
            atoms_per_window_keys,
            dim=atom_s,
            dim_single_cond=atom_s,
            dim_pairwise=atom_z,
            depth=atom_encoder_depth,
            heads=atom_encoder_heads,
            key=keys[12],
        )
        out = 2 * token_s if structure_prediction else token_s
        self.atom_to_token_trans = _seq(linear(atom_s, out, keys[13]), eqx.nn.Lambda(_relu))

    def context(self, feats: Feats, s_trunk: Array | None = None, z: Array | None = None) -> AtomContext:
        W, H = self.atoms_per_window_queries, self.atoms_per_window_keys
        atom_mask = feats["atom_pad_mask"].astype(bool)
        n_atoms = atom_mask.shape[0]
        K = n_atoms // W
        matrix = jnp.asarray(indexing_matrix(K, W, H))

        def to_keys(x: Array) -> Array:
            return single_to_keys(x, matrix, W, H)

        with autocast(None):
            c = self.embed_atom_features(atom_features(feats))
            q = c
            p = None
            if self.atom_encoder_depth > 0:
                assert self.embed_atompair_ref_pos is not None
                assert self.embed_atompair_ref_dist is not None
                assert self.embed_atompair_mask is not None
                ref_pos = feats["ref_pos"].astype(jnp.float32)
                d = to_keys(ref_pos).reshape(K, 1, H, 3) - ref_pos.reshape(K, W, 1, 3)
                d_norm = 1 / (1 + jnp.sum(d * d, axis=-1, keepdims=True))
                mask_q = atom_mask.reshape(K, W, 1)
                mask_k = to_keys(atom_mask[:, None].astype(jnp.float32)).reshape(K, 1, H).astype(bool)
                uid = feats["ref_space_uid"]
                uid_k = to_keys(uid[:, None].astype(jnp.float32)).reshape(K, 1, H).astype(uid.dtype)
                v = (mask_q & mask_k & (uid.reshape(K, W, 1) == uid_k)).astype(jnp.float32)[..., None]
                p = self.embed_atompair_ref_pos(d) * v
                p = p + self.embed_atompair_ref_dist(d_norm) * v
                p = p + self.embed_atompair_mask(v) * v

            if self.structure_prediction:
                assert s_trunk is not None
                assert z is not None
                assert self.s_to_c_trans is not None
                assert self.z_to_p_trans is not None
                assert p is not None
                c = c + broadcast_to_atoms(
                    _run(self.s_to_c_trans, s_trunk.astype(jnp.float32)), feats["atom_to_token"], feats["atom_pad_mask"]
                )
                # A masked gather avoids materializing wide one-hot matrices for the contraction.
                z_to_p = _run(self.z_to_p_trans, z.astype(jnp.float32))
                tok = feats["atom_to_token"]
                tok_k = jnp.round(to_keys(tok[:, None].astype(jnp.float32))).astype(tok.dtype)
                valid_k = to_keys(feats["atom_pad_mask"][:, None].astype(jnp.float32))
                valid = feats["atom_pad_mask"].reshape(K, W, 1, 1) * valid_k.reshape(K, 1, H, 1)
                p = p + z_to_p[tok.reshape(K, W, 1), tok_k.reshape(K, 1, H)] * valid

            if self.atom_encoder_depth > 0:
                assert self.c_to_p_trans_q is not None
                assert self.c_to_p_trans_k is not None
                assert self.p_mlp is not None
                assert p is not None
                p = p + _run(self.c_to_p_trans_q, c.reshape(K, W, 1, -1))
                p = p + _run(self.c_to_p_trans_k, to_keys(c).reshape(K, 1, H, -1))
                p = p + _run(self.p_mlp, p)
        return AtomContext(q=q, c=c, p=p, matrix=matrix)

    def pair_biases(self, ctx: AtomContext) -> Array:
        assert ctx.p is not None
        return self.atom_encoder.pair_biases(ctx.p)

    def __call__(
        self,
        feats: Feats,
        ctx: AtomContext,
        biases: Array | None = None,
        r: Float[Array, "S N 3"] | None = None,
        conditions: LayerCondition | None = None,
        *,
        bias_includes_mask: bool = False,
        atom_dt_bundle: Any = None,
    ) -> tuple[Array, Array]:
        q = ctx.q[None]
        if self.structure_prediction:
            assert r is not None
            assert self.r_to_q_trans is not None
            # Coordinates in and out of the denoiser stay float32 under
            # autocast: late in sampling, bf16 would quantise the scaled
            # input positions to ~0.1 A.
            with autocast(None):
                q = q.astype(jnp.float32) + self.r_to_q_trans(r.astype(jnp.float32))
        if self.atom_encoder_depth > 0:
            assert biases is not None
            q = self.atom_encoder(
                q,
                ctx.c[None],
                biases,
                feats["atom_pad_mask"],
                ctx.matrix,
                conditions,
                bias_includes_mask=bias_includes_mask,
                atom_dt_bundle=atom_dt_bundle,
            )

        q_to_a = _run(self.atom_to_token_trans, q).astype(jnp.float32)
        with autocast(None):
            if "token_atom_index" in feats and "token_atom_mask" in feats:
                a = mean_over_token_atoms(q_to_a, feats["token_atom_index"], feats["token_atom_mask"])
            else:
                n_tokens = feats["restype"].shape[0]
                a = mean_over_atoms(q_to_a, feats["atom_to_token"], feats["atom_pad_mask"], n_tokens)
        return a, q

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (
            self.embed_atom_features,
            self.embed_atompair_ref_pos,
            self.embed_atompair_ref_dist,
            self.embed_atompair_mask,
            self.s_to_c_trans,
            self.z_to_p_trans,
            self.r_to_q_trans,
            self.c_to_p_trans_k,
            self.c_to_p_trans_q,
            self.p_mlp,
        )


class AtomAttentionDecoder(eqx.Module):
    a_to_q_trans: Linear
    atom_decoder: AtomTransformer
    atom_feat_to_atom_pos_update: list  # nn.Sequential(LayerNorm, LinearNoBias)

    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        attn_window_queries: int,
        attn_window_keys: int,
        atom_decoder_depth: int = 3,
        atom_decoder_heads: int = 4,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.a_to_q_trans = linear(2 * token_s, atom_s, k1, init="final")
        self.atom_decoder = AtomTransformer(
            attn_window_queries,
            attn_window_keys,
            dim=atom_s,
            dim_single_cond=atom_s,
            dim_pairwise=atom_z,
            depth=atom_decoder_depth,
            heads=atom_decoder_heads,
            key=k2,
        )
        self.atom_feat_to_atom_pos_update = _seq(LayerNorm(atom_s), linear(atom_s, 3, k3, init="final"))

    def __call__(
        self,
        a: Array,
        q: Array,
        ctx: AtomContext,
        biases: Array,
        feats: Feats,
        conditions: LayerCondition | None = None,
        *,
        bias_includes_mask: bool = False,
        atom_dt_bundle: Any = None,
    ) -> Float[Array, "S N 3"]:
        with autocast(None):
            a_to_q = broadcast_to_atoms(
                self.a_to_q_trans(a.astype(jnp.float32)), feats["atom_to_token"], feats["atom_pad_mask"]
            )
        q = q.astype(jnp.float32) + a_to_q
        q = self.atom_decoder(
            q,
            ctx.c[None],
            biases,
            feats["atom_pad_mask"],
            ctx.matrix,
            conditions,
            bias_includes_mask=bias_includes_mask,
            atom_dt_bundle=atom_dt_bundle,
        )
        with autocast(None):
            return _run(self.atom_feat_to_atom_pos_update, q.astype(jnp.float32))

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.a_to_q_trans, self.atom_feat_to_atom_pos_update)
