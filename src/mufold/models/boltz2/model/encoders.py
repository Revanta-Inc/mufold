from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, ClassVar, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.models.boltz2.config import Dims, EmbedderConfig
from mufold.models.boltz2.model.transformers import AtomTransformer, LayerCondition
from mufold.nn.atoms import (
    broadcast_to_atoms,
    mean_over_atoms,
    mean_over_token_atoms,
    single_to_keys,
    token_atom_table,
)
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast

__all__ = [
    "AtomAttentionDecoder",
    "AtomAttentionEncoder",
    "AtomEncoder",
    "AtomEncoding",
    "AtomIndex",
    "InputEmbedder",
    "atom_features",
    "atom_index",
]

type Feats = dict[str, Array]
# How an atom's per-atom features are laid out as one row: the column order is
# the checkpoint's, so a descendant with a different one (Nesso's 390) passes
# its own builder rather than forking the encoder.
type AtomFeatures = Callable[[Feats], Float[Array, "N c"]]

NUM_TOKENS = 33  # const.num_tokens
NUM_METHOD_TYPES = 12  # const.num_method_types
NUM_CHAIN_TYPES = 4  # len(const.chain_type_ids)


def _relu(x: Array) -> Array:
    return jax.nn.relu(x)


def _run(layers: list, x: Array) -> Array:
    for layer in layers:
        x = layer(x)
    return x


class AtomIndex(NamedTuple):
    """The atom <-> token map, as indices, and the masks every atom module reads."""

    atom_to_token: Int[Array, " N"]  # each atom's token (0 for padding atoms)
    atom_in_token: Float[Array, " N"]  # 1 where the atom's one-hot row is non-empty
    atom_pad_mask: Float[Array, " N"]
    token_pad_mask: Float[Array, " M"]
    token_atoms: Int[Array, "M A"] | None = None
    token_atoms_mask: Float[Array, "M A"] | None = None

    @property
    def n_tokens(self) -> int:
        return self.token_pad_mask.shape[0]


def atom_index(feats: Feats) -> AtomIndex:
    a2t = feats["atom_to_token"]
    pad = feats["atom_pad_mask"].astype(jnp.float32)
    if a2t.ndim == 1:
        tok, in_token = a2t, pad
    else:
        tok = jnp.argmax(a2t, axis=-1)
        in_token = (a2t.sum(axis=-1) > 0).astype(jnp.float32)
    return AtomIndex(
        tok.astype(jnp.int32),
        in_token,
        pad,
        feats["token_pad_mask"].astype(jnp.float32),
        feats.get("token_atom_index"),
        feats.get("token_atom_mask"),
    )


def token_atom_features(feats: Mapping[str, Any], *, width: int | None = None) -> dict[str, np.ndarray]:
    a2t = np.asarray(feats["atom_to_token"])
    pad = np.asarray(feats["atom_pad_mask"]) > 0
    if a2t.ndim == 1:
        tok, in_token = a2t, pad
    else:
        tok, in_token = a2t.argmax(-1), a2t.sum(-1) > 0
    index, mask = token_atom_table(tok, in_token, len(np.asarray(feats["token_pad_mask"])), width)
    return {"token_atom_index": index, "token_atom_mask": mask}


def atom_features(feats: Feats) -> Float[Array, "N 388"]:
    n = feats["ref_pos"].shape[0]
    return jnp.concatenate(
        [
            feats["ref_pos"].astype(jnp.float32),
            feats["ref_charge"][:, None].astype(jnp.float32),
            feats["ref_element"].astype(jnp.float32),
            feats["ref_atom_name_chars"].reshape(n, 4 * 64).astype(jnp.float32),
        ],
        axis=-1,
    )


class AtomEncoding(NamedTuple):
    q: Float[Array, "N atom_s"]  # initial atom queries
    c: Float[Array, "N atom_s"]  # atom single conditioning
    p: Float[Array, "K W H atom_z"]  # windowed atom-pair conditioning


class AtomEncoder(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    embed_atom_features: Linear
    embed_atompair_ref_pos: Linear
    embed_atompair_ref_dist: Linear
    embed_atompair_mask: Linear
    s_to_c_trans: list | None  # nn.Sequential(LayerNorm, LinearNoBias)
    z_to_p_trans: list | None
    c_to_p_trans_k: list  # nn.Sequential(ReLU, LinearNoBias)
    c_to_p_trans_q: list
    p_mlp: list  # (ReLU, LinearNoBias) x 3
    atoms_per_window_queries: int = eqx.field(static=True)
    atoms_per_window_keys: int = eqx.field(static=True)
    structure_prediction: bool = eqx.field(static=True)
    features: AtomFeatures = eqx.field(static=True)

    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        atoms_per_window_queries: int,
        atoms_per_window_keys: int,
        atom_feature_dim: int,
        structure_prediction: bool = True,
        *,
        features: AtomFeatures = atom_features,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 11)
        self.embed_atom_features = linear(atom_feature_dim, atom_s, keys[0], bias=True)
        self.embed_atompair_ref_pos = linear(3, atom_z, keys[1])
        self.embed_atompair_ref_dist = linear(1, atom_z, keys[2])
        self.embed_atompair_mask = linear(1, atom_z, keys[3])
        self.atoms_per_window_queries = atoms_per_window_queries
        self.atoms_per_window_keys = atoms_per_window_keys
        self.structure_prediction = structure_prediction
        self.features = features
        if structure_prediction:
            self.s_to_c_trans = [LayerNorm(token_s), linear(token_s, atom_s, keys[4], init="final")]
            self.z_to_p_trans = [LayerNorm(token_z), linear(token_z, atom_z, keys[5], init="final")]
        else:
            self.s_to_c_trans = self.z_to_p_trans = None
        relu = eqx.nn.Lambda(_relu)
        self.c_to_p_trans_k = [relu, linear(atom_s, atom_z, keys[6], init="final")]
        self.c_to_p_trans_q = [relu, linear(atom_s, atom_z, keys[7], init="final")]
        self.p_mlp = [
            relu,
            linear(atom_z, atom_z, keys[8]),
            relu,
            linear(atom_z, atom_z, keys[9]),
            relu,
            linear(atom_z, atom_z, keys[10], init="final"),
        ]

    def __call__(self, feats: Feats, s_trunk: Array | None = None, z: Array | None = None) -> AtomEncoding:
        W, H = self.atoms_per_window_queries, self.atoms_per_window_keys
        to_keys = partial(single_to_keys, matrix=None, W=W, H=H)
        # Encode atoms in float32.
        with autocast(None):
            ref_pos = feats["ref_pos"].astype(jnp.float32)
            n = ref_pos.shape[0]
            k = n // W
            atom_mask = feats["atom_pad_mask"].astype(bool)
            uid = feats["ref_space_uid"]

            c = self.embed_atom_features(self.features(feats))

            d = to_keys(ref_pos).reshape(k, 1, H, 3) - ref_pos.reshape(k, W, 1, 3)
            d_norm = 1 / (1 + jnp.sum(d * d, axis=-1, keepdims=True))
            mask_k = to_keys(atom_mask[:, None]).reshape(k, 1, H)
            # Conformer IDs round-trip through float32 and must be below 2**24 for exact representation.
            uid_k = to_keys(uid[:, None]).reshape(k, 1, H)
            same = atom_mask.reshape(k, W, 1) & mask_k & (uid.reshape(k, W, 1) == uid_k)
            v = same.astype(jnp.float32)[..., None]
            p = self.embed_atompair_ref_pos(d) * v
            p = p + self.embed_atompair_ref_dist(d_norm) * v
            p = p + self.embed_atompair_mask(v) * v

            q = c
            if self.structure_prediction:
                assert s_trunk is not None
                assert z is not None
                assert self.s_to_c_trans is not None
                assert self.z_to_p_trans is not None
                index = atom_index(feats)
                tok, valid = index.atom_to_token, index.atom_in_token
                s_to_c = _run(self.s_to_c_trans, s_trunk.astype(jnp.float32))
                c = c + broadcast_to_atoms(s_to_c, tok, valid)
                # "bijd,bwki,bwlj->bwkld" with one-hot maps: gather only the windowed
                # (token, token) pairs and project in window chunks so large N never
                # materializes a full [M, M, token_z] float32 buffer.
                tok_q = tok.reshape(k, W)
                tok_k = to_keys(tok[:, None]).reshape(k, H)
                valid_k = to_keys(valid[:, None]).reshape(k, 1, H, 1)
                z_to_p_trans = self.z_to_p_trans

                def _proj_win(tq_sl: Array, tk_sl: Array) -> Array:
                    return _run(z_to_p_trans, z[tq_sl[:, :, None], tk_sl[:, None, :]].astype(jnp.float32))

                per_win = W * H * int(z.shape[-1]) * 4
                raw_w = max(1, (64 << 20) // max(1, per_win))
                w_chunk = min(k, 1 << (raw_w.bit_length() - 1))
                if k <= w_chunk:
                    pair = _proj_win(tok_q, tok_k)
                else:
                    full_w = (k // w_chunk) * w_chunk
                    starts_w = jnp.arange(0, full_w, w_chunk, dtype=jnp.int32)
                    body_w = jax.checkpoint(
                        lambda w0: _proj_win(
                            jax.lax.dynamic_slice_in_dim(tok_q, w0, w_chunk, axis=0),
                            jax.lax.dynamic_slice_in_dim(tok_k, w0, w_chunk, axis=0),
                        ),
                        prevent_cse=False,
                    )
                    pair = jax.lax.map(body_w, starts_w).reshape(full_w, W, H, -1)
                    if full_w != k:
                        pair = jnp.concatenate((pair, _proj_win(tok_q[full_w:], tok_k[full_w:])), axis=0)
                p = p + pair * (valid.reshape(k, W, 1, 1) * valid_k)

            p = p + _run(self.c_to_p_trans_q, c.reshape(k, W, 1, -1))
            p = p + _run(self.c_to_p_trans_k, to_keys(c).reshape(k, 1, H, -1))
            p = p + _run(self.p_mlp, p)
        return AtomEncoding(q=q, c=c, p=p)


class AtomAttentionEncoder(eqx.Module):
    r_to_q_trans: Linear | None
    atom_encoder: AtomTransformer
    atom_to_token_trans: list  # nn.Sequential(LinearNoBias, ReLU)
    structure_prediction: bool = eqx.field(static=True)

    def __init__(
        self,
        atom_s: int,
        token_s: int,
        atoms_per_window_queries: int,
        atoms_per_window_keys: int,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
        structure_prediction: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.structure_prediction = structure_prediction
        self.r_to_q_trans = linear(3, atom_s, k1, init="final") if structure_prediction else None
        self.atom_encoder = AtomTransformer(
            atoms_per_window_queries,
            atoms_per_window_keys,
            dim=atom_s,
            dim_single_cond=atom_s,
            depth=atom_encoder_depth,
            heads=atom_encoder_heads,
            fp32_conditions=structure_prediction,
            key=k2,
        )
        out = 2 * token_s if structure_prediction else token_s
        self.atom_to_token_trans = [linear(atom_s, out, k3), eqx.nn.Lambda(_relu)]

    def __call__(
        self,
        index: AtomIndex,
        q: Float[Array, "N atom_s"],
        c: Float[Array, "N atom_s"],
        biases: Array,
        r: Float[Array, "S N 3"] | None = None,
        conditions: LayerCondition | None = None,
        *,
        bias_includes_mask: bool = False,
        atom_dt_bundle: Any = None,
    ) -> tuple[Array, Array]:
        """Returns the token aggregate `a` and the atom queries `q` (`[S, ...]` with `r`, unbatched without)."""
        if self.structure_prediction:
            assert r is not None
            assert self.r_to_q_trans is not None
            q = q[None] + self.r_to_q_trans(r)
        q = self.atom_encoder(
            q,
            c,
            biases,
            index.atom_pad_mask,
            conditions,
            bias_includes_mask=bias_includes_mask,
            atom_dt_bundle=atom_dt_bundle,
        )
        q_to_a = _run(self.atom_to_token_trans, q).astype(jnp.float32)
        with autocast(None):
            if index.token_atoms is not None and index.token_atoms_mask is not None:
                a = mean_over_token_atoms(q_to_a, index.token_atoms, index.token_atoms_mask)
            else:
                a = mean_over_atoms(q_to_a, index.atom_to_token, index.atom_in_token, index.n_tokens)
        return a, q


class AtomAttentionDecoder(eqx.Module):
    a_to_q_trans: Linear
    atom_decoder: AtomTransformer
    atom_feat_to_atom_pos_update: list  # nn.Sequential(LayerNorm, LinearNoBias)

    def __init__(
        self,
        atom_s: int,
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
            depth=atom_decoder_depth,
            heads=atom_decoder_heads,
            fp32_conditions=True,
            key=k2,
        )
        self.atom_feat_to_atom_pos_update = [
            LayerNorm(atom_s),
            linear(atom_s, 3, k3, init="final"),
        ]

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.a_to_q_trans, self.atom_feat_to_atom_pos_update)

    def __call__(
        self,
        index: AtomIndex,
        a: Float[Array, "S M c"],
        q: Float[Array, "S N atom_s"],
        c: Float[Array, "N atom_s"],
        biases: Array,
        conditions: LayerCondition | None = None,
        *,
        bias_includes_mask: bool = False,
        atom_dt_bundle: Any = None,
    ) -> Float[Array, "S N 3"]:
        with autocast(None):
            a_to_q = self.a_to_q_trans(a.astype(jnp.float32))
            a_to_q = broadcast_to_atoms(a_to_q, index.atom_to_token, index.atom_in_token)
        q = q + a_to_q.astype(q.dtype)
        q = self.atom_decoder(
            q,
            c,
            biases,
            index.atom_pad_mask,
            conditions,
            bias_includes_mask=bias_includes_mask,
            atom_dt_bundle=atom_dt_bundle,
        )
        with autocast(None):
            return _run(self.atom_feat_to_atom_pos_update, q.astype(jnp.float32))


class InputEmbedder(eqx.Module):
    atom_encoder: AtomEncoder
    atom_enc_proj_z: list  # nn.Sequential(LayerNorm, Linear(bias=False))
    atom_attention_encoder: AtomAttentionEncoder
    res_type_encoding: Linear
    msa_profile_encoding: Linear
    method_conditioning_init: Embedding | None
    modified_conditioning_init: Embedding | None
    cyclic_conditioning_init: Linear | None
    mol_type_conditioning_init: Embedding | None

    def __init__(self, dims: Dims, cfg: EmbedderConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 9)
        W, H = dims.atoms_per_window_queries, dims.atoms_per_window_keys
        self.atom_encoder = AtomEncoder(
            dims.atom_s,
            dims.atom_z,
            dims.token_s,
            dims.token_z,
            W,
            H,
            dims.atom_feature_dim,
            structure_prediction=False,
            key=keys[0],
        )
        self.atom_enc_proj_z = [
            LayerNorm(dims.atom_z),
            linear(dims.atom_z, cfg.atom_encoder_depth * cfg.atom_encoder_heads, keys[1]),
        ]
        self.atom_attention_encoder = AtomAttentionEncoder(
            dims.atom_s,
            dims.token_s,
            W,
            H,
            cfg.atom_encoder_depth,
            cfg.atom_encoder_heads,
            structure_prediction=False,
            key=keys[2],
        )
        self.res_type_encoding = linear(NUM_TOKENS, dims.token_s, keys[3])
        self.msa_profile_encoding = linear(NUM_TOKENS + 1, dims.token_s, keys[4])

        def zero_embedding(n: int, k: PRNGKeyArray) -> Embedding:
            return Embedding(n, dims.token_s, key=k, zero_init=True)

        self.method_conditioning_init = (
            zero_embedding(NUM_METHOD_TYPES, keys[5]) if cfg.add_method_conditioning else None
        )
        self.modified_conditioning_init = zero_embedding(2, keys[6]) if cfg.add_modified_flag else None
        self.cyclic_conditioning_init = linear(1, dims.token_s, keys[7], init="zeros") if cfg.add_cyclic_flag else None
        self.mol_type_conditioning_init = zero_embedding(NUM_CHAIN_TYPES, keys[8]) if cfg.add_mol_type_feat else None

    def __call__(self, feats: Feats, affinity: bool = False) -> Float[Array, "M token_s"]:
        if affinity:
            profile, deletion_mean = feats["profile_affinity"], feats["deletion_mean_affinity"]
        else:
            profile, deletion_mean = feats["profile"], feats["deletion_mean"]

        enc = self.atom_encoder(feats)
        biases = self.atom_attention_encoder.atom_encoder.pair_biases(_run(self.atom_enc_proj_z, enc.p))
        a, _ = self.atom_attention_encoder(atom_index(feats), enc.q, enc.c, biases)

        profile_in = jnp.concatenate([profile.astype(jnp.float32), deletion_mean[:, None].astype(jnp.float32)], axis=-1)
        s = a + self.res_type_encoding(feats["res_type"].astype(jnp.float32)) + self.msa_profile_encoding(profile_in)
        if self.method_conditioning_init is not None:
            s = s + self.method_conditioning_init(feats["method_feature"])
        if self.modified_conditioning_init is not None:
            s = s + self.modified_conditioning_init(feats["modified"])
        if self.cyclic_conditioning_init is not None:
            cyclic = jnp.minimum(feats["cyclic_period"].astype(jnp.float32), 1.0)[:, None]
            s = s + self.cyclic_conditioning_init(cyclic)
        if self.mol_type_conditioning_init is not None:
            s = s + self.mol_type_conditioning_init(feats["mol_type"])
        return s
