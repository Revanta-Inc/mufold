from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera.model.encoders import (
    AtomContext,
    RelativePositionEncoder,
    atom_features,
)
from mufold.models.promera2.model.transformers import AtomTransformer, LayerCondition
from mufold.nn.atoms import broadcast_to_atoms, mean_over_atoms, mean_over_token_atoms, single_to_keys
from mufold.nn.conditioning import FourierEmbedding, PairwiseConditioning
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast
from mufold.nn.transition import Transition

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


class SingleConditioning(eqx.Module):
    """Token conditioning of Promera-2's score model: `s_inputs` (no `s_trunk`) plus the noise level."""

    norm_single: LayerNorm
    single_embed: Linear
    fourier_embed: FourierEmbedding
    norm_fourier: LayerNorm
    fourier_to_single: Linear
    transitions: list[Transition]

    def __init__(
        self,
        s_input_dim: int,
        token_s: int = 384,
        dim_fourier: int = 256,
        num_transitions: int = 2,
        transition_expansion_factor: int = 2,
        *,
        fp32_phase: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 3 + num_transitions)
        self.norm_single = LayerNorm(s_input_dim)
        self.single_embed = linear(s_input_dim, 2 * token_s, keys[0], bias=True)
        self.fourier_embed = FourierEmbedding(dim_fourier, fp32_phase=fp32_phase, key=keys[1])
        self.norm_fourier = LayerNorm(dim_fourier)
        self.fourier_to_single = linear(dim_fourier, 2 * token_s, keys[2])
        self.transitions = [Transition(2 * token_s, transition_expansion_factor * 2 * token_s, key=k) for k in keys[3:]]

    def static(self, s_inputs: Array) -> Float[Array, "n c"]:
        return self.single_embed(self.norm_single(s_inputs))

    def step(self, times: Float[Array, " S"], s_static: Float[Array, "n c"]) -> Float[Array, "S n c"]:
        normed_fourier = self.norm_fourier(self.fourier_embed(times))
        s = self.fourier_to_single(normed_fourier)[:, None, :] + s_static[None]
        for transition in self.transitions:
            s = transition(s) + s
        return s

    def __call__(self, times: Float[Array, " S"], s_inputs: Array) -> Float[Array, "S n c"]:
        return self.step(times, self.static(s_inputs))


class AtomAttentionEncoder(eqx.Module):
    """Embed atoms and average them into tokens (no `s_to_c_trans`; 3D RoPE when `atom_encoder_depth > 0`)."""

    embed_atom_features: Linear
    embed_atompair_ref_pos: Linear | None
    embed_atompair_ref_dist: Linear | None
    embed_atompair_mask: Linear | None
    z_to_p_trans: list | None
    r_to_q_trans: Linear | None
    c_to_p_trans_k: list | None
    c_to_p_trans_q: list | None
    p_mlp: list | None
    atom_encoder: AtomTransformer | None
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
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 13)
        atom_feature_dim += 8  # one-hot hydrogen count
        self.embed_atom_features = linear(atom_feature_dim, atom_s, keys[0])
        self.atom_encoder_depth = atom_encoder_depth
        self.atoms_per_window_queries = atoms_per_window_queries
        self.atoms_per_window_keys = atoms_per_window_keys
        self.structure_prediction = atom_encoder_depth > 0
        if self.structure_prediction:
            relu = eqx.nn.Lambda(_relu)
            self.embed_atompair_ref_pos = linear(3, atom_z, keys[1])
            self.embed_atompair_ref_dist = linear(1, atom_z, keys[2])
            self.embed_atompair_mask = linear(1, atom_z, keys[3])
            self.z_to_p_trans = _seq(LayerNorm(token_z), linear(token_z, atom_z, keys[4]))
            self.r_to_q_trans = linear(3, atom_s, keys[5])
            self.c_to_p_trans_k = _seq(relu, linear(atom_s, atom_z, keys[6]))
            self.c_to_p_trans_q = _seq(relu, linear(atom_s, atom_z, keys[7]))
            self.p_mlp = _seq(
                relu,
                linear(atom_z, atom_z, keys[8]),
                relu,
                linear(atom_z, atom_z, keys[9]),
                relu,
                linear(atom_z, atom_z, keys[10]),
            )
            self.atom_encoder = AtomTransformer(
                atoms_per_window_queries,
                atoms_per_window_keys,
                dim=atom_s,
                dim_single_cond=atom_s,
                dim_pairwise=atom_z,
                depth=atom_encoder_depth,
                heads=atom_encoder_heads,
                key=keys[11],
            )
        else:
            self.embed_atompair_ref_pos = None
            self.embed_atompair_ref_dist = None
            self.embed_atompair_mask = None
            self.z_to_p_trans = None
            self.r_to_q_trans = None
            self.c_to_p_trans_k = None
            self.c_to_p_trans_q = None
            self.p_mlp = None
            self.atom_encoder = None
        out = 2 * token_s if self.structure_prediction else token_s
        self.atom_to_token_trans = _seq(linear(atom_s, out, keys[12]), eqx.nn.Lambda(_relu))

    def context(self, feats: Feats, z: Array | None = None) -> AtomContext:
        W, H = self.atoms_per_window_queries, self.atoms_per_window_keys
        atom_mask = feats["atom_pad_mask"].astype(bool)
        n_atoms = atom_mask.shape[0]
        K = n_atoms // W

        def to_keys(x: Array) -> Array:
            return single_to_keys(x, W, H)

        with autocast(None):
            c = self.embed_atom_features(atom_features(feats))
            q = c
            p = None
            if self.structure_prediction:
                assert self.embed_atompair_ref_pos is not None
                assert self.embed_atompair_ref_dist is not None
                assert self.embed_atompair_mask is not None
                assert self.z_to_p_trans is not None
                assert self.c_to_p_trans_q is not None
                assert self.c_to_p_trans_k is not None
                assert self.p_mlp is not None
                assert z is not None
                ref_pos = feats["ref_pos"].astype(jnp.float32)
                d = to_keys(ref_pos).reshape(K, 1, H, 3) - ref_pos.reshape(K, W, 1, 3)
                d_norm = 1.0 / (1.0 + jnp.sum(d * d, axis=-1, keepdims=True))
                mask_q = atom_mask.reshape(K, W, 1)
                mask_k = to_keys(atom_mask[:, None].astype(jnp.float32)).reshape(K, 1, H).astype(bool)
                uid = feats["ref_space_uid"]
                uid_k = jnp.round(to_keys(uid[:, None].astype(jnp.float32))).reshape(K, 1, H).astype(uid.dtype)
                v = (mask_q & mask_k & (uid.reshape(K, W, 1) == uid_k)).astype(jnp.float32)[..., None]
                p = self.embed_atompair_ref_pos(d) * v
                p = p + self.embed_atompair_ref_dist(d_norm) * v
                p = p + self.embed_atompair_mask(v) * v

                z_to_p = _run(self.z_to_p_trans, z.astype(jnp.float32))
                tok = feats["atom_to_token"]
                tok_k = jnp.round(to_keys(tok[:, None].astype(jnp.float32))).astype(tok.dtype)
                valid_k = to_keys(feats["atom_pad_mask"][:, None].astype(jnp.float32))
                valid = feats["atom_pad_mask"].reshape(K, W, 1, 1) * valid_k.reshape(K, 1, H, 1)
                p = p + z_to_p[tok.reshape(K, W, 1), tok_k.reshape(K, 1, H)] * valid

                p = p + _run(self.c_to_p_trans_q, c.reshape(K, W, 1, -1))
                p = p + _run(self.c_to_p_trans_k, to_keys(c).reshape(K, 1, H, -1))
                p = p + _run(self.p_mlp, p)
        return AtomContext(q=q, c=c, p=p)

    def pair_biases(self, ctx: AtomContext) -> Array:
        assert self.atom_encoder is not None
        assert ctx.p is not None
        return self.atom_encoder.pair_biases(ctx.p)

    def __call__(
        self,
        feats: Feats,
        ctx: AtomContext,
        biases: Array | None = None,
        r: Float[Array, "S N 3"] | None = None,
        rope: tuple[Array, Array] | None = None,
        conditions: LayerCondition | None = None,
    ) -> tuple[Array, Array]:
        q = ctx.q[None]
        if self.structure_prediction:
            assert r is not None
            assert rope is not None
            assert biases is not None
            assert self.r_to_q_trans is not None
            assert self.atom_encoder is not None
            atom_mask = feats["atom_pad_mask"].astype(jnp.float32)
            with autocast(None):
                q = q.astype(jnp.float32) + self.r_to_q_trans(r.astype(jnp.float32)) * atom_mask[None, :, None]
            q = self.atom_encoder(
                q,
                ctx.c[None],
                biases,
                feats["atom_pad_mask"],
                rope,
                conditions,
                conditions_are_logits=conditions is not None,
            )

        with autocast(None):
            q_to_a = _run(self.atom_to_token_trans, q.astype(jnp.float32)).astype(jnp.float32)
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
            self.z_to_p_trans,
            self.r_to_q_trans,
            self.c_to_p_trans_k,
            self.c_to_p_trans_q,
            self.p_mlp,
            self.atom_to_token_trans,
        )


class AtomAttentionDecoder(eqx.Module):
    a_to_q_trans: Linear
    atom_decoder: AtomTransformer
    atom_feat_to_atom_pos_update: list  # [LayerNorm, LinearNoBias]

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
        rope: tuple[Array, Array],
        conditions: LayerCondition | None = None,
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
            rope,
            conditions,
            conditions_are_logits=conditions is not None,
        )
        with autocast(None):
            return _run(self.atom_feat_to_atom_pos_update, q.astype(jnp.float32))

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.a_to_q_trans, self.atom_feat_to_atom_pos_update)
