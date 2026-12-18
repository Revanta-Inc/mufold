from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.models.esmc.model import EsmcModel
from mufold.models.simplefold2.config import ModelConfig
from mufold.models.simplefold2.model.e1 import E1Model
from mufold.models.simplefold2.model.layers import (
    AdaLNOutputModule,
    FourierEncoding,
    HomogenTrunk,
    LinearProjector,
    RopePair,
)
from mufold.nn.atoms import mean_over_token_atoms
from mufold.nn.linear import Linear
from mufold.nn.precision import cast

__all__ = ["BioMoleculeFlowTransformer", "StepCache"]


class StepCache(NamedTuple):
    """Loop-invariant atom projections and RoPE tables hoisted once ahead of the diffusion scan."""

    static_atom_proj: Float[Array, "b n c"]
    res_rope: RopePair | None
    atom_rope: RopePair | None


def _rms_norm_fp32(x: Float[Array, "... d"]) -> Float[Array, "... d"]:
    """Matches ``torch.nn.functional.rms_norm(x.float(), (d,))`` with fp32 machine-epsilon eps."""
    x32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + jnp.finfo(jnp.float32).eps)
    return (x32 * inv_rms).astype(x.dtype)


def _gather(values: Float[Array, "b m ..."], idx: Int[Array, "b n"]) -> Float[Array, "b n ..."]:
    safe = jnp.clip(idx.astype(jnp.int32), 0, max(values.shape[1] - 1, 0))
    return jax.vmap(lambda v, i: v[i])(values, safe)


def _pool_atoms_to_tokens(
    atom_latent: Float[Array, "b n c"],
    feats: Mapping[str, Array],
    n_tokens: int,
    atom_mask: Bool[Array, "b n"] | None = None,
) -> Float[Array, "b m c"]:
    """Deterministic fused ``token_atom_mean`` when a host table is provided, else segment sum."""
    if "token_atom_index" in feats and "token_atom_mask" in feats:
        return mean_over_token_atoms(atom_latent, feats["token_atom_index"], feats["token_atom_mask"])
    atom_to_token_map = feats["atom_to_token_map"]
    weights = jnp.ones(atom_to_token_map.shape, jnp.float32) if atom_mask is None else atom_mask.astype(jnp.float32)
    idx = jnp.where(weights > 0.0, atom_to_token_map.astype(jnp.int32), n_tokens)

    def pool_one(lat: Array, i: Array, w: Array) -> Array:
        sums = (
            jnp.zeros((n_tokens, lat.shape[-1]), jnp.float32)
            .at[i]
            .add(lat.astype(jnp.float32) * w[:, None], mode="drop")
        )
        counts = jnp.zeros((n_tokens,), jnp.float32).at[i].add(w, mode="drop")
        return (sums / (counts[:, None] + 1e-6)).astype(lat.dtype)

    return jax.vmap(pool_one)(atom_latent, idx, weights)


def _one_hot(x: Array, num_classes: int) -> Array:
    if x.shape[-1] == num_classes and (jnp.issubdtype(x.dtype, jnp.floating) or x.ndim >= 3):
        return x.astype(jnp.float32)
    return jax.nn.one_hot(x.astype(jnp.int32), num_classes, dtype=jnp.float32)


class BioMoleculeFlowTransformer(eqx.Module):
    """SimpleFold2 flow-matching denoiser; field names match Apple's safetensors checkpoints."""

    config: ModelConfig = eqx.field(static=True)
    coord_embedder: FourierEncoding
    index_embedder: FourierEncoding
    time_embedder: FourierEncoding
    length_embedder: LinearProjector | None
    encoding_trunk: HomogenTrunk
    flow_trunk: HomogenTrunk
    atom_encoder: HomogenTrunk
    atom_decoder: HomogenTrunk
    atom_input_proj: LinearProjector
    esm_combine: tuple[Float[Array, " n_layers"], ...]
    residue_input_proj: LinearProjector
    sc_concat_proj: Linear | None
    flow_latent_project: LinearProjector
    atom_encoder_down_proj: LinearProjector
    atom_encoder_up_proj: LinearProjector
    atom_decoder_down_proj: LinearProjector
    atom_encoder_c_proj: LinearProjector
    atom_decoder_c_proj: LinearProjector
    velocity_module: AdaLNOutputModule
    esmc: EsmcModel | None
    e1: E1Model | None

    def __init__(
        self,
        config: ModelConfig,
        *,
        key: PRNGKeyArray,
        esmc: EsmcModel | None = None,
        e1: E1Model | None = None,
    ) -> None:
        self.config = config
        keys = jax.random.split(key, 18)

        self.coord_embedder = FourierEncoding.from_config(config.coord_embedder, key=keys[0])
        self.index_embedder = FourierEncoding.from_config(config.index_embedder, key=keys[1])
        self.time_embedder = FourierEncoding.from_config(config.time_embedder, key=keys[2])
        self.length_embedder = (
            LinearProjector(1, config.hidden_size, bias=False, key=keys[3]) if config.use_length_condition else None
        )

        self.encoding_trunk = HomogenTrunk(config.encoding_trunk, key=keys[4])
        self.flow_trunk = HomogenTrunk(config.flow_trunk, key=keys[5])
        self.atom_encoder = HomogenTrunk(config.atom_encoder, key=keys[6])
        self.atom_decoder = HomogenTrunk(config.atom_decoder, key=keys[7])

        atom_feat_dim = 425 + self.coord_embedder.embed_dim * 2 + self.index_embedder.embed_dim
        self.atom_input_proj = LinearProjector(atom_feat_dim, config.hidden_size, key=keys[8])
        self.esm_combine = tuple(jnp.zeros((n,), dtype=jnp.float32) for n in config.resolved_plm_num_layers)

        residue_feat_dim = (
            37 + sum(config.resolved_plm_dims) + max(config.bond_dim, 0) + (4 if config.use_chirality else 0)
        )
        self.residue_input_proj = LinearProjector(residue_feat_dim, config.hidden_size, key=keys[9])
        self.sc_concat_proj = (
            Linear(config.hidden_size + self.coord_embedder.embed_dim, config.hidden_size, key=keys[10], use_bias=True)
            if config.use_self_conditioning
            else None
        )

        h, a_enc, a_dec = config.hidden_size, config.atom_encoder.hidden_size, config.atom_decoder.hidden_size
        self.flow_latent_project = LinearProjector(h * 2, h, key=keys[11])
        self.atom_encoder_down_proj = LinearProjector(h, a_enc, key=keys[12])
        self.atom_encoder_up_proj = LinearProjector(a_enc, h, key=keys[13])
        self.atom_decoder_down_proj = LinearProjector(h, a_dec, key=keys[14])
        self.atom_encoder_c_proj = LinearProjector(h, a_enc, bias=False, key=keys[15])
        self.atom_decoder_c_proj = LinearProjector(h, a_dec, bias=False, key=keys[16])
        self.velocity_module = AdaLNOutputModule(a_dec, config.output_channels, h, key=keys[17])
        self.esmc = esmc
        self.e1 = e1

    def combine_esm_layers(self, esm_layers: Sequence[Float[Array, "b m n_layers d"]]) -> Float[Array, "b m sum_d"]:
        """Mix per-layer PLM states with ``softmax(esm_combine[i])``, RMS-norm when fused, and concatenate."""
        fused = self.config.resolved_plm_is_fused
        out = []
        for logits, raw in zip(self.esm_combine, esm_layers, strict=True):
            weights = jax.nn.softmax(logits.astype(jnp.float32), axis=0).astype(raw.dtype)
            emb = jnp.einsum("btnc,n->btc", raw, weights, preferred_element_type=jnp.float32).astype(raw.dtype)
            out.append(_rms_norm_fp32(emb) if fused else emb)
        return jnp.concatenate(out, axis=-1)

    @staticmethod
    def residue_features(feats: Mapping[str, Array]) -> Float[Array, "b m 37"]:
        flags = [
            feats[k][..., None].astype(jnp.float32)
            for k in ("is_protein", "is_rna", "is_dna", "is_ligand", "is_atomized")
        ]
        return jnp.concatenate([*flags, feats["restype"].astype(jnp.float32)], axis=-1)

    @staticmethod
    def residue_pe_pos(feats: Mapping[str, Array]) -> Float[Array, "b m 4"]:
        return jnp.stack(
            [feats[k].astype(jnp.float32) for k in ("residue_index", "entity_id", "asym_id", "sym_id")], axis=-1
        )

    @staticmethod
    def atom_pe_pos(feats: Mapping[str, Array]) -> Float[Array, "b n 4"]:
        return jnp.concatenate(
            [feats["ref_space_uid"][..., None].astype(jnp.float32), feats["ref_pos"].astype(jnp.float32)], axis=-1
        )

    def _static_atom_tail(self, feats: Mapping[str, Array], res_feat: Float[Array, "b m 37"]) -> tuple[Array, Array]:
        b_sz, n_atoms = feats["ref_pos"].shape[:2]
        a2t = feats["atom_to_token_map"]
        chars_raw = feats["ref_atom_name_chars"]
        if chars_raw.ndim >= 3 and chars_raw.shape[-1] in (64, 256):
            ref_atom_chars = chars_raw.astype(jnp.float32).reshape(b_sz, n_atoms, 256)
        else:
            ref_atom_chars = jax.nn.one_hot(chars_raw.astype(jnp.int32), 64, dtype=jnp.float32).reshape(
                b_sz, n_atoms, 256
            )
        ref_pos_emb = self.coord_embedder(feats["ref_pos"])
        tail = jnp.concatenate(
            [
                _gather(res_feat, a2t),
                self.index_embedder(a2t[..., None].astype(jnp.float32)),
                feats["ref_charge"][..., None].astype(jnp.float32),
                feats["ref_mask"][..., None].astype(jnp.float32),
                feats["resolved_atom_mask"][..., None].astype(jnp.float32),
                feats["is_atomized_atom_level"][..., None].astype(jnp.float32),
                _one_hot(feats["ref_element"], 128),
                ref_atom_chars,
            ],
            axis=-1,
        )
        return ref_pos_emb, tail

    def precompute_step_cache(self, feats: Mapping[str, Array], res_feat: Float[Array, "b m 37"]) -> StepCache:
        """Hoist static atom input projection and residue/atom RoPE tables outside the diffusion scan."""
        ref_pos_emb, tail = self._static_atom_tail(feats, res_feat)
        c_dim = self.coord_embedder.embed_dim
        w = self.atom_input_proj.proj.weight
        b = self.atom_input_proj.proj.bias
        w_static = jnp.concatenate([w[:, :c_dim], w[:, 2 * c_dim :]], axis=-1)
        x_static = jnp.concatenate([ref_pos_emb, tail], axis=-1)
        xs_c, ws_c, b_c = cast(x_static, w_static, b)
        static_proj = xs_c @ ws_c.T
        if b_c is not None:
            static_proj = static_proj + b_c
        return StepCache(
            static_atom_proj=static_proj,
            res_rope=self.flow_trunk.rope_for(self.residue_pe_pos(feats)),
            atom_rope=self.atom_encoder.rope_for(self.atom_pe_pos(feats)),
        )

    def encode(
        self,
        feats: Mapping[str, Array],
        *,
        esm_layers: Sequence[Array] | None = None,
        esm_s: Array | None = None,
        token_mask: Bool[Array, "b m"] | None = None,
        remat: bool = False,
    ) -> tuple[Float[Array, "b m c"], Float[Array, "b m 37"]]:
        """Run the residue encoding trunk once per structure."""
        if esm_s is None:
            if esm_layers is not None:
                esm_s = self.combine_esm_layers(esm_layers)
            elif "esm_s" in feats:
                esm_s = feats["esm_s"]
            else:
                raise ValueError("provide esm_layers, esm_s, or feats['esm_s']")

        res_feat = self.residue_features(feats)
        parts: list[Array] = [res_feat, esm_s.astype(jnp.float32)]
        if self.config.bond_dim > 0:
            parts.append(feats["token_bonds_laplacian"].astype(jnp.float32))
        if self.config.use_chirality:
            parts.append(feats["token_chiral_feats"].astype(jnp.float32))

        latent = self.encoding_trunk(
            self.residue_input_proj(jnp.concatenate(parts, axis=-1)),
            pos=self.residue_pe_pos(feats),
            key_mask=token_mask,
            remat=remat,
        )
        return latent, res_feat

    def denoise_step(
        self,
        noised_pos: Float[Array, "b n 3"],
        t: Float[Array, " b"],
        feats: Mapping[str, Array],
        encoding_latent: Float[Array, "b m c"],
        res_feat: Float[Array, "b m 37"],
        *,
        self_cond_pos: Float[Array, "b n 3"] | None = None,
        use_self_cond_mask: Bool[Array, ""] | bool = True,
        token_mask: Bool[Array, "b m"] | None = None,
        atom_mask: Bool[Array, "b n"] | None = None,
        step_cache: StepCache | None = None,
        remat: bool = False,
    ) -> tuple[Float[Array, "b n 3"], Float[Array, "b m c"]]:
        """Single denoiser evaluation reusing the cached encoding-trunk latent."""
        b_sz = noised_pos.shape[0]
        n_tokens = res_feat.shape[1]

        c_emb = self.time_embedder(t)
        if self.length_embedder is not None:
            length = feats["max_num_tokens"].astype(jnp.float32)
            length = jnp.broadcast_to(length[None, None], (b_sz, 1)) if length.ndim == 0 else length.reshape(b_sz, 1)
            c_emb = c_emb + self.length_embedder(jnp.log(length))

        a2t = feats["atom_to_token_map"]
        noised_pos_emb = self.coord_embedder(noised_pos)
        if step_cache is not None:
            c_dim = self.coord_embedder.embed_dim
            np_c, wn_c = cast(noised_pos_emb, self.atom_input_proj.proj.weight[:, c_dim : 2 * c_dim])
            atom_input = self.atom_input_proj.norm(step_cache.static_atom_proj + np_c @ wn_c.T)
            res_rope, atom_rope = step_cache.res_rope, step_cache.atom_rope
            res_pe, atom_pe = None, None
        else:
            ref_pos_emb, tail = self._static_atom_tail(feats, res_feat)
            atom_input = self.atom_input_proj(jnp.concatenate([ref_pos_emb, noised_pos_emb, tail], axis=-1))
            res_rope, atom_rope = None, None
            res_pe, atom_pe = self.residue_pe_pos(feats), self.atom_pe_pos(feats)

        atom_lat = self.atom_encoder_down_proj(atom_input)
        atom_lat = self.atom_encoder(
            atom_lat, c=self.atom_encoder_c_proj(c_emb), pos=atom_pe, rope=atom_rope, key_mask=atom_mask, remat=remat
        )
        atom_lat = self.atom_encoder_up_proj(atom_lat)

        flow_lat = _pool_atoms_to_tokens(atom_lat, feats, n_tokens, atom_mask=atom_mask)
        if self.config.use_self_conditioning:
            assert self.sc_concat_proj is not None
            zeros = jnp.zeros((*flow_lat.shape[:-1], self.coord_embedder.embed_dim), dtype=flow_lat.dtype)
            if self_cond_pos is None or (isinstance(use_self_cond_mask, bool) and not use_self_cond_mask):
                sc_emb = zeros
            else:
                sc_emb = self.coord_embedder(_gather(self_cond_pos, feats["token_rep_atom_idxs"])).astype(
                    flow_lat.dtype
                )
                if not isinstance(use_self_cond_mask, bool):
                    sc_emb = jnp.where(use_self_cond_mask, sc_emb, zeros)
            flow_lat = self.sc_concat_proj(jnp.concatenate([flow_lat, sc_emb], axis=-1))

        flow_lat = self.flow_latent_project(jnp.concatenate([flow_lat, encoding_latent], axis=-1))
        flow_lat = self.flow_trunk(flow_lat, c=c_emb, pos=res_pe, rope=res_rope, key_mask=token_mask, remat=remat)

        dec_lat = self.atom_decoder_down_proj(_gather(flow_lat, a2t) + atom_lat)
        dec_lat = self.atom_decoder(
            dec_lat, c=self.atom_decoder_c_proj(c_emb), pos=atom_pe, rope=atom_rope, key_mask=atom_mask, remat=remat
        )
        return self.velocity_module(dec_lat, c=c_emb), flow_lat

    def __call__(
        self,
        noised_pos: Float[Array, "b n 3"],
        t: Float[Array, " b"],
        feats: Mapping[str, Array],
        *,
        esm_layers: Sequence[Array] | None = None,
        esm_s: Array | None = None,
        latent: Float[Array, "b m c"] | None = None,
        res_feat: Float[Array, "b m 37"] | None = None,
        self_cond_pos: Float[Array, "b n 3"] | None = None,
        token_mask: Bool[Array, "b m"] | None = None,
        atom_mask: Bool[Array, "b n"] | None = None,
        remat: bool = False,
    ) -> dict[str, Any]:
        if latent is None or res_feat is None:
            latent, res_feat = self.encode(
                feats, esm_layers=esm_layers, esm_s=esm_s, token_mask=token_mask, remat=remat
            )
        velocity, flow_latent = self.denoise_step(
            noised_pos,
            t,
            feats,
            latent,
            res_feat,
            self_cond_pos=self_cond_pos,
            token_mask=token_mask,
            atom_mask=atom_mask,
            remat=remat,
        )
        return {"predict_velocity": velocity, "latent": latent, "flow_latent": flow_latent, "res_feat": res_feat}
