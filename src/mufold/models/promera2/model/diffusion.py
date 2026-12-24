from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera2.config import Dims, RoPEConfig, ScoreModelConfig
from mufold.models.promera2.model.encoders import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
    AtomContext,
    PairwiseConditioning,
    SingleConditioning,
)
from mufold.models.promera2.model.rope import masked_3d_rope, mean_noisy_positions_by_token
from mufold.models.promera2.model.transformers import DiffusionTransformer, LayerCondition, RoPEPair
from mufold.nn.linear import linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast
from mufold.sampling import edm_c_noise, edm_denoised, edm_input

__all__ = ["AtomDiffusion", "DiffusionModule", "ScoreContext"]

type Feats = dict[str, Array]


class ScoreContext(eqx.Module):
    atom: AtomContext
    token_biases: Array  # [depth, h, M, M]
    encoder_biases: Array
    decoder_biases: Array
    encoder_conditions: LayerCondition | None
    decoder_conditions: LayerCondition | None
    s_static: Array


class DiffusionModule(eqx.Module):
    single_conditioner: SingleConditioning
    pairwise_conditioner: PairwiseConditioning
    atom_attention_encoder: AtomAttentionEncoder
    s_to_a_linear: list  # [LayerNorm, LinearNoBias]
    token_transformer: DiffusionTransformer
    a_norm: LayerNorm
    atom_attention_decoder: AtomAttentionDecoder
    atom_rope: RoPEConfig = eqx.field(static=True)
    token_rope: RoPEConfig = eqx.field(static=True)
    atom_head_dim: int = eqx.field(static=True)
    token_head_dim: int = eqx.field(static=True)

    def __init__(self, dims: Dims, cfg: ScoreModelConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 6)
        token_s, token_z = dims.token_s, dims.token_z
        self.atom_rope = cfg.atom_rope
        self.token_rope = cfg.token_rope
        self.atom_head_dim = dims.atom_s // cfg.atom_encoder_heads
        self.token_head_dim = (2 * token_s) // cfg.token_transformer_heads
        self.single_conditioner = SingleConditioning(
            dims.s_input_dim,
            token_s,
            cfg.dim_fourier,
            cfg.conditioning_transition_layers,
            fp32_phase=True,
            key=keys[0],
        )
        self.pairwise_conditioner = PairwiseConditioning(
            token_z, token_z, cfg.conditioning_transition_layers, key=keys[1]
        )
        self.atom_attention_encoder = AtomAttentionEncoder(
            dims.atom_s,
            dims.atom_z,
            token_s,
            token_z,
            dims.atoms_per_window_queries,
            dims.atoms_per_window_keys,
            dims.atom_feature_dim,
            cfg.atom_encoder_depth,
            cfg.atom_encoder_heads,
            key=keys[2],
        )
        self.s_to_a_linear = [
            LayerNorm(2 * token_s),
            linear(2 * token_s, 2 * token_s, keys[3], init="final"),
        ]
        self.token_transformer = DiffusionTransformer(
            cfg.token_transformer_depth,
            cfg.token_transformer_heads,
            2 * token_s,
            2 * token_s,
            token_z,
            packed_projection=True,
            key=keys[4],
        )
        self.a_norm = LayerNorm(2 * token_s)
        self.atom_attention_decoder = AtomAttentionDecoder(
            dims.atom_s,
            dims.atom_z,
            token_s,
            dims.atoms_per_window_queries,
            dims.atoms_per_window_keys,
            cfg.atom_decoder_depth,
            cfg.atom_decoder_heads,
            key=keys[5],
        )

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.single_conditioner,)

    def context(
        self,
        feats: Feats,
        s_inputs: Array,
        z_trunk: Array,
        relpos: Array,
        n_samples: int = 1,
    ) -> ScoreContext:
        del n_samples
        z = self.pairwise_conditioner(z_trunk, relpos)
        atom = self.atom_attention_encoder.context(feats, z)
        assert atom.p is not None
        assert self.atom_attention_encoder.atom_encoder is not None
        token_biases = hpf_jax.prepare_attention_bias(
            self.token_transformer.pair_biases(z),
            feats["token_pad_mask"][None, None, None, :],
            neg_inf=-1e6,
        )
        encoder = self.atom_attention_encoder.atom_encoder
        decoder = self.atom_attention_decoder.atom_decoder
        with autocast(None):
            s_static = self.single_conditioner.static(s_inputs.astype(jnp.float32))
            encoder_biases = self.atom_attention_encoder.pair_biases(atom)
            decoder_biases = decoder.pair_biases(atom.p)
            encoder_conditions = encoder.conditions(atom.c, apply_sigmoid=False)
            decoder_conditions = decoder.conditions(atom.c, apply_sigmoid=False)
        return ScoreContext(
            atom=atom,
            token_biases=token_biases,
            encoder_biases=encoder_biases,
            decoder_biases=decoder_biases,
            encoder_conditions=encoder_conditions,
            decoder_conditions=decoder_conditions,
            s_static=s_static,
        )

    def __call__(
        self, feats: Feats, ctx: ScoreContext, r_noisy: Float[Array, "S N 3"], times: Array
    ) -> Float[Array, "S N 3"]:
        S = r_noisy.shape[0]
        with autocast(None):
            atom_mask = jnp.broadcast_to(feats["atom_pad_mask"].astype(bool)[None, :], (S, r_noisy.shape[1]))
            atom_rope = masked_3d_rope(
                r_noisy,
                atom_mask,
                head_dim=self.atom_head_dim,
                spatial_pairs_per_axis=self.atom_rope.spatial_pairs_per_axis,
                spatial_base_frequency=self.atom_rope.spatial_base_frequency,
                spatial_frequency_scale=self.atom_rope.spatial_frequency_scale,
            )
            token_positions, valid_tokens = mean_noisy_positions_by_token(r_noisy, feats)
            tok_cos, tok_sin = masked_3d_rope(
                token_positions,
                valid_tokens,
                head_dim=self.token_head_dim,
                spatial_pairs_per_axis=self.token_rope.spatial_pairs_per_axis,
                spatial_base_frequency=self.token_rope.spatial_base_frequency,
                spatial_frequency_scale=self.token_rope.spatial_frequency_scale,
            )
            token_rope = RoPEPair(tok_cos, tok_sin, tok_cos, tok_sin)
            s = self.single_conditioner.step(times, ctx.s_static)

        a, q_skip = self.atom_attention_encoder(
            feats,
            ctx.atom,
            ctx.encoder_biases,
            r_noisy,
            atom_rope,
            ctx.encoder_conditions,
        )
        a = a.astype(jnp.float32) + self.s_to_a_linear[1](self.s_to_a_linear[0](s))
        a = self.token_transformer(
            a,
            s,
            ctx.token_biases,
            feats["token_pad_mask"],
            token_rope,
            bias_includes_mask=True,
        )
        a = self.a_norm(a)
        return self.atom_attention_decoder(
            a,
            q_skip,
            ctx.atom,
            ctx.decoder_biases,
            feats,
            atom_rope,
            ctx.decoder_conditions,
        )


class AtomDiffusion(eqx.Module):
    score_model: DiffusionModule
    sigma_data: float = eqx.field(static=True)

    def __init__(self, dims: Dims, cfg: ScoreModelConfig, *, key: PRNGKeyArray) -> None:
        self.score_model = DiffusionModule(dims, cfg, key=key)
        self.sigma_data = cfg.sigma_data

    def denoise(
        self,
        feats: Feats,
        ctx: ScoreContext,
        noised_atom_coords: Float[Array, "S N 3"],
        sigma: Float[Array, " S"],
    ) -> Float[Array, "S N 3"]:
        sd = self.sigma_data
        with autocast(None):
            coords32 = noised_atom_coords.astype(jnp.float32)
            sigma32 = sigma.astype(jnp.float32)
            sig = sigma32[:, None, None]
            r_noisy = edm_input(coords32, sig, sd)
            noise_times = edm_c_noise(sigma32, sd)
        r_update = self.score_model(feats, ctx, r_noisy, noise_times)
        with autocast(None):
            return edm_denoised(coords32, r_update.astype(jnp.float32), sig, sd)
