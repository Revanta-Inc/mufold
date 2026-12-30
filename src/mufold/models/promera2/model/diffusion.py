from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera.config import Dims
from mufold.models.promera.model import diffusion as promera
from mufold.models.promera2.config import RoPEConfig, ScoreModelConfig
from mufold.models.promera2.model.encoders import AtomAttentionDecoder, AtomAttentionEncoder, AtomContext
from mufold.models.promera2.model.rope import mean_position_by_token, rope_3d
from mufold.models.promera2.model.transformers import Conditions, DiffusionTransformer
from mufold.nn.conditioning import PairwiseConditioning, SingleConditioning
from mufold.nn.linear import linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast

__all__ = ["AtomDiffusion", "DiffusionModule", "ScoreContext"]

type Feats = dict[str, Array]


class ScoreContext(eqx.Module):
    atom: AtomContext
    token_biases: Array  # [depth, h, M, M]
    encoder_biases: Array
    decoder_biases: Array
    encoder_conditions: Conditions
    decoder_conditions: Conditions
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
        self.token_head_dim = 2 * token_s // cfg.token_transformer_heads
        self.single_conditioner = SingleConditioning(
            dims.s_input_dim,
            token_s,
            cfg.dim_fourier,
            cfg.conditioning_transition_layers,
            s_trunk=False,
            key=keys[0],
        )
        self.pairwise_conditioner = PairwiseConditioning(
            token_z, token_z, cfg.conditioning_transition_layers, key=keys[1]
        )
        self.atom_attention_encoder = AtomAttentionEncoder(
            dims, cfg.atom_encoder_depth, cfg.atom_encoder_heads, key=keys[2]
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
            packed=True,
            key=keys[4],
        )
        self.a_norm = LayerNorm(2 * token_s)
        self.atom_attention_decoder = AtomAttentionDecoder(
            dims, cfg.atom_decoder_depth, cfg.atom_decoder_heads, key=keys[5]
        )

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.single_conditioner,)

    def context(self, feats: Feats, s_inputs: Array, z_trunk: Array, relpos: Array) -> ScoreContext:
        z = self.pairwise_conditioner(z_trunk, relpos)
        atom = self.atom_attention_encoder.context(feats, z=z)
        assert atom.p is not None
        token_biases = hpf_jax.prepare_attention_bias(
            self.token_transformer.pair_biases(z),
            feats["token_pad_mask"][None, None, None, :],
            neg_inf=-1e6,
        )
        encoder = self.atom_attention_encoder.atom_encoder
        decoder = self.atom_attention_decoder.atom_decoder
        with autocast(None):
            return ScoreContext(
                atom=atom,
                token_biases=token_biases,
                encoder_biases=encoder.pair_biases(atom.p),
                decoder_biases=decoder.pair_biases(atom.p),
                encoder_conditions=encoder.conditions(atom.c),
                decoder_conditions=decoder.conditions(atom.c),
                s_static=self.single_conditioner.static(None, s_inputs.astype(jnp.float32)),
            )

    def __call__(
        self, feats: Feats, ctx: ScoreContext, r_noisy: Float[Array, "S N 3"], times: Array
    ) -> Float[Array, "S N 3"]:
        with autocast(None):
            atom_rope = rope_3d(r_noisy, feats["atom_pad_mask"], self.atom_head_dim, self.atom_rope)
            token_rope = rope_3d(*mean_position_by_token(r_noisy, feats), self.token_head_dim, self.token_rope)
            s = self.single_conditioner.step(times, ctx.s_static)
        a, q = self.atom_attention_encoder(
            feats, ctx.atom, ctx.encoder_biases, r_noisy, atom_rope, ctx.encoder_conditions
        )
        a = a.astype(jnp.float32) + self.s_to_a_linear[1](self.s_to_a_linear[0](s))
        a = self.a_norm(self.token_transformer(a, s, ctx.token_biases, token_rope))
        return self.atom_attention_decoder(a, q, ctx.decoder_biases, feats, atom_rope, ctx.decoder_conditions)


class AtomDiffusion(promera.AtomDiffusion):
    score_model: DiffusionModule  # ty: ignore[incompatible-attribute-override]

    def __init__(self, dims: Dims, cfg: ScoreModelConfig, *, key: PRNGKeyArray) -> None:
        self.score_model = DiffusionModule(dims, cfg, key=key)
        self.sigma_data = cfg.sigma_data
