from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera.config import Dims, ScoreModelConfig
from mufold.models.promera.model.encoders import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
    AtomContext,
    PairwiseConditioning,
    SingleConditioning,
)
from mufold.models.promera.model.transformers import (
    DiffusionTransformer,
    LayerCondition,
)
from mufold.nn.linear import linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast
from mufold.sampling import edm_c_noise, edm_denoised, edm_input

__all__ = ["AtomDiffusion", "DiffusionModule", "ScoreContext"]

type Feats = dict[str, Array]


class ScoreContext(eqx.Module):
    s_trunk: Array
    s_inputs: Array
    z: Array  # pairwise-conditioned trunk pair representation
    atom: AtomContext
    token_biases: Array  # [depth, h, M, M]
    encoder_biases: Array
    decoder_biases: Array
    # Both atom transformers' adaptive-norm modulations and output gates on the
    # fixed atom conditioning c (None only for a transformer with no layers).
    encoder_conditions: LayerCondition | None
    decoder_conditions: LayerCondition | None
    s_static: Array | None = None


class DiffusionModule(eqx.Module):
    single_conditioner: SingleConditioning
    pairwise_conditioner: PairwiseConditioning
    atom_attention_encoder: AtomAttentionEncoder
    s_to_a_linear: list  # nn.Sequential(LayerNorm, LinearNoBias)
    token_transformer: DiffusionTransformer
    a_norm: LayerNorm
    atom_attention_decoder: AtomAttentionDecoder

    def __init__(self, dims: Dims, cfg: ScoreModelConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 6)
        token_s, token_z = dims.token_s, dims.token_z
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
            structure_prediction=True,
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
            fp32_attention=True,
            fp32_residual=True,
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
        s_trunk: Array,
        z_trunk: Array,
        relpos: Array,
        n_samples: int = 1,
    ) -> ScoreContext:
        del n_samples
        z = self.pairwise_conditioner(z_trunk, relpos)
        atom = self.atom_attention_encoder.context(feats, s_trunk, z)
        assert atom.p is not None
        token_biases = hpf_jax.prepare_attention_bias(
            self.token_transformer.pair_biases(z),
            feats["token_pad_mask"][None, None, None, :],
            neg_inf=-1e6,
        )
        encoder = self.atom_attention_encoder.atom_encoder
        decoder = self.atom_attention_decoder.atom_decoder
        with autocast(None):
            s_static = self.single_conditioner.static(s_trunk.astype(jnp.float32), s_inputs.astype(jnp.float32))
            encoder_biases = self.atom_attention_encoder.pair_biases(atom)
            decoder_biases = decoder.pair_biases(atom.p)
            encoder_conditions = encoder.conditions(atom.c)
            decoder_conditions = decoder.conditions(atom.c)
        return ScoreContext(
            s_trunk=s_trunk,
            s_inputs=s_inputs,
            z=z,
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
        # `times` may be [1] (one noise level shared by every sample, as the
        # sampler passes it): the conditioning is then computed once and
        # broadcast rather than once per identical sample.
        with autocast(None):
            if ctx.s_static is not None:
                s = self.single_conditioner.step(times, ctx.s_static)
            else:
                s = self.single_conditioner(times, ctx.s_trunk.astype(jnp.float32), ctx.s_inputs.astype(jnp.float32))
        a, q_skip = self.atom_attention_encoder(
            feats,
            ctx.atom,
            ctx.encoder_biases,
            r_noisy,
            ctx.encoder_conditions,
        )
        a = a.astype(jnp.float32) + self.s_to_a_linear[1](self.s_to_a_linear[0](s))
        a = self.token_transformer(
            a,
            s,
            ctx.token_biases,
            feats["token_pad_mask"],
            bias_includes_mask=True,
        )
        a = self.a_norm(a)
        return self.atom_attention_decoder(
            a,
            q_skip,
            ctx.atom,
            ctx.decoder_biases,
            feats,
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
        """`sigma` is per sample, or ``[1]`` for a level all samples share."""
        sd = self.sigma_data
        sig = sigma[:, None, None]
        r_update = self.score_model(feats, ctx, edm_input(noised_atom_coords, sig, sd), edm_c_noise(sigma, sd))
        return edm_denoised(noised_atom_coords, r_update, sig, sd)
