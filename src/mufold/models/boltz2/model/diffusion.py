import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.config import Dims, ScoreModelConfig
from mufold.models.boltz2.model.diffusion_conditioning import DiffusionConditioningOutput
from mufold.models.boltz2.model.encoders import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
    AtomIndex,
    atom_index,
)
from mufold.models.boltz2.model.transformers import (
    DiffusionTransformer,
    LayerCondition,
    diffusion_transformer,
)
from mufold.nn.atoms import single_to_keys
from mufold.nn.attention import _cudnn_attention_enabled
from mufold.nn.conditioning import SingleConditioning
from mufold.nn.diffusion_transformer import DtWeights, TokenProjections
from mufold.nn.kernels import cuda_dt, cuda_rt_available, stage_backend_available
from mufold.nn.linear import linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, compute_dtype

__all__ = [
    "HOIST_TOKEN_BIASES_ABOVE",
    "AtomDiffusion",
    "DiffusionModule",
    "ScoreContext",
    "score_model_blocks",
    "single_conditioning_static",
    "single_conditioning_step",
]

type Feats = dict[str, Array]

_f32 = jnp.float32
# Above this token count, compute each token transformer layer's [16, M, M] bias on the fly from z_cond
# instead of hoisting [24, 16, M, M] biases and [M, M, 384] projected pair biases.
HOIST_TOKEN_BIASES_ABOVE: int = 3072


def single_conditioning_static(sc: SingleConditioning, s_trunk: Array, s_inputs: Array) -> Float[Array, "M c"]:
    """The noise-independent half of ``SingleConditioning``: ``single_embed(norm_single(.))``."""
    return sc.single_embed(sc.norm_single(jnp.concatenate([s_trunk, s_inputs], axis=-1)))


def single_conditioning_step(
    sc: SingleConditioning,
    times: Float[Array, " S"],
    s_static: Float[Array, "M c"],
    *,
    transition_dtype: Any = None,
) -> Float[Array, "S M c"]:
    normed_fourier = sc.norm_fourier(sc.fourier_embed(times))
    s = sc.fourier_to_single(normed_fourier)[:, None, :] + s_static[None]
    use_bf16 = cuda_rt_available() and transition_dtype == jnp.bfloat16
    if use_bf16:
        with autocast(jnp.bfloat16):
            for transition in sc.transitions:
                s = s + transition(s, kernel="xla").astype(s.dtype)
    else:
        for transition in sc.transitions:
            s = transition(s) + s
    return s


class ScoreContext(eqx.Module):
    s_static: Float[Array, "M c2"]  # single_conditioning_static(s_trunk, s_inputs)
    q: Float[Array, "N atom_s"]  # conditioning's initial atom queries
    c: Float[Array, "N atom_s"]  # conditioning's atom single conditioning
    token_biases: Array | None  # [token depth, h, M, M], or None when projected on the fly from token_pair_z
    encoder_biases: Array  # [encoder depth, K, h, W, H]
    decoder_biases: Array  # [decoder depth, K, h, W, H]
    # Reuse the fixed conditioning across denoising steps. None recomputes it each time.
    encoder_conditions: LayerCondition | None
    decoder_conditions: LayerCondition | None
    index: AtomIndex
    token_dt: DtWeights | None = None
    encoder_dt: DtWeights | None = None
    decoder_dt: DtWeights | None = None
    token_biases_masked: bool = eqx.field(static=True, default=False)
    atom_biases_masked: bool = eqx.field(static=True, default=False)
    token_projections: TokenProjections | None = None
    token_pair_z: Array | None = None
    token_trans_proj_z: Any = None

    @property
    def n_atoms(self) -> int:
        return self.q.shape[0]


class DiffusionModule(eqx.Module):
    single_conditioner: SingleConditioning
    atom_attention_encoder: AtomAttentionEncoder
    s_to_a_linear: list  # nn.Sequential(LayerNorm, LinearNoBias)
    token_transformer: DiffusionTransformer
    a_norm: LayerNorm
    atom_attention_decoder: AtomAttentionDecoder

    def __init__(self, dims: Dims, cfg: ScoreModelConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 5)
        token_s, W, H = dims.token_s, dims.atoms_per_window_queries, dims.atoms_per_window_keys
        self.single_conditioner = SingleConditioning(
            token_s, token_s, cfg.dim_fourier, cfg.conditioning_transition_layers, key=keys[0]
        )
        self.atom_attention_encoder = AtomAttentionEncoder(
            dims.atom_s,
            token_s,
            W,
            H,
            cfg.atom_encoder_depth,
            cfg.atom_encoder_heads,
            structure_prediction=True,
            key=keys[1],
        )
        self.s_to_a_linear = [
            LayerNorm(2 * token_s),
            linear(2 * token_s, 2 * token_s, keys[2], init="final"),
        ]
        self.token_transformer = diffusion_transformer(
            cfg.token_transformer_depth,
            cfg.token_transformer_heads,
            2 * token_s,
            2 * token_s,
            key=keys[3],
        )
        self.a_norm = LayerNorm(2 * token_s)
        self.atom_attention_decoder = AtomAttentionDecoder(
            dims.atom_s,
            token_s,
            W,
            H,
            cfg.atom_decoder_depth,
            cfg.atom_decoder_heads,
            key=keys[4],
        )

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.single_conditioner,)

    def context(
        self,
        feats: Feats,
        s_inputs: Float[Array, "M token_s"],
        s_trunk: Float[Array, "M token_s"],
        conditioning: DiffusionConditioningOutput,
        *,
        hoist_conditions: bool = True,
        z_cond: Array | None = None,
        token_trans_proj_z: Any = None,
    ) -> ScoreContext:
        encoder = self.atom_attention_encoder.atom_encoder
        decoder = self.atom_attention_decoder.atom_decoder
        n_tok = int(z_cond.shape[-2]) if z_cond is not None else int(conditioning.token_trans_bias.shape[-2])
        use_bf16 = compute_dtype() == jnp.bfloat16
        bias_dtype = jnp.bfloat16 if use_bf16 and n_tok > 1536 else _f32
        token_biases: Array | None
        token_pair_z: Array | None
        with autocast(None):
            c = conditioning.c.astype(_f32)
            idx = atom_index(feats)
            if z_cond is not None:
                token_biases = None
                token_pair_z = z_cond.astype(jnp.bfloat16) if use_bf16 else z_cond.astype(_f32)
            else:
                token_biases = self.token_transformer.pair_biases(conditioning.token_trans_bias.astype(bias_dtype))
                token_pair_z = None
            s_static = single_conditioning_static(self.single_conditioner, s_trunk.astype(_f32), s_inputs.astype(_f32))
            q = conditioning.q.astype(_f32)
            encoder_biases = encoder.pair_biases(conditioning.atom_enc_bias.astype(_f32))
            decoder_biases = decoder.pair_biases(conditioning.atom_dec_bias.astype(_f32))
            encoder_conditions = encoder.conditions(c) if hoist_conditions else None
            decoder_conditions = decoder.conditions(c) if hoist_conditions else None
        dt = cuda_dt()
        token_dt = (
            self.token_transformer.prepare_dt_weights()
            if token_biases is not None
            and use_bf16
            and dt is not None
            and (_cudnn_attention_enabled(48) or cuda_rt_available())
            and n_tok <= min(4096, dt.MAX_DT_TOKENS)
            else None
        )
        # Stage-backend attention kernels reuse the same per-layer bias for every denoising step.
        stage_gpu = stage_backend_available() and jax.config.jax_default_matmul_precision is None
        token_biases_masked = token_biases is not None and (token_dt is not None or stage_gpu)
        if token_biases_masked and token_biases is not None:
            pad = (1.0 - idx.token_pad_mask[None, None, None, :].astype(_f32)) * -1e6
            dtype = _f32 if cuda_rt_available() else (jnp.bfloat16 if token_dt is not None else token_biases.dtype)
            token_biases = (token_biases.astype(_f32) + pad).astype(dtype)
        atom_biases_masked = False
        if (
            (stage_gpu or (use_bf16 and _cudnn_attention_enabled(32)))
            and jax.config.jax_default_matmul_precision is None
            and encoder.attn_window_queries == decoder.attn_window_queries
            and encoder.attn_window_keys == decoder.attn_window_keys
        ):
            key_mask = single_to_keys(
                idx.atom_pad_mask.astype(_f32)[..., None],
                None,
                encoder.attn_window_queries,
                encoder.attn_window_keys,
            )[..., 0]
            atom_pad = (1.0 - key_mask[None, :, None, None, :]) * -1e6
            dtype = _f32 if stage_gpu else jnp.bfloat16
            encoder_biases = (encoder_biases + atom_pad).astype(dtype)
            decoder_biases = (decoder_biases + atom_pad).astype(dtype)
            atom_biases_masked = True
        encoder_dt = (
            encoder.diffusion_transformer.prepare_atom_dt_weights()
            if use_bf16 and atom_biases_masked and encoder_conditions is not None and cuda_rt_available()
            else None
        )
        decoder_dt = (
            decoder.diffusion_transformer.prepare_atom_dt_weights()
            if use_bf16 and atom_biases_masked and decoder_conditions is not None and cuda_rt_available()
            else None
        )
        if encoder_dt is not None and encoder_conditions is not None:
            encoder_conditions = jax.tree.map(lambda x: x.astype(jnp.bfloat16), encoder_conditions)
        if decoder_dt is not None and decoder_conditions is not None:
            decoder_conditions = jax.tree.map(lambda x: x.astype(jnp.bfloat16), decoder_conditions)
        return ScoreContext(
            s_static=s_static,
            q=q,
            c=c,
            token_biases=token_biases,
            encoder_biases=encoder_biases,
            decoder_biases=decoder_biases,
            encoder_conditions=encoder_conditions,
            decoder_conditions=decoder_conditions,
            index=idx,
            token_dt=token_dt,
            encoder_dt=encoder_dt,
            decoder_dt=decoder_dt,
            token_projections=(
                self.token_transformer.pack_token_projections() if (stage_gpu and token_dt is None) else None
            ),
            token_biases_masked=token_biases_masked,
            atom_biases_masked=atom_biases_masked,
            token_pair_z=token_pair_z,
            token_trans_proj_z=token_trans_proj_z,
        )

    def __call__(
        self, ctx: ScoreContext, r_noisy: Float[Array, "S N 3"], times: Float[Array, " S"]
    ) -> Float[Array, "S N 3"]:
        """`times` may be ``[1]``: one noise level shared by every sample, computed once."""
        outer_dt = compute_dtype()
        with autocast(None):
            s = single_conditioning_step(self.single_conditioner, times, ctx.s_static, transition_dtype=outer_dt)
        a, q_skip = self.atom_attention_encoder(
            ctx.index,
            ctx.q,
            ctx.c,
            ctx.encoder_biases,
            r_noisy.astype(_f32),
            ctx.encoder_conditions,
            bias_includes_mask=ctx.atom_biases_masked,
            atom_dt_bundle=ctx.encoder_dt,
        )
        a = a + self.s_to_a_linear[1](self.s_to_a_linear[0](s))
        use_dt = (
            ctx.token_dt is not None
            and compute_dtype() == jnp.bfloat16
            and (dt := cuda_dt()) is not None
            and (_cudnn_attention_enabled(48) or cuda_rt_available())
            and math.prod(a.shape[:-1]) <= dt.MAX_DT_TOKENS
        )
        a = self.token_transformer(
            a,
            s,
            ctx.token_biases,
            ctx.index.token_pad_mask,
            dt_bundle=ctx.token_dt if use_dt else None,
            projections=ctx.token_projections,
            bias_includes_mask=ctx.token_biases_masked,
            pair_z=ctx.token_pair_z,
            pair_bias_proj=ctx.token_trans_proj_z,
        )
        a = self.a_norm(a)
        return self.atom_attention_decoder(
            ctx.index,
            a,
            q_skip,
            ctx.c,
            ctx.decoder_biases,
            ctx.decoder_conditions,
            bias_includes_mask=ctx.atom_biases_masked,
            atom_dt_bundle=ctx.decoder_dt,
        )


class AtomDiffusion(eqx.Module):
    score_model: DiffusionModule
    sigma_data: float = eqx.field(static=True)

    def __init__(self, dims: Dims, cfg: ScoreModelConfig, *, key: PRNGKeyArray) -> None:
        self.score_model = DiffusionModule(dims, cfg, key=key)
        self.sigma_data = cfg.sigma_data

    def context(
        self,
        feats: Feats,
        s_inputs: Array,
        s_trunk: Array,
        conditioning: DiffusionConditioningOutput,
        *,
        hoist_conditions: bool = True,
        z_cond: Array | None = None,
        token_trans_proj_z: Any = None,
    ) -> ScoreContext:
        return self.score_model.context(
            feats,
            s_inputs,
            s_trunk,
            conditioning,
            hoist_conditions=hoist_conditions,
            z_cond=z_cond,
            token_trans_proj_z=token_trans_proj_z,
        )

    def denoise(
        self,
        ctx: ScoreContext,
        noised_atom_coords: Float[Array, "S N 3"],
        sigma: Float[Array, " S"],
    ) -> Float[Array, "S N 3"]:
        """``preconditioned_network_forward``; `sigma` per sample, or ``[1]`` shared."""
        sd = self.sigma_data
        sigma = sigma.astype(_f32)
        sig = sigma[:, None, None]
        x = noised_atom_coords.astype(_f32)
        c_skip = sd**2 / (sig**2 + sd**2)
        c_out = sig * sd / jnp.sqrt(sd**2 + sig**2)
        c_in = 1 / jnp.sqrt(sig**2 + sd**2)
        c_noise = jnp.log(jnp.maximum(sigma / sd, 1e-20)) * 0.25
        r_update = self.score_model(ctx, c_in * x, c_noise).astype(_f32)
        return c_skip * x + c_out * r_update


def score_model_blocks(diffusion: AtomDiffusion) -> tuple:
    """The score model's three transformer block lists, for `mufold.nn.scan.prestack`."""
    sm = diffusion.score_model
    return (
        sm.token_transformer.layers,
        sm.atom_attention_encoder.atom_encoder.diffusion_transformer.layers,
        sm.atom_attention_decoder.atom_decoder.diffusion_transformer.layers,
    )
