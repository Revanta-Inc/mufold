from collections.abc import Callable
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.models.esmfold2.config import ModelConfig, StructureHeadConfig
from mufold.models.esmfold2.model.atom import AtomBase, EsmFold2AtomDecoder, EsmFold2AtomEncoder
from mufold.models.esmfold2.model.diffusion import (
    DiffusionConditioning,
    DiffusionTransformer,
    DtWeights,
    edm_denoised,
    edm_input,
)
from mufold.models.esmfold2.model.sampler import sample, sampler_schedule
from mufold.nn.kernels import cuda_rt_available
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import env_threshold
from mufold.sampling import SamplerDraws, SamplerSchedule

__all__ = ["HOIST_TOKEN_BIASES_ABOVE", "AtomFeatures", "DiffusionModule", "DiffusionStructureHead", "Prepared"]

# Above this token count, keep conditioned pair_z instead of hoisting [12, 16, N, N] fp32 biases.
HOIST_TOKEN_BIASES_ABOVE: int = 3072


class AtomFeatures(NamedTuple):
    ref_pos: Float[Array, "atoms 3"]
    ref_charge: Array
    ref_mask: Bool[Array, " atoms"]
    ref_element: Int[Array, " atoms"]
    ref_atom_name_chars: Int[Array, "atoms 4"]
    ref_space_uid: Int[Array, " atoms"]
    atom_to_token: Int[Array, " atoms"]


class Prepared(NamedTuple):
    pair_biases: Float[Array, "blocks heads n n"] | None
    atom_base: AtomBase
    dt_bundle: DtWeights | None = None
    pair_biases_bf16: Float[Array, "blocks heads n_pad n_pad"] | None = None
    enc_modulations: Float[Array, "blocks atoms m"] | None = None
    dec_modulations: Float[Array, "blocks atoms m"] | None = None
    s_base: Float[Array, "n c_s"] | None = None
    enc_w_qkvg: Float[Array, "blocks 4c c"] | None = None
    dec_w_qkvg: Float[Array, "blocks 4c c"] | None = None
    pair_z: Float[Array, "n n c_z"] | None = None
    pair_biases_masked: bool = False


class DiffusionModule(eqx.Module):
    conditioning: DiffusionConditioning
    atom_encoder: EsmFold2AtomEncoder
    atom_decoder: EsmFold2AtomDecoder
    s_to_token: Linear
    token_transformer: DiffusionTransformer
    s_step_norm: LayerNorm
    token_norm: LayerNorm
    sigma_data: float = eqx.field(static=True)

    def __init__(self, config: ModelConfig, *, key: PRNGKeyArray) -> None:
        dm, atom = config.structure_head.diffusion_module, config.atom_encoder
        c_token, c_atom = dm.token_hidden_size, dm.atom_encoder.hidden_size
        k_cond, k_enc, k_dec, k_s, k_tok = jax.random.split(key, 5)
        self.sigma_data = float(dm.sigma_data)
        self.conditioning = DiffusionConditioning(
            dm.c_z, c_token, dm.c_s_inputs, dm.sigma_data, dm.fourier_dim, dm.transition_multiplier, key=k_cond
        )
        # The atom encoder and decoder share the model's window and the inputs embedder's RoPE settings.
        atom_stack = {
            "d_atom": c_atom,
            "d_token": c_token,
            "n_blocks": dm.atom_encoder.num_hidden_layers,
            "n_heads": dm.atom_encoder.num_attention_heads,
            "swa_window_size": config.sliding_window,
            "expansion_ratio": 2,
            "spatial_rope_base_frequency": atom.spatial_rope_base_frequency,
            "n_spatial_rope_pairs_per_axis": atom.n_spatial_rope_pairs_per_axis,
            "n_uid_rope_pairs": atom.n_uid_rope_pairs,
            "uid_rope_base_frequency": atom.uid_rope_base_frequency,
        }
        self.atom_encoder = EsmFold2AtomEncoder(**atom_stack, structure_prediction=True, key=k_enc)
        self.atom_decoder = EsmFold2AtomDecoder(**atom_stack, key=k_dec)
        self.s_to_token = Linear(c_token, c_token, key=k_s, use_bias=False)
        self.token_transformer = DiffusionTransformer(
            c_token, dm.c_z, dm.token_num_heads, dm.token_num_blocks, c_token, dm.transition_multiplier, key=k_tok
        )
        self.s_step_norm = LayerNorm(c_token)
        self.token_norm = LayerNorm(c_token)

    def prepare(
        self,
        atoms: AtomFeatures,
        z_trunk: Float[Array, "n n c_z"],
        relative_position_encoding: Float[Array, "n n c_z"] | None = None,
        *,
        token_mask: Float[Array, " n"] | None = None,
        s_inputs: Float[Array, "n c_s_inputs"] | None = None,
        windowed: bool = True,
        rel_pos_slice: Callable[[Array | int, int], Array] | None = None,
    ) -> Prepared:
        z = self.conditioning.pair(z_trunk, relative_position_encoding, rel_pos_slice=rel_pos_slice)
        base = self.atom_encoder.embed_features(
            atoms.ref_pos,
            atoms.ref_mask,
            atoms.ref_space_uid,
            atoms.ref_charge,
            atoms.ref_element,
            atoms.ref_atom_name_chars,
            windowed=windowed,
        )
        n_tokens = int(z.shape[0])
        hoist = n_tokens <= env_threshold("MUFOLD_HOIST_TOKEN_BIASES_ABOVE", HOIST_TOKEN_BIASES_ABOVE)
        pair_biases_masked = False
        if hoist:
            pair_biases: Array | None = self.token_transformer.pair_biases(z)
            dt_bundle = self.token_transformer.prepare_dt_weights()
            if dt_bundle is not None and token_mask is not None and cuda_rt_available():
                pair_biases = jnp.where(
                    token_mask.astype(bool)[None, None, None, :], pair_biases.astype(jnp.float32), jnp.float32(-1e9)
                )
                pair_biases_bf16 = None
                pair_biases_masked = True
            else:
                pair_biases_bf16 = (
                    self.token_transformer.prepare_biases_bf16(pair_biases, token_mask)
                    if (dt_bundle is not None and token_mask is not None)
                    else None
                )
            pair_z: Array | None = None
        else:
            pair_biases = None
            dt_bundle = None
            pair_biases_bf16 = None
            pair_z = z
        enc_mods = self.atom_encoder.atom_transformer.precompute_modulations(
            base.c, window_index=base.params.window_index
        )
        dec_mods = self.atom_decoder.atom_transformer.precompute_modulations(
            base.c, window_index=base.params.window_index
        )
        s_base = None if s_inputs is None else self.conditioning.single_base(s_inputs)
        enc_w_qkvg = self.atom_encoder.atom_transformer.precompute_w_qkvg()
        dec_w_qkvg = self.atom_decoder.atom_transformer.precompute_w_qkvg()
        return Prepared(
            pair_biases,
            base,
            dt_bundle,
            pair_biases_bf16,
            enc_mods,
            dec_mods,
            s_base,
            enc_w_qkvg,
            dec_w_qkvg,
            pair_z,
            pair_biases_masked,
        )

    def denoise(
        self,
        prepared: Prepared,
        atoms: AtomFeatures,
        s_inputs: Float[Array, "n c_s_inputs"],
        token_mask: Float[Array, " n"],
        x_noisy: Float[Array, "atoms 3"],
        t_hat: Float[Array, ""],
        *,
        windowed: bool = True,
    ) -> Float[Array, "atoms 3"]:
        n_tokens = s_inputs.shape[0]
        s = self.conditioning.single(s_inputs, t_hat, s_base=prepared.s_base)
        enc = self.atom_encoder.encode(
            prepared.atom_base,
            atoms.atom_to_token,
            edm_input(x_noisy, t_hat, self.sigma_data),
            n_tokens=n_tokens,
            windowed=windowed,
            modulations=prepared.enc_modulations,
            w_qkvgs=prepared.enc_w_qkvg,
        )
        a = enc.a + self.s_to_token(self.s_step_norm(s))
        a = self.token_transformer(
            a,
            s,
            prepared.pair_z,
            token_mask,
            pair_biases=prepared.pair_biases,
            pair_biases_bf16=prepared.pair_biases_bf16,
            dt_bundle=prepared.dt_bundle,
            biases_padded=prepared.pair_biases_masked,
        )
        a = self.token_norm(a)
        r_update, _ = self.atom_decoder(
            a,
            enc.q,
            enc.c,
            enc.params,
            atoms.atom_to_token,
            windowed=windowed,
            modulations=prepared.dec_modulations,
            w_qkvgs=prepared.dec_w_qkvg,
        )
        return edm_denoised(x_noisy, r_update, t_hat, self.sigma_data)


class DiffusionStructureHead(eqx.Module):
    diffusion_module: DiffusionModule
    config: StructureHeadConfig = eqx.field(static=True)

    def __init__(self, config: ModelConfig, *, key: PRNGKeyArray) -> None:
        self.diffusion_module = DiffusionModule(config, key=key)
        self.config = config.structure_head

    def schedule(
        self,
        num_steps: int | None = None,
        *,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        max_inference_sigma: float | None = 256.0,
    ) -> SamplerSchedule:
        """The host-side schedule at this head's settings; ``None`` overrides mean the head's own values."""
        c = self.config
        return sampler_schedule(
            c.inference_num_steps if num_steps is None else num_steps,
            sigma_data=c.diffusion_module.sigma_data,
            sigma_max=c.inference_s_max,
            sigma_min=c.inference_s_min,
            rho=c.inference_p,
            gamma_0=c.gamma_0,
            gamma_min=c.gamma_min,
            noise_scale=c.noise_scale if noise_scale is None else noise_scale,
            step_scale=c.step_scale if step_scale is None else step_scale,
            max_inference_sigma=max_inference_sigma,
        )

    def sample(
        self,
        z_trunk: Float[Array, "n n c_z"],
        s_inputs: Float[Array, "n c_s_inputs"],
        relative_position_encoding: Float[Array, "n n c_z"] | None,
        atoms: AtomFeatures,
        token_mask: Float[Array, " n"],
        schedule: SamplerSchedule,
        draws: SamplerDraws,
        *,
        batch_size: int | None = None,
        windowed: bool = True,
        remat: bool = False,
        rel_pos_slice: Callable[[Array | int, int], Array] | None = None,
    ) -> Float[Array, "samples atoms 3"]:
        module = self.diffusion_module
        prepared = module.prepare(
            atoms,
            z_trunk,
            relative_position_encoding,
            token_mask=token_mask,
            s_inputs=s_inputs,
            windowed=windowed,
            rel_pos_slice=rel_pos_slice,
        )
        atom_mask = atoms.ref_mask.astype(jnp.float32)

        def denoiser(x_noisy: Array, t_hat: Array) -> Array:
            return module.denoise(prepared, atoms, s_inputs, token_mask, x_noisy, t_hat, windowed=windowed)

        step = jax.checkpoint(denoiser) if remat else denoiser

        def one(sample_draws: SamplerDraws) -> Array:
            return sample(step, schedule, sample_draws, atom_mask)

        n_tokens = token_mask.shape[0]
        n_samples = jax.tree.leaves(draws)[0].shape[0]
        resolved = resolve_sample_batch_size(n_tokens, n_samples, batch_size)
        if resolved is None:
            return jax.vmap(one)(draws)
        n_batches = -(-n_samples // resolved)
        if n_batches <= 1:
            return jax.lax.map(one, draws, batch_size=resolved)
        total_steps = n_batches * schedule.num_steps
        offsets = (jnp.arange(n_samples, dtype=jnp.int32) // resolved) * schedule.num_steps
        return jax.lax.map(
            lambda item: sample(step, schedule, item[0], atom_mask, step_offset=item[1], total_steps=total_steps),
            (draws, offsets),
            batch_size=resolved,
        )


def resolve_sample_batch_size(n_tokens: int, n_samples: int, batch_size: int | None) -> int | None:
    """Resolve the effective ``lax.map`` microbatch size for structure sampling."""
    if batch_size is None and n_samples > 1:
        if n_tokens > 1536:
            return 1
        if n_tokens > 768 or n_samples > 8:
            return min(4, n_samples)
    return batch_size
