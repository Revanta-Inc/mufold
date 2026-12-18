from collections.abc import Mapping
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.alphafold3.atom import AtomAttentionDecoder, AtomAttentionEncoder, AtomConditioning
from mufold.nn.alphafold3.embedders import FourierEmbedding, RelativePositionEncoding
from mufold.nn.alphafold3.transformer import DiffusionTransformer, Prepared
from mufold.nn.alphafold3.transition import Transition
from mufold.nn.chunk import map_rows, row_chunk_size
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, bf16_pair_carry, compute_dtype
from mufold.sampling import edm_denoised, edm_input

__all__ = [
    "DEFAULT_BIAS_HOIST_BYTES",
    "DenoiserContext",
    "DiffusionConditioning",
    "DiffusionModule",
    "hoist_token_biases",
]

# Cached pair biases cost one [heads, tokens, tokens] array per block. Recompute each step above the budget.
DEFAULT_BIAS_HOIST_BYTES = 4 << 30


def hoist_token_biases(
    n_blocks: int, n_heads: int, n_tokens: int, itemsize: int = 4, *, budget: int = DEFAULT_BIAS_HOIST_BYTES
) -> bool:
    if budget < 0:
        raise ValueError("budget must be non-negative")
    return n_blocks * n_heads * n_tokens * n_tokens * itemsize <= budget


class DenoiserContext(eqx.Module):
    """What one rollout's denoising steps share, computed once before the loop."""

    atoms: AtomConditioning
    token: Prepared | None
    single_s: Float[Array, "... n c_s"] | None = None


class DiffusionConditioning(eqx.Module):
    """AF3 Algorithm 21: build the per-sample single and shared pair conditioning."""

    fp32_weights: ClassVar[bool] = True
    relpe: RelativePositionEncoding
    layernorm_z_trunk: LayerNorm | None
    linear_no_bias_z_trunk: Linear | None
    layernorm_z: LayerNorm
    linear_no_bias_z: Linear
    transition_z1: Transition
    transition_z2: Transition
    layernorm_s: LayerNorm
    linear_no_bias_s: Linear
    fourier_embedding: FourierEmbedding
    layernorm_n: LayerNorm
    linear_no_bias_n: Linear
    transition_s1: Transition
    transition_s2: Transition
    sigma_data: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        sigma_data: float = 16.0,
        c_z: int = 128,
        c_z_pair_diffusion: int | None = None,
        c_s: int = 384,
        c_s_inputs: int = 449,
        c_noise_embedding: int = 256,
    ) -> None:
        keys = jax.random.split(key, 10)
        c_zpd = c_z if c_z_pair_diffusion is None else c_z_pair_diffusion
        f32 = jnp.float32

        self.relpe = RelativePositionEncoding(key=keys[0], c_z=c_zpd)
        # The trunk's pair width is compressed only when the diffusion module
        # runs narrower than the trunk, which the released config does.
        if c_zpd != c_z:
            self.layernorm_z_trunk = LayerNorm(c_z, create_offset=False)
            self.linear_no_bias_z_trunk = Linear(c_z, c_zpd, key=keys[1], use_bias=False, precision=f32)
        else:
            self.layernorm_z_trunk = None
            self.linear_no_bias_z_trunk = None

        self.layernorm_z = LayerNorm(2 * c_zpd, create_offset=False)
        self.linear_no_bias_z = Linear(2 * c_zpd, c_zpd, key=keys[2], use_bias=False, precision=f32)
        self.transition_z1 = Transition(c_zpd, 2, key=keys[3])
        self.transition_z2 = Transition(c_zpd, 2, key=keys[4])

        self.layernorm_s = LayerNorm(c_s + c_s_inputs, create_offset=False)
        self.linear_no_bias_s = Linear(c_s + c_s_inputs, c_s, key=keys[5], use_bias=False, precision=f32)
        self.fourier_embedding = FourierEmbedding(c_noise_embedding, key=keys[6])
        self.layernorm_n = LayerNorm(c_noise_embedding, create_offset=False)
        self.linear_no_bias_n = Linear(c_noise_embedding, c_s, key=keys[7], use_bias=False, precision=f32)
        self.transition_s1 = Transition(c_s, 2, key=keys[8])
        self.transition_s2 = Transition(c_s, 2, key=keys[9])
        self.sigma_data = sigma_data

    def prepare_pair(
        self,
        relp: Float[Array, "... n n d"] | Mapping[str, Any],
        z_trunk: Float[Array, "... n n c_z"],
    ) -> Float[Array, "... n n c_zpd"]:
        """The noise-independent pair conditioning, shared across all samples."""
        n = z_trunk.shape[-2]
        out_dtype = (compute_dtype() or jnp.bfloat16) if bf16_pair_carry(n) else jnp.float32

        with autocast(None):

            def _relpe_slab(i0: Array | int, size: int) -> Array:
                if isinstance(relp, Mapping):
                    asym = relp["asym_id"]
                    res = relp["residue_index"]
                    ent = relp["entity_id"]
                    tok = relp["token_index"]
                    sym = relp["sym_id"]
                    cyc = relp.get("cyclic_period")
                    return self.relpe.from_ids(
                        asym,
                        res,
                        ent,
                        tok,
                        sym,
                        cyclic_period=cyc,
                        row_asym_id=jax.lax.dynamic_slice_in_dim(asym, i0, size, axis=-1),
                        row_residue_index=jax.lax.dynamic_slice_in_dim(res, i0, size, axis=-1),
                        row_entity_id=jax.lax.dynamic_slice_in_dim(ent, i0, size, axis=-1),
                        row_token_index=jax.lax.dynamic_slice_in_dim(tok, i0, size, axis=-1),
                        row_sym_id=jax.lax.dynamic_slice_in_dim(sym, i0, size, axis=-1),
                        row_cyclic_period=None if cyc is None else jax.lax.dynamic_slice_in_dim(cyc, i0, size, axis=-1),
                    )
                return self.relpe(jax.lax.dynamic_slice_in_dim(relp, i0, size, axis=-3))

            def slab(relp_emb: Array, z_i: Array) -> Array:
                z_pair_trunk = z_i.astype(jnp.float32)
                if self.layernorm_z_trunk is not None and self.linear_no_bias_z_trunk is not None:
                    z_pair_trunk = self.linear_no_bias_z_trunk(self.layernorm_z_trunk(z_pair_trunk))
                pair_z = jnp.concatenate([z_pair_trunk, relp_emb], axis=-1)
                pair_z = self.linear_no_bias_z(self.layernorm_z(pair_z))
                pair_z = pair_z + self.transition_z1(pair_z)
                return (pair_z + self.transition_z2(pair_z)).astype(out_dtype)

            c_zpd = self.linear_no_bias_z.out_features
            lead_size = 1
            for d in z_trunk.shape[:-3]:
                lead_size *= d
            rc = row_chunk_size(
                n, lead_size * n * (2 * c_zpd) * max(z_trunk.dtype.itemsize, 4), budget=64 << 20, max_chunk=n
            )
            return map_rows(
                n,
                lambda i0, sz: slab(_relpe_slab(i0, sz), jax.lax.dynamic_slice_in_dim(z_trunk, i0, sz, axis=-3)),
                chunk_size=rc,
                axis=-3,
            )

    def prepare_single(
        self,
        s_inputs: Float[Array, "... n c_s_inputs"],
        s_trunk: Float[Array, "... n c_s"],
    ) -> Float[Array, "... n c_s"]:
        """The noise-independent single conditioning, shared across all denoising steps."""
        with autocast(None):
            single_s = jnp.concatenate([s_trunk.astype(jnp.float32), s_inputs.astype(jnp.float32)], axis=-1)
            return self.linear_no_bias_s(self.layernorm_s(single_s))

    def __call__(
        self,
        noise_level: Float[Array, " n_sample"],
        s_inputs: Float[Array, "... n c_s_inputs"],
        s_trunk: Float[Array, "... n c_s"],
        pair_z: Float[Array, "... n n c_zpd"],
        *,
        single_s: Float[Array, "... n c_s"] | None = None,
    ) -> Float[Array, "... n_sample n c_s"]:
        with autocast(None):
            if single_s is None:
                single_s = self.prepare_single(s_inputs, s_trunk)

            # Noise enters as log-sigma relative to the data scale, Fourier-featurized.
            noise_ratio = jnp.clip(noise_level.astype(jnp.float32) / self.sigma_data, min=1e-10)
            noise_n = self.fourier_embedding(jnp.log(noise_ratio) / 4).astype(single_s.dtype)

            single_s = single_s[..., None, :, :] + self.linear_no_bias_n(self.layernorm_n(noise_n))[..., None, :]
            single_s = single_s + self.transition_s1(single_s)
            return single_s + self.transition_s2(single_s)


class DiffusionModule(eqx.Module):
    diffusion_conditioning: DiffusionConditioning
    atom_attention_encoder: AtomAttentionEncoder
    layernorm_s: LayerNorm
    linear_no_bias_s: Linear
    diffusion_transformer: DiffusionTransformer
    layernorm_a: LayerNorm
    atom_attention_decoder: AtomAttentionDecoder
    sigma_data: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        sigma_data: float = 16.0,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_token: int = 768,
        c_s: int = 384,
        c_z: int = 128,
        c_z_pair_diffusion: int | None = None,
        c_s_inputs: int = 449,
        atom_encoder: Mapping[str, int] | None = None,
        transformer: Mapping[str, int] | None = None,
        atom_decoder: Mapping[str, int] | None = None,
    ) -> None:
        keys = jax.random.split(key, 5)
        c_zpd = c_z if c_z_pair_diffusion is None else c_z_pair_diffusion
        atom_encoder = atom_encoder or {"n_blocks": 3, "n_heads": 4}
        transformer = transformer or {"n_blocks": 24, "n_heads": 16}
        atom_decoder = atom_decoder or {"n_blocks": 3, "n_heads": 4}

        self.diffusion_conditioning = DiffusionConditioning(
            key=keys[0],
            sigma_data=sigma_data,
            c_z=c_z,
            c_z_pair_diffusion=c_zpd,
            c_s=c_s,
            c_s_inputs=c_s_inputs,
        )
        self.atom_attention_encoder = AtomAttentionEncoder(
            key=keys[1],
            has_coords=True,
            c_atom=c_atom,
            c_atompair=c_atompair,
            c_token=c_token,
            c_s=c_s,
            c_z=c_zpd,
            n_blocks=atom_encoder["n_blocks"],
            n_heads=atom_encoder["n_heads"],
        )
        self.layernorm_s = LayerNorm(c_s, create_offset=False)
        self.linear_no_bias_s = Linear(
            c_s,
            c_token,
            key=keys[2],
            use_bias=False,
            initializer="zeros",
            precision=jnp.float32,
        )
        self.diffusion_transformer = DiffusionTransformer(
            c_a=c_token,
            c_s=c_s,
            c_z=c_zpd,
            key=keys[3],
            n_blocks=transformer["n_blocks"],
            n_heads=transformer["n_heads"],
        )
        self.layernorm_a = LayerNorm(c_token, create_offset=False)
        self.atom_attention_decoder = AtomAttentionDecoder(
            key=keys[4],
            c_token=c_token,
            c_atom=c_atom,
            c_atompair=c_atompair,
            n_blocks=atom_decoder["n_blocks"],
            n_heads=atom_decoder["n_heads"],
        )
        self.sigma_data = sigma_data

    def prepare(
        self,
        batch: dict[str, Any],
        s_trunk: Float[Array, "... n c_s"],
        pair_z: Float[Array, "... n n c_zpd"],
        cache: tuple[Array, Array],
        *,
        s_inputs: Float[Array, "... n c_s_inputs"] | None = None,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        hoist_token_biases: bool = True,
    ) -> DenoiserContext:
        encoder = self.atom_attention_encoder.prepare_conditioning(
            cache, s_trunk[..., None, :, :], batch["atom_to_token_idx"], atom_mask=batch.get("atom_mask")
        )
        atoms = AtomConditioning(
            encoder.c_l,
            encoder.p_lm,
            encoder.encoder,
            self.atom_attention_decoder.prepare(encoder.c_l, encoder.p_lm, atom_mask=batch.get("atom_mask")),
        )
        token = None
        if hoist_token_biases:
            token = self.diffusion_transformer.prepare(z=pair_z.astype(jnp.float32), extra_attn_bias=extra_attn_bias)
        single_s = self.diffusion_conditioning.prepare_single(s_inputs, s_trunk) if s_inputs is not None else None
        return DenoiserContext(atoms, token, single_s)

    def f_forward(
        self,
        r_noisy: Float[Array, "... n_sample n_atom 3"],
        noise_level: Float[Array, " n_sample"],
        batch: dict[str, Any],
        s_inputs: Float[Array, "... n c_s_inputs"],
        s_trunk: Float[Array, "... n c_s"],
        pair_z: Float[Array, "... n n c_zpd"],
        cache: tuple[Array, Array],
        *,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        context: DenoiserContext | None = None,
    ) -> Float[Array, "... n_sample n_atom 3"]:
        """The raw network output on unit-variance coordinates."""
        s_single = self.diffusion_conditioning(
            noise_level, s_inputs, s_trunk, pair_z, single_s=None if context is None else context.single_s
        )

        if context is None:
            # The atom encoder conditions on the *trunk* single embedding, given
            # a sample axis to broadcast against the per-sample noisy coordinates.
            a_token, q_skip, c_skip, p_skip = self.atom_attention_encoder(
                batch["ref_pos"],
                batch["ref_charge"],
                batch["ref_mask"],
                batch["ref_element"],
                batch["ref_atom_name_chars"],
                batch["d_lm"],
                batch["v_lm"],
                batch["atom_to_token_idx"],
                r_l=r_noisy,
                s=s_trunk[..., None, :, :],
                z=pair_z,
                cache=cache,
                atom_mask=batch.get("atom_mask"),
            )
            decoder = token = None
        else:
            a_token, q_skip = self.atom_attention_encoder.encode(
                context.atoms,
                r_noisy,
                batch["atom_to_token_idx"],
                s_trunk.shape[-2],
                atom_mask=batch.get("atom_mask"),
                token_atom_index=batch.get("token_atom_index"),
                token_atom_mask=batch.get("token_atom_mask"),
            )
            c_skip = p_skip = None
            decoder, token = context.atoms.decoder, context.token

        dt = compute_dtype() or jnp.float32
        a_token = a_token.astype(jnp.float32) + self.linear_no_bias_s(self.layernorm_s(s_single))
        a_token = self.diffusion_transformer(
            a_token.astype(dt),
            s_single.astype(dt),
            None if token is not None else pair_z.astype(dt),
            extra_attn_bias=extra_attn_bias,
            prepared=token,
            use_nvfp4=jnp.all(noise_level.astype(jnp.float32) > 2.0 * self.sigma_data),
        ).astype(jnp.float32)
        a_token = self.layernorm_a(a_token)
        return self.atom_attention_decoder(
            a_token,
            q_skip,
            c_skip,
            p_skip,
            batch["atom_to_token_idx"],
            prepared=decoder,
            atom_mask=batch.get("atom_mask"),
        )

    def __call__(
        self,
        x_noisy: Float[Array, "... n_sample n_atom 3"],
        noise_level: Float[Array, " n_sample"],
        batch: dict[str, Any],
        s_inputs: Float[Array, "... n c_s_inputs"],
        s_trunk: Float[Array, "... n c_s"],
        pair_z: Float[Array, "... n n c_zpd"],
        cache: tuple[Array, Array],
        *,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        context: DenoiserContext | None = None,
    ) -> Float[Array, "... n_sample n_atom 3"]:
        sigma = noise_level.astype(jnp.float32)[..., None, None]
        x_f32 = x_noisy.astype(jnp.float32)
        r_update = self.f_forward(
            edm_input(x_f32, sigma, self.sigma_data),
            noise_level.astype(jnp.float32),
            batch,
            s_inputs,
            s_trunk,
            pair_z,
            cache,
            extra_attn_bias=extra_attn_bias,
            context=context,
        ).astype(jnp.float32)
        return edm_denoised(x_f32, r_update, sigma, self.sigma_data)
