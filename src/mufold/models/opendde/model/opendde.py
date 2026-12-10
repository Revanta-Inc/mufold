from collections.abc import Callable, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.opendde.config import ModelConfig
from mufold.models.opendde.data.constants import GAP_RESTYPE
from mufold.models.opendde.model.structural import StructuralTokenExpander
from mufold.nn.alphafold3.diffusion import DiffusionModule, hoist_token_biases
from mufold.nn.alphafold3.embedders import InputFeatureEmbedder, RelativePositionEncoding
from mufold.nn.alphafold3.heads import ConfidenceHead, DistogramHead
from mufold.nn.alphafold3.msa import MSAModule
from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.alphafold3.sampler import SamplerConfig, sample_diffusion
from mufold.nn.alphafold3.template import TemplateEmbedder
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, autocast, compute_dtype, env_threshold
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, initial_carry, recycle
from mufold.sampling import SamplerDraws

__all__ = [
    "N_DISTANCE_CONSTRAINT_CHANNELS",
    "ConstraintEmbedder",
    "OpenDDE",
    "RecyclingState",
    "TrunkOutputs",
    "_recycle_pair_z",
    "subsample_msa",
]

N_DISTANCE_CONSTRAINT_CHANNELS = 5


def subsample_msa(
    msa: dict[str, Array],
    msa_mask: Array | None,
    key: PRNGKeyArray,
    depth: int,
    *,
    gap_token: int = GAP_RESTYPE,
) -> tuple[dict[str, Array], Array | None]:
    """Pin the query at row 0 and subsample the remaining MSA rows valid-first without replacement."""
    rows = msa["msa"]
    n_msa = rows.shape[0]
    if depth <= 0 or n_msa <= depth:
        return msa, msa_mask

    tail = rows[1:]
    tok_valid = (
        (tail != gap_token).any(axis=-1) if tail.ndim == 2 else (jnp.argmax(tail, axis=-1) != gap_token).any(axis=-1)
    )
    if msa_mask is None:
        row_valid = tok_valid
    else:
        mask_valid = (msa_mask[1:] > 0).any(axis=-1)
        # All-ones msa_mask carries no row-validity signal; fall back to non-gap tokens.
        row_valid = jnp.where(jnp.all(mask_valid), tok_valid, mask_valid)

    u = jax.random.uniform(key, (n_msa - 1,), dtype=jnp.float32)
    rest = 1 + jnp.argsort(jnp.where(row_valid, u, u + 1.0))[: depth - 1]
    indices = jnp.concatenate([jnp.zeros((1,), jnp.int32), rest])
    sampled = {k: v[indices] for k, v in msa.items()}
    sampled_mask = None if msa_mask is None else msa_mask[indices]
    return sampled, sampled_mask


class ConstraintEmbedder(eqx.Module):
    """Project canonical 5-channel distance constraints into trunk pair space."""

    distance_z_embedder: Linear

    def __init__(self, c_z: int, *, key: PRNGKeyArray) -> None:
        self.distance_z_embedder = Linear(
            N_DISTANCE_CONSTRAINT_CHANNELS,
            c_z,
            key=key,
            use_bias=False,
            initializer="zeros",
        )

    def __call__(self, distance_constraint: Float[Array, "... n n 5"]) -> Float[Array, "... n n c_z"]:
        return self.distance_z_embedder(distance_constraint)


class TrunkOutputs(eqx.Module):
    s_inputs: Float[Array, "... n c_s_inputs"]
    s: Float[Array, "... n c_s"]
    z: Float[Array, "... n n c_z"]

    @property
    def recycling_state(self) -> RecyclingState:
        return RecyclingState(self.s, self.z)


def _recycle_pair_z(
    z_init: Array,
    z: Array,
    z_norm: LayerNorm,
    z_cycle: Linear,
    *,
    row_chunk: int | None = None,
) -> Array:
    """Compute ``z_init + z_cycle(z_norm(z))`` row-chunked (in-place over bf16 ``z`` at large N)."""
    n = z.shape[-2]
    c_z = z.shape[-1]
    in_place = z.dtype == jnp.bfloat16 and z.ndim == 3 and z_init.dtype == jnp.bfloat16
    if row_chunk is None:
        if not (in_place and n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)):
            return z_init + z_cycle(z_norm(z))
        per_row = n * c_z * 4
        raw = max(1, (64 << 20) // max(1, per_row))
        row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
    if n <= row_chunk:
        return z_init + z_cycle(z_norm(z))

    def slab(z_src: Array, i0: Array | int, size: int) -> Array:
        zi = jax.lax.dynamic_slice_in_dim(z_init, i0, size, axis=-3)
        zs = jax.lax.dynamic_slice_in_dim(z_src, i0, size, axis=-3)
        return (zi + z_cycle(z_norm(zs))).astype(z_src.dtype)

    full = (n // row_chunk) * row_chunk
    starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
    if in_place:

        def step(z_c: Array, i0: Array) -> tuple[Array, None]:
            return jax.lax.dynamic_update_slice_in_dim(z_c, slab(z_c, i0, row_chunk), i0, axis=0), None

        z_out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z, starts)
        if full != n:
            z_out = jax.lax.dynamic_update_slice_in_dim(z_out, slab(z_out, full, n - full), full, axis=0)
        return z_out
    body = jax.checkpoint(lambda i0: slab(z, i0, row_chunk), prevent_cse=False)
    slabs = jax.lax.map(body, starts)
    lead = z.shape[:-3]
    if lead:
        slabs = jnp.moveaxis(slabs, 0, -4)
    out = slabs.reshape(*lead, full, n, c_z)
    if full != n:
        out = jnp.concatenate((out, slab(z, full, n - full)), axis=-3)
    return out


class OpenDDE(eqx.Module):
    input_embedder: InputFeatureEmbedder
    relative_position_encoding: RelativePositionEncoding
    template_embedder: TemplateEmbedder
    msa_module: MSAModule
    constraint_embedder: ConstraintEmbedder | None
    pairformer_stack: PairformerStack
    diffusion_module: DiffusionModule
    distogram_head: DistogramHead
    confidence_head: ConfidenceHead
    structural_token_expander: StructuralTokenExpander
    structural_token_refiner: PairformerStack

    linear_no_bias_sinit: Linear
    linear_no_bias_zinit1: Linear
    linear_no_bias_zinit2: Linear
    linear_no_bias_token_bond: Linear
    linear_no_bias_z_cycle: Linear
    linear_no_bias_s: Linear
    layernorm_z_cycle: LayerNorm
    layernorm_s: LayerNorm

    config: ModelConfig = eqx.field(static=True)

    def __init__(self, config: ModelConfig, *, key: PRNGKeyArray) -> None:
        c = config
        keys = jax.random.split(key, 16)

        self.input_embedder = InputFeatureEmbedder(
            key=keys[0],
            c_atom=c.c_atom,
            c_atompair=c.c_atompair,
            c_token=c.c_token,
            n_blocks=c.atom_encoder.n_blocks,
            n_heads=c.atom_encoder.n_heads,
            n_queries=c.n_queries,
            n_keys=c.n_keys,
        )
        self.relative_position_encoding = RelativePositionEncoding(key=keys[1], c_z=c.c_z)
        self.template_embedder = TemplateEmbedder(
            key=keys[2],
            n_blocks=c.template_n_blocks,
            c=c.template_c,
            c_z=c.c_z,
            hidden_scale_up=c.hidden_scale_up,
        )
        self.msa_module = MSAModule(
            key=keys[3],
            n_blocks=c.msa_n_blocks,
            c_m=c.c_m,
            c_z=c.c_z,
            c_s_inputs=c.c_s_inputs,
            hidden_scale_up=c.hidden_scale_up,
        )
        self.constraint_embedder = (
            ConstraintEmbedder(c.c_z, key=jax.random.fold_in(key, 16)) if c.constraint_embedder else None
        )
        self.pairformer_stack = PairformerStack(
            key=keys[4],
            n_blocks=c.n_blocks,
            n_heads=c.n_heads,
            c_z=c.c_z,
            c_s=c.c_s,
            hidden_scale_up=c.hidden_scale_up,
        )
        self.diffusion_module = DiffusionModule(
            key=keys[5],
            sigma_data=c.sigma_data,
            c_atom=c.c_atom,
            c_atompair=c.c_atompair,
            c_token=c.diffusion_c_token,
            c_s=c.c_s,
            c_z=c.c_z,
            c_z_pair_diffusion=c.c_z_pair_diffusion,
            c_s_inputs=c.c_s_inputs,
            atom_encoder={
                "n_blocks": c.atom_encoder.n_blocks,
                "n_heads": c.atom_encoder.n_heads,
            },
            transformer={
                "n_blocks": c.diffusion_transformer.n_blocks,
                "n_heads": c.diffusion_transformer.n_heads,
            },
            atom_decoder={
                "n_blocks": c.atom_decoder.n_blocks,
                "n_heads": c.atom_decoder.n_heads,
            },
        )
        self.distogram_head = DistogramHead(key=keys[6], c_z=c.c_z, no_bins=c.no_bins)
        self.confidence_head = ConfidenceHead(
            key=keys[7],
            n_blocks=c.confidence_n_blocks,
            c_s=c.c_s,
            c_z=c.c_z,
            c_s_inputs=c.c_s_inputs,
            max_atoms_per_token=c.max_atoms_per_token,
            hidden_scale_up=c.hidden_scale_up,
        )
        self.structural_token_expander = StructuralTokenExpander(
            key=keys[8],
            c_s=c.c_s,
            c_z=c.c_z,
            c_s_inputs=c.c_s_inputs,
            n_roles=c.n_roles,
        )
        self.structural_token_refiner = PairformerStack(
            key=keys[9],
            n_blocks=c.refiner_n_blocks,
            n_heads=c.refiner_n_heads,
            c_z=c.c_z,
            c_s=c.c_s,
            num_intermediate_factor=c.refiner_intermediate_factor,
            hidden_scale_up=c.hidden_scale_up,
        )

        def nobias(c_in: int, c_out: int, k: PRNGKeyArray, **kw: Any) -> Linear:
            return Linear(c_in, c_out, key=k, use_bias=False, **kw)

        self.linear_no_bias_sinit = nobias(c.c_s_inputs, c.c_s, keys[10])
        self.linear_no_bias_zinit1 = nobias(c.c_s, c.c_z, keys[11])
        self.linear_no_bias_zinit2 = nobias(c.c_s, c.c_z, keys[12])
        self.linear_no_bias_token_bond = nobias(1, c.c_z, keys[13])
        # Zero-initialized so the first recycling pass sees no feedback.
        self.linear_no_bias_z_cycle = nobias(c.c_z, c.c_z, keys[14], initializer="zeros")
        self.linear_no_bias_s = nobias(c.c_s, c.c_s, keys[15])
        self.layernorm_z_cycle = LayerNorm(c.c_z)
        self.layernorm_s = LayerNorm(c.c_s)
        self.config = config

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (
            self.input_embedder,
            self.linear_no_bias_sinit,
            self.linear_no_bias_zinit1,
            self.linear_no_bias_zinit2,
            self.relative_position_encoding,
            self.linear_no_bias_token_bond,
            self.constraint_embedder,
            self.msa_module.linear_no_bias_m,
            self.msa_module.linear_no_bias_s,
        )

    def embed_inputs(self, batch: dict[str, Any], n_token: int) -> EmbeddedInputs:
        s_inputs = self.input_embedder(batch, n_token)
        s_init = self.linear_no_bias_sinit(s_inputs)
        z_init = self.initial_pair(s_init, batch)
        return EmbeddedInputs(s_inputs=s_inputs, s_init=s_init, z_init=z_init)

    def initial_pair(
        self, s_init: Float[Array, "... n c_s"], batch: dict[str, Any], *, row_chunk: int | None = None
    ) -> Float[Array, "... n n c_z"]:
        """Algorithm 1 lines 3-5: the pair representation before any recycling."""
        distance_constraint = batch.get("distance_constraint")
        if distance_constraint is not None and self.constraint_embedder is None:
            raise ValueError("distance_constraint needs a model with the constraint embedder (opendde_v2)")
        z1 = self.linear_no_bias_zinit1(s_init)
        z2 = self.linear_no_bias_zinit2(s_init)
        n = int(s_init.shape[-2])
        c_z = int(z1.shape[-1])
        use_chunk = (
            s_init.ndim == 2
            and "relp" not in batch
            and (row_chunk is not None or n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE))
        )
        if not use_chunk:
            z = z1[..., None, :] + z2[..., None, :, :]
            relp_emb = (
                self.relative_position_encoding(batch["relp"])
                if "relp" in batch
                else self.relative_position_encoding.from_batch(batch)
            )
            z = z + relp_emb + self.linear_no_bias_token_bond(batch["token_bonds"][..., None])
            if distance_constraint is not None:
                assert self.constraint_embedder is not None
                z = z + self.constraint_embedder(distance_constraint)
            return z

        asym, res, ent, tok, sym = (
            batch["asym_id"],
            batch["residue_index"],
            batch["entity_id"],
            batch["token_index"],
            batch["sym_id"],
        )
        cyc = batch.get("cyclic_period")
        bonds = batch["token_bonds"]

        def slab(i0: Array | int, size: int) -> Array:
            z1_sl = jax.lax.dynamic_slice_in_dim(z1, i0, size, axis=0)
            rel_sl = self.relative_position_encoding.from_ids(
                asym,
                res,
                ent,
                tok,
                sym,
                cyclic_period=cyc,
                row_asym_id=jax.lax.dynamic_slice_in_dim(asym, i0, size, axis=0),
                row_residue_index=jax.lax.dynamic_slice_in_dim(res, i0, size, axis=0),
                row_entity_id=jax.lax.dynamic_slice_in_dim(ent, i0, size, axis=0),
                row_token_index=jax.lax.dynamic_slice_in_dim(tok, i0, size, axis=0),
                row_sym_id=jax.lax.dynamic_slice_in_dim(sym, i0, size, axis=0),
                row_cyclic_period=None if cyc is None else jax.lax.dynamic_slice_in_dim(cyc, i0, size, axis=0),
            )
            tb_sl = jax.lax.dynamic_slice_in_dim(bonds, i0, size, axis=0)
            z_sl = z1_sl[:, None, :] + z2[None, :, :] + rel_sl + self.linear_no_bias_token_bond(tb_sl[..., None])
            if distance_constraint is not None:
                assert self.constraint_embedder is not None
                dc_sl = jax.lax.dynamic_slice_in_dim(distance_constraint, i0, size, axis=0)
                z_sl = z_sl + self.constraint_embedder(dc_sl)
            return z_sl

        if row_chunk is None:
            per_row = n * (2 * c_z) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return slab(0, n)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        out = jax.lax.map(jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False), starts).reshape(
            full, n, c_z
        )
        if full != n:
            out = jnp.concatenate((out, slab(full, n - full)), axis=0)
        return out

    def embed_trunk(
        self,
        batch: dict[str, Any],
        n_token: int,
        *,
        n_cycle: int | None = None,
        template_features: Float[Array, "n_templ n n 108"] | tuple[Any, Array] | None = None,
        template_multiplicity: Float[Array, " n_templ"] | None = None,
        msa: dict[str, Array] | None = None,
        msa_key: PRNGKeyArray | None = None,
        msa_depth: int | None = None,
        initial_state: RecyclingState | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        stop_recycling_gradient: bool = False,
        remat: bool = False,
        fp32_residuals: bool = False,
        embedded: EmbeddedInputs | None = None,
    ) -> TrunkOutputs:
        """Template multiplicity records how many identical template slots each stored slot represents."""
        n_cycle = self.config.n_cycle if n_cycle is None else n_cycle
        depth = self.config.msa_depth if msa_depth is None else msa_depth
        token_mask = batch.get("token_mask")
        pairs = (token_mask[:, None] & token_mask[None, :]).astype(jnp.float32) if token_mask is not None else None
        attn_bias = (
            jnp.broadcast_to(jnp.where(token_mask, 0.0, -1e9)[None, :], (n_token, n_token))
            if token_mask is not None
            else None
        )
        with autocast(None if fp32_residuals else compute_dtype()):
            if embedded is None:
                embedded = self.embed_inputs(batch, n_token)
            s_inputs, s_init, z_init = embedded.s_inputs, embedded.s_init, embedded.z_init
            assert s_init is not None
            assert z_init is not None

            msa_mask = None
            if msa is not None:
                if "msa_mask" in msa:
                    msa_mask = msa["msa_mask"].astype(z_init.dtype)
                elif token_mask is not None:
                    msa_mask = jnp.broadcast_to(token_mask[None, :], msa["msa"].shape[:2]).astype(z_init.dtype)

        pairs = None if pairs is None else pairs.astype(z_init.dtype)
        s, z = initial_carry(initial_state, s_init, z_init, dtype=jnp.float32 if fp32_residuals else None)
        has_templates = self.template_embedder.pairformer_stack.n_blocks > 0
        subsample = msa is not None and msa_key is not None and depth > 0 and msa["msa"].shape[0] > depth
        cycle_keys = jax.random.split(msa_key, n_cycle) if subsample and msa_key is not None else None
        msa_prepared = (
            self.msa_module.prepare_pair(z, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel)
            if msa is not None
            else None
        )
        pairformer_prepared = self.pairformer_stack.prepare_pair(
            z, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel
        )

        def cycle(carry: tuple[Array, Array], cycle_key: PRNGKeyArray | None) -> tuple[Array, Array]:
            s, z = carry
            z = _recycle_pair_z(z_init, z, self.layernorm_z_cycle, self.linear_no_bias_z_cycle)
            if template_features is not None and has_templates:
                z = z + self.template_embedder(
                    template_features,
                    z,
                    pairs,
                    multiplicity=template_multiplicity,
                    trimul_kernel=trimul_kernel,
                    triattn_kernel=triattn_kernel,
                    remat=remat,
                )
            if msa is not None:
                step_msa, step_mask = (
                    subsample_msa(msa, msa_mask, cycle_key, depth)
                    if subsample and cycle_key is not None
                    else (msa, msa_mask)
                )
                with autocast(None if fp32_residuals else compute_dtype()):
                    embedded_msa = self.msa_module.embed_msa(
                        step_msa["msa"], step_msa["has_deletion"], step_msa["deletion_value"], s_inputs
                    )
                z = self.msa_module(
                    embedded_msa,
                    z,
                    pairs,
                    msa_mask=step_mask,
                    token_mask=token_mask,
                    trimul_kernel=trimul_kernel,
                    triattn_kernel=triattn_kernel,
                    remat=remat,
                    prepared_pair=msa_prepared,
                )
            s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
            s_next, z = self.pairformer_stack(
                s,
                z,
                pairs,
                extra_attn_bias=attn_bias,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                prepared_groups=pairformer_prepared,
                **({"remat": True} if remat else {}),
            )
            # The trunk stack is built with c_s > 0, so it always returns `s`.
            assert s_next is not None
            return s_next, z

        s, z = recycle(cycle, (s, z), n_cycle, cycle_keys, stop_gradient=stop_recycling_gradient)
        return TrunkOutputs(s_inputs=s_inputs, s=s, z=z)

    def expand_structural_init(
        self,
        trunk: TrunkOutputs,
        batch: dict[str, Any],
        *,
        role_pairs: Sequence[int] | None = None,
    ) -> tuple[TrunkOutputs, Float[Array, "n n"]]:
        s_inputs, s, z, attn_bias = self.structural_token_expander(
            trunk.s_inputs, trunk.s, trunk.z, batch, role_pairs=role_pairs
        )
        mask = batch.get("token_mask")
        if mask is not None:
            attn_bias = attn_bias + jnp.where(mask[None, :], 0.0, -1e9)
        return TrunkOutputs(s_inputs=s_inputs, s=s, z=z), attn_bias

    def refine_structural_tokens(
        self,
        expanded: TrunkOutputs,
        attn_bias: Float[Array, "n n"],
        batch: dict[str, Any],
        *,
        refine: bool = True,
        remat: bool = False,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
    ) -> tuple[TrunkOutputs, Float[Array, "n n"]]:
        s_inputs, s, z = expanded.s_inputs, expanded.s, expanded.z
        mask = batch.get("token_mask")
        pair_mask_bool = None if mask is None else mask[:, None] & mask[None, :]
        pair_mask = None if pair_mask_bool is None else pair_mask_bool.astype(z.dtype)
        if refine:
            s, z = self.structural_token_refiner(
                s,
                z,
                pair_mask,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                extra_attn_bias=attn_bias,
                remat=remat,
            )
            assert s is not None
        if mask is not None:
            s_inputs, s = jnp.where(mask[:, None], s_inputs, 0), jnp.where(mask[:, None], s, 0)
            assert pair_mask_bool is not None
            z = jnp.where(pair_mask_bool[..., None], z, 0)
        return TrunkOutputs(s_inputs=s_inputs, s=s, z=z), attn_bias

    def expand_structural_tokens(
        self,
        trunk: TrunkOutputs,
        batch: dict[str, Any],
        *,
        refine: bool = True,
        role_pairs: Sequence[int] | None = None,
        remat: bool = False,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
    ) -> tuple[TrunkOutputs, Float[Array, "n n"]]:
        expanded, attn_bias = self.expand_structural_init(trunk, batch, role_pairs=role_pairs)
        return self.refine_structural_tokens(
            expanded,
            attn_bias,
            batch,
            refine=refine,
            remat=remat,
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
        )

    def denoiser(
        self,
        batch: dict[str, Any],
        trunk: TrunkOutputs,
        *,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        pair_z: Float[Array, "... n n c_zpd"] | None = None,
    ) -> Callable[[Float[Array, "..."], Float[Array, " n_sample"]], Float[Array, "..."]]:
        """Bind the trunk conditioning and return a `(x_noisy, sigma) -> x` step."""
        diffusion = self.diffusion_module
        if pair_z is None:
            pair_z = diffusion.diffusion_conditioning.prepare_pair(batch.get("relp", batch), trunk.z)
        cache = diffusion.atom_attention_encoder.prepare_cache(
            batch["ref_pos"],
            batch["ref_charge"],
            batch["ref_mask"],
            batch["ref_element"],
            batch["ref_atom_name_chars"],
            batch["d_lm"],
            batch["v_lm"],
            batch["atom_to_token_idx"],
            z=pair_z,
        )

        transformer = diffusion.diffusion_transformer
        n_heads = transformer.n_heads
        bias_itemsize = jnp.dtype(compute_dtype() or pair_z.dtype).itemsize
        context = diffusion.prepare(
            batch,
            trunk.s,
            pair_z,
            cache,
            extra_attn_bias=extra_attn_bias,
            hoist_token_biases=hoist_token_biases(
                transformer.n_blocks, n_heads, pair_z.shape[-2], itemsize=bias_itemsize
            ),
        )

        def denoise(
            x_noisy: Float[Array, "... n_sample n_atom 3"],
            noise_level: Float[Array, " n_sample"],
        ) -> Float[Array, "... n_sample n_atom 3"]:
            return diffusion(
                x_noisy,
                noise_level,
                batch,
                trunk.s_inputs,
                trunk.s,
                pair_z,
                cache,
                extra_attn_bias=extra_attn_bias,
                context=context,
            )

        return denoise

    def sample_coordinates(
        self,
        batch: dict[str, Any],
        trunk: TrunkOutputs,
        *,
        key: PRNGKeyArray,
        config: SamplerConfig | None = None,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        atom_mask: Float[Array, " n_atom"] | None = None,
        draws: SamplerDraws | None = None,
        pair_z: Float[Array, "... n n c_zpd"] | None = None,
    ) -> Float[Array, "n_sample n_atom 3"]:
        config = config or SamplerConfig()
        n_atom = batch["atom_to_token_idx"].shape[-1]
        if atom_mask is None:
            atom_mask = batch.get("atom_mask")
        with jax.named_scope("diffusion_context"):
            denoiser = self.denoiser(batch, trunk, extra_attn_bias=extra_attn_bias, pair_z=pair_z)
        with jax.named_scope("diffusion_steps"):
            coords = sample_diffusion(
                denoiser,
                key,
                (config.num_samples, n_atom, 3),
                config=config,
                mask=None if atom_mask is None else atom_mask.astype(jnp.float32),
                draws=draws,
            )
        if atom_mask is not None:
            return jnp.where(atom_mask.astype(bool)[:, None], coords, 0.0)
        return coords
