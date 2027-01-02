from collections.abc import Callable
from typing import Any, Literal, overload

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.models.protenix2.config import ModelConfig
from mufold.nn.alphafold3.confidence import ReducedAf3Confidence, reduce_af3_confidence
from mufold.nn.alphafold3.diffusion import DiffusionModule, hoist_token_biases
from mufold.nn.alphafold3.embedders import InputFeatureEmbedder, RelativePositionEncoding, recycle_pair
from mufold.nn.alphafold3.embedders import initial_pair as af3_initial_pair
from mufold.nn.alphafold3.heads import ConfidenceHead, ConfidencePredictions, DistogramHead
from mufold.nn.alphafold3.msa import MSAModule
from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.alphafold3.sampler import SamplerConfig, sample_diffusion
from mufold.nn.alphafold3.template import TemplateEmbedder, template_pair_features
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, bf16_pair_carry, compute_dtype
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, initial_carry, recycle, split_recycling
from mufold.nn.stages import map_samples
from mufold.sampling import SamplerDraws

__all__ = ["EmbeddedInputs", "Protenix", "RecyclingState", "TrunkDraws", "TrunkOutputs", "draw_trunk", "key_mask_bias"]

# Additive attention bias that keeps a padding key out of every softmax.
MASKED = -1e9


class TrunkOutputs(eqx.Module):
    s_inputs: Float[Array, "n c_s_inputs"]
    s: Float[Array, "n c_s"]
    z: Float[Array, "n n c_z"]

    @property
    def recycling_state(self) -> RecyclingState:
        return RecyclingState(self.s, self.z)


class TrunkDraws(eqx.Module):
    msa_rows: Bool[Array, "n_cycle n_msa"]
    mc_dropout: Bool[Array, ""]
    dropout_key: PRNGKeyArray | None = None
    dropout_mask: Bool[Array, "n_cycle n n c_z"] | None = None
    msa_order: Int[Array, "n_cycle n_msa"] | None = None
    msa_depth: Int[Array, " n_cycle"] | None = None


def draw_trunk(
    key: PRNGKeyArray,
    config: ModelConfig,
    msa_row_mask: Bool[Array, " n_msa"],
    *,
    n_cycle: int,
    mc_dropout: bool | None = None,
    msa_sampling: bool = True,
) -> TrunkDraws:
    key_apply, key_dropout, key_rows = jax.random.split(key, 3)
    if mc_dropout is None:
        apply = jax.random.bernoulli(key_apply, config.mc_dropout_apply_rate)
    else:
        apply = jnp.asarray(mc_dropout)
    if msa_sampling:
        rows, order, depth = jax.vmap(
            lambda k: _sample_msa_plan(k, msa_row_mask, config.msa_min_rows, config.msa_max_rows)
        )(jax.random.split(key_rows, n_cycle))
    else:
        rows = jnp.broadcast_to(msa_row_mask, (n_cycle, msa_row_mask.shape[0]))
        order, depth = None, None
    # Dropout off for certain (mc_dropout=False): no masks to draw.
    dropout_key = None if mc_dropout is False else jax.random.split(key_dropout, n_cycle)
    return TrunkDraws(rows, apply, dropout_key, msa_order=order, msa_depth=depth)


def _sample_msa_plan(
    key: PRNGKeyArray, valid: Bool[Array, " n_msa"], min_rows: int = 1, max_rows: int = 16384
) -> tuple[Bool[Array, " n_msa"], Int[Array, " n_msa"], Int[Array, ""]]:
    """Randomly permute valid rows into a prefix of length `depth`, returning `(row_mask, order, depth)`."""
    key_perm, key_depth = jax.random.split(key)
    n = valid.sum()
    order = jnp.argsort(jnp.where(valid, jax.random.uniform(key_perm, valid.shape), 2.0)).astype(jnp.int32)
    rank = jnp.zeros(valid.shape, jnp.int32).at[order].set(jnp.arange(valid.shape[0], dtype=jnp.int32))
    depth = jnp.minimum(jax.random.randint(key_depth, (), jnp.minimum(min_rows, n), n + 1), max_rows).astype(jnp.int32)
    return valid & (rank < depth), order, depth


def sample_msa_rows(
    key: PRNGKeyArray, valid: Bool[Array, " n_msa"], min_rows: int = 1, max_rows: int = 16384
) -> Bool[Array, " n_msa"]:
    """`sample_msa_feature_dict_random_without_replacement`, as a mask over the real rows."""
    rows, _, _ = _sample_msa_plan(key, valid, min_rows, max_rows)
    return rows


def key_mask_bias(token_mask: Bool[Array, " n"]) -> Float[Array, "n n"]:
    """The additive attention bias that keeps padding tokens out as keys."""
    return jnp.broadcast_to(jnp.where(token_mask, 0.0, MASKED)[None, :], (token_mask.shape[0],) * 2)


class Protenix(eqx.Module):
    input_embedder: InputFeatureEmbedder
    relative_position_encoding: RelativePositionEncoding
    template_embedder: TemplateEmbedder
    msa_module: MSAModule
    pairformer_stack: PairformerStack
    diffusion_module: DiffusionModule
    distogram_head: DistogramHead
    confidence_head: ConfidenceHead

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
        keys = jax.random.split(key, 14)
        self.input_embedder = InputFeatureEmbedder(
            key=keys[0],
            c_atom=c.c_atom,
            c_atompair=c.c_atompair,
            c_token=c.c_token,
            n_blocks=c.input_encoder.n_blocks,
            n_heads=c.input_encoder.n_heads,
            n_queries=c.n_queries,
            n_keys=c.n_keys,
        )
        self.relative_position_encoding = RelativePositionEncoding(key=keys[1], c_z=c.c_z)
        self.template_embedder = TemplateEmbedder(
            key=keys[2], n_blocks=c.template_n_blocks, c=c.template_c, c_z=c.c_z, hidden_scale_up=c.hidden_scale_up
        )
        self.msa_module = MSAModule(
            key=keys[3],
            n_blocks=c.msa_n_blocks,
            c_m=c.c_m,
            c_z=c.c_z,
            c_s_inputs=c.c_s_inputs,
            hidden_scale_up=c.hidden_scale_up,
            opm_first=True,
        )
        self.pairformer_stack = PairformerStack(
            key=keys[4],
            n_blocks=c.n_blocks,
            n_heads=c.n_heads,
            c_z=c.c_z,
            c_s=c.c_s,
            hidden_scale_up=c.hidden_scale_up,
            n_pairmixer_blocks=c.n_pairmixer_blocks,
            c_z_pairmixer=c.c_z_pairmixer,
            c_z_pairformer=c.c_z_pairformer,
        )
        stage = lambda s: {"n_blocks": s.n_blocks, "n_heads": s.n_heads}  # noqa: E731
        self.diffusion_module = DiffusionModule(
            key=keys[5],
            sigma_data=c.sigma_data,
            c_atom=c.c_atom,
            c_atompair=c.c_atompair,
            c_token=c.diffusion_c_token,
            c_s=c.c_s,
            c_z=c.c_z,
            c_s_inputs=c.c_s_inputs,
            atom_encoder=stage(c.atom_encoder),
            transformer=stage(c.diffusion_transformer),
            atom_decoder=stage(c.atom_decoder),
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

        def nobias(c_in: int, c_out: int, k: PRNGKeyArray, **kw: Any) -> Linear:
            return Linear(c_in, c_out, key=k, use_bias=False, **kw)

        self.linear_no_bias_sinit = nobias(c.c_s_inputs, c.c_s, keys[8])
        self.linear_no_bias_zinit1 = nobias(c.c_s, c.c_z, keys[9])
        self.linear_no_bias_zinit2 = nobias(c.c_s, c.c_z, keys[10])
        self.linear_no_bias_token_bond = nobias(1, c.c_z, keys[11])
        # The first recycle starts with zero feedback.
        self.linear_no_bias_z_cycle = nobias(c.c_z, c.c_z, keys[12], initializer="zeros")
        self.linear_no_bias_s = nobias(c.c_s, c.c_s, keys[13], initializer="zeros")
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
            self.linear_no_bias_s,
            self.msa_module.linear_no_bias_m,
            self.msa_module.linear_no_bias_s,
        )

    # ----------------------------------------------------------------------------------------- trunk

    def embed_inputs(self, batch: dict[str, Any]) -> EmbeddedInputs:
        with autocast(None):
            s_inputs = self.input_embedder(batch, batch["restype"].shape[-2])
            s_init = self.linear_no_bias_sinit(s_inputs)
            z_init = self.initial_pair(s_init, batch)
        return EmbeddedInputs(s_inputs=s_inputs, s_init=s_init, z_init=z_init)

    def initial_pair(
        self, s_init: Float[Array, "n c_s"], batch: dict[str, Any], *, row_chunk: int | None = None
    ) -> Float[Array, "n n c_z"]:
        """Algorithm 1 lines 3-5: the pair representation before any recycling."""
        return af3_initial_pair(
            s_init,
            batch,
            self.linear_no_bias_zinit1,
            self.linear_no_bias_zinit2,
            self.relative_position_encoding,
            self.linear_no_bias_token_bond,
            row_chunk=row_chunk,
        )

    def relative_positions(self, batch: dict[str, Any]) -> Float[Array, "n n 139"]:
        """Algorithm 3's one-hot block, built on the device from the token ids (it is quadratic)."""
        return self.relative_position_encoding.features(batch)

    def template_features(self, batch: dict[str, Any]) -> Float[Array, "n_templ n n 108"]:
        asym = batch["asym_id"]
        valid = (asym[:, None] == asym[None, :]).astype(jnp.float32) * pair_mask(batch["token_mask"])

        def one(i: int) -> Array:
            return template_pair_features(
                distogram=batch["template_distogram"][i],
                pseudo_beta_mask=batch["template_pseudo_beta_mask"][i],
                aatype=batch["template_aatype"][i],
                unit_vector=batch["template_unit_vector"][i],
                backbone_frame_mask=batch["template_backbone_frame_mask"][i],
                valid=valid,
            )

        return jnp.stack([one(i) for i in range(batch["template_aatype"].shape[0])])

    def embed_trunk(
        self,
        batch: dict[str, Any],
        draws: TrunkDraws,
        *,
        n_cycle: int | None = None,
        initial_state: RecyclingState | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        stop_recycling_gradient: bool = False,
        remat: bool = False,
        padded: bool = True,
        embedded: EmbeddedInputs | None = None,
    ) -> TrunkOutputs:
        n_cycle = self.config.n_cycle if n_cycle is None else n_cycle
        token_mask = batch["token_mask"]
        pairs = pair_mask(token_mask) if padded else None
        attn_bias = key_mask_bias(token_mask) if padded else None

        use_bf16_z = bf16_pair_carry(int(token_mask.shape[0]), remat=remat)
        if embedded is None:
            embedded = self.embed_inputs(batch)
        if stop_recycling_gradient and n_cycle > 1 and hpf_jax.is_differentiating():
            head = jax.tree.map(lambda a: a[:-1], draws)
            tail = jax.tree.map(lambda a: a[-1:], draws)
            kw: dict[str, Any] = {
                "trimul_kernel": trimul_kernel,
                "triattn_kernel": triattn_kernel,
                "remat": remat,
                "padded": padded,
            }
            return split_recycling(
                lambda m, b, d, st, emb: m.embed_trunk(b, d, n_cycle=n_cycle - 1, initial_state=st, embedded=emb, **kw),
                lambda early: self.embed_trunk(
                    batch, tail, n_cycle=1, initial_state=RecyclingState(early.s, early.z), embedded=embedded, **kw
                ),
                n_cycle,
                self,
                batch,
                head,
                initial_state,
                embedded,
            )
        s_inputs, s_init, z_init = embedded.s_inputs, embedded.s_init, embedded.z_init
        assert s_init is not None
        assert z_init is not None
        if use_bf16_z:
            z_init = z_init.astype(jnp.bfloat16)
        # Match the residual stream dtype to avoid widening bfloat16 activations.
        pairs = None if pairs is None else pairs.astype(z_init.dtype)
        has_templates = self.template_embedder.pairformer_stack.n_blocks > 0
        if has_templates:
            asym = batch["asym_id"]
            tpl_valid = (asym[:, None] == asym[None, :]).astype(jnp.float32) * pair_mask(token_mask)
            templates: Any = (batch, tpl_valid)
        else:
            templates = None
        rate = self.config.mc_dropout_rate
        s, z = initial_carry(
            initial_state,
            s_init,
            z_init,
            dtype=jnp.float32,
            z_dtype=jnp.bfloat16 if use_bf16_z else jnp.float32,
        )
        msa = batch["msa"]
        msa_in = msa.astype(s_inputs.dtype) if msa.ndim == 3 else msa
        template_prepared = (
            self.template_embedder.prepare(
                templates,
                z,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                remat=remat,
                precompute=n_cycle > 1,
            )
            if templates is not None
            else None
        )
        msa_prepared = self.msa_module.prepare_pair(z, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel)
        pairformer_prepared = self.pairformer_stack.prepare_pair(
            z, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel
        )

        def cycle(carry: tuple[Array, Array], drawn: tuple) -> tuple[Array, Array]:
            s, z = carry
            rows, order, depth, dropout_key, dropout_mask = drawn
            z = recycle_pair(
                z_init,
                z,
                self.layernorm_z_cycle,
                self.linear_no_bias_z_cycle,
                dropout_key=dropout_key,
                dropout_mask=dropout_mask,
                mc_dropout=draws.mc_dropout,
                dropout_rate=rate,
            )

            if templates is not None:
                z = z + self.template_embedder(
                    templates,
                    z,
                    pairs,
                    multiplicity=batch.get("template_multiplicity"),
                    trimul_kernel=trimul_kernel,
                    triattn_kernel=triattn_kernel,
                    remat=remat,
                    prepared=template_prepared,
                )

            if order is not None and depth is not None:
                msa_c = msa_in[order]
                has_del_c = batch["has_deletion"][order][..., None]
                del_val_c = batch["deletion_value"][order][..., None]
                row_mask = jnp.arange(rows.shape[0], dtype=jnp.int32) < depth
                active_seqs = depth
            else:
                msa_c = msa_in
                has_del_c = batch["has_deletion"][..., None]
                del_val_c = batch["deletion_value"][..., None]
                row_mask = rows
                active_seqs = None

            # Embed the alignment per recycle rather than holding [S, N, c_m] across all recycles and Pairformer.
            embedded_msa = self.msa_module.embed_msa(
                msa_c,
                has_del_c,
                del_val_c,
                s_inputs,
                active_seqs=active_seqs,
            )
            msa_mask = (row_mask[:, None] & token_mask[None, :]).astype(jnp.float32)
            z = self.msa_module(
                embedded_msa,
                z,
                pairs,
                msa_mask=msa_mask,
                token_mask=token_mask if padded else None,
                active_seqs=active_seqs,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                remat=remat,
                prepared_pair=msa_prepared,
            )
            with autocast(None):
                s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
            s_next, z = self.pairformer_stack(
                s,
                z,
                pairs,
                extra_attn_bias=attn_bias,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                remat=remat,
                prepared_groups=pairformer_prepared,
            )
            assert s_next is not None  # the trunk stack is built with c_s > 0
            return s_next, z

        xs = (draws.msa_rows, draws.msa_order, draws.msa_depth, draws.dropout_key, draws.dropout_mask)
        s, z = recycle(cycle, (s, z), n_cycle, xs, stop_gradient=stop_recycling_gradient)
        return TrunkOutputs(s_inputs=s_inputs, s=s, z=z)

    # ------------------------------------------------------------------------------------- diffusion

    def denoiser(
        self, batch: dict[str, Any], trunk: TrunkOutputs, *, padded: bool = True
    ) -> Callable[[Float[Array, "..."], Float[Array, " n_sample"]], Float[Array, "..."]]:
        """Bind the trunk conditioning and return a `(x_noisy, sigma) -> x` step."""
        diffusion = self.diffusion_module
        attn_bias = key_mask_bias(batch["token_mask"]) if padded else None
        pair_z = diffusion.diffusion_conditioning.prepare_pair(batch, trunk.z)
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
        bias_itemsize = jnp.dtype(compute_dtype() or pair_z.dtype).itemsize
        context = diffusion.prepare(
            batch,
            trunk.s,
            pair_z,
            cache,
            s_inputs=trunk.s_inputs,
            extra_attn_bias=attn_bias,
            hoist_token_biases=hoist_token_biases(
                transformer.n_blocks, transformer.n_heads, pair_z.shape[-2], itemsize=bias_itemsize
            ),
        )

        def denoise(x_noisy: Float[Array, "... n_sample n_atom 3"], noise_level: Float[Array, " n_sample"]) -> Array:
            return diffusion(
                x_noisy,
                noise_level,
                batch,
                trunk.s_inputs,
                trunk.s,
                pair_z,
                cache,
                extra_attn_bias=attn_bias,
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
        draws: SamplerDraws | None = None,
        padded: bool = True,
    ) -> Float[Array, "n_sample n_atom 3"]:
        config = config or SamplerConfig()
        n_atom = batch["atom_to_token_idx"].shape[-1]
        with jax.named_scope("diffusion_context"):
            denoise = self.denoiser(batch, trunk, padded=padded)
        with jax.named_scope("diffusion_steps"):
            x = sample_diffusion(
                denoise,
                key,
                (config.num_samples, n_atom, 3),
                config=config,
                mask=batch["atom_mask"].astype(jnp.float32),
                draws=draws,
            )
        return jnp.where(batch["atom_mask"][:, None], x, 0.0)

    # ----------------------------------------------------------------------------------------- heads

    def distogram(self, trunk: TrunkOutputs) -> Float[Array, "n n no_bins"]:
        return self.distogram_head(trunk.z)

    @overload
    def confidence(
        self,
        batch: dict[str, Any],
        trunk: TrunkOutputs,
        coords: Float[Array, "n_sample n_atom 3"],
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        padded: bool = True,
        keep_logits: Literal[True] = True,
    ) -> ConfidencePredictions: ...

    @overload
    def confidence(
        self,
        batch: dict[str, Any],
        trunk: TrunkOutputs,
        coords: Float[Array, "n_sample n_atom 3"],
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        padded: bool = True,
        keep_logits: Literal[False],
    ) -> ReducedAf3Confidence: ...

    @overload
    def confidence(
        self,
        batch: dict[str, Any],
        trunk: TrunkOutputs,
        coords: Float[Array, "n_sample n_atom 3"],
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        padded: bool = True,
        keep_logits: bool,
    ) -> ConfidencePredictions | ReducedAf3Confidence: ...

    def confidence(
        self,
        batch: dict[str, Any],
        trunk: TrunkOutputs,
        coords: Float[Array, "n_sample n_atom 3"],
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        padded: bool = True,
        keep_logits: bool = True,
    ) -> ConfidencePredictions | ReducedAf3Confidence:
        """Algorithm 31 for every sample; the trunk conditioning is shared, the stack runs per sample."""
        head = self.confidence_head
        token_mask = batch["token_mask"]
        s, z = head.condition(trunk.s_inputs, trunk.s, trunk.z)
        pairs = pair_mask(token_mask).astype(z.dtype) if padded else None
        attn_bias = key_mask_bias(token_mask) if padded else None
        rep = batch["rep_atom_idx"]
        compute = None if keep_logits else {"plddt", "pae", "pde"}
        asym_id = batch["asym_id"]
        prepared_groups = head.pairformer_stack.prepare_pair(
            z, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel
        )

        def score(x: Float[Array, "n_atom 3"]) -> ConfidencePredictions | ReducedAf3Confidence:
            preds = head.score(
                s,
                z,
                x[rep],
                batch["atom_to_token_idx"],
                batch["atom_to_tokatom_idx"],
                pairs,
                extra_attn_bias=attn_bias,
                compute=compute,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                prepared_groups=prepared_groups,
            )
            return preds if keep_logits else reduce_af3_confidence(preds, asym_id, token_mask if padded else None)

        return map_samples(score, coords)


def pair_mask(token_mask: Bool[Array, " n"]) -> Float[Array, "n n"]:
    """Pairs of real tokens, as the float mask the triangle layers multiply by."""
    return (token_mask[:, None] & token_mask[None, :]).astype(jnp.float32)
