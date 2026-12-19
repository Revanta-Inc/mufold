import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.model import geometry
from mufold.models.alphafold2.model.all_atom import atom37_to_torsion_angles
from mufold.models.alphafold2.model.all_atom_multimer import compute_chi_angles
from mufold.models.alphafold2.model.common import (
    create_extra_msa_feature,
    dgram_from_positions,
    pseudo_beta_fn,
)
from mufold.models.alphafold2.model.evoformer import EvoformerIteration, evoformer_stack, run_evoformer_stack
from mufold.models.alphafold2.model.sampling import embedding_features
from mufold.models.alphafold2.model.template import TemplateEmbedding, TemplateEmbeddingMultimer
from mufold.models.alphafold2.nn import LayerNorm, Linear, bfloat16_params
from mufold.nn.embedding import wrap_cyclic_offset
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import autocast, bf16_pair_carry, compute_dtype

__all__ = ["EmbeddingsAndEvoformer", "EmbeddingsAndEvoformerMultimer", "RelativeEncoding"]

type Batch = dict[str, Array]
type Representations = dict[str, Float[Array, "..."]]


class _Recycling(eqx.Module):
    preprocess_1d: Linear
    preprocess_msa: Linear
    left_single: Linear
    right_single: Linear
    prev_pos_linear: Linear | None
    prev_msa_first_row_norm: LayerNorm | None
    prev_pair_norm: LayerNorm | None
    prev_pos: tuple[int, float, float] = eqx.field(static=True)

    def _init_inputs(self, c: Config, target_channels: int, keys: jax.Array) -> None:
        self.preprocess_1d = Linear(target_channels, c.msa_channel, key=keys[0])
        self.preprocess_msa = Linear(49, c.msa_channel, key=keys[1])
        self.left_single = Linear(target_channels, c.pair_channel, key=keys[2])
        self.right_single = Linear(target_channels, c.pair_channel, key=keys[3])
        p = c.prev_pos
        self.prev_pos_linear = Linear(p.num_bins, c.pair_channel, key=keys[4]) if c.recycle_pos else None
        self.prev_pos = (p.num_bins, p.min_bin, p.max_bin)
        if c.recycle_features:
            self.prev_msa_first_row_norm = LayerNorm(c.msa_channel)
            self.prev_pair_norm = LayerNorm(c.pair_channel)
        else:
            self.prev_msa_first_row_norm = self.prev_pair_norm = None


def _recycled_pair_bias(
    module: _Recycling, batch: Batch, pair: Array, msa: Array, dtype: DTypeLike
) -> tuple[Array, Array]:
    """Add the recycled position distogram and the normalized previous representations."""
    if module.prev_pos_linear is not None:
        prev_pseudo_beta = pseudo_beta_fn(batch["aatype"], batch["prev_pos"], None)
        dgram = dgram_from_positions(prev_pseudo_beta, *module.prev_pos).astype(dtype)
        pair = pair + module.prev_pos_linear(dgram)
    if module.prev_msa_first_row_norm is not None and module.prev_pair_norm is not None:
        first_row = module.prev_msa_first_row_norm(batch["prev_msa_first_row"]).astype(dtype)
        msa = msa.at[0].add(first_row)
        pair = pair + module.prev_pair_norm(batch["prev_pair"]).astype(dtype)
    return pair, msa


class EmbeddingsAndEvoformer(_Recycling):
    pair_activiations: Linear  # Checkpoint key spelling.
    template_embedding: TemplateEmbedding | None
    extra_msa_activations: Linear
    extra_msa_stack: EvoformerIteration
    template_single_embedding: Linear | None
    template_projection: Linear | None
    evoformer_iteration: EvoformerIteration
    single_activations: Linear
    max_relative_feature: int = eqx.field(static=True)

    def __init__(self, config: Config, *, key: PRNGKeyArray) -> None:
        c = config
        keys = jax.random.split(key, 12)
        self._init_inputs(c, 22, keys)
        self.max_relative_feature = c.max_relative_feature
        self.pair_activiations = Linear(2 * c.max_relative_feature + 1, c.pair_channel, key=keys[5])
        self.template_embedding = (
            TemplateEmbedding(c.template, c.pair_channel, key=keys[6]) if c.template.enabled else None
        )
        self.extra_msa_activations = Linear(25, c.extra_msa_channel, key=keys[7])
        self.extra_msa_stack = evoformer_stack(
            c.evoformer,
            c.extra_msa_channel,
            c.pair_channel,
            c.extra_msa_stack_num_block,
            is_extra_msa=True,
            key=keys[8],
        )
        if c.template.enabled and c.template.embed_torsion_angles:
            self.template_single_embedding = Linear(57, c.msa_channel, initializer="relu", key=keys[9])
            self.template_projection = Linear(c.msa_channel, c.msa_channel, initializer="relu", key=keys[10])
        else:
            self.template_single_embedding = self.template_projection = None
        self.evoformer_iteration = evoformer_stack(
            c.evoformer,
            c.msa_channel,
            c.pair_channel,
            c.evoformer_num_block,
            is_extra_msa=False,
            key=keys[11],
        )
        self.single_activations = Linear(c.msa_channel, c.seq_channel, key=keys[3])

    def __call__(self, batch: Batch, *, kernel: TriangleKernel = "auto") -> Representations:
        dtype = jnp.float32
        target_feat = batch["target_feat"]
        msa = self.preprocess_1d(target_feat)[None] + self.preprocess_msa(batch["msa_feat"])
        pair = self.left_single(target_feat)[:, None] + self.right_single(target_feat)[None]
        mask_2d = batch["seq_mask"][:, None] * batch["seq_mask"][None, :]
        pair, msa = _recycled_pair_bias(self, batch, pair, msa, dtype)

        if self.max_relative_feature:
            pos = batch["residue_index"]
            offset = pos[:, None] - pos[None, :]
            if "cyclic_period" in batch:
                offset = wrap_cyclic_offset(offset, batch["cyclic_period"])
            rel_pos = jax.nn.one_hot(
                jnp.clip(offset + self.max_relative_feature, min=0, max=2 * self.max_relative_feature),
                2 * self.max_relative_feature + 1,
            )
            pair = pair + self.pair_activiations(rel_pos)

        if self.template_embedding is not None:
            template_batch = {k: v for k, v in batch.items() if k.startswith("template_")}
            pair = pair + self.template_embedding(pair, template_batch, mask_2d, kernel=kernel)

        extra_msa = self.extra_msa_activations(create_extra_msa_feature(batch))
        _, pair = run_evoformer_stack(
            self.extra_msa_stack, extra_msa, pair, batch["extra_msa_mask"], mask_2d, kernel=kernel
        )

        msa_mask = batch["msa_mask"]
        if self.template_single_embedding is not None and self.template_projection is not None:
            num_templ, num_res = batch["template_aatype"].shape
            torsions = atom37_to_torsion_angles(
                aatype=batch["template_aatype"],
                all_atom_pos=batch["template_all_atom_positions"],
                all_atom_mask=batch["template_all_atom_masks"],
                placeholder_for_undefined=False,  # `not zero_init`; zero_init is True
            )
            template_features = jnp.concatenate(
                [
                    jax.nn.one_hot(batch["template_aatype"], 22, axis=-1),
                    torsions["torsion_angles_sin_cos"].reshape(num_templ, num_res, 14),
                    torsions["alt_torsion_angles_sin_cos"].reshape(num_templ, num_res, 14),
                    torsions["torsion_angles_mask"],
                ],
                axis=-1,
            )
            template_act = jax.nn.relu(self.template_single_embedding(template_features))
            template_act = self.template_projection(template_act)
            msa = jnp.concatenate([msa, template_act], axis=0)
            torsion_mask = torsions["torsion_angles_mask"][:, :, 2].astype(msa_mask.dtype)
            msa_mask = jnp.concatenate([msa_mask, torsion_mask], axis=0)

        msa, pair = run_evoformer_stack(self.evoformer_iteration, msa, pair, msa_mask, mask_2d, kernel=kernel)
        num_sequences = batch["msa_feat"].shape[0]
        return {
            "single": self.single_activations(msa[0]),
            "pair": pair,
            "msa": msa[:num_sequences],
            "msa_first_row": msa[0],
        }


class RelativeEncoding(eqx.Module):
    position_activations: Linear
    max_relative_idx: int = eqx.field(static=True)
    max_relative_chain: int = eqx.field(static=True)
    use_chain_relative: bool = eqx.field(static=True)

    def __init__(self, c: Config, *, key: PRNGKeyArray) -> None:
        self.max_relative_idx = c.max_relative_idx
        self.max_relative_chain = c.max_relative_chain
        self.use_chain_relative = c.use_chain_relative
        if c.use_chain_relative:
            num_features = 2 * c.max_relative_idx + 2 + 1 + 2 * c.max_relative_chain + 2
        else:
            num_features = 2 * c.max_relative_idx + 1
        self.position_activations = Linear(num_features, c.pair_channel, key=key)

    def __call__(self, batch: Batch, dtype: DTypeLike) -> Float[Array, "r r c_z"]:
        pos = batch["residue_index"]
        asym_id = batch["asym_id"]
        asym_id_same = asym_id[:, None] == asym_id[None, :]
        offset = pos[:, None] - pos[None, :]
        if "cyclic_period" in batch:
            offset = wrap_cyclic_offset(offset, batch["cyclic_period"])
        clipped = jnp.clip(offset + self.max_relative_idx, min=0, max=2 * self.max_relative_idx)
        if self.use_chain_relative:
            final_offset = jnp.where(asym_id_same, clipped, (2 * self.max_relative_idx + 1) * jnp.ones_like(clipped))
            rel_pos = jax.nn.one_hot(final_offset, 2 * self.max_relative_idx + 2)
            entity_id = batch["entity_id"]
            entity_id_same = entity_id[:, None] == entity_id[None, :]
            rel_sym_id = batch["sym_id"][:, None] - batch["sym_id"][None, :]
            max_chain = self.max_relative_chain
            clipped_chain = jnp.clip(rel_sym_id + max_chain, min=0, max=2 * max_chain)
            final_chain = jnp.where(entity_id_same, clipped_chain, (2 * max_chain + 1) * jnp.ones_like(clipped_chain))
            rel_chain = jax.nn.one_hot(final_chain, 2 * max_chain + 2)
            rel_feat = jnp.concatenate([rel_pos, entity_id_same.astype(rel_pos.dtype)[..., None], rel_chain], axis=-1)
        else:
            rel_feat = jax.nn.one_hot(clipped, 2 * self.max_relative_idx + 1)
        return self.position_activations(rel_feat.astype(dtype))


class EmbeddingsAndEvoformerMultimer(_Recycling):
    relative_encoding: RelativeEncoding | None  # rendered as `~_relative_encoding`
    template_embedding: TemplateEmbeddingMultimer | None
    extra_msa_activations: Linear
    extra_msa_stack: EvoformerIteration
    template_single_embedding: Linear | None
    template_projection: Linear | None
    evoformer_iteration: EvoformerIteration
    single_activations: Linear
    config: Config = eqx.field(static=True)
    bfloat16: bool = eqx.field(static=True)

    def __init__(self, config: Config, global_config: Config, *, key: PRNGKeyArray) -> None:
        c = config
        keys = jax.random.split(key, 12)
        self._init_inputs(c, 21, keys)
        self.config = c
        self.bfloat16 = bool(global_config.bfloat16)
        self.relative_encoding = RelativeEncoding(c, key=keys[5]) if c.max_relative_idx else None
        self.template_embedding = (
            TemplateEmbeddingMultimer(c.template, c.pair_channel, key=keys[6]) if c.template.enabled else None
        )
        self.extra_msa_activations = Linear(25, c.extra_msa_channel, key=keys[7])
        self.extra_msa_stack = evoformer_stack(
            c.evoformer,
            c.extra_msa_channel,
            c.pair_channel,
            c.extra_msa_stack_num_block,
            is_extra_msa=True,
            key=keys[8],
        )
        if c.template.enabled:
            self.template_single_embedding = Linear(34, c.msa_channel, initializer="relu", key=keys[9])
            self.template_projection = Linear(c.msa_channel, c.msa_channel, initializer="relu", key=keys[10])
        else:
            self.template_single_embedding = self.template_projection = None
        self.evoformer_iteration = evoformer_stack(
            c.evoformer,
            c.msa_channel,
            c.pair_channel,
            c.evoformer_num_block,
            is_extra_msa=False,
            key=keys[11],
        )
        self.single_activations = Linear(c.msa_channel, c.seq_channel, key=keys[3])

    def __call__(self, batch: Batch, key: PRNGKeyArray, *, kernel: TriangleKernel = "auto") -> Representations:
        run_bf16 = self.bfloat16 and compute_dtype() != jnp.float32
        use_bf16 = run_bf16 and bf16_pair_carry(int(batch["seq_mask"].shape[0]), precision="bf16")
        dtype = jnp.bfloat16 if use_bf16 else jnp.float32
        cast = bfloat16_params if use_bf16 else (lambda x: x)
        with autocast(jnp.bfloat16 if run_bf16 else compute_dtype()):
            batch, features, key = embedding_features(batch, key, self.config)
            if "soft_mask" in batch:
                soft_mask = batch["soft_mask"].astype(bool)
                features["target_feat"] = jnp.where(
                    soft_mask[:, None], batch["soft_residues"].astype(jnp.float32), features["target_feat"]
                )
                msa_feat = features["msa_feat"]
                q_row = msa_feat[0]
                old_msa = q_row[:, :23]
                new_msa = jnp.where(soft_mask[:, None], batch["soft_alignment"].astype(jnp.float32), old_msa)
                old_prof = q_row[:, 25:48]
                cluster_size = jnp.maximum(batch["cluster_count"][0], 1.0)
                soft_prof = old_prof + (batch["soft_profile"].astype(jnp.float32) - old_msa) / cluster_size
                new_prof = jnp.where(soft_mask[:, None], soft_prof, old_prof)
                q_row = q_row.at[:, :23].set(new_msa).at[:, 25:48].set(new_prof)
                features["msa_feat"] = msa_feat.at[0].set(q_row)

            target_feat = features["target_feat"].astype(dtype)
            msa = cast(self.preprocess_1d)(target_feat)[None]
            msa = msa + cast(self.preprocess_msa)(features["msa_feat"].astype(dtype))
            pair = cast(self.left_single)(target_feat)[:, None]
            pair = pair + cast(self.right_single)(target_feat)[None]
            mask_2d = (batch["seq_mask"][:, None] * batch["seq_mask"][None, :]).astype(dtype)
            pair, msa = _recycled_pair_bias(cast(self), batch, pair, msa, dtype)

            if self.relative_encoding is not None:
                pair = pair + cast(self.relative_encoding)(batch, dtype)

            if self.template_embedding is not None:
                template_batch = {
                    k: batch[k]
                    for k in (
                        "template_aatype",
                        "template_all_atom_positions",
                        "template_all_atom_mask",
                    )
                }
                multichain_mask = batch["asym_id"][:, None] == batch["asym_id"][None, :]
                pair = pair + cast(self.template_embedding)(
                    pair, template_batch, mask_2d, multichain_mask, kernel=kernel
                )

            # Project the extra MSA in float32 before casting.
            with autocast(None):
                extra_msa = self.extra_msa_activations(features["extra_msa_feat"]).astype(dtype)
            extra_mask = features["extra_msa_mask"].astype(dtype)
            _, pair = run_evoformer_stack(
                cast(self.extra_msa_stack), extra_msa, pair, extra_mask, mask_2d, kernel=kernel
            )

            num_msa_sequences = msa.shape[0]
            msa_mask = batch["msa_mask"].astype(dtype)
            if self.template_single_embedding is not None:
                template_act, template_mask = self._template_embedding_1d(batch, dtype, use_bf16=use_bf16)
                msa = jnp.concatenate([msa, template_act], axis=0)
                msa_mask = jnp.concatenate([msa_mask, template_mask], axis=0)

            msa, pair = run_evoformer_stack(cast(self.evoformer_iteration), msa, pair, msa_mask, mask_2d, kernel=kernel)
            output = {
                "single": cast(self.single_activations)(msa[0]),
                "pair": pair,
                "msa": msa[:num_msa_sequences],
                "msa_first_row": msa[0],
            }
            return {k: v.astype(jnp.float32) for k, v in output.items()}

    def _template_embedding_1d(self, batch: Batch, dtype: DTypeLike, *, use_bf16: bool = False) -> tuple[Array, Array]:
        assert self.template_single_embedding is not None
        assert self.template_projection is not None
        cast = bfloat16_params if use_bf16 else (lambda x: x)
        aatype_one_hot = jax.nn.one_hot(batch["template_aatype"], 22, axis=-1)
        chi_angles, chi_masks = [], []
        for i in range(batch["template_aatype"].shape[0]):
            positions = geometry.Vec3Array.from_array(batch["template_all_atom_positions"][i])
            angles, mask = compute_chi_angles(
                positions, batch["template_all_atom_mask"][i], batch["template_aatype"][i]
            )
            chi_angles.append(angles)
            chi_masks.append(mask)
        chi_angles, chi_mask = jnp.stack(chi_angles), jnp.stack(chi_masks)
        features = jnp.concatenate(
            [
                aatype_one_hot,
                jnp.sin(chi_angles) * chi_mask,
                jnp.cos(chi_angles) * chi_mask,
                chi_mask,
            ],
            axis=-1,
        ).astype(dtype)
        template_mask = chi_mask[:, :, 0].astype(dtype)
        act = jax.nn.relu(cast(self.template_single_embedding)(features))
        return cast(self.template_projection)(act), template_mask
