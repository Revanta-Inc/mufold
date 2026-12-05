import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.model import geometry
from mufold.models.alphafold2.model.all_atom_multimer import make_backbone_affine
from mufold.models.alphafold2.model.attention import Attention, TriangleAttention
from mufold.models.alphafold2.model.common import dgram_from_positions, pseudo_beta_fn
from mufold.models.alphafold2.model.evoformer import Transition, TriangleMultiplication
from mufold.models.alphafold2.nn import LayerNorm, Linear, stacked
from mufold.nn.kernels import TriangleKernel
from mufold.nn.scan import scan_stacked

__all__ = [
    "SingleTemplateEmbedding",
    "SingleTemplateEmbeddingMultimer",
    "TemplateEmbedding",
    "TemplateEmbeddingIteration",
    "TemplateEmbeddingMultimer",
    "TemplatePairBlock",
    "TemplatePairStack",
]


class TemplatePairBlock(eqx.Module):
    """One block of the monomer's template pair stack (Alg. 16), residual updates."""

    triangle_attention_starting_node: TriangleAttention
    triangle_attention_ending_node: TriangleAttention
    triangle_multiplication_outgoing: TriangleMultiplication
    triangle_multiplication_incoming: TriangleMultiplication
    pair_transition: Transition

    def __init__(self, config: Config, num_channel: int, *, key: PRNGKeyArray) -> None:
        k = jax.random.split(key, 5)
        self.triangle_attention_starting_node = TriangleAttention(
            config.triangle_attention_starting_node, num_channel, key=k[0]
        )
        self.triangle_attention_ending_node = TriangleAttention(
            config.triangle_attention_ending_node, num_channel, key=k[1]
        )
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            config.triangle_multiplication_outgoing, num_channel, key=k[2]
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            config.triangle_multiplication_incoming, num_channel, key=k[3]
        )
        self.pair_transition = Transition(config.pair_transition, num_channel, key=k[4])

    def __call__(
        self, act: Float[Array, "r r c"], mask: Float[Array, "r r"], *, kernel: TriangleKernel
    ) -> Float[Array, "r r c"]:
        act = act + self.triangle_attention_starting_node(act, mask, kernel=kernel)
        act = act + self.triangle_attention_ending_node(act, mask, kernel=kernel)
        act = act + self.triangle_multiplication_outgoing(act, mask, kernel=kernel)
        act = act + self.triangle_multiplication_incoming(act, mask, kernel=kernel)
        return act + self.pair_transition(act, mask)


class TemplatePairStack(eqx.Module):
    """The blocks, stacked under `__layer_stack_no_state`."""

    layer_stack_no_state: TemplatePairBlock | None  # aliased to Haiku's scope name

    def __init__(self, config: Config, num_channel: int, *, key: PRNGKeyArray) -> None:
        self.layer_stack_no_state = (
            stacked(config.num_block, lambda k: TemplatePairBlock(config, num_channel, key=k), key)
            if config.num_block
            else None
        )

    def __call__(
        self, act: Float[Array, "r r c"], mask: Float[Array, "r r"], *, kernel: TriangleKernel
    ) -> Float[Array, "r r c"]:
        if self.layer_stack_no_state is None:
            return act
        return scan_stacked(self.layer_stack_no_state, act, lambda block, a: block(a, mask, kernel=kernel))


class SingleTemplateEmbedding(eqx.Module):
    embedding2d: Linear
    template_pair_stack: TemplatePairStack
    output_layer_norm: LayerNorm
    dgram_features: tuple[int, float, float] = eqx.field(static=True)

    def __init__(self, config: Config, *, key: PRNGKeyArray) -> None:
        if config.use_template_unit_vector:
            raise NotImplementedError("use_template_unit_vector=True (no released model uses it)")
        num_channels = config.template_pair_stack.triangle_attention_ending_node.value_dim
        num_features = config.dgram_features.num_bins + 1 + 2 * 22 + 3 + 1
        k1, k2 = jax.random.split(key)
        self.embedding2d = Linear(num_features, num_channels, initializer="relu", key=k1)
        self.template_pair_stack = TemplatePairStack(config.template_pair_stack, num_channels, key=k2)
        self.output_layer_norm = LayerNorm(num_channels)
        d = config.dgram_features
        self.dgram_features = (d.num_bins, d.min_bin, d.max_bin)

    def __call__(
        self,
        batch: dict[str, Array],
        mask_2d: Float[Array, "r r"],
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "r r c_t"]:
        dtype = mask_2d.dtype
        num_res = batch["template_aatype"].shape[0]
        template_mask = batch["template_pseudo_beta_mask"]
        template_mask_2d = (template_mask[:, None] * template_mask[None, :]).astype(dtype)
        num_bins, min_bin, max_bin = self.dgram_features
        dgram = dgram_from_positions(batch["template_pseudo_beta"], num_bins, min_bin, max_bin)
        aatype = jax.nn.one_hot(batch["template_aatype"], 22, axis=-1, dtype=dtype)

        n, ca, c = (residue_constants.atom_order[a] for a in ("N", "CA", "C"))
        masks = batch["template_all_atom_masks"]
        backbone_mask = masks[..., n] * masks[..., ca] * masks[..., c]
        backbone_mask_2d = (backbone_mask[:, None] * backbone_mask[None, :]).astype(dtype)
        unit_vector = jnp.zeros((num_res, num_res, 3), dtype)  # use_template_unit_vector=False

        act = jnp.concatenate(
            [
                dgram.astype(dtype),
                template_mask_2d[:, :, None],
                jnp.tile(aatype[None, :, :], [num_res, 1, 1]),
                jnp.tile(aatype[:, None, :], [1, num_res, 1]),
                unit_vector,
                backbone_mask_2d[..., None],
            ],
            axis=-1,
        )
        act = act * backbone_mask_2d[..., None]
        act = self.embedding2d(act)
        act = self.template_pair_stack(act, mask_2d, kernel=kernel)
        return self.output_layer_norm(act)


class TemplateEmbedding(eqx.Module):
    single_template_embedding: SingleTemplateEmbedding
    attention: Attention

    def __init__(self, config: Config, pair_channel: int, *, key: PRNGKeyArray) -> None:
        k1, k2 = jax.random.split(key)
        num_channels = config.template_pair_stack.triangle_attention_ending_node.value_dim
        self.single_template_embedding = SingleTemplateEmbedding(config, key=k1)
        self.attention = Attention(config.attention, pair_channel, num_channels, pair_channel, key=k2)

    def __call__(
        self,
        query_embedding: Float[Array, "r r c_z"],
        template_batch: dict[str, Array],
        mask_2d: Float[Array, "r r"],
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "r r c_z"]:
        num_res, _, query_channels = query_embedding.shape
        dtype = query_embedding.dtype
        template_mask = template_batch["template_mask"].astype(dtype)
        per_template = {
            k: template_batch[k]
            for k in (
                "template_aatype",
                "template_pseudo_beta",
                "template_pseudo_beta_mask",
                "template_all_atom_masks",
            )
        }
        templates = jax.lax.map(lambda b: self.single_template_embedding(b, mask_2d, kernel=kernel), per_template)
        num_templates, num_channels = templates.shape[0], templates.shape[-1]
        mask = template_mask[None, None, None, :]

        # Subbatch attention over token rows i (<= 64 MiB per slab) rather than all N^2 pairs at once.
        def attend_rows(q_rows: Array, t_rows: Array) -> Array:
            n_r = q_rows.shape[0]
            fq = q_rows.reshape(n_r * num_res, 1, query_channels)
            ft = jnp.transpose(t_rows, [1, 2, 0, 3]).reshape(n_r * num_res, num_templates, num_channels)
            return self.attention(fq, ft, mask).reshape(n_r, num_res, query_channels)

        per_row = num_res * num_templates * (4 * num_channels) * max(templates.dtype.itemsize, 4)
        raw = max(1, (64 << 20) // max(1, per_row))
        row_chunk = min(num_res, 1 << (raw.bit_length() - 1))
        if num_res <= row_chunk:
            embedding = attend_rows(query_embedding, templates)
        else:
            full = (num_res // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
            body = jax.checkpoint(
                lambda i0: attend_rows(
                    jax.lax.dynamic_slice_in_dim(query_embedding, i0, row_chunk, axis=0),
                    jax.lax.dynamic_slice_in_dim(templates, i0, row_chunk, axis=1),
                ),
                prevent_cse=False,
            )
            embedding = jax.lax.map(body, starts).reshape(full, num_res, query_channels)
            if full != num_res:
                tail = attend_rows(query_embedding[full:], templates[:, full:])
                embedding = jnp.concatenate((embedding, tail), axis=0)
        return embedding * (jnp.sum(template_mask) > 0.0).astype(embedding.dtype)


class TemplateEmbeddingIteration(eqx.Module):
    """The multimer's pair-stack block."""

    triangle_multiplication_outgoing: TriangleMultiplication
    triangle_multiplication_incoming: TriangleMultiplication
    triangle_attention_starting_node: TriangleAttention
    triangle_attention_ending_node: TriangleAttention
    pair_transition: Transition

    def __init__(self, config: Config, num_channel: int, *, key: PRNGKeyArray) -> None:
        k = jax.random.split(key, 5)
        self.triangle_multiplication_outgoing = TriangleMultiplication(
            config.triangle_multiplication_outgoing, num_channel, key=k[0]
        )
        self.triangle_multiplication_incoming = TriangleMultiplication(
            config.triangle_multiplication_incoming, num_channel, key=k[1]
        )
        self.triangle_attention_starting_node = TriangleAttention(
            config.triangle_attention_starting_node, num_channel, key=k[2]
        )
        self.triangle_attention_ending_node = TriangleAttention(
            config.triangle_attention_ending_node, num_channel, key=k[3]
        )
        self.pair_transition = Transition(config.pair_transition, num_channel, key=k[4])

    def __call__(
        self, act: Float[Array, "r r c"], mask: Float[Array, "r r"], *, kernel: TriangleKernel
    ) -> Float[Array, "r r c"]:
        act = act + self.triangle_multiplication_outgoing(act, mask, kernel=kernel)
        act = act + self.triangle_multiplication_incoming(act, mask, kernel=kernel)
        act = act + self.triangle_attention_starting_node(act, mask, kernel=kernel)
        act = act + self.triangle_attention_ending_node(act, mask, kernel=kernel)
        return act + self.pair_transition(act, mask)


# Input order and trailing contraction axes for each template projection.
_MULTIMER_PAIR_INPUTS = (
    ("dgram", 1),
    ("pseudo_beta_mask_2d", 0),
    ("aatype_row", 1),
    ("aatype_col", 1),
    ("unit_vector_x", 0),
    ("unit_vector_y", 0),
    ("unit_vector_z", 0),
    ("backbone_mask_2d", 0),
    ("query_embedding", 1),
)


class SingleTemplateEmbeddingMultimer(eqx.Module):
    query_embedding_norm: LayerNorm
    template_pair_embedding: list[Linear]  # renders as template_pair_embedding_<i>
    template_embedding_iteration: TemplateEmbeddingIteration
    output_layer_norm: LayerNorm
    dgram_features: tuple[int, float, float] = eqx.field(static=True)

    def __init__(self, config: Config, pair_channel: int, *, key: PRNGKeyArray) -> None:
        num_channels = config.num_channels
        d = config.dgram_features
        in_channels = {"dgram": d.num_bins, "aatype_row": 22, "aatype_col": 22}
        in_channels["query_embedding"] = pair_channel
        keys = jax.random.split(key, len(_MULTIMER_PAIR_INPUTS) + 1)
        self.query_embedding_norm = LayerNorm(pair_channel)
        self.template_pair_embedding = [
            Linear(in_channels[name] if dims else (), num_channels, initializer="relu", key=k)
            for (name, dims), k in zip(_MULTIMER_PAIR_INPUTS, keys[:-1], strict=True)
        ]
        self.template_embedding_iteration = stacked(
            config.template_pair_stack.num_block,
            lambda k: TemplateEmbeddingIteration(config.template_pair_stack, num_channels, key=k),
            keys[-1],
        )
        self.output_layer_norm = LayerNorm(num_channels)
        self.dgram_features = (d.num_bins, d.min_bin, d.max_bin)

    def __call__(
        self,
        query_embedding: Float[Array, "r r c_z"],
        template_aatype: Array,
        template_all_atom_positions: Float[Array, "r 37 3"],
        template_all_atom_mask: Float[Array, "r 37"],
        padding_mask_2d: Float[Array, "r r"],
        multichain_mask_2d: Float[Array, "r r"],
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "r r c_t"]:
        dtype = query_embedding.dtype
        positions, pseudo_beta_mask = pseudo_beta_fn(
            template_aatype, template_all_atom_positions, template_all_atom_mask
        )
        pseudo_beta_mask_2d = pseudo_beta_mask[:, None] * pseudo_beta_mask[None, :]
        pseudo_beta_mask_2d = pseudo_beta_mask_2d * multichain_mask_2d
        num_bins, min_bin, max_bin = self.dgram_features
        dgram = dgram_from_positions(positions, num_bins, min_bin, max_bin)
        dgram = (dgram * pseudo_beta_mask_2d[..., None]).astype(dtype)
        pseudo_beta_mask_2d = pseudo_beta_mask_2d.astype(dtype)
        aatype = jax.nn.one_hot(template_aatype, 22, axis=-1, dtype=dtype)

        # Frames are built in float32 even when the trunk runs in bfloat16.
        atom_pos = geometry.Vec3Array.from_array(template_all_atom_positions.astype(jnp.float32))
        rigid, backbone_mask = make_backbone_affine(atom_pos, template_all_atom_mask, template_aatype)
        rigid_vec = rigid[:, None].inverse().apply_to_point(rigid.translation)
        unit = rigid_vec.normalized()
        unit_vector = [unit.x, unit.y, unit.z]
        if dtype == jnp.bfloat16:
            unit_vector = [x.astype(jnp.bfloat16) for x in unit_vector]
            backbone_mask = backbone_mask.astype(jnp.bfloat16)
        backbone_mask_2d = backbone_mask[:, None] * backbone_mask[None, :]
        backbone_mask_2d = backbone_mask_2d * multichain_mask_2d
        unit_vector = [x * backbone_mask_2d for x in unit_vector]

        inputs = [
            dgram,
            pseudo_beta_mask_2d,
            aatype[None, :, :],
            aatype[:, None, :],
            *unit_vector,
            backbone_mask_2d,
            self.query_embedding_norm(query_embedding),
        ]
        act = self.template_pair_embedding[0](inputs[0])
        for linear, x in zip(self.template_pair_embedding[1:], inputs[1:], strict=True):
            act = act + linear(x)

        act = scan_stacked(
            self.template_embedding_iteration,
            act,
            lambda block, a: block(a, padding_mask_2d, kernel=kernel),
        )
        return self.output_layer_norm(act)


class TemplateEmbeddingMultimer(eqx.Module):
    single_template_embedding: SingleTemplateEmbeddingMultimer
    output_linear: Linear
    num_channels: int = eqx.field(static=True)

    def __init__(self, config: Config, pair_channel: int, *, key: PRNGKeyArray) -> None:
        k1, k2 = jax.random.split(key)
        self.single_template_embedding = SingleTemplateEmbeddingMultimer(config, pair_channel, key=k1)
        self.output_linear = Linear(config.num_channels, pair_channel, initializer="relu", key=k2)
        self.num_channels = config.num_channels

    def __call__(
        self,
        query_embedding: Float[Array, "r r c_z"],
        template_batch: dict[str, Array],
        padding_mask_2d: Float[Array, "r r"],
        multichain_mask_2d: Float[Array, "r r"],
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "r r c_z"]:
        num_templates = template_batch["template_aatype"].shape[0]
        num_res = query_embedding.shape[0]

        def step(total: Array, xs: tuple[Array, Array, Array]) -> tuple[Array, None]:
            aatype, positions, mask = xs
            embedding = self.single_template_embedding(
                query_embedding,
                aatype,
                positions,
                mask,
                padding_mask_2d,
                multichain_mask_2d,
                kernel=kernel,
            )
            return total + embedding, None

        init = jnp.zeros((num_res, num_res, self.num_channels), query_embedding.dtype)
        total, _ = jax.lax.scan(
            step,
            init,
            (
                template_batch["template_aatype"],
                template_batch["template_all_atom_positions"],
                template_batch["template_all_atom_mask"],
            ),
        )
        embedding = jax.nn.relu(total / num_templates)
        return self.output_linear(embedding)
