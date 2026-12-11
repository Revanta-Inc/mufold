from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera.config import NUM_TOKENS, Dims, MSAConfig, PairformerConfig
from mufold.models.promera.model.encoders import AtomAttentionEncoder
from mufold.models.promera.nn import (
    AttentionPairBias,
    OuterProductMean,
    PairWeightedAveraging,
    Transition,
    TriangleAttention,
    TriangleMultiplication,
    linear,
)
from mufold.nn.kernels import TriangleKernelSpec, cuda_infer, split_triangle_kernels
from mufold.nn.linear import Linear
from mufold.nn.msa import msa_row_update
from mufold.nn.pair_block import plan_pair_block, prepare_pair_block
from mufold.nn.precision import autocast, compute_dtype, dropout_residual
from mufold.nn.scan import Stacked, cast_stacked_bf16, scan_blocks, stack_blocks
from mufold.progress import active_recycle, emit_trunk_block

__all__ = [
    "DistogramModule",
    "InputEmbedder",
    "MSALayer",
    "MSAModule",
    "PairformerLayer",
    "PairformerModule",
]

type Feats = dict[str, Array]


def _plan_pair_layer(
    sample: "MSALayer | PairformerLayer",
    transition: Transition,
    z: Array,
    kernel: TriangleKernelSpec,
) -> Any:
    return plan_pair_block(
        z,
        tri_mul_out=sample.tri_mul_out,
        tri_mul_in=sample.tri_mul_in,
        tri_att_start=sample.tri_att_start,
        tri_att_end=sample.tri_att_end,
        transition=transition,
        kernel=kernel,
        check_small_fp32=True,
        require_all=True,
    )


def _prepare_pair_layer(
    layer: "MSALayer | PairformerLayer",
    transition: Transition,
    plan: Any,
    infer: Any,
) -> Any:
    return prepare_pair_block(
        plan,
        infer,
        tri_mul_out=layer.tri_mul_out,
        tri_mul_in=layer.tri_mul_in,
        tri_att_start=layer.tri_att_start,
        tri_att_end=layer.tri_att_end,
        transition=transition,
    )


class InputEmbedder(eqx.Module):
    atom_attention_encoder: AtomAttentionEncoder
    mask_std_feats: bool = eqx.field(static=True)

    def __init__(self, dims: Dims, depth: int, heads: int, *, key: PRNGKeyArray) -> None:
        self.atom_attention_encoder = AtomAttentionEncoder(
            dims.atom_s,
            dims.atom_z,
            dims.token_s,
            dims.token_z,
            dims.atoms_per_window_queries,
            dims.atoms_per_window_keys,
            dims.atom_feature_dim,
            depth,
            heads,
            structure_prediction=False,
            key=key,
        )
        self.mask_std_feats = True

    def __call__(self, feats: Feats) -> Float[Array, "n s_in"]:
        encoder = self.atom_attention_encoder
        a, _ = encoder(feats, encoder.context(feats))
        a = a[0]
        if self.mask_std_feats:
            a = jnp.where(feats["is_std"][:, None].astype(bool), 0.0, a)
        return jnp.concatenate(
            [
                a,
                feats["restype_probabilities"]
                if "restype_probabilities" in feats
                else jax.nn.one_hot(feats["restype"], NUM_TOKENS),
                feats["profile"],
                feats["deletion_mean"][:, None],
                feats["is_epitope"][:, None].astype(jnp.float32),
            ],
            axis=-1,
        )


def _triangles(token_z: int, head_width: int, num_heads: int, key: PRNGKeyArray) -> tuple:
    k = jax.random.split(key, 4)
    return (
        TriangleMultiplication(token_z, outgoing=True, key=k[0]),
        TriangleMultiplication(token_z, outgoing=False, key=k[1]),
        TriangleAttention(token_z, head_width, num_heads, starting=True, inf=1e9, key=k[2]),
        TriangleAttention(token_z, head_width, num_heads, starting=False, inf=1e9, key=k[3]),
    )


class MSALayer(eqx.Module):
    msa_transition: Transition
    pair_weighted_averaging: PairWeightedAveraging
    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    tri_att_start: TriangleAttention
    tri_att_end: TriangleAttention
    z_transition: Transition
    outer_product_mean: OuterProductMean

    def __init__(self, msa_s: int, token_z: int, cfg: MSAConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 5)
        self.msa_transition = Transition(msa_s, msa_s * 4, key=keys[0])
        self.pair_weighted_averaging = PairWeightedAveraging(msa_s, token_z, 32, 8, key=keys[1])
        (self.tri_mul_out, self.tri_mul_in, self.tri_att_start, self.tri_att_end) = _triangles(
            token_z, cfg.pairwise_head_width, cfg.pairwise_num_heads, keys[2]
        )
        self.z_transition = Transition(token_z, token_z * 4, key=keys[3])
        self.outer_product_mean = OuterProductMean(msa_s, 32, token_z, key=keys[4])

    def __call__(
        self,
        z: Array,
        m: Array,
        token_mask: Array | None,
        msa_mask: Array,
        *,
        kernel: TriangleKernelSpec = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> tuple[Array, Array]:
        tm_k, ta_k = split_triangle_kernels(kernel)
        m = msa_row_update(m, z, token_mask, self.pair_weighted_averaging, self.msa_transition, kernel=tm_k)
        z = z + self.outer_product_mean(m, msa_mask)
        if pair_plan is not None and prepared_pair is not None:
            z = pair_plan.apply(z, token_mask, prepared_pair)
        elif (plan := _plan_pair_layer(self, self.z_transition, z, kernel)) is not None:
            infer = cuda_infer(tm_k)
            assert infer is not None
            z = plan.apply(z, token_mask, _prepare_pair_layer(self, self.z_transition, plan, infer))
        else:
            z = z + dropout_residual(self.tri_mul_out(z, token_mask, kernel=tm_k))
            z = z + dropout_residual(self.tri_mul_in(z, token_mask, kernel=tm_k))
            z = z + dropout_residual(self.tri_att_start(z, token_mask, kernel=ta_k))
            z = z + dropout_residual(self.tri_att_end(z, token_mask, kernel=ta_k))
            z = self.z_transition(z, kernel=tm_k, residual=True)
        return z, m


class MSAModule(eqx.Module):
    s_proj: Linear
    msa_proj: Linear
    layers: list[MSALayer] | Stacked

    def __init__(self, token_z: int, s_input_dim: int, cfg: MSAConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 2 + cfg.msa_blocks)
        self.s_proj = linear(s_input_dim, cfg.msa_s, keys[0])
        self.msa_proj = linear(NUM_TOKENS + 2, cfg.msa_s, keys[1])
        self.layers = [MSALayer(cfg.msa_s, token_z, cfg, key=k) for k in keys[2:]]

    def __call__(
        self,
        z: Array,
        emb: Array,
        feats: Feats,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        padded: bool = True,
    ) -> Array:
        # Gather MSA tokens directly from msa_proj.weight instead of materializing [S, N, NUM_TOKENS + 2].
        w = self.msa_proj.weight.T
        dtype = self.msa_proj.precision or compute_dtype() or jnp.result_type(emb.dtype, w.dtype)
        table = w.astype(dtype).astype(jnp.float32)
        m = (
            feats["msa_probabilities"].astype(dtype).astype(jnp.float32) @ table[:NUM_TOKENS]
            if "msa_probabilities" in feats
            else table[:NUM_TOKENS][feats["msa"]]
        )
        m = m + feats["has_deletion"].astype(dtype).astype(jnp.float32)[..., None] * table[NUM_TOKENS]
        m = m + feats["deletion_value"].astype(dtype).astype(jnp.float32)[..., None] * table[NUM_TOKENS + 1]
        m = m.astype(emb.dtype if self.msa_proj.precision is not None else dtype)
        m = m + self.s_proj(emb)[None]
        # The scan carry must keep one dtype; the first layer already widens
        # both streams to float32 (see dropout_residual), so start there.
        z, m = z.astype(jnp.float32), m.astype(jnp.float32)
        token_mask = None
        if padded:
            token_mask = feats["token_pad_mask"].astype(jnp.float32)
            token_mask = token_mask[:, None] * token_mask[None, :]
        msa_mask = feats["msa_mask"].astype(jnp.float32)

        if not self.layers:
            return z
        stacked, static = stack_blocks(self.layers, "MSA")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        plan = _plan_pair_layer(sample, sample.z_transition, z, kernel)
        if plan is None:

            def apply(layer: MSALayer, carry: tuple[Array, Array]) -> tuple[Array, Array]:
                return layer(*carry, token_mask, msa_mask, kernel=kernel)

            z, _ = scan_blocks(self.layers, (z, m), eqx.filter_checkpoint(apply) if remat else apply, what="MSA")
            return z

        infer = cuda_infer(split_triangle_kernels(kernel)[0])
        assert infer is not None
        prepared = _prepare_pair_layer(stacked, stacked.z_transition, plan, infer)

        def step(carry: tuple[Array, Array], xs: tuple[MSALayer, Any]) -> tuple[tuple[Array, Array], None]:
            params, q_params = xs
            layer = eqx.combine(params, static)
            return layer(*carry, token_mask, msa_mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params), None

        (z, _), _ = jax.lax.scan(jax.checkpoint(step) if remat else step, (z, m), (stacked, prepared))
        return z


class PairformerLayer(eqx.Module):
    attention: AttentionPairBias | None
    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    tri_att_start: TriangleAttention
    tri_att_end: TriangleAttention
    transition_s: Transition | None
    transition_z: Transition

    def __init__(self, token_s: int, token_z: int, cfg: PairformerConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 4)
        update_s = not cfg.no_update_s
        self.attention = (
            AttentionPairBias(token_s, token_z, cfg.num_heads, fp32_core=True, key=keys[0]) if update_s else None
        )
        (self.tri_mul_out, self.tri_mul_in, self.tri_att_start, self.tri_att_end) = _triangles(
            token_z, cfg.pairwise_head_width, cfg.pairwise_num_heads, keys[1]
        )
        self.transition_s = Transition(token_s, token_s * 4, key=keys[2]) if update_s else None
        self.transition_z = Transition(token_z, token_z * 4, key=keys[3])

    def __call__(
        self,
        s: Array,
        z: Array,
        mask: Array,
        pair_mask: Array | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> tuple[Array, Array]:
        tm_k, ta_k = split_triangle_kernels(kernel)
        if pair_plan is not None and prepared_pair is not None:
            z = pair_plan.apply(z, pair_mask, prepared_pair)
        elif (plan := _plan_pair_layer(self, self.transition_z, z, kernel)) is not None:
            infer = cuda_infer(tm_k)
            assert infer is not None
            z = plan.apply(z, pair_mask, _prepare_pair_layer(self, self.transition_z, plan, infer))
        else:
            z = z + dropout_residual(self.tri_mul_out(z, pair_mask, kernel=tm_k))
            z = z + dropout_residual(self.tri_mul_in(z, pair_mask, kernel=tm_k))
            z = z + dropout_residual(self.tri_att_start(z, pair_mask, kernel=ta_k))
            z = z + dropout_residual(self.tri_att_end(z, pair_mask, kernel=ta_k))
            z = self.transition_z(z, kernel=tm_k, residual=True)
        if self.attention is not None and self.transition_s is not None:
            with autocast(None):
                s = s.astype(jnp.float32)
                bias = self.attention.pair_bias(z if z.dtype == jnp.bfloat16 else z.astype(jnp.float32))
                s = s + self.attention(s, bias, mask.astype(jnp.float32))
                s = s + self.transition_s(s)
        return s, z

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.attention, self.transition_s) if self.attention is not None else ()


class PairformerModule(eqx.Module):
    layers: list[PairformerLayer] | Stacked

    def __init__(self, dims: Dims, cfg: PairformerConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, cfg.num_blocks)
        self.layers = [PairformerLayer(dims.token_s, dims.token_z, cfg, key=k) for k in keys]

    def __call__(
        self,
        s: Array,
        z: Array,
        mask: Array,
        pair_mask: Array | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
    ) -> tuple[Array, Array]:
        if not self.layers:
            return s, z
        z32 = z.astype(jnp.float32)
        stacked, static = stack_blocks(self.layers, "Pairformer")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        s_carry = s.astype(jnp.float32) if sample.attention is not None else s
        plan = _plan_pair_layer(sample, sample.transition_z, z32, kernel)
        track_blocks = active_recycle() is not None
        n_blocks = len(self.layers)
        if plan is None:
            stacked = cast_stacked_bf16(
                stacked, "tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end", "transition_z"
            )

            def apply(layer: PairformerLayer, carry: tuple[Array, Array]) -> tuple[Array, Array]:
                return layer(*carry, mask, pair_mask, kernel=kernel)

            return scan_blocks(
                Stacked(stacked, static),
                (s_carry, z32),
                eqx.filter_checkpoint(apply) if remat else apply,
                what="Pairformer",
                on_step=(lambda idx, out_: emit_trunk_block(idx, n_blocks, out_)) if track_blocks else None,
            )

        infer = cuda_infer(split_triangle_kernels(kernel)[0])
        assert infer is not None
        prepared = _prepare_pair_layer(stacked, stacked.transition_z, plan, infer)

        if track_blocks:

            def tracked_step(
                carry: tuple[Array, Array], xs: tuple[PairformerLayer, Any, Any]
            ) -> tuple[tuple[Array, Array], None]:
                params, q_params, idx = xs
                layer = eqx.combine(params, static)
                out_ = layer(*carry, mask, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params)
                emit_trunk_block(idx, n_blocks, out_)
                return out_, None

            out, _ = jax.lax.scan(
                jax.checkpoint(tracked_step) if remat else tracked_step,
                (s_carry, z32),
                (stacked, prepared, jnp.arange(n_blocks)),
            )
            return out

        def step(carry: tuple[Array, Array], xs: tuple[PairformerLayer, Any]) -> tuple[tuple[Array, Array], None]:
            params, q_params = xs
            layer = eqx.combine(params, static)
            return layer(*carry, mask, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params), None

        out, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, (s_carry, z32), (stacked, prepared))
        return out


class DistogramModule(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    distogram: Linear

    def __init__(self, token_z: int, num_bins: int, *, key: PRNGKeyArray) -> None:
        self.distogram = linear(token_z, num_bins, key, bias=True)

    def __call__(self, z: Array) -> Array:
        with autocast(None):
            z32 = z.astype(jnp.float32)
            return self.distogram(z32 + jnp.swapaxes(z32, 0, 1))
