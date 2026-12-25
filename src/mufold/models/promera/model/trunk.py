from collections.abc import Sequence
from typing import Any, ClassVar, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera.config import NUM_TOKENS, Dims, MSAConfig, PairformerConfig
from mufold.models.promera.model.encoders import AtomAttentionEncoder
from mufold.nn.attention import AttentionPairBias
from mufold.nn.kernels import TriangleKernel, TriangleKernelSpec, split_triangle_kernels
from mufold.nn.linear import Linear, linear
from mufold.nn.msa import OuterProductMean, PairWeightedAveraging, msa_row_update
from mufold.nn.pair_block import plan_pair_block, prepare_pair_block
from mufold.nn.precision import autocast, bf16_pair_carry, compute_dtype, dropout_residual
from mufold.nn.scan import Stacked, cast_stacked_bf16, scan_steps, stack_blocks
from mufold.nn.transition import Transition
from mufold.nn.triangle import TriangleAttention, TriangleMultiplication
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


class PairTransition(Protocol):
    def __call__(
        self,
        x: Float[Array, "... d"],
        *,
        kernel: TriangleKernel = ...,
        residual: bool = ...,
        update: Float[Array, "... d"] | None = ...,
        chunk_size: int | None = ...,
    ) -> Float[Array, "... d"]: ...


class PairLayer(Protocol):
    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication


def _plan_pair_layer(
    sample: PairLayer,
    transition: PairTransition,
    z: Any,
    kernel: TriangleKernelSpec,
) -> Any:
    return plan_pair_block(
        z,
        tri_mul_out=sample.tri_mul_out,
        tri_mul_in=sample.tri_mul_in,
        tri_att_start=getattr(sample, "tri_att_start", None),
        tri_att_end=getattr(sample, "tri_att_end", None),
        transition=transition,
        kernel=kernel,
        check_small_fp32=True,
        require_all=True,
    )


def _prepare_pair_layer(
    layer: PairLayer,
    transition: PairTransition,
    plan: Any,
) -> Any:
    return prepare_pair_block(
        plan,
        tri_mul_out=layer.tri_mul_out,
        tri_mul_in=layer.tri_mul_in,
        tri_att_start=getattr(layer, "tri_att_start", None),
        tri_att_end=getattr(layer, "tri_att_end", None),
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


def _pair_stack(
    layer: PairLayer,
    transition: PairTransition,
    z: Array,
    pair_mask: Array | None,
    kernel: TriangleKernelSpec,
    pair_plan: Any = None,
    prepared_pair: Any = None,
) -> Array:
    if pair_plan is not None and prepared_pair is not None:
        return pair_plan.apply(z, pair_mask, prepared_pair)
    tm_k, ta_k = split_triangle_kernels(kernel)
    if (plan := _plan_pair_layer(layer, transition, z, kernel)) is not None:
        return plan.apply(z, pair_mask, _prepare_pair_layer(layer, transition, plan))
    z_dt = z.dtype

    def _res(u: Array) -> Array:
        return u.astype(z_dt) if z_dt == jnp.bfloat16 else dropout_residual(u)

    z = z + _res(layer.tri_mul_out(z, pair_mask, kernel=tm_k))
    tri_att_start = getattr(layer, "tri_att_start", None)
    tri_att_end = getattr(layer, "tri_att_end", None)
    if tri_att_start is not None and tri_att_end is not None:
        z = z + _res(layer.tri_mul_in(z, pair_mask, kernel=tm_k))
        z = z + _res(tri_att_start(z, pair_mask, kernel=ta_k))
        out = transition(z, kernel=tm_k, residual=True, update=_res(tri_att_end(z, pair_mask, kernel=ta_k)))
    else:
        out = transition(z, kernel=tm_k, residual=True, update=_res(layer.tri_mul_in(z, pair_mask, kernel=tm_k)))
    return out.astype(z_dt) if out.dtype != z_dt else out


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
        num_mask: Array | None = None,
    ) -> tuple[Array, Array]:
        tm_k = split_triangle_kernels(kernel)[0]
        m = msa_row_update(m, z, token_mask, self.pair_weighted_averaging, self.msa_transition, kernel=tm_k)
        z = self.outer_product_mean(m, msa_mask, num_mask=num_mask, add_to=z)
        z = _pair_stack(
            self, self.z_transition, z, token_mask, kernel, pair_plan=pair_plan, prepared_pair=prepared_pair
        )
        return z, m


class MSALayerBlock(PairLayer, Protocol):
    z_transition: Transition

    def __call__(
        self,
        z: Array,
        m: Array,
        token_mask: Array | None,
        msa_mask: Array,
        *,
        kernel: TriangleKernelSpec = ...,
        pair_plan: Any = ...,
        prepared_pair: Any = ...,
        num_mask: Array | None = ...,
    ) -> tuple[Array, Array]: ...


def _prepare_pair_stack(
    layers: Sequence[PairLayer] | Stacked,
    what: str,
    transition_attr: str,
    z: Any,
    kernel: TriangleKernelSpec,
    *,
    remat: bool = False,
) -> tuple[Any, Any, Any, Any] | None:
    if not layers:
        return None
    z_spec = jax.ShapeDtypeStruct(z.shape, jnp.bfloat16 if bf16_pair_carry(z.shape[0], remat=remat) else jnp.float32)
    stacked, static = stack_blocks(layers, what)
    assert isinstance(stacked, eqx.Module)
    sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
    plan = _plan_pair_layer(sample, getattr(sample, transition_attr), z_spec, kernel)
    prepared = None
    if plan is not None:
        prepared = _prepare_pair_layer(stacked, getattr(stacked, transition_attr), plan)
    else:
        attrs = ["tri_mul_out", "tri_mul_in"]
        if getattr(sample, "tri_att_start", None) is not None:
            attrs.extend(("tri_att_start", "tri_att_end"))
        attrs.append(transition_attr)
        stacked = cast_stacked_bf16(stacked, *attrs)
    return stacked, static, plan, prepared


class MSAModule(eqx.Module):
    s_proj: Linear
    msa_proj: Linear
    layers: Sequence[MSALayerBlock] | Stacked

    def __init__(self, token_z: int, s_input_dim: int, cfg: MSAConfig, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 2 + cfg.msa_blocks)
        self.s_proj = linear(s_input_dim, cfg.msa_s, keys[0])
        self.msa_proj = linear(NUM_TOKENS + 2, cfg.msa_s, keys[1])
        self.layers = [MSALayer(cfg.msa_s, token_z, cfg, key=k) for k in keys[2:]]

    def prepare_pair(
        self, z: Any, kernel: TriangleKernelSpec = "auto", *, remat: bool = False
    ) -> tuple[Any, Any, Any, Any] | None:
        """Pre-stack and optionally FP8-quantize MSA pair weights once outside a recycle loop."""
        return _prepare_pair_stack(self.layers, "MSA", "z_transition", z, kernel, remat=remat)

    def __call__(
        self,
        z: Array,
        emb: Array,
        feats: Feats,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        padded: bool = True,
        num_mask: Array | None = None,
        prepared_stack: tuple[Any, Any, Any, Any] | None = None,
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
        z_dtype = jnp.bfloat16 if bf16_pair_carry(z.shape[0], remat=remat) else jnp.float32
        z, m = z.astype(z_dtype), m.astype(jnp.float32)
        token_mask = None
        if padded:
            token_mask = feats["token_pad_mask"].astype(jnp.float32)
            token_mask = token_mask[:, None] * token_mask[None, :]
        msa_mask = feats["msa_mask"].astype(jnp.float32)

        if not self.layers:
            return z
        if num_mask is None:
            num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask, msa_mask), 1)
        if prepared_stack is None:
            prepared_stack = self.prepare_pair(z, kernel, remat=remat)
        assert prepared_stack is not None
        stacked, static, plan, prepared = prepared_stack
        return scan_steps(
            lambda carry, xs: eqx.combine(xs[0], static)(
                *carry, token_mask, msa_mask, kernel=kernel, pair_plan=plan, prepared_pair=xs[1], num_mask=num_mask
            ),
            (z, m),
            (stacked, prepared),
            remat=remat,
        )[0]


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
        z = _pair_stack(self, self.transition_z, z, pair_mask, kernel, pair_plan=pair_plan, prepared_pair=prepared_pair)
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

    def prepare_pair(
        self, z: Any, kernel: TriangleKernelSpec = "auto", *, remat: bool = False
    ) -> tuple[Any, Any, Any, Any] | None:
        """Pre-stack and optionally FP8-quantize pair weights once outside a recycle or sample loop."""
        return _prepare_pair_stack(self.layers, "Pairformer", "transition_z", z, kernel, remat=remat)

    def __call__(
        self,
        s: Array,
        z: Array,
        mask: Array,
        pair_mask: Array | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        prepared_stack: tuple[Any, Any, Any, Any] | None = None,
    ) -> tuple[Array, Array]:
        if not self.layers:
            return s, z
        z_dtype = jnp.bfloat16 if bf16_pair_carry(z.shape[0], remat=remat) else jnp.float32
        z_carry = z.astype(z_dtype)
        if prepared_stack is None:
            prepared_stack = self.prepare_pair(z_carry, kernel, remat=remat)
        assert prepared_stack is not None
        stacked, static, plan, prepared = prepared_stack
        s_carry = s.astype(jnp.float32) if static.attention is not None else s
        n_blocks = len(self.layers)
        return scan_steps(
            lambda carry, xs: eqx.combine(xs[0], static)(
                *carry, mask, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=xs[1]
            ),
            (s_carry, z_carry),
            (stacked, prepared),
            remat=remat,
            n_steps=n_blocks,
            on_step=(lambda idx, out_: emit_trunk_block(idx, n_blocks, out_)) if active_recycle() is not None else None,
        )


class DistogramModule(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    distogram: Linear

    def __init__(self, token_z: int, num_bins: int, *, key: PRNGKeyArray) -> None:
        self.distogram = linear(token_z, num_bins, key, bias=True)

    def __call__(self, z: Array) -> Array:
        with autocast(None):
            z32 = z.astype(jnp.float32)
            return self.distogram(z32 + jnp.swapaxes(z32, 0, 1))
