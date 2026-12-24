from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.promera.model.trunk import (
    DistogramModule,
    _pair_stack,
    _prepare_pair_stack,
)
from mufold.models.promera.model.trunk import MSAModule as _PromeraMSAModule
from mufold.models.promera2.config import NUM_TOKENS, Dims, MSAConfig, PairformerConfig
from mufold.models.promera2.model.encoders import AtomAttentionEncoder
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernel, TriangleKernelSpec, split_triangle_kernels
from mufold.nn.linear import Linear, linear
from mufold.nn.msa import OuterProductMean, PairWeightedAveraging, msa_row_update
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import bf16_pair_carry
from mufold.nn.scan import Stacked, scan_steps
from mufold.nn.transition import Transition, _fused_swiglu, _swiglu_chunked
from mufold.nn.triangle import TriangleMultiplication
from mufold.progress import active_recycle, emit_trunk_block

__all__ = [
    "DistogramModule",
    "InputEmbedder",
    "MSALayer",
    "MSAModule",
    "PackedFc12Transition",
    "PairformerLayer",
    "PairformerModule",
]

type Feats = dict[str, Array]


class PackedFc12Transition(eqx.Module):
    """SwiGLU transition whose checkpoint stores the two branches packed in ``fc12.weight``."""

    norm: LayerNorm
    fc12: Linear
    fc3: Linear

    def __init__(self, dim: int, hidden: int, *, key: PRNGKeyArray) -> None:
        k12, k3 = jax.random.split(key, 2)
        self.norm = LayerNorm(dim)
        self.fc12 = linear(dim, 2 * hidden, k12)
        self.fc3 = linear(hidden, dim, k3, init="final")

    def __call__(
        self,
        x: Float[Array, "... d"],
        *,
        kernel: TriangleKernel = "xla",
        residual: bool = False,
        update: Float[Array, "... d"] | None = None,
        chunk_size: int | None = None,
    ) -> Float[Array, "... d"]:
        w12 = self.fc12.weight
        if kernel != "xla" and self.fc12.precision is None:
            fused = _fused_swiglu(x, self.norm, w12, self.fc3, kernel=kernel, residual=residual, update=update)
            if fused is not None:
                return fused
        if update is not None:
            x = x + update
        return _swiglu_chunked(x, self.norm, w12, self.fc3, chunk_size, residual=residual)


class InputEmbedder(eqx.Module):
    atom_attention_encoder: AtomAttentionEncoder
    anti_epitope_embedding: Embedding

    def __init__(self, dims: Dims, *, key: PRNGKeyArray) -> None:
        k_atom, k_anti = jax.random.split(key, 2)
        self.atom_attention_encoder = AtomAttentionEncoder(
            dims.atom_s,
            dims.atom_z,
            dims.token_s,
            dims.token_z,
            dims.atoms_per_window_queries,
            dims.atoms_per_window_keys,
            dims.atom_feature_dim,
            atom_encoder_depth=0,
            atom_encoder_heads=4,
            key=k_atom,
        )
        self.anti_epitope_embedding = Embedding(2, dims.token_s, key=k_anti)

    def __call__(self, feats: Feats) -> Float[Array, "n s_in"]:
        encoder = self.atom_attention_encoder
        a, _ = encoder(feats, encoder.context(feats))
        a = jnp.where(feats["is_std"][:, None].astype(bool), 0.0, a[0])
        anti = (
            feats["is_anti_epitope"].astype(jnp.int32)
            if "is_anti_epitope" in feats
            else jnp.zeros(feats["restype"].shape[0], dtype=jnp.int32)
        )
        a = a + self.anti_epitope_embedding(anti)
        res_type = (
            feats["restype_probabilities"]
            if "restype_probabilities" in feats
            else jax.nn.one_hot(feats["restype"], NUM_TOKENS)
        )
        return jnp.concatenate(
            [
                a,
                res_type,
                feats["profile"],
                feats["deletion_mean"][:, None],
                feats["is_epitope"][:, None].astype(jnp.float32),
            ],
            axis=-1,
        )


class MSALayer(eqx.Module):
    msa_transition: Transition
    pair_weighted_averaging: PairWeightedAveraging
    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    z_transition: Transition
    outer_product_mean: OuterProductMean

    def __init__(self, msa_s: int, token_z: int, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 6)
        self.msa_transition = Transition(msa_s, msa_s * 4, key=keys[0])
        self.pair_weighted_averaging = PairWeightedAveraging(msa_s, token_z, 32, 8, key=keys[1])
        self.tri_mul_out = TriangleMultiplication(token_z, outgoing=True, key=keys[2])
        self.tri_mul_in = TriangleMultiplication(token_z, outgoing=False, key=keys[3])
        self.z_transition = Transition(token_z, token_z * 4, key=keys[4])
        self.outer_product_mean = OuterProductMean(msa_s, 32, token_z, key=keys[5])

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


class MSAModule(_PromeraMSAModule):
    def __init__(self, token_z: int, s_input_dim: int, cfg: MSAConfig, *, key: PRNGKeyArray) -> None:  # type: ignore[override]
        keys = jax.random.split(key, 2 + cfg.msa_blocks)
        self.s_proj = linear(s_input_dim, cfg.msa_s, keys[0])
        self.msa_proj = linear(NUM_TOKENS + 2, cfg.msa_s, keys[1])
        self.layers = [MSALayer(cfg.msa_s, token_z, key=k) for k in keys[2:]]


class PairformerLayer(eqx.Module):
    """Pair-only Pairformer block: triangle multiplications and packed SwiGLU transition."""

    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    transition_z: PackedFc12Transition

    def __init__(self, token_z: int, *, key: PRNGKeyArray) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.tri_mul_out = TriangleMultiplication(token_z, outgoing=True, key=k1)
        self.tri_mul_in = TriangleMultiplication(token_z, outgoing=False, key=k2)
        self.transition_z = PackedFc12Transition(token_z, token_z * 4, key=k3)

    def __call__(
        self,
        z: Array,
        pair_mask: Array | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> Array:
        return _pair_stack(
            self, self.transition_z, z, pair_mask, kernel, pair_plan=pair_plan, prepared_pair=prepared_pair
        )


class PairformerModule(eqx.Module):
    layers: list[PairformerLayer] | Stacked

    def __init__(self, token_z: int, cfg: PairformerConfig | int, *, key: PRNGKeyArray) -> None:
        n_blocks = cfg.num_blocks if isinstance(cfg, PairformerConfig) else int(cfg)
        keys = jax.random.split(key, max(n_blocks, 1))
        self.layers = [PairformerLayer(token_z, key=k) for k in keys[:n_blocks]]

    def prepare_pair(
        self, z: Any, kernel: TriangleKernelSpec = "auto", *, remat: bool = False
    ) -> tuple[Any, Any, Any, Any] | None:
        return _prepare_pair_stack(self.layers, "Pairformer", "transition_z", z, kernel, remat=remat)

    def __call__(
        self,
        z: Array,
        pair_mask: Array | None,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        prepared_stack: tuple[Any, Any, Any, Any] | None = None,
    ) -> Array:
        if not self.layers:
            return z
        z_dtype = jnp.bfloat16 if bf16_pair_carry(z.shape[0], remat=remat) else jnp.float32
        z_carry = z.astype(z_dtype)
        if prepared_stack is None:
            prepared_stack = self.prepare_pair(z_carry, kernel, remat=remat)
        assert prepared_stack is not None
        stacked, static, plan, prepared = prepared_stack
        n_blocks = len(self.layers)
        return scan_steps(
            lambda carry, xs: eqx.combine(xs[0], static)(
                carry, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=xs[1]
            ),
            z_carry,
            (stacked, prepared),
            remat=remat,
            n_steps=n_blocks,
            on_step=(lambda idx, out_: emit_trunk_block(idx, n_blocks, out_)) if active_recycle() is not None else None,
        )
