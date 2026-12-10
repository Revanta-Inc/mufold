from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from mufold.models.bioemu2.config import BioEmu2Config
from mufold.models.bioemu2.model.layers import FourierEmbedding, FusedRelativePositionEncoder, Transition
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernel, cuda_dt, cuda_dt_op, cuda_infer
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, bf16_pair_carry, compute_dtype, env_threshold
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, initial_carry, recycle
from mufold.nn.scan import Stacked, cast_stacked_bf16, scan_blocks, stack_blocks
from mufold.nn.triangle import TriangleMultiplication

RECOMPUTE_Z_INIT_ABOVE: int = 4096


def _plan_mixer(sample: "PairMixerLayer | PairMixerMSALayer", z: Array, kernel: TriangleKernel) -> Any:
    if compute_dtype() != jnp.bfloat16:
        return None
    infer = cuda_infer(kernel)
    if infer is None:
        return None
    # Keep BioEmu-2's PairMixer SwiGLU in BF16 (PackedTransition): real pair activations have
    # >1,000x channel outliers across 48 layers x 4 recycles that degrade under low-precision SwiGLU.
    return infer.plan_pair_block(z, eps_tm=sample.tri_mul_out.norm_in.eps)


def _tm_weights(tm: TriangleMultiplication, infer: Any) -> Any:
    return infer.TriMulWeights(
        wg_in=tm.g_in.weight,
        wp_in=tm.p_in.weight,
        wo=tm.p_out.weight,
        wg_out=tm.g_out.weight,
        nw_in=tm.norm_in.weight,
        nb_in=tm.norm_in.bias,
        nw_out=tm.norm_out.weight,
        nb_out=tm.norm_out.bias,
    )


def _prepare_mixer(layer: "PairMixerLayer | PairMixerMSALayer", plan: Any, infer: Any) -> Any:
    return plan.prepare(
        tri_mul_out=_tm_weights(layer.tri_mul_out, infer),
        tri_mul_in=_tm_weights(layer.tri_mul_in, infer),
    )


class ContactConditioning(eqx.Module):
    fourier_embedding: FourierEmbedding
    encoder: Linear
    encoding_unspecified: Array
    encoding_unselected: Array

    def __init__(self, token_z: int, *, key: Array) -> None:
        keys = jax.random.split(key, 2)
        self.fourier_embedding = FourierEmbedding(token_z, key=keys[0])
        self.encoder = Linear(token_z + 4, token_z, key=keys[1])
        self.encoding_unspecified = jnp.zeros(token_z)
        self.encoding_unselected = jnp.zeros(token_z)

    def row_slice(self, feats: dict[str, Array], start: Array | int, size: int) -> Array:
        cc = jax.lax.dynamic_slice_in_dim(feats["contact_conditioning"], start, size, axis=0).astype(jnp.float32)
        threshold = (jax.lax.dynamic_slice_in_dim(feats["contact_threshold"], start, size, axis=0) - 4) / 16
        encoded = self.encoder(
            jnp.concatenate([cc[..., 2:], threshold[..., None], self.fourier_embedding(threshold)], -1)
        )
        encoded = (
            encoded * (1 - cc[..., :2].sum(-1, keepdims=True))
            + self.encoding_unspecified * cc[..., :1]
            + self.encoding_unselected * cc[..., 1:2]
        )
        mask = feats["token_pad_mask"]
        mask_i = jax.lax.dynamic_slice_in_dim(mask, start, size, axis=0)
        return jnp.where((mask_i[:, None] & mask[None, :])[..., None], encoded, 0)

    def __call__(self, feats: dict[str, Array], *, row_chunk: int | None = None) -> Array:
        n = int(feats["contact_conditioning"].shape[0])
        c_z = self.encoder.out_features
        if row_chunk is None:
            per_row = n * (2 * c_z + 4) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return self.row_slice(feats, 0, n)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(lambda i0: self.row_slice(feats, i0, row_chunk), prevent_cse=False)
        out = jax.lax.map(body, starts).reshape(full, n, c_z)
        if full != n:
            out = jnp.concatenate((out, self.row_slice(feats, full, n - full)), axis=0)
        return out


class MethodConditioning(eqx.Module):
    embedding: Embedding
    pair_embedding: Embedding | None

    def __init__(self, token_s: int, token_z: int, *, key: Array, embed_into_pairs: bool) -> None:
        keys = jax.random.split(key, 2)
        self.embedding = Embedding(17, token_s, key=keys[0])
        self.pair_embedding = Embedding(17, token_z, key=keys[1]) if embed_into_pairs else None

    @staticmethod
    def pair_row_slice(z_1d: Array, mask: Array, start: Array | int, size: int) -> Array:
        z_i = jax.lax.dynamic_slice_in_dim(z_1d, start, size, axis=0)
        mask_i = jax.lax.dynamic_slice_in_dim(mask, start, size, axis=0)
        return jnp.where((mask_i[:, None] & mask[None, :])[..., None], z_i[:, None] + z_1d[None, :], 0)

    def __call__(self, feats: dict[str, Array], *, row_chunk: int | None = None) -> tuple[Array, Array | None]:
        mask = feats["token_pad_mask"]
        s = jnp.where(mask[:, None], self.embedding(feats["method_feature"]), 0)
        if self.pair_embedding is None:
            return s, None
        z = self.pair_embedding(feats["method_feature"])
        n, c_z = int(z.shape[0]), int(z.shape[-1])
        if row_chunk is None:
            per_row = n * c_z * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return s, self.pair_row_slice(z, mask, 0, n)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(lambda i0: self.pair_row_slice(z, mask, i0, row_chunk), prevent_cse=False)
        out = jax.lax.map(body, starts).reshape(full, n, c_z)
        if full != n:
            out = jnp.concatenate((out, self.pair_row_slice(z, mask, full, n - full)), axis=0)
        return s, out


class OuterProductMeanVanilla(eqx.Module):
    norm: LayerNorm
    proj_ab: Linear
    proj_o: Linear

    def __init__(self, c_in: int, c_hidden: int, c_out: int, *, key: Array) -> None:
        keys = jax.random.split(key, 2)
        self.norm = LayerNorm(c_in)
        self.proj_ab = Linear(c_in, 2 * c_hidden, key=keys[0], use_bias=False)
        self.proj_o = Linear(c_hidden * c_hidden, c_out, key=keys[1])

    def __call__(
        self,
        m: Array,
        mask: Array,
        *,
        z_acc: Array | None = None,
        row_chunk: int | None = None,
    ) -> Array:
        m_norm = self.norm(m)
        ab_dtype = compute_dtype() or jnp.result_type(m_norm.dtype, self.proj_ab.weight.dtype)
        if self.proj_ab.precision is None and m_norm.dtype != ab_dtype:
            m_norm = m_norm.astype(ab_dtype)
        projected = jnp.where(mask[..., None], self.proj_ab(m_norm), 0)
        a, b = jnp.split(projected, 2, axis=-1)
        # Normalize by the number of valid rows, including rows where this residue is absent.
        denom = jnp.maximum(mask.any(-1).sum(), 1)
        n, c_h = a.shape[1], a.shape[2]
        opm_fn = (
            cuda_dt_op(
                "supports_outer_product_mean",
                "outer_product_mean",
                fallback_flag="has_opm_outer_bf16",
                fallback_op="opm_outer_bf16",
            )
            if (
                c_h == 32
                and a.dtype == jnp.bfloat16
                and b.dtype == jnp.bfloat16
                and self.proj_o.precision is None
                and jax.config.jax_default_matmul_precision is None
            )
            else None
        )

        def outer_slab(a_i: Array) -> Array:
            if opm_fn is not None:
                num_i = jnp.broadcast_to(denom.astype(jnp.float32), (a_i.shape[1], n))
                return self.proj_o(opm_fn(a_i, b, num_i))
            outer = jnp.einsum("sic,sjd->ijcd", a_i.astype(jnp.float32), b.astype(jnp.float32))
            outer = outer.reshape(*outer.shape[:2], -1) / denom
            return self.proj_o(outer.astype(m.dtype))

        elem_bytes = 2 if opm_fn is not None else 4
        if row_chunk is None:
            per_row = n * c_h * c_h * elem_bytes
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if z_acc is not None:
            if n <= row_chunk:
                return z_acc + outer_slab(a).astype(z_acc.dtype)
            full = (n // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

            def step(z_c: Array, i0: Array) -> tuple[Array, None]:
                z_sl = jax.lax.dynamic_slice_in_dim(z_c, i0, row_chunk, axis=0)
                opm_sl = outer_slab(jax.lax.dynamic_slice_in_dim(a, i0, row_chunk, axis=1)).astype(z_c.dtype)
                return jax.lax.dynamic_update_slice_in_dim(z_c, z_sl + opm_sl, i0, axis=0), None

            z_out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z_acc, starts)
            if full != n:
                z_tail = jax.lax.dynamic_slice_in_dim(z_out, full, n - full, axis=0)
                opm_tail = outer_slab(a[:, full:, :]).astype(z_out.dtype)
                z_out = jax.lax.dynamic_update_slice_in_dim(z_out, z_tail + opm_tail, full, axis=0)
            return z_out
        if n <= row_chunk:
            return outer_slab(a)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: outer_slab(jax.lax.dynamic_slice_in_dim(a, i0, row_chunk, axis=1)),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, -1)
        if full != n:
            out = jnp.concatenate((out, outer_slab(a[:, full:, :])), axis=0)
        return out


class PairWeightedAveraging(eqx.Module):
    norm_m: LayerNorm
    norm_z: LayerNorm
    proj_m: Linear
    proj_g: Linear
    proj_z: Linear
    proj_o: Linear
    c_h: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)

    def __init__(self, c_m: int, c_z: int, c_h: int = 32, num_heads: int = 8, *, key: Array) -> None:
        keys = jax.random.split(key, 4)
        self.norm_m, self.norm_z = LayerNorm(c_m), LayerNorm(c_z)
        self.proj_m = Linear(c_m, c_h * num_heads, key=keys[0], use_bias=False)
        self.proj_g = Linear(c_m, c_h * num_heads, key=keys[1], use_bias=False)
        self.proj_z = Linear(c_z, num_heads, key=keys[2], use_bias=False)
        self.proj_o = Linear(c_h * num_heads, c_m, key=keys[3], use_bias=False)
        self.c_h, self.num_heads = c_h, num_heads

    def __call__(self, m: Array, z: Array, mask: Array) -> Array:
        if (
            z.ndim == 3
            and z.shape[0] == z.shape[1]
            and self.norm_z.weight is not None
            and self.proj_z.bias is None
            and self.proj_z.precision is None
            and jax.config.jax_default_matmul_precision is None
            and (dt := cuda_dt()) is not None
            and dt.has_pair_bias_ln(z.dtype, jnp.float32, int(z.shape[-1]), self.num_heads)
        ):
            bias_h = dt.pair_bias_ln(
                z, self.norm_z.weight, self.norm_z.bias, self.proj_z.weight, eps=self.norm_z.eps, out_dtype=jnp.float32
            )
            weights_h = jax.nn.softmax(jnp.where(mask[None], bias_h, -1e6), axis=-1)
        else:
            bias = self.proj_z(self.norm_z(z)).astype(jnp.float32)
            weights_h = jnp.moveaxis(jax.nn.softmax(jnp.where(mask[..., None], bias, -1e6), axis=1), -1, 0)

        v_dtype = compute_dtype() or jnp.result_type(m.dtype, self.proj_m.weight.dtype)
        pwa_fn = (
            cuda_dt_op(
                "supports_msa_pair_weighted_averaging",
                "msa_pair_weighted_averaging",
                fallback_flag="has_msa_pwa_bf16",
                fallback_op="msa_pwa_bf16",
            )
            if (
                self.c_h == 32
                and v_dtype == jnp.bfloat16
                and self.proj_m.bias is None
                and self.proj_g.bias is None
                and self.proj_m.precision is None
                and self.proj_g.precision is None
                and jax.config.jax_default_matmul_precision is None
            )
            else None
        )
        w_mg = (
            jnp.concatenate([self.proj_m.weight, self.proj_g.weight], axis=0).astype(jnp.bfloat16)
            if pwa_fn is not None
            else None
        )
        weights_bf16 = weights_h.astype(jnp.bfloat16) if pwa_fn is not None else None
        weights_ijh = jnp.moveaxis(weights_h, 0, -1) if pwa_fn is None else None

        def apply_slab(m_s: Array) -> Array:
            m_norm = self.norm_m(m_s)
            if pwa_fn is not None and w_mg is not None and weights_bf16 is not None:
                vg = (m_norm.astype(jnp.bfloat16) @ w_mg.T).reshape(*m_norm.shape[:2], 2, self.num_heads, self.c_h)
                return self.proj_o(pwa_fn(vg, weights_bf16, None))
            assert weights_ijh is not None
            v = self.proj_m(m_norm).reshape(*m_norm.shape[:2], self.num_heads, self.c_h)
            out = jnp.einsum("ijh,sjhd->sihd", weights_ijh, v).reshape(*m_norm.shape[:2], -1)
            return self.proj_o(jax.nn.sigmoid(self.proj_g(m_norm)) * out)

        n_seq, n_tok = m.shape[:2]
        per_seq = n_tok * (3 * self.num_heads * self.c_h) * max(m.dtype.itemsize, 4)
        raw = max(1, (64 << 20) // max(1, per_seq))
        s_chunk = min(n_seq, 1 << (raw.bit_length() - 1))
        if n_seq <= s_chunk:
            return apply_slab(m)
        full = (n_seq // s_chunk) * s_chunk
        starts = jnp.arange(0, full, s_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda s0: apply_slab(jax.lax.dynamic_slice_in_dim(m, s0, s_chunk, axis=0)),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n_tok, -1)
        if full != n_seq:
            out = jnp.concatenate((out, apply_slab(m[full:])), axis=0)
        return out


class PairMixerLayer(eqx.Module):
    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    transition_z: Transition

    def __init__(self, token_z: int, *, key: Array) -> None:
        keys = jax.random.split(key, 3)
        self.tri_mul_out = TriangleMultiplication(token_z, outgoing=True, key=keys[0])
        self.tri_mul_in = TriangleMultiplication(token_z, outgoing=False, key=keys[1])
        self.transition_z = Transition(token_z, 4 * token_z, key=keys[2])

    def __call__(
        self,
        z: Array,
        mask: Array,
        *,
        kernel: TriangleKernel = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> Array:
        if pair_plan is not None and prepared_pair is not None:
            return pair_plan.apply(
                z, mask, prepared_pair, fallback_swiglu=lambda x: self.transition_z(x, kernel=kernel, residual=True)
            )
        if (plan := _plan_mixer(self, z, kernel)) is not None:
            infer = cuda_infer(kernel)
            assert infer is not None
            return plan.apply(
                z,
                mask,
                _prepare_mixer(self, plan, infer),
                fallback_swiglu=lambda x: self.transition_z(x, kernel=kernel, residual=True),
            )
        z = z + self.tri_mul_out(z, mask, kernel=kernel)
        z = z + self.tri_mul_in(z, mask, kernel=kernel)
        return self.transition_z(z, kernel=kernel, residual=True)


class PairMixerModule(eqx.Module):
    layers: list[PairMixerLayer] | Stacked

    def __init__(self, token_z: int, num_blocks: int, *, key: Array) -> None:
        self.layers = [PairMixerLayer(token_z, key=k) for k in jax.random.split(key, num_blocks)]

    def prepare_weights(self, z: Array, kernel: TriangleKernel) -> tuple[Any, Any, Any, Any] | None:
        if not self.layers:
            return None
        stacked, static = stack_blocks(self.layers, "PairMixer")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        plan = _plan_mixer(sample, z, kernel)
        if plan is None:
            return None
        infer = cuda_infer(kernel)
        assert infer is not None
        return stacked, static, plan, _prepare_mixer(stacked, plan, infer)

    def __call__(
        self,
        z: Array,
        mask: Array,
        *,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
        prepared: tuple[Any, Any, Any, Any] | None = None,
    ) -> Array:
        if not self.layers:
            return z
        if prepared is None:
            prepared = self.prepare_weights(z, kernel)
        if prepared is None:
            stacked, static = stack_blocks(self.layers, "PairMixer")

            def apply(layer: PairMixerLayer, z: Array) -> Array:
                return layer(z, mask, kernel=kernel)

            return scan_blocks(
                Stacked(cast_stacked_bf16(stacked), static), z, eqx.filter_checkpoint(apply) if remat else apply
            )
        stacked, static, plan, q_stacked = prepared

        def step(carry: Array, xs: tuple[PairMixerLayer, Any]) -> tuple[Array, None]:
            params, q_params = xs
            return eqx.combine(params, static)(carry, mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params), None

        out, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, z, (stacked, q_stacked))
        return out


class PairMixerMSALayer(eqx.Module):
    msa_transition: Transition
    pair_weighted_averaging: PairWeightedAveraging
    tri_mul_out: TriangleMultiplication
    tri_mul_in: TriangleMultiplication
    z_transition: Transition
    outer_product_mean: OuterProductMeanVanilla

    def __init__(self, msa_s: int, token_z: int, *, key: Array) -> None:
        keys = jax.random.split(key, 6)
        self.msa_transition = Transition(msa_s, msa_s * 4, key=keys[0])
        self.pair_weighted_averaging = PairWeightedAveraging(msa_s, token_z, key=keys[1])
        self.tri_mul_out = TriangleMultiplication(token_z, outgoing=True, key=keys[2])
        self.tri_mul_in = TriangleMultiplication(token_z, outgoing=False, key=keys[3])
        self.z_transition = Transition(token_z, token_z * 4, key=keys[4])
        self.outer_product_mean = OuterProductMeanVanilla(msa_s, 32, token_z, key=keys[5])

    def __call__(
        self,
        z: Array,
        m: Array,
        mask: Array,
        msa_mask: Array,
        *,
        kernel: TriangleKernel,
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> tuple[Array, Array]:
        m = self.msa_transition(m, kernel=kernel, residual=True, update=self.pair_weighted_averaging(m, z, mask))
        if z.dtype == jnp.bfloat16 and z.shape[0] > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
            z = self.outer_product_mean(m, msa_mask, z_acc=z)
        else:
            z = z + self.outer_product_mean(m, msa_mask)
        if pair_plan is not None and prepared_pair is not None:
            return pair_plan.apply(
                z, mask, prepared_pair, fallback_swiglu=lambda x: self.z_transition(x, kernel=kernel, residual=True)
            ), m
        if (plan := _plan_mixer(self, z, kernel)) is not None:
            infer = cuda_infer(kernel)
            assert infer is not None
            return (
                plan.apply(
                    z,
                    mask,
                    _prepare_mixer(self, plan, infer),
                    fallback_swiglu=lambda x: self.z_transition(x, kernel=kernel, residual=True),
                ),
                m,
            )
        z = z + self.tri_mul_out(z, mask, kernel=kernel)
        z = z + self.tri_mul_in(z, mask, kernel=kernel)
        return self.z_transition(z, kernel=kernel, residual=True), m


class PairMixerMSAModule(eqx.Module):
    s_proj: Linear
    msa_proj: Linear
    layers: list[PairMixerMSALayer] | Stacked
    use_paired_feature: bool = eqx.field(static=True)

    def __init__(self, cfg: BioEmu2Config, *, key: Array) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.s_proj = Linear(cfg.s_input_dim, cfg.msa_s, key=k1, use_bias=False)
        self.msa_proj = Linear(cfg.num_msa_tokens + 2 + int(cfg.use_paired_feature), cfg.msa_s, key=k2, use_bias=False)
        self.layers = [PairMixerMSALayer(cfg.msa_s, cfg.token_z, key=k) for k in jax.random.split(k3, cfg.msa_blocks)]
        self.use_paired_feature = cfg.use_paired_feature

    def prepare_weights(self, z: Array, kernel: TriangleKernel) -> tuple[Any, Any, Any, Any] | None:
        if not self.layers:
            return None
        stacked, static = stack_blocks(self.layers, "PairMixerMSA")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        plan = _plan_mixer(sample, z, kernel)
        if plan is None:
            return None
        infer = cuda_infer(kernel)
        assert infer is not None
        return stacked, static, plan, _prepare_mixer(stacked, plan, infer)

    def __call__(
        self,
        z: Array,
        emb: Array,
        feats: dict[str, Array],
        *,
        kernel: TriangleKernel,
        remat: bool,
        prepared: tuple[Any, Any, Any, Any] | None = None,
    ) -> Array:
        parts = [feats["msa"], feats["has_deletion"][..., None], feats["deletion_value"][..., None]]
        if self.use_paired_feature:
            parts.append(feats["msa_paired"][..., None])
        m = self.msa_proj(jnp.concatenate(parts, -1)) + self.s_proj(emb)[None, :]
        mask = feats["token_pad_mask"]
        pair_mask = mask[:, None] & mask[None, :]
        if not self.layers:
            return z
        if prepared is None:
            prepared = self.prepare_weights(z, kernel)
        if prepared is None:

            def apply(layer: PairMixerMSALayer, carry: tuple[Array, Array]) -> tuple[Array, Array]:
                return layer(*carry, pair_mask, feats["msa_mask"], kernel=kernel)

            z, _ = scan_blocks(self.layers, (z, m), eqx.filter_checkpoint(apply) if remat else apply)
            return z
        stacked, static, plan, q_stacked = prepared

        def step(carry: tuple[Array, Array], xs: tuple[PairMixerMSALayer, Any]) -> tuple[tuple[Array, Array], None]:
            params, q_params = xs
            layer = eqx.combine(params, static)
            return layer(
                *carry, pair_mask, feats["msa_mask"], kernel=kernel, pair_plan=plan, prepared_pair=q_params
            ), None

        (z, _), _ = jax.lax.scan(jax.checkpoint(step) if remat else step, (z, m), (stacked, q_stacked))
        return z


def _recycle_pair(
    z_init: Array | None,
    z: Array,
    z_norm: LayerNorm,
    z_recycle: Linear,
    *,
    z_dtype: Any = None,
    init_pair_slab: Callable[[Array | int, int], Array] | None = None,
    row_chunk: int | None = None,
) -> Array:
    """Compute ``z_init + z_recycle(z_norm(z))`` row-chunked (in-place over bf16/recomputed z)."""
    if z_init is None and init_pair_slab is None:
        raise ValueError("either z_init or init_pair_slab must be provided")
    n, _, c_z = z.shape

    def slab(z_src: Array, i0: Array | int, size: int) -> Array:
        if init_pair_slab is not None:
            zi = init_pair_slab(i0, size)
        else:
            assert z_init is not None
            zi = jax.lax.dynamic_slice_in_dim(z_init, i0, size, axis=0)
        zs = jax.lax.dynamic_slice_in_dim(z_src, i0, size, axis=0)
        upd = z_recycle(z_norm(zs))
        if z_dtype is not None and upd.dtype != z_dtype:
            upd = upd.astype(z_dtype)
        out_sl = zi + upd
        if (z_dtype is not None or init_pair_slab is not None) and out_sl.dtype != z_src.dtype:
            out_sl = out_sl.astype(z_src.dtype)
        return out_sl

    if row_chunk is None:
        if (
            init_pair_slab is None
            and not bf16_pair_carry(n)
            and n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)
        ):
            assert z_init is not None
            upd = z_recycle(z_norm(z))
            if z_dtype is not None and upd.dtype != z_dtype:
                upd = upd.astype(z_dtype)
            return z_init + upd
        if init_pair_slab is not None:
            per_row = n * (3 * c_z) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
        else:
            per_row = n * c_z * max(z.dtype.itemsize, 2)
            raw = max(1, (512 << 20) // max(1, per_row))
        row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
    if n <= row_chunk:
        return slab(z, 0, n)
    full = (n // row_chunk) * row_chunk
    starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
    if z.dtype == jnp.bfloat16 or init_pair_slab is not None:

        def step(z_c: Array, i0: Array) -> tuple[Array, None]:
            return jax.lax.dynamic_update_slice_in_dim(z_c, slab(z_c, i0, row_chunk), i0, axis=0), None

        out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z, starts)
        if full != n:
            out = jax.lax.dynamic_update_slice_in_dim(out, slab(out, full, n - full), full, axis=0)
        return out
    body = jax.checkpoint(lambda i0: slab(z, i0, row_chunk), prevent_cse=False)
    out = jax.lax.map(body, starts).reshape(full, n, c_z)
    if full != n:
        out = jnp.concatenate((out, slab(z, full, n - full)), axis=0)
    return out


class PairMixerSequenceEmbedder(eqx.Module):
    s_init: Linear
    z_init_1: Linear
    z_init_2: Linear
    token_bonds: Linear
    rel_pos: FusedRelativePositionEncoder
    contact_conditioning: ContactConditioning | None
    method_conditioning: MethodConditioning | None
    msa_module: PairMixerMSAModule
    pairmixer_module: PairMixerModule
    s_recycle: Linear
    z_recycle: Linear
    s_norm: LayerNorm
    z_norm: LayerNorm
    uncond_transition: Transition | None

    def __init__(self, cfg: BioEmu2Config, *, key: Array) -> None:
        keys = iter(jax.random.split(key, 12))
        self.s_init = Linear(cfg.s_input_dim, cfg.token_s, key=next(keys), use_bias=False)
        self.z_init_1 = Linear(cfg.s_input_dim, cfg.token_z, key=next(keys), use_bias=False)
        self.z_init_2 = Linear(cfg.s_input_dim, cfg.token_z, key=next(keys), use_bias=False)
        self.token_bonds = Linear(1, cfg.token_z, key=next(keys), use_bias=False)
        self.rel_pos = FusedRelativePositionEncoder(cfg.token_z, key=next(keys), r_max=cfg.r_max, s_max=cfg.s_max)
        self.contact_conditioning = (
            ContactConditioning(cfg.token_z, key=next(keys)) if cfg.use_contact_conditioning else None
        )
        self.method_conditioning = (
            MethodConditioning(cfg.token_s, cfg.token_z, key=next(keys), embed_into_pairs=cfg.embed_method_into_pairs)
            if cfg.use_method_conditioning
            else None
        )
        self.msa_module = PairMixerMSAModule(cfg, key=next(keys))
        self.pairmixer_module = PairMixerModule(cfg.token_z, cfg.num_blocks, key=next(keys))
        self.s_recycle = Linear(cfg.token_s, cfg.token_s, key=next(keys), use_bias=False)
        self.z_recycle = Linear(cfg.token_z, cfg.token_z, key=next(keys), use_bias=False)
        self.s_norm, self.z_norm = LayerNorm(cfg.token_s), LayerNorm(cfg.token_z)
        self.uncond_transition = (
            Transition(cfg.token_z, cfg.token_z * 4, key=next(keys)) if cfg.use_unconditional_branch else None
        )

    def embed_inputs(
        self,
        s_inputs: Array,
        feats: dict[str, Array],
        *,
        fp32_residuals: bool = False,
    ) -> EmbeddedInputs:
        s_init = self.s_init(s_inputs)
        z_init = self.z_init_1(s_inputs)[:, None] + self.z_init_2(s_inputs)[None, :]
        if self.method_conditioning is not None:
            sm, zm = self.method_conditioning(feats)
            s_init = s_init + sm
            z_init = z_init if zm is None else z_init + zm
        z_init = z_init + self.rel_pos(feats) + self.token_bonds(feats["token_bonds"])
        if self.contact_conditioning is not None:
            z_init = z_init + self.contact_conditioning(feats)
        if fp32_residuals:
            s_init, z_init = s_init.astype(jnp.float32), z_init.astype(jnp.float32)
        return EmbeddedInputs(s_inputs=s_inputs, s_init=s_init, z_init=z_init)

    def __call__(
        self,
        s_inputs: Array,
        feats: dict[str, Array],
        *,
        recycling_steps: int = 0,
        stop_recycling_gradient: bool = True,
        initial_state: RecyclingState | None = None,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
        unconditional: bool = False,
        fp32_residuals: bool = False,
        embedded: EmbeddedInputs | None = None,
    ) -> RecyclingState:
        mask = feats["token_pad_mask"]
        n = int(mask.shape[0])
        z_dtype = jnp.float32 if fp32_residuals else (jnp.bfloat16 if bf16_pair_carry(n) else None)
        slab_fn: Callable[[Array | int, int], Array] | None = None
        z_init: Array | None = None
        if embedded is not None:
            assert embedded.s_init is not None
            assert embedded.z_init is not None
            s_init, z_init = embedded.s_init, embedded.z_init
            if fp32_residuals:
                s_init, z_init = s_init.astype(jnp.float32), z_init.astype(jnp.float32)
            s_inputs = embedded.s_inputs
            c_z = int(z_init.shape[-1])
        else:
            s_init = self.s_init(s_inputs)
            z1 = self.z_init_1(s_inputs)
            z2 = self.z_init_2(s_inputs)
            method_z_1d: Array | None = None
            if self.method_conditioning is not None:
                sm = jnp.where(mask[:, None], self.method_conditioning.embedding(feats["method_feature"]), 0)
                s_init = s_init + sm
                if self.method_conditioning.pair_embedding is not None:
                    method_z_1d = self.method_conditioning.pair_embedding(feats["method_feature"])
            c_z = int(z1.shape[-1])

            def init_pair_slab(i0: Array | int, size: int) -> Array:
                z1_sl = jax.lax.dynamic_slice_in_dim(z1, i0, size, axis=0)
                z_sl = z1_sl[:, None] + z2[None, :]
                if method_z_1d is not None:
                    z_sl = z_sl + MethodConditioning.pair_row_slice(method_z_1d, mask, i0, size)
                tb_sl = jax.lax.dynamic_slice_in_dim(feats["token_bonds"], i0, size, axis=0)
                z_sl = z_sl + self.rel_pos.row_slice(feats, i0, size) + self.token_bonds(tb_sl)
                if self.contact_conditioning is not None:
                    z_sl = z_sl + self.contact_conditioning.row_slice(feats, i0, size)
                return z_sl.astype(z_dtype) if z_dtype is not None else z_sl

            recompute_z_init = (
                not unconditional
                and not fp32_residuals
                and n > env_threshold("MUFOLD_RECOMPUTE_Z_INIT_ABOVE", RECOMPUTE_Z_INIT_ABOVE)
            )
            if recompute_z_init:
                slab_fn = init_pair_slab
            elif n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                z_init = init_pair_slab(0, n)
            else:
                per_row = n * (3 * c_z) * 4
                raw = max(1, (64 << 20) // max(1, per_row))
                row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
                if n <= row_chunk:
                    z_init = init_pair_slab(0, n)
                else:
                    full = (n // row_chunk) * row_chunk
                    starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
                    body = jax.checkpoint(lambda i0: init_pair_slab(i0, row_chunk), prevent_cse=False)
                    z_init = jax.lax.map(body, starts).reshape(full, n, c_z)
                    if full != n:
                        z_init = jnp.concatenate((z_init, init_pair_slab(full, n - full)), axis=0)
            if fp32_residuals:
                s_init = s_init.astype(jnp.float32)
        if unconditional:
            if self.uncond_transition is None:
                raise ValueError("this checkpoint has no unconditional trunk")
            assert z_init is not None
            return RecyclingState(s_init, z_init + self.uncond_transition(self.z_norm(z_init)))
        pair_mask = mask[:, None] & mask[None, :]
        if z_dtype is not None:
            carry_z_dtype = z_dtype
        elif z_init is not None:
            carry_z_dtype = z_init.dtype
        else:
            assert slab_fn is not None
            carry_z_dtype = jax.eval_shape(lambda: slab_fn(0, min(n, 1))).dtype
        z_like: Any = jax.ShapeDtypeStruct((n, n, c_z), carry_z_dtype) if z_init is None else z_init
        carry = initial_carry(
            initial_state,
            s_init,
            z_like,
            dtype=jnp.float32 if fp32_residuals else None,
            z_dtype=carry_z_dtype,
        )
        q_msa = self.msa_module.prepare_weights(carry[1], kernel)
        q_mixer = self.pairmixer_module.prepare_weights(carry[1], kernel)

        def step(carry_: tuple[Array, Array], _: None) -> tuple[Array, Array]:
            s, z = carry_
            s = s_init + self.s_recycle(self.s_norm(s))
            z = _recycle_pair(z_init, z, self.z_norm, self.z_recycle, z_dtype=z_dtype, init_pair_slab=slab_fn)
            z = self.msa_module(z, s_inputs, feats, kernel=kernel, remat=remat, prepared=q_msa)
            return s, self.pairmixer_module(z, pair_mask, kernel=kernel, remat=remat, prepared=q_mixer)

        s, z = recycle(
            step,
            carry,
            recycling_steps + 1,
            stop_gradient=stop_recycling_gradient,
        )
        return RecyclingState(s, z)
