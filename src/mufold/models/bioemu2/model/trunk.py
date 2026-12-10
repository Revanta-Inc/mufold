from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from mufold.models.bioemu2.config import BioEmu2Config
from mufold.models.bioemu2.model.layers import FourierEmbedding, FusedRelativePositionEncoder, Transition
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernel, cuda_infer
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, initial_carry, recycle
from mufold.nn.scan import Stacked, cast_stacked_bf16, scan_blocks, stack_blocks
from mufold.nn.triangle import TriangleMultiplication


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
        tm.g_in.weight,
        tm.p_in.weight,
        tm.p_out.weight,
        tm.g_out.weight,
        tm.norm_in.weight,
        tm.norm_in.bias,
        tm.norm_out.weight,
        tm.norm_out.bias,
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

    def __call__(self, feats: dict[str, Array]) -> Array:
        cc, threshold = feats["contact_conditioning"], (feats["contact_threshold"] - 4) / 16
        encoded = self.encoder(
            jnp.concatenate([cc[..., 2:], threshold[..., None], self.fourier_embedding(threshold)], -1)
        )
        encoded = (
            encoded * (1 - cc[..., :2].sum(-1, keepdims=True))
            + self.encoding_unspecified * cc[..., :1]
            + self.encoding_unselected * cc[..., 1:2]
        )
        mask = feats["token_pad_mask"]
        return jnp.where((mask[:, None] & mask[None, :])[..., None], encoded, 0)


class MethodConditioning(eqx.Module):
    embedding: Embedding
    pair_embedding: Embedding | None

    def __init__(self, token_s: int, token_z: int, *, key: Array, embed_into_pairs: bool) -> None:
        keys = jax.random.split(key, 2)
        self.embedding = Embedding(17, token_s, key=keys[0])
        self.pair_embedding = Embedding(17, token_z, key=keys[1]) if embed_into_pairs else None

    def __call__(self, feats: dict[str, Array]) -> tuple[Array, Array | None]:
        mask = feats["token_pad_mask"]
        s = jnp.where(mask[:, None], self.embedding(feats["method_feature"]), 0)
        if self.pair_embedding is None:
            return s, None
        z = self.pair_embedding(feats["method_feature"])
        return s, jnp.where((mask[:, None] & mask[None, :])[..., None], z[:, None] + z[None, :], 0)


class OuterProductMeanVanilla(eqx.Module):
    norm: LayerNorm
    proj_ab: Linear
    proj_o: Linear

    def __init__(self, c_in: int, c_hidden: int, c_out: int, *, key: Array) -> None:
        keys = jax.random.split(key, 2)
        self.norm = LayerNorm(c_in)
        self.proj_ab = Linear(c_in, 2 * c_hidden, key=keys[0], use_bias=False)
        self.proj_o = Linear(c_hidden * c_hidden, c_out, key=keys[1])

    def __call__(self, m: Array, mask: Array) -> Array:
        projected = jnp.where(mask[..., None], self.proj_ab(self.norm(m)), 0)
        a, b = jnp.split(projected, 2, axis=-1)
        # Normalize by the number of valid rows, including rows where this residue is absent.
        denom = jnp.maximum(mask.any(-1).sum(), 1)

        def outer_slab(a_i: Array) -> Array:
            outer = jnp.einsum("sic,sjd->ijcd", a_i.astype(jnp.float32), b.astype(jnp.float32))
            outer = outer.reshape(*outer.shape[:2], -1) / denom
            return self.proj_o(outer.astype(m.dtype))

        n, c_h = a.shape[1], a.shape[2]
        per_row = n * c_h * c_h * 4
        raw = max(1, (64 << 20) // max(1, per_row))
        row_chunk = min(n, 1 << (raw.bit_length() - 1))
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
        bias = self.proj_z(self.norm_z(z)).astype(jnp.float32)
        weights = jax.nn.softmax(jnp.where(mask[..., None], bias, -1e6), axis=1)

        def apply_slab(m_s: Array) -> Array:
            m_norm = self.norm_m(m_s)
            v = self.proj_m(m_norm).reshape(*m_norm.shape[:2], self.num_heads, self.c_h)
            out = jnp.einsum("ijh,sjhd->sihd", weights, v).reshape(*m_norm.shape[:2], -1)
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
            return pair_plan.apply(z, mask, prepared_pair, fallback_swiglu=lambda x: x + self.transition_z(x))
        if (plan := _plan_mixer(self, z, kernel)) is not None:
            infer = cuda_infer(kernel)
            assert infer is not None
            return plan.apply(
                z, mask, _prepare_mixer(self, plan, infer), fallback_swiglu=lambda x: x + self.transition_z(x)
            )
        z = z + self.tri_mul_out(z, mask, kernel=kernel)
        z = z + self.tri_mul_in(z, mask, kernel=kernel)
        return self.transition_z(z, kernel=kernel, residual=True)


class PairMixerModule(eqx.Module):
    layers: list[PairMixerLayer] | Stacked

    def __init__(self, token_z: int, num_blocks: int, *, key: Array) -> None:
        self.layers = [PairMixerLayer(token_z, key=k) for k in jax.random.split(key, num_blocks)]

    def __call__(self, z: Array, mask: Array, *, kernel: TriangleKernel = "auto", remat: bool = False) -> Array:
        if not self.layers:
            return z
        stacked, static = stack_blocks(self.layers, "PairMixer")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        plan = _plan_mixer(sample, z, kernel)
        if plan is None:

            def apply(layer: PairMixerLayer, z: Array) -> Array:
                return layer(z, mask, kernel=kernel)

            return scan_blocks(
                Stacked(cast_stacked_bf16(stacked), static), z, eqx.filter_checkpoint(apply) if remat else apply
            )
        infer = cuda_infer(kernel)
        assert infer is not None
        prepared = _prepare_mixer(stacked, plan, infer)

        def step(carry: Array, xs: tuple[PairMixerLayer, Any]) -> tuple[Array, None]:
            params, q_params = xs
            return eqx.combine(params, static)(carry, mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params), None

        out, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, z, (stacked, prepared))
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
        m = m + self.pair_weighted_averaging(m, z, mask)
        m = m + self.msa_transition(m)
        z = z + self.outer_product_mean(m, msa_mask)
        if pair_plan is not None and prepared_pair is not None:
            return pair_plan.apply(z, mask, prepared_pair, fallback_swiglu=lambda x: x + self.z_transition(x)), m
        if (plan := _plan_mixer(self, z, kernel)) is not None:
            infer = cuda_infer(kernel)
            assert infer is not None
            return (
                plan.apply(
                    z, mask, _prepare_mixer(self, plan, infer), fallback_swiglu=lambda x: x + self.z_transition(x)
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

    def __call__(self, z: Array, emb: Array, feats: dict[str, Array], *, kernel: TriangleKernel, remat: bool) -> Array:
        parts = [feats["msa"], feats["has_deletion"][..., None], feats["deletion_value"][..., None]]
        if self.use_paired_feature:
            parts.append(feats["msa_paired"][..., None])
        m = self.msa_proj(jnp.concatenate(parts, -1)) + self.s_proj(emb)[None, :]
        mask = feats["token_pad_mask"]
        pair_mask = mask[:, None] & mask[None, :]
        if not self.layers:
            return z
        stacked, static = stack_blocks(self.layers, "PairMixerMSA")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        plan = _plan_mixer(sample, z, kernel)
        if plan is None:

            def apply(layer: PairMixerMSALayer, carry: tuple[Array, Array]) -> tuple[Array, Array]:
                return layer(*carry, pair_mask, feats["msa_mask"], kernel=kernel)

            z, _ = scan_blocks(self.layers, (z, m), eqx.filter_checkpoint(apply) if remat else apply)
            return z
        infer = cuda_infer(kernel)
        assert infer is not None
        prepared = _prepare_mixer(stacked, plan, infer)

        def step(carry: tuple[Array, Array], xs: tuple[PairMixerMSALayer, Any]) -> tuple[tuple[Array, Array], None]:
            params, q_params = xs
            layer = eqx.combine(params, static)
            return layer(
                *carry, pair_mask, feats["msa_mask"], kernel=kernel, pair_plan=plan, prepared_pair=q_params
            ), None

        (z, _), _ = jax.lax.scan(jax.checkpoint(step) if remat else step, (z, m), (stacked, prepared))
        return z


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
        emb = self.embed_inputs(s_inputs, feats, fp32_residuals=fp32_residuals) if embedded is None else embedded
        assert emb.s_init is not None
        s_init, z_init = emb.s_init, emb.z_init
        if fp32_residuals:
            s_init, z_init = s_init.astype(jnp.float32), z_init.astype(jnp.float32)
        s_inputs = emb.s_inputs
        if unconditional:
            if self.uncond_transition is None:
                raise ValueError("this checkpoint has no unconditional trunk")
            return RecyclingState(s_init, z_init + self.uncond_transition(self.z_norm(z_init)))
        mask = feats["token_pad_mask"]
        pair_mask = mask[:, None] & mask[None, :]

        def step(carry: tuple[Array, Array], _: None) -> tuple[Array, Array]:
            s, z = carry
            s = s_init + self.s_recycle(self.s_norm(s))
            z = z_init + self.z_recycle(self.z_norm(z))
            z = self.msa_module(z, s_inputs, feats, kernel=kernel, remat=remat)
            return s, self.pairmixer_module(z, pair_mask, kernel=kernel, remat=remat)

        s, z = recycle(
            step,
            initial_carry(initial_state, s_init, z_init, dtype=jnp.float32 if fp32_residuals else None),
            recycling_steps + 1,
            stop_gradient=stop_recycling_gradient,
        )
        return RecyclingState(s, z)
