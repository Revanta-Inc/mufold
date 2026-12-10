from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array

from mufold.models.bioemu2.config import BioEmu2Config
from mufold.models.bioemu2.model.atoms import AtomAttentionEncoder, AtomContext
from mufold.models.bioemu2.model.layers import (
    AttentionLayer,
    ConditionedSlidingWindowTransformerLayer,
    ConditionedTransformerLayer,
    DampedHarmonicTimeEmbedding,
    FourierEmbedding,
    SlidingWindowAttentionLayer,
    Transition,
    ada_ln,
    broadcast_tokens,
    conditioning,
    gather_centers,
    norm_linear,
    sequential,
)
from mufold.nn.kernels import cuda_dt_op, stage_backend_available
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, compute_dtype, env_threshold
from mufold.nn.scan import Stacked, scan_blocks, stack_blocks
from mufold.nn.transition import PackedTransition

PAIR_BIAS_CACHE_BUDGET = 256 << 20


class LayerModulations(NamedTuple):
    token: Array
    atom: Array
    coupling_q: Array
    coupling_s: Array


class StaticContext(NamedTuple):
    z: Array
    atom_encoder_context: AtomContext
    atom_mask: Array
    atom_pad_mask: Array
    token_pad_mask: Array
    atom_to_token_ids: Array
    token_center_atom_index: Array
    coords_cond: Array
    is_dynamics_conditioned: Array
    dt: Array
    attention_biases: tuple[Array, Array] | None = None
    a_base: Array | None = None
    single_base: Array | None = None
    layer_modulations: LayerModulations | None = None
    padded_atom_ids: Array | None = None
    packed_w_qkvg: tuple[Array, Array] | None = None


class SingleConditioning(eqx.Module):
    norm_single: LayerNorm
    single_embed: Linear
    fourier_embed: FourierEmbedding
    norm_fourier: LayerNorm
    fourier_to_single: Linear
    dt_embed: DampedHarmonicTimeEmbedding | None
    dt_embed_to_single: Linear | None
    transitions: list[Transition]

    def __init__(self, cfg: BioEmu2Config, *, key: Array) -> None:
        keys = iter(jax.random.split(key, 5))
        self.norm_single = LayerNorm(cfg.token_s + cfg.s_input_dim)
        self.single_embed = Linear(cfg.token_s + cfg.s_input_dim, cfg.a_s, key=next(keys))
        self.fourier_embed = FourierEmbedding(cfg.dim_fourier, key=next(keys))
        self.norm_fourier = LayerNorm(cfg.dim_fourier)
        self.fourier_to_single = Linear(cfg.dim_fourier, cfg.a_s, key=next(keys), use_bias=False)
        self.dt_embed = (
            DampedHarmonicTimeEmbedding(cfg.dt_embed_num_timescales) if cfg.use_dynamics_conditioning else None
        )
        self.dt_embed_to_single = (
            Linear(cfg.dt_embed_num_timescales * 9, cfg.a_s, key=next(keys), use_bias=False)
            if cfg.use_dynamics_conditioning
            else None
        )
        self.transitions = [
            Transition(cfg.a_s, 2 * cfg.a_s, key=k)
            for k in jax.random.split(next(keys), cfg.conditioning_transition_layers)
        ]

    def __call__(
        self,
        times: Array,
        s_trunk: Array,
        s_inputs: Array,
        dt: Array,
        is_dynamics_conditioned: Array,
        *,
        base: Array | None = None,
    ) -> Array:
        s = self.compute_base(s_trunk, s_inputs) if base is None else base
        s = s + self.fourier_to_single(self.norm_fourier(self.fourier_embed(times)))
        if self.dt_embed is not None:
            assert self.dt_embed_to_single is not None
            s = s + jnp.where(is_dynamics_conditioned, self.dt_embed_to_single(self.dt_embed(dt)), 0)
        return scan_blocks(self.transitions, s, lambda layer, s: s + layer(s))

    def compute_base(self, s_trunk: Array, s_inputs: Array) -> Array:
        return self.single_embed(self.norm_single(jnp.concatenate([s_trunk, s_inputs], -1)))


class PairwiseConditioning(eqx.Module):
    dim_pairwise_init_proj: list[Any]
    transitions: list[Transition]

    def __init__(self, cfg: BioEmu2Config, *, key: Array) -> None:
        k1, k2 = jax.random.split(key)
        width = cfg.token_z if cfg.a_z is None else cfg.a_z
        self.dim_pairwise_init_proj = norm_linear(2 * cfg.token_z, width, k1)
        self.transitions = [
            Transition(width, 2 * width, key=k) for k in jax.random.split(k2, cfg.conditioning_transition_layers)
        ]

    def __call__(
        self,
        z_trunk: Array,
        token_rel_pos_feats: Array | None,
        *,
        rel_pos_slice: Callable[[Array | int, int], Array] | None = None,
        row_chunk: int | None = None,
    ) -> Array:
        if token_rel_pos_feats is None and rel_pos_slice is None:
            raise ValueError("either token_rel_pos_feats or rel_pos_slice must be provided")

        def slab(z_sl: Array, rel_sl: Array) -> Array:
            z = sequential(self.dim_pairwise_init_proj, jnp.concatenate([z_sl, rel_sl], -1))
            return scan_blocks(self.transitions, z, lambda layer, z: z + layer(z))

        if z_trunk.ndim != 3:
            assert token_rel_pos_feats is not None
            return slab(z_trunk, token_rel_pos_feats)

        n = z_trunk.shape[0]
        c_in = self.dim_pairwise_init_proj[1].in_features
        c_out = self.dim_pairwise_init_proj[1].out_features
        if row_chunk is None:
            if n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                row_chunk = n
            else:
                per_row = n * max(c_in, 4 * c_out) * 4
                raw = max(1, (64 << 20) // max(1, per_row))
                row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if token_rel_pos_feats is not None:
            get_rel: Callable[[Array | int, int], Array] = lambda i0, sz: jax.lax.dynamic_slice_in_dim(  # noqa: E731
                token_rel_pos_feats, i0, sz, axis=0
            )
        else:
            assert rel_pos_slice is not None
            get_rel = rel_pos_slice
        if n <= row_chunk:
            rel = token_rel_pos_feats if token_rel_pos_feats is not None else get_rel(0, n)
            return slab(z_trunk, rel)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        in_place = (
            z_trunk.dtype == jnp.bfloat16
            and compute_dtype() == jnp.bfloat16
            and c_out == z_trunk.shape[-1]
            and (row_chunk < n or n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE))
        )
        if in_place:

            def step(z_c: Array, i0: Array) -> tuple[Array, None]:
                z_sl = jax.lax.dynamic_slice_in_dim(z_c, i0, row_chunk, axis=0)
                upd = slab(z_sl, get_rel(i0, row_chunk)).astype(z_c.dtype)
                return jax.lax.dynamic_update_slice_in_dim(z_c, upd, i0, axis=0), None

            z_out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z_trunk, starts)
            if full != n:
                rel_tail = token_rel_pos_feats[full:] if token_rel_pos_feats is not None else get_rel(full, n - full)
                z_tail = jax.lax.dynamic_slice_in_dim(z_out, full, n - full, axis=0)
                z_out = jax.lax.dynamic_update_slice_in_dim(
                    z_out, slab(z_tail, rel_tail).astype(z_out.dtype), full, axis=0
                )
            return z_out

        def body(i0: Array) -> Array:
            z_sl = jax.lax.dynamic_slice_in_dim(z_trunk, i0, row_chunk, axis=0)
            return slab(z_sl, get_rel(i0, row_chunk))

        out = jax.lax.map(jax.checkpoint(body, prevent_cse=False), starts).reshape(full, n, c_out)
        if full != n:
            rel_tail = token_rel_pos_feats[full:] if token_rel_pos_feats is not None else get_rel(full, n - full)
            out = jnp.concatenate((out, slab(z_trunk[full:], rel_tail)), axis=0)
        return out


class DualStreamCoupling(eqx.Module):
    s_to_q_mixer: Transition
    q_to_s_mixer: Transition
    q_coupling_cond: list[Any]
    s_coupling_cond: list[Any]

    def __init__(self, a_s: int, atom_s: int, *, key: Array) -> None:
        keys = jax.random.split(key, 4)
        self.s_to_q_mixer = Transition(a_s + atom_s, 2 * (a_s + atom_s), atom_s, key=keys[0], use_norm=False)
        self.q_to_s_mixer = Transition(a_s + atom_s, 2 * (a_s + atom_s), a_s, key=keys[1], use_norm=False)
        self.q_coupling_cond = conditioning(a_s, 3 * atom_s + 2 * a_s, keys[2])
        self.s_coupling_cond = conditioning(a_s, 3 * a_s + 2 * atom_s, keys[3])

    def __call__(
        self,
        s: Array,
        q: Array,
        c: Array,
        context: StaticContext,
        lns_scale: Array | float = 1.0,
        *,
        modulations: LayerModulations | None = None,
        c_padded: Array | None = None,
    ) -> tuple[Array, Array]:
        a_s, atom_s = s.shape[-1], q.shape[-1]
        split = [a_s + atom_s, 2 * (a_s + atom_s)]
        ids = (
            context.padded_atom_ids
            if context.padded_atom_ids is not None
            else jnp.where(context.atom_pad_mask, jnp.maximum(context.atom_to_token_ids, 0), len(c))
        )
        if modulations is None:
            cp = jnp.pad(c, ((0, 1), (0, 0))) if c_padded is None else c_padded
            q_mod_tok = sequential(self.q_coupling_cond, cp)
            s_modulation = sequential(self.s_coupling_cond, c)
        else:
            q_mod_tok = modulations.coupling_q
            s_modulation = modulations.coupling_s
        ass, bs, gs = jnp.split(s_modulation, split, axis=-1)
        q_to_s = jnp.concatenate([gather_centers(q, context.token_center_atom_index, context.token_pad_mask), s], -1)
        s_update = gs * self.q_to_s_mixer(lns_scale * ada_ln(q_to_s, ass, bs))

        mixer = self.s_to_q_mixer
        if (
            stage_backend_available()
            and q.ndim == 2
            and s.ndim == 2
            and jax.config.jax_default_matmul_precision is None
        ):
            aq_s = q_mod_tok[:, :a_s]
            aq_q = q_mod_tok[:, a_s : a_s + atom_s]
            bq_s = q_mod_tok[:, a_s + atom_s : 2 * a_s + atom_s]
            bq_q = q_mod_tok[:, 2 * a_s + atom_s : 2 * a_s + 2 * atom_s]
            gq_tok = q_mod_tok[:, 2 * a_s + 2 * atom_s :]
            s_pad = jnp.pad(s, ((0, 1), (0, 0)))
            s32 = s_pad.astype(jnp.float32)
            q32 = q.astype(jnp.float32)
            inv_d = jnp.float32(1.0 / (a_s + atom_s))
            mu = (s32.sum(-1)[ids] + q32.sum(-1)) * inv_d
            var = (jnp.square(s32).sum(-1)[ids] + jnp.square(q32).sum(-1)) * inv_d - mu * mu
            inv_std = jax.lax.rsqrt(jnp.maximum(var, jnp.float32(0.0)) + jnp.float32(1e-5))
            w12 = (
                jnp.asarray(mixer.fc12_weight)
                if isinstance(mixer, PackedTransition)
                else jnp.concatenate([mixer.fc1.weight, mixer.fc2.weight], axis=-2)
            )
            dt = compute_dtype() or jnp.result_type(q.dtype, w12.dtype)
            w_s = w12[:, :a_s].astype(dt)
            w_q = w12[:, a_s:].astype(dt)
            scale_s = jnp.float32(1.0) + aq_s.astype(jnp.float32)
            lns_f32 = jnp.asarray(lns_scale, jnp.float32)
            tok_in = jnp.concatenate(
                [
                    (s32 * scale_s).astype(dt),
                    scale_s.astype(dt),
                    (lns_f32 * bq_s.astype(jnp.float32)).astype(dt),
                ],
                axis=0,
            )
            a_tok, b_tok, c_tok = jnp.split(tok_in @ w_s.T, 3, axis=0)
            xq = lns_f32 * (
                inv_std[:, None] * (q32 - mu[:, None]) * (jnp.float32(1.0) + aq_q[ids].astype(jnp.float32))
                + bq_q[ids].astype(jnp.float32)
            )
            hq = xq.astype(dt) @ w_q.T
            ca_v = lns_f32 * inv_std
            cb_v = -ca_v * mu
            hidden = hpf_jax.factored_swiglu_gather(
                a_tok, b_tok, c_tok, hq, ca_v, cb_v, ids, inv_scale=1.0, out_dtype=dt
            )
            q_update = gq_tok[ids] * mixer.fc3(hidden)
        else:
            q_modulation = q_mod_tok[ids]
            aq, bq, gq = jnp.split(q_modulation, split, axis=-1)
            s_to_q = jnp.concatenate([broadcast_tokens(s, context.atom_to_token_ids, context.atom_pad_mask), q], -1)
            q_update = gq * mixer(lns_scale * ada_ln(s_to_q, aq, bq))
        return s + s_update, q + q_update


class DualStreamDiffusionLayer(eqx.Module):
    coupling: DualStreamCoupling
    atom_block: ConditionedSlidingWindowTransformerLayer
    token_block: ConditionedTransformerLayer

    def __init__(self, cfg: BioEmu2Config, *, key: Array) -> None:
        keys = jax.random.split(key, 3)
        self.coupling = DualStreamCoupling(cfg.a_s, cfg.atom_s, key=keys[0])
        self.atom_block = ConditionedSlidingWindowTransformerLayer(
            cfg.atom_s,
            cfg.atom_z,
            cfg.a_s,
            cfg.atom_attention_heads,
            4 * cfg.atom_s,
            (cfg.atoms_per_window_queries, cfg.atoms_per_window_keys),
            key=keys[1],
        )
        self.token_block = ConditionedTransformerLayer(
            cfg.a_s,
            cfg.token_z if cfg.a_z is None else cfg.a_z,
            cfg.a_s,
            cfg.token_attention_heads,
            4 * cfg.a_s,
            key=keys[2],
        )

    def __call__(
        self,
        s: Array,
        q: Array,
        p: Array,
        c: Array,
        context: StaticContext,
        lns_scale: Array | float,
        *,
        pair_biases: tuple[Array, Array] | None = None,
        modulations: LayerModulations | None = None,
        c_padded: Array | None = None,
        packed_w_qkvg: tuple[Array, Array] | None = None,
    ) -> tuple[Array, Array]:
        token_bias, atom_bias = (None, None) if pair_biases is None else pair_biases
        token_w_qkvg, atom_w_qkvg = (None, None) if packed_w_qkvg is None else packed_w_qkvg
        ids = (
            context.padded_atom_ids
            if context.padded_atom_ids is not None
            else jnp.where(context.atom_pad_mask, jnp.maximum(context.atom_to_token_ids, 0), len(c))
        )
        if modulations is None:
            c_pad = jnp.pad(c, ((0, 1), (0, 0))) if c_padded is None else c_padded
            atom_mod_tok = self.atom_block.compute_modulation(c_pad)
        else:
            c_pad = None
            atom_mod_tok = modulations.atom
        q = self.atom_block(
            q,
            p,
            c,
            context.atom_pad_mask,
            lns_scale=lns_scale,
            pair_bias=atom_bias,
            modulation=atom_mod_tok,
            atom_ids=ids,
            packed_w_qkvg=atom_w_qkvg,
        )
        s = self.token_block(
            s,
            context.z,
            c,
            context.token_pad_mask,
            lns_scale=lns_scale,
            pair_bias=token_bias,
            modulation=None if modulations is None else modulations.token,
            packed_w_qkvg=token_w_qkvg,
        )
        return self.coupling(s, q, c, context, lns_scale, modulations=modulations, c_padded=c_pad)


class ReadoutSuperposition(eqx.Module):
    s_to_hidden: Linear
    q_to_hidden: Linear
    to_out: list[Any]

    def __init__(self, atom_s: int, token_s: int, *, key: Array) -> None:
        keys = jax.random.split(key, 3)
        self.s_to_hidden = Linear(token_s, 384, key=keys[0], use_bias=False)
        self.q_to_hidden = Linear(atom_s, 384, key=keys[1], use_bias=False)
        self.to_out = [LayerNorm(384, create_offset=False), Linear(384, 3, key=keys[2], use_bias=False)]

    def __call__(self, a: Array, q: Array, ids: Array, mask: Array) -> Array:
        readout_tail = cuda_dt_op("supports_indexed_adaln", "indexed_adaln_readout")
        if (
            readout_tail is not None
            and compute_dtype() == jnp.bfloat16
            and q.ndim == 2
            and a.ndim == 2
            and self.q_to_hidden.out_features == 384
            and len(self.to_out) == 2
            and isinstance(self.to_out[0], LayerNorm)
            and self.to_out[0].weight is not None
            and self.to_out[0].bias is None
            and isinstance(self.to_out[1], Linear)
            and self.to_out[1].bias is None
            and self.to_out[1].precision is None
        ):
            return readout_tail(
                self.q_to_hidden(q),
                self.s_to_hidden(a),
                ids,
                mask,
                self.to_out[0].weight,
                self.to_out[1].weight,
            )
        q = self.q_to_hidden(q) + broadcast_tokens(self.s_to_hidden(a), ids, mask)
        return sequential(self.to_out, q)


class DualStreamDiffusionModule(eqx.Module):
    s_trunk_to_a: list[Any]
    single_conditioner: SingleConditioning
    pairwise_conditioner: PairwiseConditioning
    atom_feature_embedder: AtomAttentionEncoder
    layers: list[DualStreamDiffusionLayer]
    r_token_to_a: Linear
    readout: ReadoutSuperposition
    use_lns: bool = eqx.field(static=True)

    def __init__(self, cfg: BioEmu2Config, *, key: Array) -> None:
        keys = jax.random.split(key, 7)
        self.s_trunk_to_a = norm_linear(cfg.token_s, cfg.a_s, keys[0])
        self.single_conditioner = SingleConditioning(cfg, key=keys[1])
        self.pairwise_conditioner = PairwiseConditioning(cfg, key=keys[2])
        self.atom_feature_embedder = AtomAttentionEncoder(cfg, key=keys[3], structure_prediction=True)
        self.layers = [
            DualStreamDiffusionLayer(cfg, key=k) for k in jax.random.split(keys[4], cfg.diffusion_transformer_depth)
        ]
        self.r_token_to_a = Linear(3, cfg.a_s, key=keys[5], use_bias=False)
        self.readout = ReadoutSuperposition(cfg.atom_s, cfg.a_s, key=keys[6])
        self.use_lns = cfg.use_lns

    def precompute_modulations(self, conditioning: Array) -> LayerModulations:
        padded = jnp.pad(conditioning, ((0, 0), (0, 1), (0, 0)))
        stacked = Stacked(*stack_blocks(self.layers, "diffusion modulation cache"))

        def project(layer: DualStreamDiffusionLayer) -> LayerModulations:
            return LayerModulations(
                layer.token_block.compute_modulation(conditioning),
                layer.atom_block.compute_modulation(padded),
                sequential(layer.coupling.q_coupling_cond, padded),
                sequential(layer.coupling.s_coupling_cond, conditioning),
            )

        return jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), stacked.map(eqx.filter_checkpoint(project)))

    def compute_static_context(
        self,
        s_trunk: Array,
        z_trunk: Array,
        relative_position_encoding: Array | None,
        feats: dict[str, Array],
        *,
        s_inputs: Array | None = None,
        cache_conditioning: bool = False,
        rel_pos: Any = None,
    ) -> StaticContext:
        if relative_position_encoding is None and rel_pos is None:
            raise ValueError("either relative_position_encoding or rel_pos must be provided")
        atom = self.atom_feature_embedder.compute_static_context(feats, s_trunk, z_trunk)
        if relative_position_encoding is None:
            z = self.pairwise_conditioner(
                z_trunk, None, rel_pos_slice=lambda i0, size: rel_pos.row_slice(feats, i0, size)
            )
        else:
            z = self.pairwise_conditioner(z_trunk, relative_position_encoding)
        biases = None
        packed_w_qkvg = None
        if cache_conditioning:
            # Cache time-independent projections once per ensemble. Bound the
            # additional live memory and fall back for large token/atom axes.
            stacked = Stacked(*stack_blocks(self.layers, "diffusion bias cache"))
            token = stacked.static.token_block.attention.pair_bias_attn.num_heads * z.shape[0] ** 2
            atom_heads = stacked.static.atom_block.transformer_layer.attention.attention_layer.pair_bias_attn.num_heads
            atom_size = atom_heads * atom.p.shape[0] * atom.p.shape[1] * atom.p.shape[2]
            if (token + atom_size) * len(stacked) * z.dtype.itemsize <= PAIR_BIAS_CACHE_BUDGET:

                def project(layer: DualStreamDiffusionLayer) -> tuple[Array, Array]:
                    return layer.token_block.compute_pair_bias(z), layer.atom_block.compute_pair_bias(atom.p)

                biases = stacked.map(eqx.filter_checkpoint(project))
            if (
                compute_dtype() == jnp.bfloat16
                and cuda_dt_op("supports_indexed_adaln", "indexed_adaln_atom_pre") is not None
            ):

                def pack_w(layer: DualStreamDiffusionLayer) -> tuple[Array, Array]:
                    t_attn = layer.token_block.attention
                    a_attn = layer.atom_block.transformer_layer.attention
                    assert isinstance(t_attn, AttentionLayer)
                    assert isinstance(a_attn, SlidingWindowAttentionLayer)
                    ta = t_attn.pair_bias_attn
                    aa = a_attn.attention_layer.pair_bias_attn
                    tw = jnp.concatenate([ta.proj_qkv.weight, ta.proj_g.weight], axis=0).astype(jnp.bfloat16)
                    aw = jnp.concatenate([aa.proj_qkv.weight, aa.proj_g.weight], axis=0).astype(jnp.bfloat16)
                    return tw, aw

                packed_w_qkvg = stacked.map(pack_w)
        padded_ids = jnp.where(
            feats["atom_pad_mask"], jnp.maximum(feats["token_idx_at_atom"], 0), len(feats["token_pad_mask"])
        )
        return StaticContext(
            z,
            atom,
            feats["atom_mask"],
            feats["atom_pad_mask"],
            feats["token_pad_mask"],
            feats["token_idx_at_atom"],
            feats["token_center_atom_index"],
            feats.get("coords_cond", jnp.zeros_like(feats["template_coords"])),
            feats.get("is_dynamics_conditioned", jnp.asarray(False)),
            feats.get("dt", jnp.asarray(0.0)),
            biases,
            sequential(self.s_trunk_to_a, s_trunk) if cache_conditioning else None,
            self.single_conditioner.compute_base(s_trunk, s_inputs)
            if cache_conditioning and s_inputs is not None
            else None,
            None,
            padded_ids,
            packed_w_qkvg,
        )

    def denoise(
        self,
        context: StaticContext,
        s_inputs: Array,
        s_trunk: Array,
        r_noisy: Array,
        times: Array,
        *,
        remat: bool = False,
        single_conditioning: Array | None = None,
    ) -> Array:
        r_noisy = jnp.where(context.atom_mask[:, None], r_noisy, 0)
        c = (
            self.single_conditioner(
                times,
                s_trunk,
                s_inputs,
                context.dt,
                context.is_dynamics_conditioned,
                base=context.single_base,
            )
            if single_conditioning is None
            else single_conditioning
        )
        _, q = self.atom_feature_embedder.apply_dynamic(
            context.atom_encoder_context,
            r_noisy,
            coords_cond=context.coords_cond,
            is_dynamics_conditioned=context.is_dynamics_conditioned,
            dt=context.dt,
        )
        a = sequential(self.s_trunk_to_a, s_trunk) if context.a_base is None else context.a_base
        a = a + self.r_token_to_a(gather_centers(r_noisy, context.token_center_atom_index, context.token_pad_mask))

        c_pad = jnp.pad(c, ((0, 1), (0, 0))) if context.layer_modulations is None else None

        def apply(layer: DualStreamDiffusionLayer, carry: tuple) -> tuple:
            a, q, i = carry
            scale = jax.lax.rsqrt(i + 1.0) if self.use_lns else 1.0
            index = i.astype(jnp.int32)
            biases = (
                None
                if context.attention_biases is None
                else (
                    context.attention_biases[0][index],
                    context.attention_biases[1][index],
                )
            )
            mods = (
                None
                if context.layer_modulations is None
                else jax.tree.map(lambda x: x[index], context.layer_modulations)
            )
            w_qkvg = (
                None
                if context.packed_w_qkvg is None
                else (
                    context.packed_w_qkvg[0][index],
                    context.packed_w_qkvg[1][index],
                )
            )
            a, q = layer(
                a,
                q,
                context.atom_encoder_context.p,
                c,
                context,
                scale,
                pair_biases=biases,
                modulations=mods,
                c_padded=c_pad,
                packed_w_qkvg=w_qkvg,
            )
            return a, q, i + 1

        a, q, _ = scan_blocks(self.layers, (a, q, jnp.asarray(0.0)), eqx.filter_checkpoint(apply) if remat else apply)
        return self.readout(a, q, context.atom_to_token_ids, context.atom_pad_mask)
