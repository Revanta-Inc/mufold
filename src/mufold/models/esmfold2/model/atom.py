import functools
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from mufold.models.esmfold2.model._atom_attention import (
    ATOM_FEATURE_DIM,
    CHAR_VOCAB_SIZE,
    MAX_ATOMIC_NUMBER,
    MAX_CHARS,
    XYZ_DIMS,
    AtomBase,
    AtomEncoding,
    AttentionParams,
    WindowIndex,
    apply_rotary_emb_3d,
    build_3d_rope,
    build_window_index,
    dense_band_attention,
    rms_norm,
    windowed_band_attention,
)
from mufold.nn.atoms import mean_over_token_atoms
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, compute_dtype
from mufold.nn.scan import Stacked, stack_blocks

__all__ = [
    "ATOM_FEATURE_DIM",
    "AtomBase",
    "AtomEncoding",
    "AttentionParams",
    "EsmFold2AtomDecoder",
    "EsmFold2AtomEncoder",
    "SWA3DRoPEAttention",
    "SWAAtomBlock",
    "SWAAtomTransformer",
    "SwiGLUFFN",
    "WindowIndex",
    "apply_rotary_emb_3d",
    "atom_features",
    "build_3d_rope",
    "build_window_index",
    "dense_band_attention",
    "rms_norm",
    "scatter_atom_to_token",
    "windowed_band_attention",
]


class SwiGLUFFN(eqx.Module):
    """``w_down(silu(x1) * x2)`` with ``[x1 | x2] = w_up(x)``; the hidden size is rounded up to a multiple of 256."""

    w_up: Linear
    w_down: Linear

    def __init__(self, d_model: int, expansion_ratio: int = 2, *, key: PRNGKeyArray) -> None:
        k_up, k_down = jax.random.split(key)
        hidden = ((expansion_ratio * (d_model // 3) * 2) + 255) // 256 * 256
        self.w_up = Linear(d_model, 2 * hidden, key=k_up, use_bias=False)
        self.w_down = Linear(hidden, d_model, key=k_down, use_bias=False)

    def __call__(self, x: Float[Array, "... c"]) -> Float[Array, "... c"]:
        x1, x2 = jnp.split(self.w_up(x), 2, axis=-1)
        return self.w_down(jax.nn.silu(x1) * x2)


@functools.partial(jax.jit, inline=False)
def hpf_rmsnorm_rope_3d_qkvg(qkvg: Array, cos_t: Array, sin_t: Array) -> tuple[Array, Array, Array, Array]:
    q = apply_rotary_emb_3d(rms_norm(qkvg[..., 0, :, :]), cos_t, sin_t)
    k = apply_rotary_emb_3d(rms_norm(qkvg[..., 1, :, :]), cos_t, sin_t)
    return q, k, qkvg[..., 2, :, :], qkvg[..., 3, :, :]


@functools.partial(jax.jit, inline=False)
def hpf_swa_atom_pre(
    a: Array, mod: Array, wqkvg: Array, cos_t: Array, sin_t: Array
) -> tuple[Array, Array, Array, Array]:
    d = a.shape[-1]
    shift_a, scale_a = mod[..., :d], mod[..., d : 2 * d]
    x = rms_norm(a) * (1 + scale_a) + shift_a
    head_dim = 2 * cos_t.shape[-1]
    n_heads = d // head_dim
    qkvg = (x.astype(wqkvg.dtype) @ wqkvg.T).reshape(*a.shape[:-1], 4, n_heads, head_dim)
    q = apply_rotary_emb_3d(rms_norm(qkvg[..., 0, :, :]), cos_t, sin_t)
    k = apply_rotary_emb_3d(rms_norm(qkvg[..., 1, :, :]), cos_t, sin_t)
    return q, k, qkvg[..., 2, :, :], qkvg[..., 3, :, :]


@functools.partial(jax.jit, inline=False)
def hpf_swa_atom_post(
    attn_out: Array,
    a: Array,
    mod: Array,
    valid_mask: Array,
    wo: Array,
    wup: Array,
    wdn: Array,
) -> Array:
    d = a.shape[-1]
    gate_a = mod[..., 2 * d : 3 * d]
    shift_f = mod[..., 3 * d : 4 * d]
    scale_f = mod[..., 4 * d : 5 * d]
    gate_f = mod[..., 5 * d :]
    out = jnp.where(valid_mask[:, None, None], attn_out, jnp.zeros((), attn_out.dtype)).reshape(*a.shape[:-1], d)
    x = a + gate_a * (out.astype(wo.dtype) @ wo.T)
    y = rms_norm(x) * (1 + scale_f) + shift_f
    h1, h2 = jnp.split(y.astype(wup.dtype) @ wup.T, 2, axis=-1)
    ffn = (jax.nn.silu(h1) * h2).astype(wdn.dtype) @ wdn.T
    return x + gate_f * ffn


class SWA3DRoPEAttention(eqx.Module):
    Wqkv: Linear
    out_proj: Linear
    gate_proj: Linear
    n_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    half_window: int = eqx.field(static=True)

    def __init__(self, d_model: int, n_heads: int, half_window: int = 64, *, key: PRNGKeyArray) -> None:
        k_qkv, k_out, k_gate = jax.random.split(key, 3)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.half_window = half_window
        self.Wqkv = Linear(d_model, 3 * d_model, key=k_qkv, use_bias=False)
        self.out_proj = Linear(d_model, d_model, key=k_out, use_bias=False)
        self.gate_proj = Linear(d_model, d_model, key=k_gate, use_bias=False)

    @property
    def scale(self) -> float:
        return self.head_dim**-0.5

    def __call__(
        self, x: Float[Array, "n c"], params: AttentionParams, *, windowed: bool = True
    ) -> Float[Array, "n c"]:
        n = x.shape[0]
        if (
            self.Wqkv.bias is None
            and self.gate_proj.bias is None
            and self.Wqkv.precision is None
            and self.gate_proj.precision is None
        ):
            comp = compute_dtype() or jnp.result_type(x.dtype, self.Wqkv.weight.dtype)
            w_qkvg = jnp.concatenate([self.Wqkv.weight, self.gate_proj.weight], axis=0).astype(comp)
            qkvg = (x.astype(comp) @ w_qkvg.T).reshape(n, 4, self.n_heads, self.head_dim)
            q, k, v, g = hpf_rmsnorm_rope_3d_qkvg(qkvg, params.cos, params.sin)
        else:
            q, k, v = jnp.moveaxis(self.Wqkv(x).reshape(n, 3, self.n_heads, self.head_dim), 1, 0)
            q, k = rms_norm(q), rms_norm(k)
            q = apply_rotary_emb_3d(q, params.cos, params.sin)
            k = apply_rotary_emb_3d(k, params.cos, params.sin)
            g = self.gate_proj(x)

        if windowed and n > 3 * self.half_window:
            out = windowed_band_attention(
                q, k, v, params.mask, self.half_window, self.scale, window_index=params.window_index
            )
        else:
            out = dense_band_attention(q, k, v, params.mask, self.half_window, self.scale)
        return self.out_proj(out.astype(q.dtype).reshape(n, -1) * jax.nn.sigmoid(g.reshape(n, -1)))


def _is_standard_swa_block(block: "SWAAtomBlock") -> bool:
    return (
        block.attn.Wqkv.bias is None
        and block.attn.gate_proj.bias is None
        and block.attn.out_proj.bias is None
        and block.ffn.w_up.bias is None
        and block.ffn.w_down.bias is None
        and block.attn.Wqkv.precision is None
        and block.attn.gate_proj.precision is None
        and block.attn.out_proj.precision is None
        and block.ffn.w_up.precision is None
        and block.ffn.w_down.precision is None
    )


class SWAAtomBlock(eqx.Module):
    """adaLN-Zero block: gated SWA attention then gated SwiGLU FFN, modulated by `Linear(SiLU(c))`."""

    adaln_modulation: list[eqx.nn.Lambda | Linear]
    attn: SWA3DRoPEAttention
    ffn: SwiGLUFFN

    def __init__(
        self, d_atom: int, n_heads: int, half_window: int = 64, expansion_ratio: int = 2, *, key: PRNGKeyArray
    ) -> None:
        k_mod, k_attn, k_ffn = jax.random.split(key, 3)
        # nn.Sequential(nn.SiLU(), Linear): the weight sits at index 1 in the checkpoint.
        self.adaln_modulation = [eqx.nn.Lambda(jax.nn.silu), Linear(d_atom, 6 * d_atom, key=k_mod, use_bias=False)]
        self.attn = SWA3DRoPEAttention(d_atom, n_heads, half_window, key=k_attn)
        self.ffn = SwiGLUFFN(d_atom, expansion_ratio, key=k_ffn)

    def __call__(
        self,
        x: Float[Array, "n c"],
        c_l: Float[Array, "n c"],
        params: AttentionParams,
        *,
        windowed: bool = True,
        modulation: Float[Array, "n m"] | None = None,
    ) -> Float[Array, "n c"]:
        if modulation is None:
            silu, projection = self.adaln_modulation
            modulation = projection(silu(c_l))
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = jnp.split(modulation, 6, axis=-1)
        x = x + gate_a * self.attn(rms_norm(x) * (1 + scale_a) + shift_a, params, windowed=windowed)
        return x + gate_f * self.ffn(rms_norm(x) * (1 + scale_f) + shift_f)


class SWAAtomTransformer(eqx.Module):
    """`n_blocks` atom blocks (unrolled for small stacks, scanned otherwise); every block shares `c_l` and RoPE."""

    blocks: list[SWAAtomBlock] | Stacked
    head_dim: int = eqx.field(static=True)
    spatial_rope_base_frequency: float = eqx.field(static=True)
    n_spatial_rope_pairs_per_axis: int = eqx.field(static=True)
    n_uid_rope_pairs: int = eqx.field(static=True)
    uid_rope_base_frequency: float = eqx.field(static=True)

    def __init__(
        self,
        d_atom: int = 128,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.head_dim = d_atom // n_heads
        self.spatial_rope_base_frequency = spatial_rope_base_frequency
        self.n_spatial_rope_pairs_per_axis = n_spatial_rope_pairs_per_axis
        self.n_uid_rope_pairs = n_uid_rope_pairs
        self.uid_rope_base_frequency = uid_rope_base_frequency
        self.blocks = [
            SWAAtomBlock(d_atom, n_heads, swa_window_size // 2, expansion_ratio, key=block_key)
            for block_key in jax.random.split(key, n_blocks)
        ]

    def build_rope(
        self, ref_pos: Float[Array, "n 3"], ref_space_uid: Int[Array, " n"]
    ) -> tuple[Float[Array, "n half"], Float[Array, "n half"]]:
        return build_3d_rope(
            ref_pos,
            ref_space_uid,
            self.head_dim,
            self.n_spatial_rope_pairs_per_axis,
            self.n_uid_rope_pairs,
            self.spatial_rope_base_frequency,
            self.uid_rope_base_frequency,
        )

    @property
    def half_window(self) -> int:
        if not self.blocks:
            return 0
        _, static = stack_blocks(self.blocks, "SWAAtomTransformer")
        return int(static.attn.half_window)

    @property
    def n_heads(self) -> int:
        if not self.blocks:
            return 0
        _, static = stack_blocks(self.blocks, "SWAAtomTransformer")
        return int(static.attn.n_heads)

    def _sample_block(self) -> SWAAtomBlock:
        if isinstance(self.blocks, Stacked):
            return eqx.combine(self.blocks.params, self.blocks.static)
        return self.blocks[0]

    def _can_use_windowed_block(self, wi: WindowIndex | None, n_orig: int, *, windowed: bool, comp: Any) -> bool:
        return (
            windowed
            and wi is not None
            and n_orig > 3 * self.half_window
            and wi.allowed.shape[1] >= 2
            and wi.allowed.shape[1] % 2 == 0
            and wi.allowed.shape[2] % 2 == 0
            and hpf_jax.supports_windowed_biased_attention(comp, self.head_dim)
            and _is_standard_swa_block(self._sample_block())
        )

    def precompute_modulations(
        self, c_l: Float[Array, "n c"], *, window_index: WindowIndex | None = None, windowed: bool = True
    ) -> Float[Array, "b n m"] | None:
        """Compute every block's ``adaln_modulation(c_l)`` once across denoising steps."""
        if not self.blocks:
            return None
        blocks = self.blocks
        if not isinstance(blocks, Stacked):
            blocks = Stacked(*stack_blocks(blocks, "SWAAtomTransformer"))
        silu_c = jax.nn.silu(c_l)
        mods = blocks.map(lambda block: block.adaln_modulation[1](silu_c))
        comp = compute_dtype() or jnp.result_type(c_l.dtype, self._sample_block().attn.Wqkv.weight.dtype)
        if self._can_use_windowed_block(window_index, int(c_l.shape[0]), windowed=windowed, comp=comp):
            assert window_index is not None
            n_padded = int(window_index.allowed.shape[0] * window_index.allowed.shape[1])
            mods = mods[:, window_index.source]
            if (pad_n := n_padded - int(mods.shape[1])) > 0:
                mods = jnp.pad(mods, ((0, 0), (0, pad_n), (0, 0)))
            mods = mods.astype(comp)
        return mods

    def __call__(
        self,
        q_l: Float[Array, "n c"],
        c_l: Float[Array, "n c"],
        params: AttentionParams,
        *,
        return_intermediates: bool = False,
        windowed: bool = True,
        modulations: Float[Array, "b n m"] | None = None,
        modulations_compacted: bool = False,
    ) -> tuple[Float[Array, "n c"], Float[Array, "b n c"] | None]:
        if not self.blocks:
            return q_l, None
        n_blocks = len(self.blocks)
        n_orig = int(q_l.shape[0])
        wi = params.window_index
        comp = compute_dtype() or jnp.result_type(q_l.dtype, self._sample_block().attn.Wqkv.weight.dtype)
        if self._can_use_windowed_block(wi, n_orig, windowed=windowed, comp=comp):
            assert wi is not None
            n_win, block, width = wi.allowed.shape
            n_padded = n_win * block
            pad_n = n_padded - n_orig
            q_pad = q_l[wi.source]
            if pad_n > 0:
                q_pad = jnp.pad(q_pad, ((0, pad_n), (0, 0)))
            if (
                wi.cos_compacted_pad is not None
                and wi.sin_compacted_pad is not None
                and wi.valid_compacted_pad is not None
                and wi.allowed_bias is not None
            ):
                cos_pad, sin_pad, valid_pad, base_bias = (
                    wi.cos_compacted_pad,
                    wi.sin_compacted_pad,
                    wi.valid_compacted_pad,
                    wi.allowed_bias,
                )
            else:
                cos_pad = params.cos[wi.source]
                sin_pad = params.sin[wi.source]
                valid_pad = wi.valid_compacted
                if pad_n > 0:
                    cos_pad = jnp.pad(cos_pad, ((0, pad_n), (0, 0)))
                    sin_pad = jnp.pad(sin_pad, ((0, pad_n), (0, 0)))
                    valid_pad = jnp.pad(valid_pad, ((0, pad_n),))
                base_bias = hpf_jax.prepare_attention_bias(
                    jnp.zeros((n_win, 1, block, width), jnp.float32), wi.allowed[:, None, :, :], neg_inf=-1e9
                )
            if modulations is None:
                mods_pad = self.precompute_modulations(c_l, window_index=wi, windowed=windowed)
                assert mods_pad is not None
            elif modulations_compacted:
                mods_pad = modulations
            else:
                mods_pad = modulations[:, wi.source]
                if pad_n > 0:
                    mods_pad = jnp.pad(mods_pad, ((0, 0), (0, pad_n), (0, 0)))
            bias_h = jnp.broadcast_to(base_bias, (n_win, self.n_heads, block, width))
            stacked, static = stack_blocks(self.blocks, "SWAAtomTransformer")
            wqkvgs = jnp.concatenate([stacked.attn.Wqkv.weight, stacked.attn.gate_proj.weight], axis=1).astype(comp)
            wos = stacked.attn.out_proj.weight.astype(comp)
            wups = stacked.ffn.w_up.weight.astype(comp)
            wdns = stacked.ffn.w_down.weight.astype(comp)
            scale = float(static.attn.scale)

            def _apply_swa(carry: Array, mod: Array, wqkvg: Array, wo: Array, wup: Array, wdn: Array) -> Array:
                q, k, v, g = hpf_swa_atom_pre(carry, mod, wqkvg, cos_pad, sin_pad)
                out = hpf_jax.windowed_biased_attention(
                    q, k, v, bias_h, None, window_queries=int(block), window_keys=int(width), scale=scale, gate=g
                )
                return hpf_swa_atom_post(out, carry, mod, valid_pad, wo, wup, wdn)

            if n_blocks <= 4:
                outs: list[Array] | None = [] if return_intermediates else None
                for i in range(n_blocks):
                    q_pad = _apply_swa(q_pad, mods_pad[i], wqkvgs[i], wos[i], wups[i], wdns[i])
                    if outs is not None:
                        outs.append(q_pad)
                intermediates = None if outs is None else jnp.stack(outs, axis=0)
            else:

                def swa_step(carry: Array, xs: tuple[Array, ...]) -> tuple[Array, Array | None]:
                    carry = _apply_swa(carry, *xs)
                    return carry, carry if return_intermediates else None

                q_pad, intermediates = jax.lax.scan(swa_step, q_pad, (mods_pad, wqkvgs, wos, wups, wdns))

            q_out = q_pad[:n_orig][wi.position]
            if intermediates is not None:
                intermediates = intermediates[:, :n_orig][:, wi.position]
            return q_out, intermediates

        if n_blocks <= 4:
            if isinstance(self.blocks, Stacked):
                stacked, static = self.blocks.params, self.blocks.static
                blocks = [eqx.combine(jax.tree.map(lambda x, idx=i: x[idx], stacked), static) for i in range(n_blocks)]
            else:
                blocks = self.blocks
            outs_fb: list[Array] | None = [] if return_intermediates else None
            for i, blk in enumerate(blocks):
                mod_i = None if modulations is None else modulations[i]
                q_l = blk(q_l, c_l, params, windowed=windowed, modulation=mod_i)
                if outs_fb is not None:
                    outs_fb.append(q_l)
            intermediates = None if outs_fb is None else jnp.stack(outs_fb, axis=0)
        else:
            stacked, static = stack_blocks(self.blocks, "SWAAtomTransformer")

            def step(carry: Array, xs: tuple[SWAAtomBlock, Array | None]) -> tuple[Array, Array | None]:
                carry = eqx.combine(xs[0], static)(carry, c_l, params, windowed=windowed, modulation=xs[1])
                return carry, carry if return_intermediates else None

            q_l, intermediates = jax.lax.scan(step, q_l, (stacked, modulations))

        return q_l, intermediates


# --------------------------------------------------------------------------------------------------------------
# Atom <-> token maps


def scatter_atom_to_token(
    atom_features: Float[Array, "n c"],
    atom_to_token: Int[Array, " n"],
    n_tokens: int,
    atom_mask: Bool[Array, " n"],
) -> Float[Array, "l c"]:
    """Mean of the valid atoms' features per token; a token without valid atoms is zero."""
    weight = atom_mask.astype(atom_features.dtype)
    total = jax.ops.segment_sum(atom_features * weight[:, None], atom_to_token, num_segments=n_tokens)
    count = jax.ops.segment_sum(weight, atom_to_token, num_segments=n_tokens)
    return jnp.where(count[:, None] > 0, total / jnp.maximum(count, 1)[:, None], 0.0)


# --------------------------------------------------------------------------------------------------------------
# Encoder and decoder


def atom_features(
    ref_pos: Float[Array, "n 3"],
    atom_attention_mask: Array,
    ref_charge: Array,
    ref_element: Int[Array, " n"],
    ref_atom_name_chars: Int[Array, "n 4"],
) -> Float[Array, "n 389"]:
    """The 389-dim atom feature `[pos | charge | mask | element one-hot | 4 name-char one-hots]`."""
    n = ref_pos.shape[0]
    mask = atom_attention_mask.astype(jnp.float32)
    element = jax.nn.one_hot(ref_element, MAX_ATOMIC_NUMBER, dtype=jnp.float32) * mask[:, None]
    chars = jax.nn.one_hot(ref_atom_name_chars, CHAR_VOCAB_SIZE, dtype=jnp.float32) * mask[:, None, None]
    return jnp.concatenate(
        [
            ref_pos.astype(jnp.float32),
            ref_charge.astype(jnp.float32)[:, None],
            mask[:, None],
            element,
            chars.reshape(n, MAX_CHARS * CHAR_VOCAB_SIZE),
        ],
        axis=-1,
    )


class EsmFold2AtomEncoder(eqx.Module):
    """Atom features -> `atom_linear`/`atom_norm` -> SWA blocks -> per-token mean of `relu(atom_to_token_linear)`."""

    atom_linear: Linear
    atom_norm: LayerNorm
    coords_linear: Linear | None
    atom_transformer: SWAAtomTransformer
    atom_to_token_linear: Linear

    def __init__(
        self,
        d_atom: int = 128,
        d_token: int = 768,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        structure_prediction: bool = True,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k_atom, k_coords, k_transformer, k_out = jax.random.split(key, 4)
        self.atom_linear = Linear(ATOM_FEATURE_DIM, d_atom, key=k_atom, use_bias=False)
        self.atom_norm = LayerNorm(d_atom)
        self.coords_linear = (
            Linear(2 * XYZ_DIMS, d_atom, key=k_coords, use_bias=False) if structure_prediction else None
        )
        self.atom_transformer = SWAAtomTransformer(
            d_atom,
            n_blocks,
            n_heads,
            swa_window_size,
            expansion_ratio,
            spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs,
            uid_rope_base_frequency,
            key=k_transformer,
        )
        self.atom_to_token_linear = Linear(
            d_atom, d_token if structure_prediction else d_token // 2, key=k_out, use_bias=False
        )

    def embed_features(
        self,
        ref_pos: Float[Array, "n 3"],
        atom_attention_mask: Array,
        ref_space_uid: Int[Array, " n"],
        ref_charge: Array,
        ref_element: Int[Array, " n"],
        ref_atom_name_chars: Int[Array, "n 4"],
        *,
        windowed: bool = True,
    ) -> AtomBase:
        """The conditioning ``c`` and the RoPE tables: independent of the noisy coordinates and of the step."""
        feats = atom_features(ref_pos, atom_attention_mask, ref_charge, ref_element, ref_atom_name_chars)
        cos, sin = self.atom_transformer.build_rope(ref_pos, ref_space_uid)
        mask = atom_attention_mask.astype(bool)
        hw = self.atom_transformer.half_window
        comp = (
            (compute_dtype() or self.atom_transformer._sample_block().attn.Wqkv.weight.dtype)
            if self.atom_transformer.blocks
            else jnp.float32
        )
        prepare_bias = bool(self.atom_transformer.blocks) and hpf_jax.supports_windowed_biased_attention(
            comp, self.atom_transformer.head_dim
        )
        window_index = (
            build_window_index(mask, hw, cos=cos, sin=sin, prepare_bias=prepare_bias)
            if (windowed and hw > 0 and mask.shape[0] > 3 * hw)
            else None
        )
        return AtomBase(self.atom_norm(self.atom_linear(feats)), AttentionParams(cos, sin, mask, window_index))

    def encode(
        self,
        base: AtomBase,
        atom_to_token: Int[Array, " n"],
        r_l: Float[Array, "n 3"] | None = None,
        pred_r1: Float[Array, "n 3"] | None = None,
        *,
        n_tokens: int,
        return_intermediates: bool = False,
        windowed: bool = True,
        modulations: Float[Array, "b n m"] | None = None,
        modulations_compacted: bool = False,
        token_atom_index: Int[Array, "l slots"] | None = None,
        token_atom_mask: Float[Array, "l slots"] | None = None,
    ) -> AtomEncoding:
        """Run the blocks and aggregate to tokens. ``r_l`` (noisy coordinates / ``sigma``) needs ``coords_linear``."""
        q = base.c
        if self.coords_linear is not None and r_l is not None:
            if pred_r1 is None and self.coords_linear.bias is None and self.coords_linear.precision is None:
                dt = compute_dtype() or jnp.result_type(r_l.dtype, self.coords_linear.weight.dtype)
                q = q + (r_l.astype(dt) @ self.coords_linear.weight[:, :XYZ_DIMS].astype(dt).T)
            else:
                if pred_r1 is None:
                    pred_r1 = jnp.zeros_like(r_l)
                q = q + self.coords_linear(jnp.concatenate([r_l, pred_r1], axis=-1))

        q, intermediates = self.atom_transformer(
            q,
            base.c,
            base.params,
            return_intermediates=return_intermediates,
            windowed=windowed,
            modulations=modulations,
            modulations_compacted=modulations_compacted,
        )
        q_proj = jax.nn.relu(self.atom_to_token_linear(q))
        if token_atom_index is not None and token_atom_mask is not None:
            a = mean_over_token_atoms(q_proj, token_atom_index, token_atom_mask)
        else:
            a = scatter_atom_to_token(q_proj, atom_to_token, n_tokens, base.params.mask)
        return AtomEncoding(a, q, base.c, base.params, intermediates)

    def __call__(
        self,
        ref_pos: Float[Array, "n 3"],
        atom_attention_mask: Array,
        ref_space_uid: Int[Array, " n"],
        ref_charge: Array,
        ref_element: Int[Array, " n"],
        ref_atom_name_chars: Int[Array, "n 4"],
        atom_to_token: Int[Array, " n"],
        r_l: Float[Array, "n 3"] | None = None,
        pred_r1: Float[Array, "n 3"] | None = None,
        *,
        n_tokens: int,
        return_intermediates: bool = False,
        windowed: bool = True,
        token_atom_index: Int[Array, "l slots"] | None = None,
        token_atom_mask: Float[Array, "l slots"] | None = None,
    ) -> AtomEncoding:
        base = self.embed_features(
            ref_pos,
            atom_attention_mask,
            ref_space_uid,
            ref_charge,
            ref_element,
            ref_atom_name_chars,
            windowed=windowed,
        )
        return self.encode(
            base,
            atom_to_token,
            r_l,
            pred_r1,
            n_tokens=n_tokens,
            return_intermediates=return_intermediates,
            windowed=windowed,
            token_atom_index=token_atom_index,
            token_atom_mask=token_atom_mask,
        )


class EsmFold2AtomDecoder(eqx.Module):
    """Token activations -> atoms (`token_to_atom_linear`), added to the encoder's stream `q_l`, SWA blocks, `norm` and
    `output_linear` to the coordinate update `r_l`.
    """

    token_to_atom_linear: Linear
    atom_transformer: SWAAtomTransformer
    norm: LayerNorm
    output_linear: Linear

    def __init__(
        self,
        d_atom: int = 128,
        d_token: int = 768,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k_in, k_transformer, k_out = jax.random.split(key, 3)
        self.token_to_atom_linear = Linear(d_token, d_atom, key=k_in, use_bias=False)
        self.atom_transformer = SWAAtomTransformer(
            d_atom,
            n_blocks,
            n_heads,
            swa_window_size,
            expansion_ratio,
            spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs,
            uid_rope_base_frequency,
            key=k_transformer,
        )
        self.norm = LayerNorm(d_atom)
        self.output_linear = Linear(d_atom, XYZ_DIMS, key=k_out, use_bias=False)

    def __call__(
        self,
        a_i: Float[Array, "l t"],
        q_l: Float[Array, "n c"],
        c_l: Float[Array, "n c"],
        p_lm: AttentionParams,
        atom_to_token: Int[Array, " n"],
        *,
        return_intermediates: bool = False,
        windowed: bool = True,
        modulations: Float[Array, "b n m"] | None = None,
        modulations_compacted: bool = False,
    ) -> tuple[Float[Array, "n 3"], Float[Array, "b n c"] | None]:
        """``(r_update, intermediates)``; ``q_l``, ``c_l`` and ``p_lm`` are the encoder's skip outputs."""
        atom_to_token = jnp.where(p_lm.mask, atom_to_token, 0)
        q_l = q_l + self.token_to_atom_linear(a_i)[atom_to_token]
        q_l, intermediates = self.atom_transformer(
            q_l,
            c_l,
            p_lm,
            return_intermediates=return_intermediates,
            windowed=windowed,
            modulations=modulations,
            modulations_compacted=modulations_compacted,
        )
        with autocast(None):
            r_update = self.output_linear(self.norm(q_l))
        return r_update, intermediates

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.output_linear,)
