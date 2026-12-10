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
    RMS_EPS,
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
from mufold.models.esmfold2.model._atom_attention import rotate_half as rotate_half
from mufold.nn.kernels import cuda_dt_op, cuda_rt_available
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
        self, x: Float[Array, "n c"], params: AttentionParams, *, windowed: bool = True, compacted: bool = False
    ) -> Float[Array, "n c"]:
        n = x.shape[0]
        if (
            cuda_rt_available()
            and compute_dtype() == jnp.bfloat16
            and self.head_dim == 32
            and self.Wqkv.bias is None
            and self.gate_proj.bias is None
            and self.Wqkv.precision is None
            and self.gate_proj.precision is None
            and jax.config.jax_default_matmul_precision is None
        ):
            w_qkvg = jnp.concatenate([self.Wqkv.weight, self.gate_proj.weight], axis=0).astype(jnp.bfloat16)
            qkvg = (x.astype(jnp.bfloat16) @ w_qkvg.T).reshape(n, 4, self.n_heads, self.head_dim)
            rope_fn = cuda_dt_op(
                "supports_rmsnorm_rope_3d_qkvg",
                "rmsnorm_rope_3d_qkvg",
                fallback_flag="has_rmsnorm_rope_3d_qkvg_bf16",
                fallback_op="rmsnorm_rope_3d_qkvg_bf16",
            )
            if rope_fn is not None:
                q, k, v, g = rope_fn(qkvg, params.cos, params.sin, eps=RMS_EPS)
            else:
                q, k, v, g = qkvg[:, 0], qkvg[:, 1], qkvg[:, 2], qkvg[:, 3]
                q = apply_rotary_emb_3d(rms_norm(q), params.cos, params.sin)
                k = apply_rotary_emb_3d(rms_norm(k), params.cos, params.sin)

            if (
                compacted
                and windowed
                and n > 3 * self.half_window
                and params.window_index is not None
                and params.window_index.allowed_bias is not None
                and hasattr(hpf_jax, "windowed_biased_attention")
            ):
                wi = params.window_index
                block = max(self.half_window, 1)
                n_blocks = -(-n // block)
                n_padded = n_blocks * block
                width = block + 2 * self.half_window
                if wi.allowed.shape == (n_blocks, block, width):
                    bias_h = wi.allowed_bias
                    assert bias_h is not None
                    if bias_h.shape[1] != self.n_heads:
                        bias_h = jnp.broadcast_to(bias_h, (n_blocks, self.n_heads, block, width))
                    pad_n = n_padded - n
                    if pad_n > 0:
                        pad_cfg = ((0, pad_n), (0, 0), (0, 0))
                        q_in = jnp.pad(q, pad_cfg)
                        k_in = jnp.pad(k, pad_cfg)
                        v_in = jnp.pad(v, pad_cfg)
                        g_in = jnp.pad(g, pad_cfg)
                    else:
                        q_in, k_in, v_in, g_in = q, k, v, g
                    out = hpf_jax.windowed_biased_attention(
                        q_in,
                        k_in,
                        v_in,
                        bias_h,
                        None,
                        window_queries=block,
                        window_keys=width,
                        scale=self.scale,
                        gate=g_in,
                    )[:n]
                    out = jnp.where(wi.valid_compacted[:, None, None], out, jnp.zeros((), out.dtype))
                    return self.out_proj(out.reshape(n, -1))

            if windowed and n > 3 * self.half_window:
                out = windowed_band_attention(
                    q, k, v, params.mask, self.half_window, self.scale, window_index=params.window_index
                )
            else:
                out = dense_band_attention(q, k, v, params.mask, self.half_window, self.scale)
            return self.out_proj((out * jax.nn.sigmoid(g)).reshape(n, -1))

        q, k, v = jnp.moveaxis(self.Wqkv(x).reshape(n, 3, self.n_heads, self.head_dim), 1, 0)
        q, k = rms_norm(q), rms_norm(k)
        q = apply_rotary_emb_3d(q, params.cos, params.sin)
        k = apply_rotary_emb_3d(k, params.cos, params.sin)

        input_dtype = q.dtype
        if input_dtype not in (jnp.float16, jnp.bfloat16):
            q, k, v = q.astype(jnp.bfloat16), k.astype(jnp.bfloat16), v.astype(jnp.bfloat16)

        if windowed and n > 3 * self.half_window:
            out = windowed_band_attention(
                q, k, v, params.mask, self.half_window, self.scale, window_index=params.window_index
            )
        else:
            out = dense_band_attention(q, k, v, params.mask, self.half_window, self.scale)

        out = out.astype(input_dtype).reshape(n, -1)
        return self.out_proj(out * jax.nn.sigmoid(self.gate_proj(x)))


def _fused_swa_ops(
    block: "SWAAtomBlock",
    window_index: WindowIndex | None,
    *,
    d_atom: int,
    n_orig: int,
    windowed: bool,
) -> tuple[Any, Any] | None:
    """Return ``(pre_fn, post_fn)`` iff every fused SWA atom-block precondition holds."""
    if not (
        windowed
        and cuda_rt_available()
        and window_index is not None
        and window_index.allowed_bias is not None
        and window_index.cos_compacted_pad is not None
        and window_index.sin_compacted_pad is not None
        and window_index.valid_compacted_pad is not None
        and n_orig > 3 * block.attn.half_window
        and compute_dtype() == jnp.bfloat16
        and jax.config.jax_default_matmul_precision is None
        and block.attn.n_heads == 4
        and block.attn.head_dim == 32
        and d_atom == 128
        and block.ffn.w_up.weight.shape[-2:] == (512, 128)
        and block.ffn.w_down.weight.shape[-2:] == (128, 256)
        and block.attn.Wqkv.bias is None
        and block.attn.gate_proj.bias is None
        and block.attn.out_proj.bias is None
        and block.ffn.w_up.bias is None
        and block.ffn.w_down.bias is None
        and block.attn.Wqkv.precision is None
        and block.attn.gate_proj.precision is None
        and block.attn.out_proj.precision is None
        and block.ffn.w_up.precision is None
        and block.ffn.w_down.precision is None
        and hasattr(hpf_jax, "windowed_biased_attention")
    ):
        return None
    pre_fn = cuda_dt_op(
        "supports_swa_atom",
        "swa_atom_pre",
        fallback_flag="has_dt_swa_atom_bf16",
        fallback_op="dt_swa_atom_pre_bf16",
    )
    post_fn = cuda_dt_op(
        "supports_swa_atom",
        "swa_atom_post",
        fallback_flag="has_dt_swa_atom_bf16",
        fallback_op="dt_swa_atom_post_bf16",
    )
    if pre_fn is None or post_fn is None:
        return None
    return pre_fn, post_fn


def _can_fuse_swa_block(
    block: "SWAAtomBlock",
    window_index: WindowIndex | None,
    *,
    d_atom: int,
    n_orig: int,
    windowed: bool,
) -> bool:
    return _fused_swa_ops(block, window_index, d_atom=d_atom, n_orig=n_orig, windowed=windowed) is not None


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
        compacted: bool = False,
        compacted_padded: bool = False,
        w_qkvg: Float[Array, "4c c"] | None = None,
    ) -> Float[Array, "n c"]:
        fused_ops = (
            _fused_swa_ops(
                self,
                params.window_index,
                d_atom=int(x.shape[-1]),
                n_orig=int(params.window_index.source.shape[0]),
                windowed=windowed,
            )
            if compacted_padded and modulation is not None and params.window_index is not None
            else None
        )
        if fused_ops is not None:
            pre_fn, post_fn = fused_ops
            wi = params.window_index
            assert wi is not None
            assert wi.allowed_bias is not None
            assert wi.cos_compacted_pad is not None
            assert wi.sin_compacted_pad is not None
            assert wi.valid_compacted_pad is not None
            assert modulation is not None
            n_blocks, block, width = wi.allowed.shape
            bias_h = wi.allowed_bias
            if bias_h.shape[1] != self.attn.n_heads:
                bias_h = jnp.broadcast_to(bias_h, (n_blocks, self.attn.n_heads, block, width))
            w_packed = (
                w_qkvg
                if w_qkvg is not None
                else jnp.concatenate([self.attn.Wqkv.weight, self.attn.gate_proj.weight], axis=0).astype(jnp.bfloat16)
            )
            q, k, v, g = pre_fn(x, modulation, w_packed, wi.cos_compacted_pad, wi.sin_compacted_pad, eps=RMS_EPS)
            out = hpf_jax.windowed_biased_attention(
                q,
                k,
                v,
                bias_h,
                None,
                window_queries=int(block),
                window_keys=int(width),
                scale=self.attn.scale,
                gate=g,
            )
            return post_fn(
                out,
                x,
                modulation,
                wi.valid_compacted_pad,
                self.attn.out_proj.weight,
                self.ffn.w_up.weight,
                self.ffn.w_down.weight,
                eps=RMS_EPS,
            )

        if modulation is None:
            silu, projection = self.adaln_modulation
            modulation = projection(silu(c_l))
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = jnp.split(modulation, 6, axis=-1)
        x = x + gate_a * self.attn(
            rms_norm(x) * (1 + scale_a) + shift_a, params, windowed=windowed, compacted=compacted
        )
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
        if _can_fuse_swa_block(
            self._sample_block(),
            window_index,
            d_atom=int(c_l.shape[-1]),
            n_orig=int(c_l.shape[0]),
            windowed=windowed,
        ):
            assert window_index is not None
            assert window_index.cos_compacted_pad is not None
            mods = mods[:, window_index.source]
            n_padded = int(window_index.cos_compacted_pad.shape[0])
            pad_n = n_padded - int(mods.shape[1])
            if pad_n > 0:
                mods = jnp.pad(mods, ((0, 0), (0, pad_n), (0, 0)))
            mods = mods.astype(jnp.bfloat16)
        return mods

    def precompute_w_qkvg(self) -> Float[Array, "b 4c c"] | None:
        """Pre-pack ``[Wqkv.weight, gate_proj.weight]`` per block once across denoising steps."""
        if not self.blocks or not cuda_rt_available() or compute_dtype() != jnp.bfloat16:
            return None
        blocks = self.blocks
        if not isinstance(blocks, Stacked):
            blocks = Stacked(*stack_blocks(blocks, "SWAAtomTransformer"))
        return blocks.map(
            lambda block: jnp.concatenate([block.attn.Wqkv.weight, block.attn.gate_proj.weight], axis=0).astype(
                jnp.bfloat16
            )
        )

    def __call__(
        self,
        q_l: Float[Array, "n c"],
        c_l: Float[Array, "n c"],
        params: AttentionParams,
        *,
        return_intermediates: bool = False,
        windowed: bool = True,
        modulations: Float[Array, "b n m"] | None = None,
        w_qkvgs: Float[Array, "b 4c c"] | None = None,
    ) -> tuple[Float[Array, "n c"], Float[Array, "b n c"] | None]:
        if not self.blocks:
            return q_l, None
        n_blocks = len(self.blocks)
        n_orig = int(q_l.shape[0])
        wi = params.window_index
        use_compact = (
            windowed
            and wi is not None
            and wi.allowed_bias is not None
            and cuda_rt_available()
            and n_orig > 3 * self.half_window
            and self.head_dim == 32
            and hasattr(hpf_jax, "windowed_biased_attention")
        )
        use_compact_pad = (
            use_compact
            and wi is not None
            and wi.cos_compacted_pad is not None
            and modulations is not None
            and int(modulations.shape[1]) == int(wi.cos_compacted_pad.shape[0])
            and _can_fuse_swa_block(
                self._sample_block(),
                wi,
                d_atom=int(q_l.shape[-1]),
                n_orig=n_orig,
                windowed=windowed,
            )
        )
        if use_compact_pad:
            assert wi is not None
            assert wi.cos_compacted_pad is not None
            n_padded = int(wi.cos_compacted_pad.shape[0])
            pad_n = n_padded - n_orig
            q_l = q_l[wi.source]
            if pad_n > 0:
                q_l = jnp.pad(q_l, ((0, pad_n), (0, 0)))
        elif use_compact:
            assert wi is not None
            q_l = q_l[wi.source]
            c_l = c_l[wi.source]
            params = AttentionParams(params.cos[wi.source], params.sin[wi.source], wi.valid_compacted, wi)
            if modulations is not None and int(modulations.shape[1]) == n_orig:
                modulations = modulations[:, wi.source]

        def _uncompact(t: Array) -> Array:
            assert wi is not None
            if use_compact_pad:
                return t[:n_orig][wi.position]
            return t[wi.position]

        if n_blocks <= 4:
            if isinstance(self.blocks, Stacked):
                stacked, static = self.blocks.params, self.blocks.static
                blocks = [eqx.combine(jax.tree.map(lambda x, idx=i: x[idx], stacked), static) for i in range(n_blocks)]
            else:
                blocks = self.blocks
            outs: list[Array] | None = [] if return_intermediates else None
            for i, block in enumerate(blocks):
                mod = None if modulations is None else modulations[i]
                wqkvg = None if w_qkvgs is None else w_qkvgs[i]
                q_l = block(
                    q_l,
                    c_l,
                    params,
                    windowed=windowed,
                    modulation=mod,
                    compacted=use_compact,
                    compacted_padded=use_compact_pad,
                    w_qkvg=wqkvg,
                )
                if outs is not None:
                    outs.append(_uncompact(q_l) if (use_compact and wi is not None) else q_l)
            if use_compact and wi is not None:
                q_l = _uncompact(q_l)
            return q_l, None if outs is None else jnp.stack(outs, axis=0)
        stacked, static = stack_blocks(self.blocks, "SWAAtomTransformer")

        def step(carry: Array, xs: tuple[SWAAtomBlock, Array | None, Array | None]) -> tuple[Array, Array | None]:
            block_params, mod, wqkvg = xs
            carry = eqx.combine(block_params, static)(
                carry,
                c_l,
                params,
                windowed=windowed,
                modulation=mod,
                compacted=use_compact,
                compacted_padded=use_compact_pad,
                w_qkvg=wqkvg,
            )
            return carry, carry if return_intermediates else None

        q_l, intermediates = jax.lax.scan(step, q_l, (stacked, modulations, w_qkvgs))
        if use_compact and wi is not None:
            q_l = _uncompact(q_l)
            if intermediates is not None:
                intermediates = (
                    intermediates[:, :n_orig][:, wi.position] if use_compact_pad else intermediates[:, wi.position]
                )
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
        window_index = (
            build_window_index(mask, hw, n_heads=self.atom_transformer.n_heads)
            if (windowed and hw > 0 and mask.shape[0] > 3 * hw)
            else None
        )
        if window_index is not None and cuda_rt_available():
            n_padded = int(window_index.allowed.shape[0]) * int(window_index.allowed.shape[1])
            pad_n = n_padded - int(mask.shape[0])
            cos_cp = cos[window_index.source]
            sin_cp = sin[window_index.source]
            val_cp = window_index.valid_compacted
            if pad_n > 0:
                cos_cp = jnp.pad(cos_cp, ((0, pad_n), (0, 0)))
                sin_cp = jnp.pad(sin_cp, ((0, pad_n), (0, 0)))
                val_cp = jnp.pad(val_cp, ((0, pad_n),))
            window_index = window_index._replace(
                valid_compacted_pad=val_cp,
                cos_compacted_pad=cos_cp,
                sin_compacted_pad=sin_cp,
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
        w_qkvgs: Float[Array, "b 4c c"] | None = None,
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
            w_qkvgs=w_qkvgs,
        )
        a = scatter_atom_to_token(jax.nn.relu(self.atom_to_token_linear(q)), atom_to_token, n_tokens, base.params.mask)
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
        w_qkvgs: Float[Array, "b 4c c"] | None = None,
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
            w_qkvgs=w_qkvgs,
        )
        with autocast(None):
            r_update = self.output_linear(self.norm(q_l))
        return r_update, intermediates

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.output_linear,)
