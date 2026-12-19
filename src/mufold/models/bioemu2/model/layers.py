import functools
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array

from mufold.nn.attention import project_pair_bias
from mufold.nn.chunk import map_rows, row_chunk_size
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype
from mufold.nn.transition import PackedTransition
from mufold.nn.transition import Transition as Transition


def sequential(layers: Sequence[Callable], x: Array) -> Array:
    for layer in layers:
        x = layer(x)
    return x


def norm_linear(c_in: int, c_out: int, key: Array, *, bias: bool = False) -> list[Any]:
    return [LayerNorm(c_in), Linear(c_in, c_out, key=key, use_bias=bias)]


def conditioning(c_in: int, c_out: int, key: Array) -> list[Any]:
    return [LayerNorm(c_in), eqx.nn.Lambda(jax.nn.silu), Linear(c_in, c_out, key=key)]


def ada_ln(x: Array, alpha: Array, beta: Array) -> Array:
    x32 = x.astype(jnp.float32)
    mean = x32.mean(-1, keepdims=True)
    centered = x32 - mean
    normed = centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + 1e-5)
    return (normed * (1.0 + alpha.astype(jnp.float32)) + beta.astype(jnp.float32)).astype(x.dtype)


class FourierEmbedding(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    proj: Linear

    def __init__(self, dim: int, *, key: Array) -> None:
        self.proj = Linear(1, dim, key=key)

    def __call__(self, times: Array) -> Array:
        return jnp.cos(2 * jnp.pi * self.proj(jnp.asarray(times)[..., None]))


class MultiExponentialTimeEmbedding(eqx.Module):
    taus: Array

    def __init__(self, dim: int) -> None:
        self.taus = jnp.logspace(0, 9, dim)

    def __call__(self, times: Array) -> Array:
        return jnp.exp(-jnp.asarray(times)[..., None] / self.taus)


class DampedHarmonicTimeEmbedding(eqx.Module):
    taus: Array
    quality_factors: Array

    def __init__(self, num_timescales: int) -> None:
        self.taus = jnp.logspace(0, 9, num_timescales)
        self.quality_factors = jnp.asarray([0.25, 0.5, 1.0, 2.0])

    def __call__(self, times: Array) -> Array:
        scaled = jnp.asarray(times)[..., None] / self.taus
        envelope = jnp.exp(-scaled)
        phase = 2 * jnp.pi * scaled[..., :, None] * self.quality_factors
        shape = (*scaled.shape[:-1], -1)
        return jnp.concatenate(
            [
                envelope,
                (envelope[..., None] * jnp.sin(phase)).reshape(shape),
                (envelope[..., None] * jnp.cos(phase)).reshape(shape),
            ],
            -1,
        )


class FusedRelativePositionEncoder(eqx.Module):
    embed_rel_pos: Embedding
    embed_rel_token: Embedding
    embed_same_entity: Linear
    embed_rel_chain: Embedding
    r_max: int = eqx.field(static=True)
    s_max: int = eqx.field(static=True)

    def __init__(self, token_z: int, *, key: Array, r_max: int = 32, s_max: int = 2) -> None:
        keys = jax.random.split(key, 4)
        self.r_max, self.s_max = r_max, s_max
        self.embed_rel_pos = Embedding(2 * r_max + 2, token_z, key=keys[0])
        self.embed_rel_token = Embedding(2 * r_max + 2, token_z, key=keys[1])
        self.embed_same_entity = Linear(1, token_z, key=keys[2], use_bias=False)
        self.embed_rel_chain = Embedding(2 * s_max + 2, token_z, key=keys[3])

    def row_slice(self, feats: dict[str, Array], start: Array | int, size: int) -> Array:
        asym, entity, res, sym = (feats[k] for k in ("asym_id", "entity_id", "residue_index", "sym_id"))
        n = len(asym)
        asym_i = jax.lax.dynamic_slice_in_dim(asym, start, size, axis=0)
        entity_i = jax.lax.dynamic_slice_in_dim(entity, start, size, axis=0)
        res_i = jax.lax.dynamic_slice_in_dim(res, start, size, axis=0)
        sym_i = jax.lax.dynamic_slice_in_dim(sym, start, size, axis=0)
        same_chain = asym_i[:, None] == asym[None, :]
        same_entity = entity_i[:, None] == entity[None, :]
        same_res = res_i[:, None] == res[None, :]

        tok_i = start + jnp.arange(size, dtype=jnp.int32)
        tok_j = jnp.arange(n, dtype=jnp.int32)
        pos = jnp.where(
            same_chain,
            jnp.clip(res_i[:, None] - res[None, :] + self.r_max, 0, 2 * self.r_max),
            2 * self.r_max + 1,
        )
        tok = jnp.where(
            same_chain & same_res,
            jnp.clip(tok_i[:, None] - tok_j[None, :] + self.r_max, 0, 2 * self.r_max),
            2 * self.r_max + 1,
        )
        chain = jnp.where(
            same_entity,
            jnp.clip(sym_i[:, None] - sym[None, :] + self.s_max, 0, 2 * self.s_max),
            2 * self.s_max + 1,
        )
        return (
            self.embed_rel_pos(pos)
            + self.embed_rel_token(tok)
            + self.embed_same_entity(same_entity[..., None].astype(jnp.float32))
            + self.embed_rel_chain(chain)
        )

    def __call__(
        self,
        feats: dict[str, Array],
        *,
        row_slice: tuple[Array | int, int] | None = None,
        row_chunk: int | None = None,
    ) -> Array:
        if row_slice is not None:
            start, size = row_slice
            return self.row_slice(feats, start, size)
        n = int(feats["asym_id"].shape[0])
        c_z = int(self.embed_rel_pos.weight.shape[-1])
        rc = row_chunk if row_chunk is not None else row_chunk_size(n, n * c_z * 4, budget=64 << 20)
        return map_rows(n, lambda i0, sz: self.row_slice(feats, i0, sz), chunk_size=rc)


def window_indices(n: int, w: int, h: int) -> tuple[Array, Array]:
    idx = jnp.arange(n // w)[:, None] * w + jnp.arange(h)[None] - (h - w) // 2
    return jnp.clip(idx, 0, n - 1), (idx >= 0) & (idx < n)


def window_keys(x: Array, w: int, h: int, *, fill: float | int = 0) -> Array:
    idx, valid = window_indices(len(x), w, h)
    return jnp.where(valid[(...,) + (None,) * (x.ndim - 1)], x[idx], fill)


def broadcast_tokens(x: Array, ids: Array, mask: Array) -> Array:
    return jnp.where(mask[:, None], x[jnp.maximum(ids, 0)], 0)


def broadcast_projection(project: Callable[[Array], Array], x: Array, ids: Array, mask: Array) -> Array:
    """Project token conditioning before gathering repeated copies at atoms."""
    projected = project(jnp.pad(x, ((0, 1), (0, 0))))
    return projected[jnp.where(mask, jnp.maximum(ids, 0), len(x))]


def gather_centers(x: Array, ids: Array, mask: Array) -> Array:
    return jnp.where(mask[:, None], x[jnp.maximum(ids, 0)], 0)


class AttentionPairBias(eqx.Module):
    norm_s: LayerNorm | None
    proj_qkv: Linear
    proj_q_bias: Array
    proj_g: Linear
    norm_z: LayerNorm
    proj_z: Linear
    proj_o: Linear
    num_heads: int = eqx.field(static=True)
    window: tuple[int, int] | None = eqx.field(static=True)

    def __init__(
        self,
        c_s: int,
        c_z: int,
        num_heads: int,
        *,
        key: Array,
        initial_norm: bool = False,
        window: tuple[int, int] | None = None,
    ) -> None:
        keys = jax.random.split(key, 4)
        self.norm_s = LayerNorm(c_s) if initial_norm else None
        self.proj_qkv = Linear(c_s, 3 * c_s, key=keys[0], use_bias=False)
        self.proj_q_bias = jnp.zeros(c_s)
        self.proj_g = Linear(c_s, c_s, key=keys[1], use_bias=False)
        self.norm_z = LayerNorm(c_z, create_offset=False)
        self.proj_z = Linear(c_z, num_heads, key=keys[2], use_bias=False)
        self.proj_o = Linear(c_s, c_s, key=keys[3], use_bias=False)
        self.num_heads, self.window = num_heads, window

    def compute_pair_bias(self, z: Array, *, out_dtype: Any | None = None) -> Array:
        if self.window is None and z.ndim == 3:
            return project_pair_bias(z, self.norm_z, self.proj_z, out_dtype=out_dtype, heads_first=True)
        out = jnp.moveaxis(self.proj_z(self.norm_z(z)), -1, 0 if self.window is None else 1)
        return out if out_dtype is None or out.dtype == out_dtype else out.astype(out_dtype)

    def __call__(
        self,
        s: Array,
        z: Array,
        mask: Array,
        *,
        pair_bias: Array | None = None,
        bias_includes_mask: bool = False,
    ) -> Array:
        s = s if self.norm_s is None else self.norm_s(s)
        n, c = s.shape
        if (
            self.proj_qkv.precision is None
            and self.proj_g.precision is None
            and self.proj_qkv.bias is None
            and self.proj_g.bias is None
        ):
            w_qkvg = jnp.concatenate([self.proj_qkv.weight, self.proj_g.weight], axis=0)
            s_c, w_c = cast(s, w_qkvg)
            q, k, v, gate_lin = jnp.split(s_c @ w_c.T, 4, axis=-1)
        else:
            q, k, v = jnp.split(self.proj_qkv(s), 3, axis=-1)
            gate_lin = self.proj_g(s)
        heads, d = self.num_heads, c // self.num_heads
        use_fused = compute_dtype() == jnp.bfloat16 and jax.config.jax_default_matmul_precision is None
        bias = self.compute_pair_bias(z) if pair_bias is None else pair_bias
        if self.window is None:
            q = q + self.proj_q_bias
            q, k, v = (x.reshape(n, heads, d) for x in (q, k, v))
            out = _masked_pair_attention(
                q, k, v, bias, mask, d=d, use_fused=use_fused, bias_includes_mask=bias_includes_mask
            ).reshape(n, c)
            return self.proj_o(jax.nn.sigmoid(gate_lin) * out)
        w, h = self.window
        if use_fused and hpf_jax.supports_windowed_biased_attention(compute_dtype(), d) and n % w == 0:
            out = hpf_jax.windowed_biased_attention(
                q.reshape(n, heads, d),
                k.reshape(n, heads, d),
                v.reshape(n, heads, d),
                bias,
                mask,
                window_queries=w,
                window_keys=h,
                scale=d**-0.5,
                q_bias=self.proj_q_bias,
                gate=gate_lin.reshape(n, heads, d),
            ).reshape(n, c)
            return self.proj_o(out)
        q = (q + self.proj_q_bias).reshape(n // w, w, heads, d)
        k, v = (window_keys(x, w, h).reshape(n // w, h, heads, d) for x in (k, v))
        valid = window_keys(mask, w, h)
        out = _masked_pair_attention(q, k, v, bias, valid, d=d, use_fused=use_fused).reshape(n, c)
        return self.proj_o(jax.nn.sigmoid(gate_lin) * out)


def _masked_pair_attention(
    q: Array,
    k: Array,
    v: Array,
    bias: Array,
    mask: Array,
    *,
    d: int,
    use_fused: bool,
    bias_includes_mask: bool = False,
) -> Array:
    if use_fused:
        k = jnp.where(mask[..., None, None], k, 0.0)
        v = jnp.where(mask[..., None, None], v, 0.0)
        masked_bias = (
            bias if bias_includes_mask else hpf_jax.prepare_attention_bias(bias, mask[..., None, None, :], neg_inf=-1e6)
        )
        if q.ndim == 3:
            return hpf_jax.biased_attention(q[None], k[None], v[None], masked_bias[None], None, scale=d**-0.5)[
                0
            ].astype(q.dtype)
        return hpf_jax.biased_attention(q, k, v, masked_bias, None, scale=d**-0.5).astype(q.dtype)
    attn = jnp.einsum("...ihd,...jhd->...hij", q, k) / d**0.5
    logits = (attn + bias).astype(jnp.float32)
    if not bias_includes_mask:
        logits = jnp.where(mask[..., None, None, :], logits, -1e6)
    weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
    return jnp.einsum("...hij,...jhd->...ihd", weights, v)


@functools.partial(jax.jit, inline=False)
def hpf_indexed_atom_pre(
    a: Array, mod_tok: Array, ids: Array, wqkvg: Array, lns_scale: Array
) -> tuple[Array, Array, Array, Array]:
    mod = mod_tok[ids]
    aa, ab = mod[..., :128], mod[..., 128:256]
    x = lns_scale * ada_ln(a, aa, ab)
    qkvg = (x.astype(wqkvg.dtype) @ wqkvg.T).reshape(*a.shape[:-1], 4, 4, 32)
    return qkvg[..., 0, :, :], qkvg[..., 1, :, :], qkvg[..., 2, :, :], qkvg[..., 3, :, :]


@functools.partial(jax.jit, inline=False)
def hpf_indexed_atom_post(
    attn_out: Array,
    a: Array,
    mod_tok: Array,
    ids: Array,
    wo: Array,
    wup: Array,
    wdn: Array,
    lns_scale: Array,
) -> Array:
    mod = mod_tok[ids]
    ag, ma, mb, mg = mod[..., 256:384], mod[..., 384:512], mod[..., 512:640], mod[..., 640:768]
    x = a + ag * (attn_out.reshape(*a.shape[:-1], 128).astype(wo.dtype) @ wo.T)
    y = lns_scale * ada_ln(x, ma, mb)
    h1, h2 = jnp.split(y.astype(wup.dtype) @ wup.T, 2, axis=-1)
    return x + mg * ((jax.nn.silu(h1) * h2).astype(wdn.dtype) @ wdn.T)


@functools.partial(jax.jit, inline=False)
def hpf_indexed_token_pre(
    a: Array, mod: Array, mask: Array, wqkvg: Array, q_bias: Array, lns_scale: Array
) -> tuple[Array, Array, Array, Array]:
    aa, ab = mod[..., :768], mod[..., 768:1536]
    x = lns_scale * ada_ln(a, aa, ab)
    q, k, v, g = jnp.split(x.astype(wqkvg.dtype) @ wqkvg.T, 4, axis=-1)
    q = (q + q_bias.astype(q.dtype)).reshape(*a.shape[:-1], 16, 48)
    k = jnp.where(mask[..., None], k, 0.0).reshape(*a.shape[:-1], 16, 48)
    v = jnp.where(mask[..., None], v, 0.0).reshape(*a.shape[:-1], 16, 48)
    return q, k, v, jax.nn.sigmoid(g)


@functools.partial(jax.jit, inline=False)
def hpf_indexed_token_post(
    attn_out: Array,
    g_sig: Array,
    a: Array,
    mod: Array,
    wo: Array,
    wup: Array,
    wdn: Array,
    lns_scale: Array,
) -> Array:
    ag, ma, mb, mg = mod[..., 1536:2304], mod[..., 2304:3072], mod[..., 3072:3840], mod[..., 3840:4608]
    x = a + ag * ((g_sig * attn_out).astype(wo.dtype) @ wo.T)
    y = lns_scale * ada_ln(x, ma, mb)
    h1, h2 = jnp.split(y.astype(wup.dtype) @ wup.T, 2, axis=-1)
    return x + mg * ((jax.nn.silu(h1) * h2).astype(wdn.dtype) @ wdn.T)


def _attn_is_fusable(attn: AttentionPairBias) -> bool:
    return (
        attn.norm_s is None
        and attn.proj_qkv.precision is None
        and attn.proj_g.precision is None
        and attn.proj_o.precision is None
        and attn.proj_qkv.bias is None
        and attn.proj_g.bias is None
        and attn.proj_o.bias is None
    )


class AttentionLayer(eqx.Module):
    pair_bias_attn: AttentionPairBias

    def __init__(
        self, dim: int, dim_pairwise: int, heads: int, *, key: Array, window: tuple[int, int] | None = None
    ) -> None:
        self.pair_bias_attn = AttentionPairBias(dim, dim_pairwise, heads, key=key, window=window)

    def compute_pair_bias(self, pairs: Array, *, out_dtype: Any | None = None) -> Array:
        return self.pair_bias_attn.compute_pair_bias(pairs, out_dtype=out_dtype)

    def __call__(
        self,
        x: Array,
        pairs: Array,
        mask: Array,
        *,
        pair_bias: Array | None = None,
        bias_includes_mask: bool = False,
    ) -> Array:
        return self.pair_bias_attn(x, pairs, mask, pair_bias=pair_bias, bias_includes_mask=bias_includes_mask)


class SlidingWindowAttentionLayer(eqx.Module):
    attention_layer: AttentionLayer

    def __init__(self, dim: int, dim_pairwise: int, heads: int, window: tuple[int, int], *, key: Array) -> None:
        self.attention_layer = AttentionLayer(dim, dim_pairwise, heads, key=key, window=window)

    def compute_pair_bias(self, pairs: Array, *, out_dtype: Any | None = None) -> Array:
        return self.attention_layer.compute_pair_bias(pairs, out_dtype=out_dtype)

    def __call__(
        self,
        x: Array,
        pairs: Array,
        mask: Array,
        *,
        pair_bias: Array | None = None,
        bias_includes_mask: bool = False,
    ) -> Array:
        return self.attention_layer(x, pairs, mask, pair_bias=pair_bias, bias_includes_mask=bias_includes_mask)


def _transition_weights_if_bf16_fusable(tr: Any, c_in: int, hidden: int) -> tuple[Array, Array] | None:
    if tr.norm is not None or tr.fc3.bias is not None or tr.fc3.precision is not None:
        return None
    if isinstance(tr, PackedTransition):
        w_up = jnp.asarray(tr.fc12_weight)
    elif (
        isinstance(tr, Transition)
        and tr.fc1.bias is None
        and tr.fc2.bias is None
        and tr.fc1.precision is None
        and tr.fc2.precision is None
    ):
        w_up = jnp.concatenate([tr.fc1.weight, tr.fc2.weight], axis=0)
    else:
        return None
    if w_up.shape != (2 * hidden, c_in) or tr.fc3.weight.shape != (c_in, hidden):
        return None
    return w_up, tr.fc3.weight


class ConditionedTransformerLayer(eqx.Module):
    cond: list[Any]
    attention: AttentionLayer | SlidingWindowAttentionLayer
    transition: Transition

    def __init__(
        self,
        dim: int,
        dim_pairwise: int,
        dim_cond: int,
        heads: int,
        transition_hidden: int,
        *,
        key: Array,
        window: tuple[int, int] | None = None,
    ) -> None:
        keys = jax.random.split(key, 3)
        self.cond = conditioning(dim_cond, 6 * dim, keys[0])
        self.attention = (
            AttentionLayer(dim, dim_pairwise, heads, key=keys[1])
            if window is None
            else SlidingWindowAttentionLayer(dim, dim_pairwise, heads, window, key=keys[1])
        )
        self.transition = Transition(dim, transition_hidden, key=keys[2], use_norm=False)

    def compute_pair_bias(self, pairs: Array, *, out_dtype: Any | None = None) -> Array:
        return self.attention.compute_pair_bias(pairs, out_dtype=out_dtype)

    def compute_modulation(self, c: Array) -> Array:
        return sequential(self.cond, c)

    def __call__(
        self,
        x: Array,
        pairs: Array,
        c: Array,
        mask: Array,
        *,
        lns_scale: Array | float = 1.0,
        pair_bias: Array | None = None,
        modulation: Array | None = None,
        atom_ids: Array | None = None,
        bias_includes_mask: bool = False,
    ) -> Array:
        if x.ndim == 2 and jax.config.jax_default_matmul_precision is None:
            lns = jnp.asarray(lns_scale, jnp.float32)
            if isinstance(self.attention, SlidingWindowAttentionLayer) and x.shape[-1] == 128 and atom_ids is not None:
                attn = self.attention.attention_layer.pair_bias_attn
                tr_w = _transition_weights_if_bf16_fusable(self.transition, 128, 512)
                comp = compute_dtype() or jnp.result_type(x.dtype, attn.proj_qkv.weight.dtype)
                if (
                    modulation is not None
                    and tr_w is not None
                    and _attn_is_fusable(attn)
                    and attn.num_heads == 4
                    and attn.window is not None
                    and x.shape[0] % attn.window[0] == 0
                    and hpf_jax.supports_windowed_biased_attention(comp, 32)
                ):
                    w_qkvg = jnp.concatenate([attn.proj_qkv.weight, attn.proj_g.weight], axis=0).astype(comp)
                    w_up, w_dn = tr_w[0].astype(comp), tr_w[1].astype(comp)
                    wo = attn.proj_o.weight.astype(comp)
                    q, k, v, g = hpf_indexed_atom_pre(x, modulation, atom_ids, w_qkvg, lns)
                    bias = attn.compute_pair_bias(pairs) if pair_bias is None else pair_bias
                    w_q, w_k = attn.window
                    attn_out = hpf_jax.windowed_biased_attention(
                        q,
                        k,
                        v,
                        bias,
                        mask,
                        window_queries=w_q,
                        window_keys=w_k,
                        scale=32**-0.5,
                        q_bias=attn.proj_q_bias,
                        gate=g,
                    ).reshape(x.shape[0], 128)
                    return hpf_indexed_atom_post(attn_out, x, modulation, atom_ids, wo, w_up, w_dn, lns)
            elif isinstance(self.attention, AttentionLayer) and x.shape[-1] == 768:
                attn = self.attention.pair_bias_attn
                tr_w = _transition_weights_if_bf16_fusable(self.transition, 768, 3072)
                if tr_w is not None and _attn_is_fusable(attn) and attn.num_heads == 16 and attn.window is None:
                    comp = compute_dtype() or jnp.result_type(x.dtype, attn.proj_qkv.weight.dtype)
                    mod = self.compute_modulation(c) if modulation is None else modulation
                    w_qkvg = jnp.concatenate([attn.proj_qkv.weight, attn.proj_g.weight], axis=0).astype(comp)
                    w_up, w_dn = tr_w[0].astype(comp), tr_w[1].astype(comp)
                    wo = attn.proj_o.weight.astype(comp)
                    q, k, v, g_sig = hpf_indexed_token_pre(x, mod, mask, w_qkvg, attn.proj_q_bias.astype(comp), lns)
                    bias = attn.compute_pair_bias(pairs) if pair_bias is None else pair_bias
                    attn_bias = (
                        bias
                        if bias_includes_mask
                        else hpf_jax.prepare_attention_bias(bias, mask[None, None, :], neg_inf=-1e6)
                    )
                    attn_out = hpf_jax.biased_attention(
                        q[None], k[None], v[None], attn_bias[None], None, scale=48**-0.5
                    ).reshape(x.shape[0], 768)
                    return hpf_indexed_token_post(attn_out, g_sig, x, mod, wo, w_up, w_dn, lns)
        mod = self.compute_modulation(c) if modulation is None else modulation
        if atom_ids is not None:
            mod = mod[atom_ids]
        aa, ab, ag, ma, mb, mg = jnp.split(mod, 6, axis=-1)
        x = x + ag * self.attention(
            lns_scale * ada_ln(x, aa, ab), pairs, mask, pair_bias=pair_bias, bias_includes_mask=bias_includes_mask
        )
        return x + mg * self.transition(lns_scale * ada_ln(x, ma, mb))


class ConditionedSlidingWindowTransformerLayer(eqx.Module):
    transformer_layer: ConditionedTransformerLayer

    def __init__(
        self,
        dim: int,
        dim_pairwise: int,
        dim_cond: int,
        heads: int,
        transition_hidden: int,
        window: tuple[int, int],
        *,
        key: Array,
    ) -> None:
        self.transformer_layer = ConditionedTransformerLayer(
            dim,
            dim_pairwise,
            dim_cond,
            heads,
            transition_hidden,
            key=key,
            window=window,
        )

    def compute_pair_bias(self, pairs: Array) -> Array:
        return self.transformer_layer.compute_pair_bias(pairs)

    def compute_modulation(self, c: Array) -> Array:
        return self.transformer_layer.compute_modulation(c)

    def __call__(
        self,
        x: Array,
        pairs: Array,
        c: Array,
        mask: Array,
        *,
        lns_scale: Array | float = 1.0,
        pair_bias: Array | None = None,
        modulation: Array | None = None,
        atom_ids: Array | None = None,
    ) -> Array:
        return self.transformer_layer(
            x,
            pairs,
            c,
            mask,
            lns_scale=lns_scale,
            pair_bias=pair_bias,
            modulation=modulation,
            atom_ids=atom_ids,
        )
