import copy
import math
from collections.abc import Callable
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, PyTree

from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.nn import LayerNorm, chunk_size, chunked
from mufold.nn.attention import dot_product_attention
from mufold.nn.kernels import FUSED, TriangleKernel, load_fused, resolve_triattn_kernel
from mufold.nn.precision import cast as cast_projection

__all__ = [
    "Attention",
    "GlobalAttention",
    "MSAColumnAttention",
    "MSAColumnGlobalAttention",
    "MSARowAttentionWithPairBias",
    "Softmax",
    "TriangleAttention",
    "with_softmax",
]

type Softmax = Literal["deepmind", "colabfold"]


def _glorot(key: PRNGKeyArray, shape: tuple[int, ...]) -> Array:
    fan_in, fan_out = shape[0], math.prod(shape[1:])
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit)


def _head_dims(config: Config, q_channels: int, m_channels: int) -> tuple[int, int, int]:
    num_head = config.num_head
    key_dim = config.get("key_dim", q_channels)
    value_dim = config.get("value_dim", m_channels)
    assert key_dim % num_head == 0
    assert value_dim % num_head == 0
    return num_head, key_dim // num_head, value_dim // num_head


class Attention(eqx.Module):
    query_w: Float[Array, "c_q h d_k"]
    key_w: Float[Array, "c_m h d_k"]
    value_w: Float[Array, "c_m h d_v"]
    gating_w: Float[Array, "c_q h d_v"] | None
    gating_b: Float[Array, "h d_v"] | None
    output_w: Float[Array, "h d_v c_o"]
    output_b: Float[Array, " c_o"]
    softmax: Softmax = eqx.field(static=True, default="deepmind")

    def __init__(
        self,
        config: Config,
        q_channels: int,
        m_channels: int,
        output_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        num_head, key_dim, value_dim = _head_dims(config, q_channels, m_channels)
        kq, kk, kv = jax.random.split(key, 3)
        self.query_w = _glorot(kq, (q_channels, num_head, key_dim))
        self.key_w = _glorot(kk, (m_channels, num_head, key_dim))
        self.value_w = _glorot(kv, (m_channels, num_head, value_dim))
        if config.gating:
            self.gating_w = jnp.zeros((q_channels, num_head, value_dim))
            self.gating_b = jnp.ones((num_head, value_dim))
        else:
            self.gating_w = self.gating_b = None
        self.output_w = jnp.zeros((num_head, value_dim, output_dim))
        self.output_b = jnp.zeros((output_dim,))

    def project(
        self, q_data: Float[Array, "... q c_q"], m_data: Float[Array, "... k c_m"]
    ) -> tuple[Array, Array, Array]:
        """Queries (already scaled by ``1/sqrt(d_k)``), keys and values, ``[..., n, h, d]``."""
        key_dim = self.query_w.shape[-1]
        q_dtype = jnp.result_type(q_data, self.query_w)
        k_dtype = jnp.result_type(m_data, self.key_w)
        v_dtype = jnp.result_type(m_data, self.value_w)
        qd, qw = cast_projection(q_data, self.query_w)
        md_k, kw = cast_projection(m_data, self.key_w)
        md_v, vw = cast_projection(m_data, self.value_w)
        q = (jnp.einsum("...qa,ahc->...qhc", qd, qw) * key_dim ** (-0.5)).astype(q_dtype)
        k = jnp.einsum("...ka,ahc->...khc", md_k, kw).astype(k_dtype)
        v = jnp.einsum("...ka,ahc->...khc", md_v, vw).astype(v_dtype)
        return q, k, v

    def finish(
        self, weighted_avg: Float[Array, "... q h d_v"], q_data: Float[Array, "... q c_q"]
    ) -> Float[Array, "... q c_o"]:
        if self.gating_w is not None:
            assert self.gating_b is not None
            g_dtype = jnp.result_type(q_data, self.gating_w)
            qd, gw, gb = cast_projection(q_data, self.gating_w, self.gating_b)
            gate = (jnp.einsum("...qc,chv->...qhv", qd, gw) + gb).astype(g_dtype)
            weighted_avg = weighted_avg * jax.nn.sigmoid(gate)
        o_dtype = jnp.result_type(weighted_avg, self.output_w)
        wa, ow, ob = cast_projection(weighted_avg, self.output_w, self.output_b)
        return (jnp.einsum("...qhc,hco->...qo", wa, ow) + ob).astype(o_dtype)

    def __call__(
        self,
        q_data: Float[Array, "... q c_q"],
        m_data: Float[Array, "... k c_m"],
        mask: Array,
        nonbatched_bias: Float[Array, "h q k"] | None = None,
    ) -> Float[Array, "... q c_o"]:
        if q_data.ndim == 3:
            batch, n_heads = q_data.shape[0], self.query_w.shape[1]
            per_row = n_heads * q_data.shape[1] * m_data.shape[1] * 4
            mask_axis = 0 if mask.shape[0] == batch and batch > 1 else None
            if self.softmax == "colabfold":
                return _subbatch(
                    lambda q, m, mk: self._attend(q, m, mk, nonbatched_bias),
                    (q_data, m_data, mask),
                    (0, 0, mask_axis),
                )
            return chunked(
                lambda q, m, mk: self._attend(q, m, mk, nonbatched_bias),
                (q_data, m_data, mask),
                (0, 0, mask_axis),
                chunk_size(batch, per_row),
            )
        return self._attend(q_data, m_data, mask, nonbatched_bias)

    def _attend(
        self,
        q_data: Float[Array, "... q c_q"],
        m_data: Float[Array, "... k c_m"],
        mask: Array,
        nonbatched_bias: Float[Array, "h q k"] | None,
    ) -> Float[Array, "... q c_o"]:
        q, k, v = self.project(q_data, m_data)
        if self.softmax == "colabfold":
            # ColabFold's Attention: additive mask bias, clipped logits, softmax
            # in the activation dtype.
            logits = jnp.einsum("...qhc,...khc->...hqk", q, k) + _mask_to_bias(mask, q.dtype)
            if nonbatched_bias is not None:
                logits = logits + nonbatched_bias
            clip = _logit_clip(logits.dtype)
            weights = jax.nn.softmax(jnp.clip(logits, -clip, clip))
            weighted_avg = jnp.einsum("...hqk,...khc->...qhc", weights, v)
        elif q.shape[-1] == v.shape[-1] and q.dtype != jnp.bfloat16:
            weighted_avg = dot_product_attention(q, k, v, nonbatched_bias, mask.astype(bool))
        else:
            # Explicit normalization preserves bfloat16 rounding.
            logits = jnp.einsum("...qhc,...khc->...hqk", q, k)
            if nonbatched_bias is not None:
                logits = logits + nonbatched_bias
            weights = _softmax(jnp.where(mask.astype(bool), logits, -1e9))
            weighted_avg = jnp.einsum("...hqk,...khc->...qhc", weights, v)
        return self.finish(weighted_avg, q_data)


class GlobalAttention(eqx.Module):
    """Attention with one query per batch row, averaged over the queries (Alg. 19)."""

    query_w: Float[Array, "c_q h d_k"]
    key_w: Float[Array, "c_m d_k"]
    value_w: Float[Array, "c_m d_v"]
    output_w: Float[Array, "h d_v c_o"]
    output_b: Float[Array, " c_o"]
    gating_w: Float[Array, "c_q h d_v"] | None
    gating_b: Float[Array, "h d_v"] | None
    softmax: Softmax = eqx.field(static=True, default="deepmind")

    def __init__(
        self,
        config: Config,
        q_channels: int,
        m_channels: int,
        output_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        num_head, key_dim, value_dim = _head_dims(config, q_channels, m_channels)
        kq, kk, kv = jax.random.split(key, 3)
        self.query_w = _glorot(kq, (q_channels, num_head, key_dim))
        self.key_w = _glorot(kk, (m_channels, key_dim))
        self.value_w = _glorot(kv, (m_channels, value_dim))
        self.output_w = jnp.zeros((num_head, value_dim, output_dim))
        self.output_b = jnp.zeros((output_dim,))
        if config.gating:
            self.gating_w = jnp.zeros((q_channels, num_head, value_dim))
            self.gating_b = jnp.ones((num_head, value_dim))
        else:
            self.gating_w = self.gating_b = None

    def __call__(
        self,
        q_data: Float[Array, "b q c_q"],
        m_data: Float[Array, "b k c_m"],
        q_mask: Float[Array, "b q 1"],
    ) -> Float[Array, "b q c_o"]:
        if self.softmax == "colabfold":
            return _subbatch(self._attend, (q_data, m_data, q_mask), (0, 0, 0))
        return self._attend(q_data, m_data, q_mask)

    def _attend(
        self,
        q_data: Float[Array, "b q c_q"],
        m_data: Float[Array, "b k c_m"],
        q_mask: Float[Array, "b q 1"],
    ) -> Float[Array, "b q c_o"]:
        key_dim = self.query_w.shape[-1]
        v = jnp.einsum("bka,ac->bkc", m_data, self.value_w)
        q_avg = _mask_mean(q_mask, q_data, axis=1)
        q = jnp.einsum("ba,ahc->bhc", q_avg, self.query_w) * key_dim ** (-0.5)
        k = jnp.einsum("bka,ac->bkc", m_data, self.key_w)
        logits = jnp.einsum("bhc,bkc->bhk", q, k)
        if self.softmax == "colabfold":
            logits = logits + _mask_to_bias(q_mask[:, None, :, 0], q_data.dtype)
            clip = _logit_clip(logits.dtype)
            weights = jax.nn.softmax(jnp.clip(logits, -clip, clip))
        else:
            logits = jnp.where(q_mask[:, None, :, 0].astype(bool), logits, -1e9)
            weights = _softmax(logits)
        weighted_avg = jnp.einsum("bhk,bkc->bhc", weights, v)
        if self.gating_w is not None:
            assert self.gating_b is not None
            gate = jnp.einsum("bqc,chv->bqhv", q_data, self.gating_w)
            weighted_avg = weighted_avg[:, None] * jax.nn.sigmoid(gate + self.gating_b)
            return jnp.einsum("bqhc,hco->bqo", weighted_avg, self.output_w) + self.output_b
        out = jnp.einsum("bhc,hco->bo", weighted_avg, self.output_w) + self.output_b
        return out[:, None]


def _mask_mean(mask: Array, value: Array, axis: int, eps: float = 1e-10) -> Array:
    """`utils.mask_mean` along `axis`, where mask and value agree in size."""
    assert mask.shape[axis] == value.shape[axis]
    return jnp.sum(mask * value, axis=axis) / (jnp.sum(mask, axis=axis) + eps)


def _softmax(logits: Array) -> Array:
    """Normalize bfloat16 logits in float32."""
    if logits.dtype == jnp.bfloat16:
        return jax.nn.softmax(logits.astype(jnp.float32)).astype(jnp.bfloat16)
    return jax.nn.softmax(logits)


def _mask_to_bias(mask: Array, dtype: jnp.dtype) -> Array:
    """Use a finite negative bias in float16."""
    big_neg = -1e4 if jnp.dtype(dtype) == jnp.float16 else -1e9
    return (big_neg * (1.0 - mask.astype(jnp.float32))).astype(dtype)


def _logit_clip(dtype: jnp.dtype) -> float:
    """A bound finite in `dtype`."""
    return 1e4 if jnp.dtype(dtype) == jnp.float16 else 1e8


# The fork's global_config.subbatch_size: rows per inference_subbatch chunk.
_COLABFOLD_SUBBATCH = 4


def _subbatch(
    fn: Callable[..., Array],
    args: tuple[Array, ...],
    in_axes: tuple[int | None, ...],
    shard_size: int = _COLABFOLD_SUBBATCH,
) -> Array:
    in_size = max(a.shape[ax] for a, ax in zip(args, in_axes, strict=True) if ax is not None)
    num_extra_shards = (in_size - 1) // shard_size
    last_shard_size = in_size % shard_size or shard_size

    def piece(start: Array | int, size: int) -> list[Array]:
        return [
            a if ax is None else jax.lax.dynamic_slice_in_dim(a, start, size, ax)
            for a, ax in zip(args, in_axes, strict=True)
        ]

    remainder = jax.eval_shape(lambda: fn(*piece(0, last_shard_size)))
    out_shape = remainder.shape
    if num_extra_shards > 0:
        regular = jax.eval_shape(lambda: fn(*piece(0, shard_size))).shape
        out_shape = (regular[0] * num_extra_shards + remainder.shape[0], *regular[1:])

    def compute(outputs: Array, start: Array | int, size: int) -> Array:
        return jax.lax.dynamic_update_slice_in_dim(outputs, fn(*piece(start, size)), start, 0)

    outputs = jnp.zeros(out_shape, remainder.dtype)
    starts = jnp.arange(0, in_size - shard_size + 1, shard_size)
    if starts.shape[0] > 0:
        outputs, _ = jax.lax.scan(lambda o, i: (compute(o, i, shard_size), ()), outputs, starts)
    if last_shard_size != shard_size:
        outputs = compute(outputs, in_size - last_shard_size, last_shard_size)
    return outputs


def with_softmax(tree: PyTree, softmax: Softmax) -> PyTree:
    """A copy of `tree` whose `Attention` and `GlobalAttention` use `softmax`."""
    kinds = (Attention, GlobalAttention)

    def set_softmax(node: object) -> object:
        if isinstance(node, kinds):
            node = copy.copy(node)
            object.__setattr__(node, "softmax", softmax)  # a static field: no tree_at
        return node

    return jax.tree.map(set_softmax, tree, is_leaf=lambda node: isinstance(node, kinds))


class MSARowAttentionWithPairBias(eqx.Module):
    query_norm: LayerNorm
    feat_2d_norm: LayerNorm
    feat_2d_weights: Float[Array, "c_z h"]
    attention: Attention

    def __init__(self, config: Config, msa_channel: int, pair_channel: int, *, key: PRNGKeyArray) -> None:
        assert config.orientation == "per_row"
        kb, ka = jax.random.split(key)
        self.query_norm = LayerNorm(msa_channel)
        self.feat_2d_norm = LayerNorm(pair_channel)
        self.feat_2d_weights = jax.random.normal(kb, (pair_channel, config.num_head)) / math.sqrt(pair_channel)
        self.attention = Attention(config, msa_channel, msa_channel, msa_channel, key=ka)

    def __call__(
        self,
        msa_act: Float[Array, "s r c_m"],
        msa_mask: Float[Array, "s r"],
        pair_act: Float[Array, "r r c_z"],
    ) -> Float[Array, "s r c_m"]:
        mask = msa_mask[:, None, None, :]
        msa_act = self.query_norm(msa_act)
        pair_act = self.feat_2d_norm(pair_act)
        bias = jnp.einsum("qkc,ch->hqk", pair_act, self.feat_2d_weights)
        return self.attention(msa_act, msa_act, mask, bias)


class MSAColumnAttention(eqx.Module):
    query_norm: LayerNorm
    attention: Attention

    def __init__(self, config: Config, msa_channel: int, *, key: PRNGKeyArray) -> None:
        assert config.orientation == "per_column"
        self.query_norm = LayerNorm(msa_channel)
        self.attention = Attention(config, msa_channel, msa_channel, msa_channel, key=key)

    def __call__(self, msa_act: Float[Array, "s r c"], msa_mask: Float[Array, "s r"]) -> Float[Array, "s r c"]:
        msa_act = jnp.swapaxes(msa_act, -2, -3)
        msa_mask = jnp.swapaxes(msa_mask, -1, -2)
        mask = msa_mask[:, None, None, :]
        msa_act = self.query_norm(msa_act)
        msa_act = self.attention(msa_act, msa_act, mask)
        return jnp.swapaxes(msa_act, -2, -3)


class MSAColumnGlobalAttention(eqx.Module):
    query_norm: LayerNorm
    attention: GlobalAttention

    def __init__(self, config: Config, msa_channel: int, *, key: PRNGKeyArray) -> None:
        assert config.orientation == "per_column"
        self.query_norm = LayerNorm(msa_channel)
        self.attention = GlobalAttention(config, msa_channel, msa_channel, msa_channel, key=key)

    def __call__(self, msa_act: Float[Array, "s r c"], msa_mask: Float[Array, "s r"]) -> Float[Array, "s r c"]:
        msa_act = jnp.swapaxes(msa_act, -2, -3)
        msa_mask = jnp.swapaxes(msa_mask, -1, -2)
        msa_act = self.query_norm(msa_act)
        msa_act = self.attention(msa_act, msa_act, msa_mask[..., None])
        return jnp.swapaxes(msa_act, -2, -3)


class TriangleAttention(eqx.Module):
    query_norm: LayerNorm
    feat_2d_weights: Float[Array, "c h"]
    attention: Attention
    per_column: bool = eqx.field(static=True)

    def __init__(self, config: Config, pair_channel: int, *, key: PRNGKeyArray) -> None:
        assert config.orientation in ("per_row", "per_column")
        kb, ka = jax.random.split(key)
        self.query_norm = LayerNorm(pair_channel)
        self.feat_2d_weights = jax.random.normal(kb, (pair_channel, config.num_head)) / math.sqrt(pair_channel)
        self.attention = Attention(config, pair_channel, pair_channel, pair_channel, key=ka)
        self.per_column = config.orientation == "per_column"

    def __call__(
        self,
        pair_act: Float[Array, "r r c"],
        pair_mask: Float[Array, "r r"],
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "r r c"]:
        if self.per_column:
            pair_act = jnp.swapaxes(pair_act, -2, -3)
            pair_mask = jnp.swapaxes(pair_mask, -1, -2)
        pair_act = self.query_norm(pair_act)
        b_dtype = jnp.result_type(pair_act, self.feat_2d_weights)
        bias = jnp.einsum("qkc,ch->hqk", *cast_projection(pair_act, self.feat_2d_weights)).astype(b_dtype)
        head_dim = int(self.attention.query_w.shape[-1])
        which = resolve_triattn_kernel(
            kernel,
            pair_act,
            head_dim=head_dim,
            masked=True,
            supported=head_dim == int(self.attention.value_w.shape[-1]),
        )
        if which in FUSED:
            out = self._fused(pair_act, pair_mask, bias, which)
        else:
            out = self.attention(pair_act, pair_act, pair_mask[:, None, None, :], bias)
        return jnp.swapaxes(out, -2, -3) if self.per_column else out

    def _fused(self, x: Array, mask: Array, bias: Array, which: str) -> Array:
        fused = load_fused(which)
        q, k, v = self.attention.project(x, x)
        n_rows, n_seq, n_heads, head_dim = q.shape
        native = which == "highpairformer"

        def to_kernel(t: Array) -> Array:
            if native:
                return t[None]
            # [rows, seq, h, d] -> the kernel's [B, rows, h, seq, d]
            return jnp.swapaxes(t, -2, -3)[None]

        out, *_ = fused.triangle_attention(
            to_kernel(q),
            to_kernel(k),
            to_kernel(v),
            bias=bias[None, None].astype(jnp.float32),
            mask=mask.astype(bool).reshape(1, n_rows, 1, 1, n_seq),
            scale=1.0,  # the queries already carry 1/sqrt(d)
            **({"layout": "BNSHD"} if native else {}),
        )
        if native:
            weighted_avg = out.reshape(n_rows, n_seq, n_heads, head_dim)
        else:
            weighted_avg = jnp.swapaxes(out.reshape(n_rows, n_heads, n_seq, head_dim), -2, -3)
        return self.attention.finish(weighted_avg.astype(x.dtype), x)
