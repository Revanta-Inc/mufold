from collections.abc import Sequence
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import load_prepare, load_weights_async, prepare_model
from mufold.models.simplefold2.config import E1Config, e1_600m
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.precision import Precision, cast, precision_jit
from mufold.nn.scan import Stacked, stack_blocks
from mufold.weights import checkpoint_path

__all__ = [
    "E1_AA_IDS",
    "E1_VOCAB",
    "E1_VOCAB_SIZE",
    "E1Model",
    "E1Tokenizer",
    "load_e1",
    "prepare_e1",
    "soft_e1_tokens",
]

E1_VOCAB: dict[str, int] = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<bos_glm>": 3,
    "<eos_span>": 4,
    "?": 5,
    "1": 6,
    "2": 7,
    **{chr(ord("A") + i): 8 + i for i in range(26)},
}
E1_VOCAB_SIZE = len(E1_VOCAB)
E1_AA_IDS: tuple[int, ...] = tuple(E1_VOCAB[a] for a in AMINO_ACIDS)
_E1_BOUNDARY_IDS = (E1_VOCAB["<bos>"], E1_VOCAB["<eos>"], E1_VOCAB["1"], E1_VOCAB["2"], E1_VOCAB["<pad>"])


def soft_e1_tokens(
    input_ids: Array,
    batch_idx: Array | np.ndarray,
    pos_idx: Array | np.ndarray,
    probabilities: Array | np.ndarray,
    *,
    soft: bool = True,
) -> Array:
    """Build pure-JAX E1 inputs: hard token ids ``[B, L]`` or soft weights ``[B, L, E1_VOCAB_SIZE]``."""
    ids_in = jnp.asarray(input_ids, dtype=jnp.int32)
    b_idx, p_idx = jnp.asarray(batch_idx, dtype=jnp.int32), jnp.asarray(pos_idx, dtype=jnp.int32)
    probs = jnp.asarray(probabilities)
    aa_ids = jnp.asarray(E1_AA_IDS, dtype=jnp.int32)
    if not soft:
        return ids_in.at[b_idx, p_idx].set(aa_ids[jax.lax.stop_gradient(probs.argmax(-1))])
    base = jax.nn.one_hot(ids_in, E1_VOCAB_SIZE, dtype=probs.dtype)
    soft_rows = jnp.zeros((probs.shape[0], E1_VOCAB_SIZE), dtype=probs.dtype).at[:, aa_ids].set(probs)
    return base.at[b_idx, p_idx].set(soft_rows)


class E1Tokenizer:
    """Pure-NumPy tokenizer matching Profluent-E1's ``E1BatchPreparer``."""

    def __init__(self, max_num_sequences: int = 512, max_num_positions_within_seq: int = 8192) -> None:
        self.max_num_sequences = max_num_sequences
        self.max_num_positions_within_seq = max_num_positions_within_seq
        self.pad_token_id = E1_VOCAB["<pad>"]

    def prepare_singleseq(self, sequence: str) -> tuple[np.ndarray, np.ndarray]:
        cleaned = sequence.replace("?", "")
        if not (cleaned and cleaned.isalpha() and cleaned.isupper()):
            raise ValueError(f"Invalid E1 sequence {sequence!r}: expected [A-Z?] characters only")
        if len(sequence) > self.max_num_positions_within_seq:
            raise ValueError(f"Sequence length {len(sequence)} exceeds max {self.max_num_positions_within_seq}")
        tokens = np.array([E1_VOCAB[t] for t in ("<bos>", "1", *sequence, "2", "<eos>")], dtype=np.int32)
        return tokens, np.arange(len(tokens), dtype=np.int32)

    def prepare_multiseq(self, sequence: str) -> dict[str, np.ndarray]:
        parts = sequence.split(",")
        if len(parts) > self.max_num_sequences:
            raise ValueError(f"Number of sequences {len(parts)} exceeds max_num_sequences={self.max_num_sequences}")
        encoded = [self.prepare_singleseq(part) for part in parts]
        global_parts, ctx_len = [], 0
        for _, pos in encoded:
            global_parts.append(pos + ctx_len)
            ctx_len = max(ctx_len, int(pos.max()) + ctx_len + 1)
        return {
            "input_ids": np.concatenate([t for t, _ in encoded]),
            "within_seq_position_ids": np.concatenate([p for _, p in encoded]),
            "global_position_ids": np.concatenate(global_parts),
            "sequence_ids": np.repeat(np.arange(len(encoded), dtype=np.int32), [len(t) for t, _ in encoded]),
        }

    def prepare_batch(self, sequences: Sequence[str]) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
        """Tokenize and right-pad comma-separated multiseq strings, returning ``(batch, query_masks)``."""
        encs = [self.prepare_multiseq(seq) for seq in sequences]
        bsz, max_len = len(encs), max(len(e["input_ids"]) for e in encs)
        batch = {
            "input_ids": np.full((bsz, max_len), self.pad_token_id, dtype=np.int32),
            "within_seq_position_ids": np.full((bsz, max_len), -1, dtype=np.int32),
            "global_position_ids": np.full((bsz, max_len), -1, dtype=np.int32),
            "sequence_ids": np.full((bsz, max_len), -1, dtype=np.int32),
        }
        for b, e in enumerate(encs):
            n = len(e["input_ids"])
            for k, arr in batch.items():
                arr[b, :n] = e[k]
        seq_ids = batch["sequence_ids"]
        query_mask = (seq_ids == seq_ids.max(axis=1, keepdims=True)) & ~np.isin(batch["input_ids"], _E1_BOUNDARY_IDS)
        return batch, [query_mask[b] for b in range(bsz)]


def _rotary_cos_sin(
    position_ids: Int[Array, "b l"], head_dim: int, base: float, dtype: Any
) -> tuple[Float[Array, "b l 1 d"], Float[Array, "b l 1 d"]]:
    inv_freq = jnp.float32(base) ** -(jnp.arange(0, head_dim, 2, dtype=jnp.float32) / jnp.float32(head_dim))
    angles = jnp.maximum(position_ids, 0).astype(jnp.float32)[..., None] * inv_freq[None, None, :]
    angles = jnp.concatenate([angles, angles], axis=-1)
    return jnp.cos(angles)[:, :, None, :].astype(dtype), jnp.sin(angles)[:, :, None, :].astype(dtype)


class E1RMSNorm(eqx.Module):
    weight: Float[Array, " d"]
    eps: float = eqx.field(static=True)

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        self.weight = jnp.ones((hidden_size,), dtype=jnp.float32)
        self.eps = eps

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "... d"]:
        x32 = x.astype(jnp.float32)
        return (
            x32
            * jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + self.eps)
            * self.weight.astype(jnp.float32)
        ).astype(x.dtype)


class E1Attention(eqx.Module):
    q_proj: Linear
    k_proj: Linear
    v_proj: Linear
    o_proj: Linear
    num_heads: int = eqx.field(static=True)
    num_kv_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    clip_qkv: float | None = eqx.field(static=True)

    def __init__(self, config: E1Config, *, key: PRNGKeyArray) -> None:
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.clip_qkv = config.clip_qkv
        self.q_proj = Linear(config.hidden_size, self.num_heads * self.head_dim, key=k1, use_bias=False)
        self.k_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, key=k2, use_bias=False)
        self.v_proj = Linear(config.hidden_size, self.num_kv_heads * self.head_dim, key=k3, use_bias=False)
        self.o_proj = Linear(self.num_heads * self.head_dim, config.hidden_size, key=k4, use_bias=False)

    def __call__(
        self,
        x: Float[Array, "b l c"],
        rotary: tuple[Float[Array, "b l 1 d"], Float[Array, "b l 1 d"]],
        mask: Bool[Array, "b 1 l l"],
    ) -> Float[Array, "b l c"]:
        b_sz, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(b_sz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(b_sz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(b_sz, seq_len, self.num_kv_heads, self.head_dim)
        if self.clip_qkv is not None:
            c = self.clip_qkv
            q, k, v = jnp.clip(q, -c, c), jnp.clip(k, -c, c), jnp.clip(v, -c, c)
        cos, sin = rotary[0].astype(q.dtype), rotary[1].astype(q.dtype)
        q1, q2 = jnp.split(q, 2, axis=-1)
        k1, k2 = jnp.split(k, 2, axis=-1)
        q = q * cos + jnp.concatenate([-q2, q1], axis=-1) * sin
        k = k * cos + jnp.concatenate([-k2, k1], axis=-1) * sin
        q_c, k_c, v_c = cast(q, k, v)
        out = jax.nn.dot_product_attention(q_c, k_c, v_c, mask=mask, scale=self.head_dim**-0.5).astype(x.dtype)
        return self.o_proj(out.reshape(b_sz, seq_len, -1))


class E1NormAttentionNorm(eqx.Module):
    self_attn: E1Attention
    input_layernorm: E1RMSNorm
    post_attention_layernorm: E1RMSNorm

    def __init__(self, config: E1Config, *, key: PRNGKeyArray) -> None:
        self.self_attn = E1Attention(config, key=key)
        self.input_layernorm = E1RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = E1RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        x: Float[Array, "b l c"],
        rotary: tuple[Float[Array, "b l 1 d"], Float[Array, "b l 1 d"]],
        mask: Bool[Array, "b 1 l l"],
    ) -> tuple[Float[Array, "b l c"], Float[Array, "b l c"]]:
        x = x + self.self_attn(self.input_layernorm(x), rotary, mask)
        return self.post_attention_layernorm(x), x


class E1MLP(eqx.Module):
    w1: Linear
    w2: Linear
    w3: Linear | None

    def __init__(self, config: E1Config, *, key: PRNGKeyArray) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.w1 = Linear(config.hidden_size, config.intermediate_size, key=k1, use_bias=False)
        self.w2 = Linear(config.intermediate_size, config.hidden_size, key=k2, use_bias=False)
        self.w3 = (
            Linear(config.hidden_size, config.intermediate_size, key=k3, use_bias=False) if config.gated_mlp else None
        )

    def __call__(self, x: Float[Array, "b l c"]) -> Float[Array, "b l c"]:
        h = jax.nn.silu(self.w1(x))
        return self.w2(h * self.w3(x) if self.w3 is not None else h)


class E1FFN(eqx.Module):
    mlp: E1MLP

    def __init__(self, config: E1Config, *, key: PRNGKeyArray) -> None:
        self.mlp = E1MLP(config, key=key)

    def __call__(self, x: Float[Array, "b l c"]) -> Float[Array, "b l c"]:
        return self.mlp(x)


class E1DecoderLayer(eqx.Module):
    norm_attn_norm: E1NormAttentionNorm
    ffn: E1FFN

    def __init__(self, config: E1Config, *, key: PRNGKeyArray) -> None:
        k1, k2 = jax.random.split(key)
        self.norm_attn_norm = E1NormAttentionNorm(config, key=k1)
        self.ffn = E1FFN(config, key=k2)

    def __call__(
        self,
        x: Float[Array, "b l c"],
        rotary: tuple[Float[Array, "b l 1 d"], Float[Array, "b l 1 d"]],
        mask: Bool[Array, "b 1 l l"],
    ) -> Float[Array, "b l c"]:
        normed, residual = self.norm_attn_norm(x, rotary, mask)
        return residual + self.ffn(normed)


class E1Model(eqx.Module):
    """Profluent-E1 encoder; keys match ``Profluent-Bio/E1-600m`` under ``prefix='model.'``."""

    config: E1Config = eqx.field(static=True)
    embed_tokens: Embedding
    embed_seq_id: Embedding
    layers: tuple[E1DecoderLayer, ...] | Stacked
    norm: E1RMSNorm

    def __init__(self, config: E1Config | None = None, *, key: PRNGKeyArray) -> None:
        cfg = config or e1_600m()
        self.config = cfg
        k_tok, k_seq, k_layers = jax.random.split(key, 3)
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.hidden_size, key=k_tok)
        self.embed_seq_id = Embedding(cfg.max_num_sequences, cfg.hidden_size, key=k_seq)
        self.layers = tuple(E1DecoderLayer(cfg, key=k) for k in jax.random.split(k_layers, cfg.num_hidden_layers))
        self.norm = E1RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def prestacked(self) -> "E1Model":
        if isinstance(self.layers, Stacked):
            return self
        return eqx.tree_at(lambda m: m.layers, self, Stacked(*stack_blocks(self.layers, "E1")))

    @precision_jit
    def __call__(
        self,
        input_ids: Int[Array, "b l"] | None,
        within_seq_position_ids: Int[Array, "b l"],
        global_position_ids: Int[Array, "b l"],
        sequence_ids: Int[Array, "b l"],
        *,
        gather: Int[Array, "b g"] | None = None,
        soft_tokens: Float[Array, "b l v"] | None = None,
        inputs_embeds: Float[Array, "b l c"] | None = None,
        remat: bool = False,
        precision: Precision | None = None,
    ) -> Float[Array, "n_layers_plus_1 b s c"]:
        """Return all ``num_hidden_layers + 1`` hidden states (or gathered query positions)."""
        seq_ids = sequence_ids.astype(jnp.int32)
        if soft_tokens is not None:
            table = self.embed_tokens.weight
            tok_emb = jnp.matmul(
                soft_tokens.astype(jnp.float32), table.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
            ).astype(table.dtype)
        elif inputs_embeds is not None:
            tok_emb = inputs_embeds
        else:
            assert input_ids is not None
            tok_emb = self.embed_tokens(input_ids.astype(jnp.int32))
        x = tok_emb + self.embed_seq_id(jnp.maximum(seq_ids, 0))
        seq_len = seq_ids.shape[1]

        valid = seq_ids >= 0
        pairs = valid[:, :, None] & valid[:, None, :]
        pad_self = jnp.eye(seq_len, dtype=jnp.bool_)[None, :, :] & ~valid[:, :, None]
        within_mask = (((seq_ids[:, :, None] == seq_ids[:, None, :]) & pairs) | pad_self)[:, None]
        global_mask = (((seq_ids[:, :, None] >= seq_ids[:, None, :]) & pairs) | pad_self)[:, None]

        head_dim = self.config.hidden_size // self.config.num_attention_heads
        within_rotary = _rotary_cos_sin(within_seq_position_ids, head_dim, self.config.rope_theta_within_seq, x.dtype)
        global_rotary = _rotary_cos_sin(global_position_ids, head_dim, self.config.rope_theta_global, x.dtype)

        every = self.config.global_attention_every_n_layers
        is_global_flags = tuple(every > 0 and (i + 1) % every == 0 for i in range(self.config.num_hidden_layers))

        def keep(h: Array) -> Array:
            return h if gather is None else jax.vmap(lambda row, idx: row[idx])(h, gather.astype(jnp.int32))

        if isinstance(self.layers, Stacked):
            stacked = self.layers

            def scan_step(carry: Array, xs: tuple[E1DecoderLayer, Array]) -> tuple[Array, Array]:
                params, is_glob = xs
                layer = eqx.combine(params, stacked.static)
                rotary = (
                    jnp.where(is_glob, global_rotary[0], within_rotary[0]),
                    jnp.where(is_glob, global_rotary[1], within_rotary[1]),
                )
                return layer(carry, rotary, jnp.where(is_glob, global_mask, within_mask)), keep(carry)

            body = jax.checkpoint(scan_step) if remat else scan_step
            x, pre_states = jax.lax.scan(body, x, (stacked.params, jnp.asarray(is_global_flags, dtype=jnp.bool_)))
            return jnp.concatenate([pre_states, keep(self.norm(x))[None]], axis=0)

        states = []
        for layer, is_glob in zip(self.layers, is_global_flags, strict=True):
            states.append(keep(x))
            rotary = global_rotary if is_glob else within_rotary
            mask = global_mask if is_glob else within_mask
            x = jax.checkpoint(layer)(x, rotary, mask) if remat else layer(x, rotary, mask)
        states.append(keep(self.norm(x)))
        return jnp.stack(states, axis=0)


def prepare_e1(model: E1Model, *, dtype: Any = None) -> E1Model:
    return prepare_model(model, lambda m: (m.layers,), dtype=dtype)


def load_e1(
    source: str | Path | None = None,
    *,
    config: E1Config | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[E1Model]:
    """Load Profluent E1-600m from safetensors, dropping ``mlm_head.*``."""
    cfg = config or e1_600m()
    path = checkpoint_path(source, "e1", "e1-600m", "model.safetensors.index.json")
    shape = eqx.filter_eval_shape(E1Model, cfg, key=jax.random.key(0))
    prep = load_prepare(prepare_e1, stacked=stacked, precision=precision)
    return load_weights_async(
        shape, path, prefix="model.", ignore=lambda name: name.startswith("mlm_head."), prepare=prep, cache=cache
    )
