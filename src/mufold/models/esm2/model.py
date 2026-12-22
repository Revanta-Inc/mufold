import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.convert import load_weights
from mufold.convert.load import is_parameter
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import Precision, cast, precision_jit

from .config import Esm2Config, esm2_t33_650m

__all__ = [
    "Esm2ForMaskedLM",
    "Esm2MaskedLMOutput",
    "Esm2Model",
    "Esm2Output",
    "EsmAttention",
    "EsmEmbeddings",
    "EsmEncoder",
    "EsmIntermediate",
    "EsmLMHead",
    "EsmLayer",
    "EsmOutput",
    "EsmRotaryEmbedding",
    "EsmSelfAttention",
    "EsmSelfOutput",
    "gelu",
]

# Training mask rate used for embedding rescaling.
MASK_RATIO_TRAIN = 0.15 * 0.8

# Checkpoint keys omitted from the encoder.
UNUSED_KEYS = frozenset(
    {
        "esm.embeddings.position_embeddings.weight",
        "esm.embeddings.position_ids",
        "esm.contact_head.regression.weight",
        "esm.contact_head.regression.bias",
    }
)


def gelu(x: Array) -> Array:
    return x * 0.5 * (1.0 + jax.scipy.special.erf(x / math.sqrt(2.0)))


def rotate_half(x: Array) -> Array:
    """``[-x2, x1]`` with the split at half the head dimension (GPT-NeoX order)."""
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class Esm2Output(eqx.Module):
    last_hidden_state: Float[Array, "l c"]
    hidden_states: tuple[Float[Array, "l c"], ...] = ()


class Esm2MaskedLMOutput(Esm2Output):
    logits: Float[Array, "l v"] = eqx.field(default=None)


class EsmRotaryEmbedding(eqx.Module):
    inv_freq: Float[Array, " half"]

    def __init__(self, config: Esm2Config) -> None:
        dim = config.attention_head_size
        exponent = jnp.arange(0, dim, 2, dtype=jnp.float32) / dim
        self.inv_freq = 1.0 / (config.rope_theta**exponent)

    def __call__(self, position_ids: Int[Array, " l"]) -> tuple[Array, Array]:
        freqs = position_ids[:, None].astype(jnp.float32) * self.inv_freq.astype(jnp.float32)
        emb = jnp.concatenate([freqs, freqs], axis=-1)
        return jnp.cos(emb), jnp.sin(emb)


def apply_rotary_pos_emb(q: Array, k: Array, cos: Array, sin: Array) -> tuple[Array, Array]:
    """Rotate ``[h, l, d]`` queries and keys by ``[l, d]`` angles, in float32."""
    dtype = q.dtype
    q32, k32 = q.astype(jnp.float32), k.astype(jnp.float32)
    q_embed = q32 * cos + rotate_half(q32) * sin
    k_embed = k32 * cos + rotate_half(k32) * sin
    return q_embed.astype(dtype), k_embed.astype(dtype)


class EsmEmbeddings(eqx.Module):
    """The token embedding, its mask-dropout rescale, and nothing else."""

    word_embeddings: Embedding
    layer_norm: LayerNorm | None
    token_dropout: bool = eqx.field(static=True)
    mask_token_id: int = eqx.field(static=True)

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        self.word_embeddings = Embedding(config.vocab_size, config.hidden_size, key=key)
        self.layer_norm = (
            LayerNorm(config.hidden_size, eps=config.layer_norm_eps) if config.emb_layer_norm_before else None
        )
        self.token_dropout = config.token_dropout
        self.mask_token_id = config.mask_token_id

    def __call__(
        self,
        input_ids: Int[Array, " l"] | None = None,
        attention_mask: Float[Array, " l"] | None = None,
        *,
        soft_tokens: Float[Array, "l v"] | None = None,
    ) -> Float[Array, "l c"]:
        if (input_ids is None) == (soft_tokens is None):
            raise ValueError("Pass exactly one of input_ids or soft_tokens")
        if soft_tokens is None:
            assert input_ids is not None
            length = input_ids.shape[0]
            is_mask = (input_ids == self.mask_token_id).astype(jnp.float32)
            embeddings = self.word_embeddings(input_ids)
            # masked_fill: a <mask> token contributes nothing to the residual stream.
            embeddings = jnp.where(is_mask[:, None] > 0, 0.0, embeddings)
        else:
            length = soft_tokens.shape[0]
            is_mask = soft_tokens[:, self.mask_token_id].astype(jnp.float32)
            # Zeroing the mask column preserves gradients through the other token probabilities.
            weights = soft_tokens.at[:, self.mask_token_id].set(0.0)
            embeddings = weights @ self.word_embeddings.weight.astype(weights.dtype)

        if self.token_dropout:
            # An unmasked sequence still receives the 0.88 embedding scale.
            src_lengths = length if attention_mask is None else attention_mask.sum()
            mask_ratio_observed = is_mask.sum() / src_lengths
            embeddings = (embeddings * (1 - MASK_RATIO_TRAIN) / (1 - mask_ratio_observed)).astype(embeddings.dtype)

        if self.layer_norm is not None:
            embeddings = self.layer_norm(embeddings)
        if attention_mask is not None:
            embeddings = embeddings * attention_mask[:, None].astype(embeddings.dtype)
        return embeddings


class EsmSelfAttention(eqx.Module):
    """Multi-head self-attention with RoPE applied after the query is scaled."""

    query: Linear
    key: Linear
    value: Linear
    rotary_embeddings: EsmRotaryEmbedding
    num_attention_heads: int = eqx.field(static=True)
    attention_head_size: int = eqx.field(static=True)

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 3)
        size = config.hidden_size
        self.query = Linear(size, size, key=keys[0])
        self.key = Linear(size, size, key=keys[1])
        self.value = Linear(size, size, key=keys[2])
        self.rotary_embeddings = EsmRotaryEmbedding(config)
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.attention_head_size

    def _heads(self, x: Float[Array, "l c"]) -> Float[Array, "h l d"]:
        l = x.shape[0]
        return x.reshape(l, self.num_attention_heads, self.attention_head_size).transpose(1, 0, 2)

    def __call__(
        self,
        hidden_states: Float[Array, "l c"],
        attention_bias: Float[Array, "*h l l"] | None = None,
        position_ids: Int[Array, " l"] | None = None,
    ) -> Float[Array, "l c"]:
        length = hidden_states.shape[0]
        query = self._heads(self.query(hidden_states))
        key = self._heads(self.key(hidden_states))
        value = self._heads(self.value(hidden_states))

        query = query * self.attention_head_size**-0.5
        if position_ids is None:
            position_ids = jnp.arange(length)
        cos, sin = self.rotary_embeddings(position_ids)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        logits = jnp.einsum("hqd,hkd->hqk", query, key)
        if attention_bias is not None:
            logits = logits + attention_bias
        probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(value.dtype)
        context = jnp.einsum("hqk,hkd->hqd", probs, value)
        return context.transpose(1, 0, 2).reshape(length, -1)


class EsmSelfOutput(eqx.Module):
    dense: Linear

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        self.dense = Linear(config.hidden_size, config.hidden_size, key=key)

    def __call__(self, hidden_states: Array, input_tensor: Array) -> Array:
        return self.dense(hidden_states) + input_tensor


class EsmAttention(eqx.Module):
    """Pre-norm attention: normalize, attend, project, add the *unnormalized* residual."""

    # The checkpoint uses self as a field name, which precludes a generated dataclass constructor.
    self: EsmSelfAttention
    output: EsmSelfOutput
    LayerNorm: LayerNorm

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 2)
        self.self = EsmSelfAttention(config, key=keys[0])
        self.output = EsmSelfOutput(config, key=keys[1])
        self.LayerNorm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def __call__(
        self,
        hidden_states: Float[Array, "l c"],
        attention_bias: Array | None = None,
        position_ids: Array | None = None,
    ) -> Float[Array, "l c"]:
        normed = self.LayerNorm(hidden_states)
        attended = self.self(normed, attention_bias, position_ids)
        return self.output(attended, hidden_states)


class EsmIntermediate(eqx.Module):
    dense: Linear

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        self.dense = Linear(config.hidden_size, config.intermediate_size, key=key)

    def __call__(self, hidden_states: Array) -> Array:
        return gelu(self.dense(hidden_states))


class EsmOutput(eqx.Module):
    dense: Linear

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        self.dense = Linear(config.intermediate_size, config.hidden_size, key=key)

    def __call__(self, hidden_states: Array, input_tensor: Array) -> Array:
        return self.dense(hidden_states) + input_tensor


class EsmLayer(eqx.Module):
    attention: EsmAttention
    intermediate: EsmIntermediate
    output: EsmOutput
    LayerNorm: LayerNorm

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 3)
        self.attention = EsmAttention(config, key=keys[0])
        self.intermediate = EsmIntermediate(config, key=keys[1])
        self.output = EsmOutput(config, key=keys[2])
        self.LayerNorm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def __call__(
        self,
        hidden_states: Float[Array, "l c"],
        attention_bias: Array | None = None,
        position_ids: Array | None = None,
    ) -> Float[Array, "l c"]:
        attended = self.attention(hidden_states, attention_bias, position_ids)
        normed = self.LayerNorm(attended)
        return self.output(self.intermediate(normed), attended)


class EsmEncoder(eqx.Module):
    layer: tuple[EsmLayer, ...]
    emb_layer_norm_after: LayerNorm

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, config.num_hidden_layers)
        self.layer = tuple(EsmLayer(config, key=k) for k in keys)
        self.emb_layer_norm_after = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def __call__(
        self,
        hidden_states: Float[Array, "l c"],
        attention_bias: Array | None = None,
        position_ids: Array | None = None,
        *,
        output_hidden_states: bool = False,
        remat: bool = False,
    ) -> Esm2Output:
        collected: list[Array] = []
        for block in self.layer:
            if output_hidden_states:
                collected.append(hidden_states)
            apply = eqx.filter_checkpoint(block) if remat else block
            hidden_states = apply(hidden_states, attention_bias, position_ids)
        hidden_states = self.emb_layer_norm_after(hidden_states)
        if output_hidden_states:
            # The last saved hidden state includes final normalization.
            collected.append(hidden_states)
        return Esm2Output(hidden_states, tuple(collected))


class Esm2Model(eqx.Module):
    """The ESM-2 encoder: embeddings, ``num_hidden_layers`` blocks, the final norm."""

    embeddings: EsmEmbeddings
    encoder: EsmEncoder
    config: Esm2Config = eqx.field(static=True)

    def __init__(self, config: Esm2Config | None = None, *, key: PRNGKeyArray) -> None:
        config = config or esm2_t33_650m()
        keys = jax.random.split(key, 2)
        self.embeddings = EsmEmbeddings(config, key=keys[0])
        self.encoder = EsmEncoder(config, key=keys[1])
        self.config = config

    def attention_bias(self, attention_mask: Float[Array, " l"] | None) -> Array | None:
        """A padding mask as an additive bias over keys."""
        if attention_mask is None:
            return None
        keep = attention_mask.astype(jnp.float32) > 0
        return jnp.where(keep, 0.0, jnp.finfo(jnp.float32).min)[None, None, :]

    @precision_jit
    def __call__(
        self,
        input_ids: Int[Array, " l"] | None = None,
        attention_mask: Float[Array, " l"] | None = None,
        *,
        soft_tokens: Float[Array, "l v"] | None = None,
        inputs_embeds: Float[Array, "l c"] | None = None,
        position_ids: Int[Array, " l"] | None = None,
        output_hidden_states: bool = False,
        remat: bool = False,
        precision: Precision | None = None,
    ) -> Esm2Output:
        """Include BOS and EOS. Direct embeddings bypass token-dropout rescaling, so callers must supply already scaled
        embeddings.
        """
        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids, attention_mask, soft_tokens=soft_tokens)
        elif input_ids is not None or soft_tokens is not None:
            raise ValueError("Pass inputs_embeds alone, without input_ids or soft_tokens")
        if position_ids is None:
            position_ids = jnp.arange(inputs_embeds.shape[0])
        return self.encoder(
            inputs_embeds,
            self.attention_bias(attention_mask),
            position_ids,
            output_hidden_states=output_hidden_states,
            remat=remat,
        )


class EsmLMHead(eqx.Module):
    """Masked-LM projection. Nesso never calls it; it is five tensors, so it stays."""

    dense: Linear
    layer_norm: LayerNorm
    bias: Float[Array, " v"]

    def __init__(self, config: Esm2Config, *, key: PRNGKeyArray) -> None:
        self.dense = Linear(config.hidden_size, config.hidden_size, key=key)
        self.layer_norm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.bias = jnp.zeros((config.vocab_size,), jnp.float32)

    def __call__(self, features: Float[Array, "l c"], decoder_weight: Float[Array, "v c"]) -> Float[Array, "l v"]:
        x = self.layer_norm(gelu(self.dense(features)))
        return jnp.matmul(*cast(x, decoder_weight.T)).astype(jnp.float32) + self.bias


class Esm2ForMaskedLM(eqx.Module):
    esm: Esm2Model
    lm_head: EsmLMHead
    config: Esm2Config = eqx.field(static=True)

    def __init__(self, config: Esm2Config | None = None, *, key: PRNGKeyArray) -> None:
        config = config or esm2_t33_650m()
        keys = jax.random.split(key, 2)
        self.esm = Esm2Model(config, key=keys[0])
        self.lm_head = EsmLMHead(config, key=keys[1])
        self.config = config

    @precision_jit
    def __call__(
        self,
        input_ids: Int[Array, " l"] | None = None,
        attention_mask: Float[Array, " l"] | None = None,
        *,
        soft_tokens: Float[Array, "l v"] | None = None,
        inputs_embeds: Float[Array, "l c"] | None = None,
        position_ids: Int[Array, " l"] | None = None,
        output_hidden_states: bool = False,
        remat: bool = False,
        precision: Precision | None = None,
    ) -> Esm2MaskedLMOutput:
        """:meth:`Esm2Model.__call__`, plus the masked-LM logits."""
        out = self.esm(
            input_ids,
            attention_mask,
            soft_tokens=soft_tokens,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            output_hidden_states=output_hidden_states,
            remat=remat,
        )
        logits = self.lm_head(out.last_hidden_state, self.esm.embeddings.word_embeddings.weight)
        return Esm2MaskedLMOutput(out.last_hidden_state, out.hidden_states, logits)


def build(config: Esm2Config | None = None, *, seed: int = 0) -> Esm2ForMaskedLM:
    """A shape-only tree ready for `mufold.convert.load_weights`."""
    return eqx.filter_eval_shape(Esm2ForMaskedLM, config or esm2_t33_650m(), key=jax.random.key(seed))


def load(path: str | Path, config: Esm2Config | None = None, *, cache: CacheLike = None) -> Esm2ForMaskedLM:
    return load_weights(build(config), path, ignore=UNUSED_KEYS, cache=cache)


def embed_sequence(
    model: Esm2Model | Esm2ForMaskedLM | Pending[Esm2Model] | Pending[Esm2ForMaskedLM],
    sequence: str,
    *,
    remat: bool = False,
    precision: Precision | None = None,
) -> Float[Array, "1 l c"]:
    """`nesso.data.esm.extract_esm_embedding` exactly: `[1, len(sequence) + 2, c]`."""
    from .tokenizer import Esm2Tokenizer

    resolved: Esm2Model | Esm2ForMaskedLM = model.result() if isinstance(model, Pending) else model
    encoder = resolved.esm if isinstance(resolved, Esm2ForMaskedLM) else resolved
    ids = jnp.asarray(Esm2Tokenizer().encode(sequence), dtype=jnp.int32)
    out = encoder(ids, jnp.ones_like(ids, dtype=jnp.float32), remat=remat, precision=precision)
    return out.last_hidden_state[None]


def embed_soft_sequence(
    model: Esm2Model | Esm2ForMaskedLM | Pending[Esm2Model] | Pending[Esm2ForMaskedLM],
    probabilities: Float[Array, "l k"],
    *,
    alphabet: str | None = None,
    remat: bool = False,
    precision: Precision | None = None,
) -> Float[Array, "1 l c"]:
    """`embed_sequence` for a relaxed sequence, with the gradient intact."""
    from .tokenizer import AMINO_ACIDS, Esm2Tokenizer, amino_acid_probabilities, one_hot

    resolved: Esm2Model | Esm2ForMaskedLM = model.result() if isinstance(model, Pending) else model
    encoder = resolved.esm if isinstance(resolved, Esm2ForMaskedLM) else resolved
    vocab = encoder.config.vocab_size
    if alphabet is None and probabilities.shape[-1] == vocab:
        soft = probabilities
    else:
        soft = amino_acid_probabilities(probabilities, alphabet=alphabet or AMINO_ACIDS)
    tokenizer = Esm2Tokenizer()
    specials = one_hot(jnp.asarray([tokenizer.cls_token_id, tokenizer.eos_token_id]))
    tokens = jnp.concatenate([specials[:1], soft.astype(specials.dtype), specials[1:]], axis=0)
    mask = jnp.ones((tokens.shape[0],), jnp.float32)
    out = encoder(attention_mask=mask, soft_tokens=tokens, remat=remat, precision=precision)
    return out.last_hidden_state[None]


def parameter_count(model: eqx.Module) -> int:
    return sum(int(leaf.size) for leaf in jax.tree.leaves(eqx.filter(model, is_parameter)))
