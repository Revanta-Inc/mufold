from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import Precision, precision_jit

from .config import EsmcConfig
from .layers import EsmcTransformerStack, ExactGELU
from .sae import EsmcSaeLayer


class EsmcOutput(eqx.Module):
    last_hidden_state: Array
    hidden_states: Array | None = None
    sae_outputs: dict[str, Array] | None = None
    attentions: tuple[Array, ...] = ()
    last_hidden_state_prenorm: Array | None = None


class EsmcMaskedLMOutput(eqx.Module):
    loss: Array | None
    logits: Array
    last_hidden_state: Array
    hidden_states: Array | None = None
    sae_outputs: dict[str, Array] | None = None
    attentions: tuple[Array, ...] = ()
    last_hidden_state_prenorm: Array | None = None


class EsmcSequenceClassifierOutput(eqx.Module):
    loss: Array | None
    logits: Array
    last_hidden_state: Array
    hidden_states: Array | None = None
    sae_outputs: dict[str, Array] | None = None
    attentions: tuple[Array, ...] = ()


class EsmcTokenClassifierOutput(EsmcSequenceClassifierOutput):
    pass


def cross_entropy(logits: Array, labels: Array) -> Array:
    valid = labels != -100
    indices = jnp.where(valid, labels, 0)[..., None]
    log_probabilities = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    loss = -jnp.take_along_axis(log_probabilities, indices, axis=-1)[..., 0]
    # Ignoring all labels gives NaN.
    return jnp.where(valid, loss, 0).sum() / valid.sum()


class EsmcPreTrainedModel(eqx.Module):
    config: EsmcConfig = eqx.field(static=True)

    def save_pretrained(self, directory: str | Path) -> None:
        from .loading import save_pretrained

        save_pretrained(self, directory)


class EsmcModel(EsmcPreTrainedModel):
    embed: Embedding
    transformer: EsmcTransformerStack
    _sae_models: dict[str, EsmcSaeLayer]

    def __init__(self, config: EsmcConfig, *, key: PRNGKeyArray) -> None:
        self.config = config
        key1, key2 = jax.random.split(key)
        self.embed = Embedding(config.vocab_size, config.hidden_size, key=key1)
        self.transformer = EsmcTransformerStack(
            config.hidden_size, config.num_attention_heads, config.num_hidden_layers, key=key2
        )
        self._sae_models = {}

    def prestacked(self) -> Self:
        """The blocks held as one stacked view, run as a scan (`EsmcTransformerStack.prestacked`)."""
        return eqx.tree_at(lambda m: m.transformer, self, self.transformer.prestacked())

    def add_sae_models(self, sae_models: Sequence[EsmcSaeLayer]) -> Self:
        layers = dict(self._sae_models)
        for layer in sae_models:
            name = f"layer{layer.layer}"
            if name in layers:
                raise ValueError(f"An SAE is already registered at {name}")
            if layer.layer > self.config.num_hidden_layers or layer.params.d_model != self.config.hidden_size:
                raise ValueError("SAE layer index or model width does not match this encoder")
            layers[name] = layer
        return eqx.tree_at(lambda m: m._sae_models, self, layers)

    @precision_jit
    def __call__(
        self,
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
        sequence_id: Array | None = None,
        *,
        soft_tokens: Array | None = None,
        inputs_embeds: Array | None = None,
        output_hidden_states: bool | None = None,
        output_attentions: bool | None = None,
        return_dict: bool | None = None,
        compute_sae: bool = True,
        normalize_sae: bool = False,
        remat: bool = False,
        position_ids: Array | None = None,
        precision: Precision | None = None,
    ) -> EsmcOutput | tuple:
        if sum(value is not None for value in (input_ids, soft_tokens, inputs_embeds)) != 1:
            raise ValueError("Supply exactly one of input_ids, soft_tokens, inputs_embeds")
        output_hidden_states = (
            self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        )
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        return_dict = self.config.return_dict if return_dict is None else return_dict
        output_sae = compute_sae and bool(self._sae_models)
        if input_ids is not None:
            if input_ids.ndim != 2 or not jnp.issubdtype(input_ids.dtype, jnp.integer):
                raise ValueError("input_ids must be an integer [batch, length] array")
            if output_sae:
                input_ids = eqx.error_if(
                    input_ids,
                    jnp.any(input_ids == self.config.mask_token_id),
                    "SAEs were trained on unmasked sequences; remove mask tokens",
                )
            x = self.embed(input_ids)
        elif soft_tokens is not None:
            if soft_tokens.ndim != 3 or soft_tokens.shape[-1] != self.config.vocab_size:
                raise ValueError("soft_tokens must have shape [batch, length, vocab_size]")
            x = soft_tokens @ self.embed.weight
        else:
            assert inputs_embeds is not None
            x = inputs_embeds
        if x.ndim != 3 or x.shape[-1] != self.config.hidden_size:
            raise ValueError("Embeddings must have shape [batch, length, hidden_size]")
        if attention_mask is not None and attention_mask.shape != x.shape[:2]:
            raise ValueError("attention_mask must match [batch, length]")
        if position_ids is not None and position_ids.shape != (x.shape[1],):
            raise ValueError("position_ids must match [length]")
        if sequence_id is not None:
            if sequence_id.shape != x.shape[:2]:
                raise ValueError("sequence_id must match [batch, length]")
            if attention_mask is not None:
                sequence_id = jnp.where(attention_mask.astype(bool), sequence_id, -1)
            token_mask = sequence_id >= 0
            # Padding positions share the sequence ID -1.
            mask = sequence_id[:, None, :, None] == sequence_id[:, None, None, :]
        else:
            if attention_mask is None:
                attention_mask = (
                    input_ids != self.config.pad_token_id if input_ids is not None else jnp.ones(x.shape[:2], bool)
                )
            token_mask = attention_mask.astype(bool)
            mask = token_mask[:, None, None, :]
        collect = set(range(self.config.num_hidden_layers + 1)) if output_hidden_states else set()
        if output_sae:
            for layer in self._sae_models.values():
                collect.add(layer.layer)
                if layer.params.use_residual_update_instead_of_states and layer.layer > 0:
                    collect.add(layer.layer - 1)
        indices = sorted(collect)
        last, prenorm, states, attentions = self.transformer(
            x,
            mask,
            layers_to_collect=indices,
            output_attentions=output_attentions,
            remat=remat,
            position_ids=position_ids,
        )
        sae_outputs = None
        if output_sae:
            by_index = dict(zip(indices, states, strict=True))
            sae_outputs = {}
            for name, layer in self._sae_models.items():
                state = by_index[layer.layer]
                if layer.params.use_residual_update_instead_of_states and layer.layer > 0:
                    state = state - by_index[layer.layer - 1]
                features = layer.features(state, normalize=normalize_sae)
                sae_outputs[name] = jnp.where(token_mask[..., None], features, 0)
        hidden = jnp.stack(states) if output_hidden_states else None
        if not return_dict:
            return tuple(v for v in (last, hidden, sae_outputs, attentions) if v is not None)
        return EsmcOutput(last, hidden, sae_outputs, attentions, prenorm if output_hidden_states else None)


class _WithEncoder(EsmcPreTrainedModel):
    esmc: EsmcModel

    def add_sae_models(self, sae_models: Sequence[EsmcSaeLayer]) -> Self:
        return eqx.tree_at(lambda m: m.esmc, self, self.esmc.add_sae_models(sae_models))


class EsmcForMaskedLM(_WithEncoder):
    lm_head: tuple[Linear, ExactGELU, LayerNorm, Linear]

    def __init__(self, config: EsmcConfig, *, key: PRNGKeyArray) -> None:
        self.config = config
        key1, key2, key3 = jax.random.split(key, 3)
        self.esmc = EsmcModel(config, key=key1)
        self.lm_head = (
            Linear(config.hidden_size, config.hidden_size, key=key2),
            ExactGELU(),
            LayerNorm(config.hidden_size),
            Linear(config.hidden_size, config.vocab_size, key=key3),
        )

    @precision_jit
    def __call__(
        self,
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
        sequence_id: Array | None = None,
        *,
        labels: Array | None = None,
        return_dict: bool | None = None,
        precision: Precision | None = None,
        **kwargs: Any,
    ) -> EsmcMaskedLMOutput | tuple:
        out = self.esmc(input_ids, attention_mask, sequence_id, return_dict=True, **kwargs)
        assert isinstance(out, EsmcOutput)
        logits = out.last_hidden_state
        for module in self.lm_head:
            logits = module(logits)
        loss = cross_entropy(logits, labels) if labels is not None else None
        return_dict = self.config.return_dict if return_dict is None else return_dict
        if not return_dict:
            return tuple(
                v
                for v in (
                    loss,
                    logits,
                    out.last_hidden_state,
                    out.hidden_states,
                    out.sae_outputs,
                    out.attentions,
                )
                if v is not None
            )
        return EsmcMaskedLMOutput(
            loss,
            logits,
            out.last_hidden_state,
            out.hidden_states,
            out.sae_outputs,
            out.attentions,
            out.last_hidden_state_prenorm,
        )


class EsmcClassificationHead(eqx.Module):
    dense: Linear
    out_proj: Linear
    dropout: eqx.nn.Dropout

    def __init__(self, config: EsmcConfig, *, key: PRNGKeyArray) -> None:
        key1, key2 = jax.random.split(key)
        self.dense = Linear(config.hidden_size, config.hidden_size, key=key1)
        self.out_proj = Linear(config.hidden_size, config.num_labels, key=key2)
        self.dropout = eqx.nn.Dropout(config.classifier_dropout)

    def __call__(self, x: Array, *, key: PRNGKeyArray | None, inference: bool) -> Array:
        key1, key2 = (None, None) if key is None else jax.random.split(key)
        x = self.dropout(x[:, 0, :], key=key1, inference=inference)
        x = jnp.tanh(self.dense(x))
        return self.out_proj(self.dropout(x, key=key2, inference=inference))


class EsmcForSequenceClassification(_WithEncoder):
    classifier: EsmcClassificationHead

    def __init__(self, config: EsmcConfig, *, key: PRNGKeyArray) -> None:
        self.config = config
        key1, key2 = jax.random.split(key)
        self.esmc = EsmcModel(config, key=key1)
        self.classifier = EsmcClassificationHead(config, key=key2)

    @precision_jit
    def __call__(
        self,
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
        sequence_id: Array | None = None,
        *,
        labels: Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool = True,
        return_dict: bool | None = None,
        precision: Precision | None = None,
        **kwargs: Any,
    ) -> EsmcSequenceClassifierOutput | tuple:
        out = self.esmc(input_ids, attention_mask, sequence_id, return_dict=True, **kwargs)
        assert isinstance(out, EsmcOutput)
        logits = self.classifier(out.last_hidden_state, key=key, inference=inference)
        loss = None
        if labels is not None:
            problem = self.config.problem_type
            if problem is None:
                problem = (
                    "regression"
                    if self.config.num_labels == 1
                    else (
                        "single_label_classification"
                        if jnp.issubdtype(labels.dtype, jnp.integer)
                        else "multi_label_classification"
                    )
                )
            scores = logits.astype(jnp.float32)
            if problem == "regression":
                loss = jnp.mean((scores.reshape(labels.shape) - labels) ** 2)
            elif problem == "single_label_classification":
                loss = cross_entropy(scores, labels)
            elif problem == "multi_label_classification":
                loss = jnp.mean(jax.nn.softplus(scores) - labels * scores)
            else:
                raise ValueError(f"Unknown classification problem_type: {problem}")
        result = EsmcSequenceClassifierOutput(
            loss, logits, out.last_hidden_state, out.hidden_states, out.sae_outputs, out.attentions
        )
        if return_dict if return_dict is not None else self.config.return_dict:
            return result
        return tuple(
            v
            for v in (
                loss,
                logits,
                out.last_hidden_state,
                out.hidden_states,
                out.sae_outputs,
                out.attentions,
            )
            if v is not None
        )


class EsmcForTokenClassification(_WithEncoder):
    classifier: Linear
    dropout: eqx.nn.Dropout

    def __init__(self, config: EsmcConfig, *, key: PRNGKeyArray) -> None:
        self.config = config
        key1, key2 = jax.random.split(key)
        self.esmc = EsmcModel(config, key=key1)
        self.classifier = Linear(config.hidden_size, config.num_labels, key=key2)
        self.dropout = eqx.nn.Dropout(config.classifier_dropout)

    @precision_jit
    def __call__(
        self,
        input_ids: Array | None = None,
        attention_mask: Array | None = None,
        sequence_id: Array | None = None,
        *,
        labels: Array | None = None,
        key: PRNGKeyArray | None = None,
        inference: bool = True,
        return_dict: bool | None = None,
        precision: Precision | None = None,
        **kwargs: Any,
    ) -> EsmcTokenClassifierOutput | tuple:
        out = self.esmc(input_ids, attention_mask, sequence_id, return_dict=True, **kwargs)
        assert isinstance(out, EsmcOutput)
        logits = self.classifier(self.dropout(out.last_hidden_state, key=key, inference=inference))
        loss = cross_entropy(logits, labels) if labels is not None else None
        result = EsmcTokenClassifierOutput(
            loss, logits, out.last_hidden_state, out.hidden_states, out.sae_outputs, out.attentions
        )
        if return_dict if return_dict is not None else self.config.return_dict:
            return result
        return tuple(
            v
            for v in (
                loss,
                logits,
                out.last_hidden_state,
                out.hidden_states,
                out.sae_outputs,
                out.attentions,
            )
            if v is not None
        )
