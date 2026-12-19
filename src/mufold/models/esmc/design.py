from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, PRNGKeyArray
from tensorferry import Pending

from mufold.nn.stages import NO_TRITON_GEMM_OPTIONS
from mufold.weights import resolve_model

from .model import EsmcForMaskedLM, EsmcMaskedLMOutput, EsmcOutput
from .tokenizer import amino_acid_probabilities

type Reduction = Literal["max", "mean", "sum"]


@dataclass(frozen=True, slots=True)
class FeatureTerm:
    feature: int
    weight: float = 1.0
    reduction: Reduction = "max"
    maximize: bool = True


@jax.tree_util.register_dataclass
@dataclass(slots=True)
class DesignLoss:
    total: Array
    grad: Array
    pooled: dict[int, Array]
    naturalness: Array | None = None


def _tokens(probabilities: Array) -> Array:
    residues = amino_acid_probabilities(probabilities)
    special = jax.nn.one_hot(jnp.array([0, 2]), 64, dtype=probabilities.dtype)
    shape = (probabilities.shape[0], 1, 64)
    return jnp.concatenate(
        (jnp.broadcast_to(special[0], shape), residues, jnp.broadcast_to(special[1], shape)),
        axis=1,
    )


def _naturalness_positions(length: int, samples: int | None, key: PRNGKeyArray | None) -> Array:
    if samples is not None and samples <= 0:
        raise ValueError("naturalness_samples must be positive or None")
    if samples is None or samples >= length:
        return jnp.arange(length)
    if key is None:
        raise ValueError("Sampled naturalness requires an explicit PRNG key")
    # Sampling is independent of design, uniform, and without replacement.
    # The same positions across a batch leave each design's estimate unbiased.
    return jax.random.permutation(key, length)[:samples]


def _masked_naturalness(model: EsmcForMaskedLM, tokens: Array, positions: Array, *, mask_batch_size: int) -> Array:
    """Mean masked NLL [B], with full gradients through targets and context."""
    # Hoist the shared soft embedding lookup outside the mask loop.
    embeddings = tokens @ model.esmc.embed.weight
    mask_embedding = model.esmc.embed.weight[model.config.mask_token_id]

    def score_position(i: Array) -> Array:
        # Position ``i + 1`` is written and read as selects (a where, and a sum over a masked axis), not as
        # ``.at[:, i + 1].set(...)`` and ``x[:, i + 1]``, avoiding batched multi-axis window scatters and their
        # transposes while giving exact values and gradients.
        at_position = (jnp.arange(embeddings.shape[1]) == i + 1)[None, :, None]

        def read(x: Array) -> Array:
            return jnp.sum(jnp.where(at_position, x, 0), axis=1)

        masked = jnp.where(at_position, mask_embedding, embeddings)
        out = model.esmc(
            inputs_embeds=masked,
            compute_sae=False,
            remat=True,
            return_dict=True,
            output_hidden_states=False,
            output_attentions=False,
        )
        assert isinstance(out, EsmcOutput)
        logits = read(out.last_hidden_state)
        for module in model.lm_head:
            logits = module(logits)
        logp = jax.nn.log_softmax(logits, axis=-1)
        return -(read(tokens) * logp).sum(axis=-1)

    # Outer remat bounds saved activations across mask groups; block remat
    # separately bounds a group's encoder activations. Neither detaches context.
    chunk = min(mask_batch_size, positions.shape[0])
    nll = jax.lax.map(
        jax.checkpoint(score_position),
        positions,
        batch_size=None if chunk == 1 else chunk,
    )
    return nll.mean(axis=0)


class EsmcDesigner(eqx.Module):
    """Frozen ESMC/SAE parameters with gradients only with respect to a design."""

    model: EsmcForMaskedLM
    layer: int = eqx.field(static=True)

    def __init__(self, model: EsmcForMaskedLM | Pending[EsmcForMaskedLM], layer: int) -> None:
        self.model = resolve_model(model)
        self.layer = layer

    @hpf_jax.filter_jit(compiler_options=NO_TRITON_GEMM_OPTIONS)
    def loss_and_grad(
        self,
        design: Array,
        terms: Sequence[FeatureTerm],
        *,
        naturalness_weight: float = 0.0,
        naturalness_samples: int | None = None,
        mask_batch_size: int = 1,
        key: PRNGKeyArray | None = None,
    ) -> DesignLoss:
        """Score normalized probabilities in AlphaFold restype order."""
        if design.ndim not in (2, 3) or design.shape[-1] != 20:
            raise ValueError("design must have shape [L,20] or [B,L,20]")
        if not jnp.issubdtype(design.dtype, jnp.floating):
            raise ValueError("design must contain floating-point probabilities")
        single = design.ndim == 2
        p = design[None] if single else design
        batch, length, _ = p.shape
        if not batch or not length:
            raise ValueError("Empty designs are not supported")
        if naturalness_weight < 0 or any(term.weight < 0 for term in terms):
            raise ValueError("Weights must be nonnegative")
        if mask_batch_size <= 0:
            raise ValueError("mask_batch_size must be positive")
        if len({term.feature for term in terms}) != len(terms):
            raise ValueError("pooled requires unique feature indices")
        reductions = {"max": jnp.max, "mean": jnp.mean, "sum": jnp.sum}
        if any(term.reduction not in reductions for term in terms):
            raise ValueError("Supported reductions: max, mean, sum")
        positions = _naturalness_positions(length, naturalness_samples, key) if naturalness_weight != 0.0 else None

        def objective(probabilities: Array) -> tuple[Array, tuple]:
            tokens = _tokens(probabilities)
            total = jnp.zeros(batch, dtype=p.dtype)
            pooled = {}
            if terms:
                out = self.model(
                    soft_tokens=tokens,
                    normalize_sae=True,
                    remat=True,
                    return_dict=True,
                    output_hidden_states=False,
                    output_attentions=False,
                )
                assert isinstance(out, EsmcMaskedLMOutput)
                name = f"layer{self.layer}"
                if out.sae_outputs is None or name not in out.sae_outputs:
                    raise ValueError(f"Attach an SAE at {name} before using feature terms")
                features = out.sae_outputs[name][:, 1:-1, :]
                for term in terms:
                    if not 0 <= term.feature < features.shape[-1]:
                        raise ValueError(f"Invalid SAE feature: {term.feature}")
                    value = reductions[term.reduction](features[..., term.feature], axis=1)
                    pooled[term.feature] = value
                    sign = -1.0 if term.maximize else 1.0
                    total = total + sign * term.weight * value

            naturalness = None
            if positions is not None:
                naturalness = _masked_naturalness(self.model, tokens, positions, mask_batch_size=mask_batch_size)
                total = total + naturalness_weight * naturalness
            return total.sum(), (total, pooled, naturalness)

        (_, (total, pooled, naturalness)), grad = jax.value_and_grad(objective, has_aux=True)(p)
        if single:
            total, grad = total[0], grad[0]
            pooled = {feature: value[0] for feature, value in pooled.items()}
            naturalness = None if naturalness is None else naturalness[0]
        return DesignLoss(total, grad, pooled, naturalness)
