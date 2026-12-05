from collections.abc import Mapping
from typing import Any, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from .search import DesignedSequence, _positive_integer, sample_sequence

__all__ = ["InverseFolding", "SequenceSampler"]


class SequenceSampler[S](Protocol):
    def __call__(self, sample: S, *, key: PRNGKeyArray, num_sequences: int) -> DesignedSequence: ...


class InverseFolding(eqx.Module):
    sampler: SequenceSampler
    num_sequences: int = eqx.field(static=True, default=1)
    include_original: bool = eqx.field(static=True, default=False)

    def __init__(self, sampler: SequenceSampler, *, num_sequences: int = 1, include_original: bool = False) -> None:
        self.num_sequences = _positive_integer(num_sequences, "num_sequences")
        if not isinstance(include_original, bool):
            raise ValueError("include_original must be a bool")
        self.sampler, self.include_original = sampler, include_original

    def __call__(self, sample: Any, *, key: PRNGKeyArray) -> DesignedSequence:
        original = None
        if self.include_original:
            if not hasattr(sample, "sequence"):
                raise ValueError("include_original requires sample.sequence with shape [L,20]")
            original = sample_sequence(sample, key=key)
        designed = self.sampler(sample, key=key, num_sequences=self.num_sequences)
        sequences = designed.sequence
        if sequences.ndim != 3 or sequences.shape[0] != self.num_sequences or sequences.shape[-1] != 20:
            raise ValueError("sampler must return sequences with shape [num_sequences,L,20]")
        if not isinstance(designed.aux, Mapping):
            raise TypeError("sampler metrics must be a mapping of per-draw floating arrays")
        metrics = {
            "log_probability": jnp.full((self.num_sequences,), jnp.nan),
            "mean_log_probability": jnp.full((self.num_sequences,), jnp.nan),
            **designed.aux,
        }

        def metric(value: Any) -> Array:
            value = jnp.asarray(value)
            if value.shape[:1] != (self.num_sequences,) or not jnp.issubdtype(value.dtype, jnp.floating):
                raise ValueError("sampler metrics must be floating arrays with a leading num_sequences axis")
            if self.include_original:
                value = jnp.concatenate((jnp.full((1, *value.shape[1:]), jnp.nan, value.dtype), value))
            return value

        metrics = jax.tree.map(metric, metrics)
        if original is not None:
            if original.shape != sequences.shape[1:]:
                raise ValueError("sample.sequence must match the sampler's design rows")
            sequences = jnp.concatenate((original[None], sequences))
        return DesignedSequence(sequences, metrics)
