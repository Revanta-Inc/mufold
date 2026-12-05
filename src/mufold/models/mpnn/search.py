from dataclasses import replace
from typing import Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray
from tensorferry import Pending

from mufold.design.search import DesignedSequence
from mufold.models.mpnn.alphabet import LEGACY_TO_RESTYPE
from mufold.models.mpnn.model import MPNN, MPNNInput
from mufold.models.mpnn.model import sample as mpnn_sample
from mufold.weights import resolve_model

__all__ = ["MPNNInputAdapter", "MPNNSequenceSampler"]


class MPNNInputAdapter[S](Protocol):
    """A generator's MPNN input layout and output residue selection."""

    @property
    def design_rows(self) -> Array: ...

    @property
    def supported_kinds(self) -> tuple[str, ...]: ...

    def __call__(self, sample: S) -> MPNNInput: ...


class MPNNSequenceSampler(eqx.Module):
    params: dict[str, Array]
    kind: str = eqx.field(static=True)
    adapter: MPNNInputAdapter
    temperature: Array

    def __init__(self, model: MPNN | Pending[MPNN], adapter: MPNNInputAdapter, *, temperature: float = 0.1) -> None:
        resolved = resolve_model(model)
        if resolved.kind not in adapter.supported_kinds:
            kinds = " or ".join(adapter.supported_kinds)
            raise ValueError(f"{type(adapter).__module__}.{type(adapter).__name__} requires {kinds}")
        if not len(adapter.design_rows):
            raise ValueError("MPNN sequence sampling requires protein design rows")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.params, self.kind = resolved.params, resolved.kind
        self.adapter, self.temperature = adapter, jnp.asarray(temperature, jnp.float32)

    def mpnn_input(self, sample: object) -> MPNNInput:
        return replace(self.adapter(sample), temperature=self.temperature)

    def __call__(self, sample: object, *, key: PRNGKeyArray, num_sequences: int = 1) -> DesignedSequence:
        inp = self.mpnn_input(sample)
        out = mpnn_sample(MPNN(self.kind, self.params), inp, key, num_sequences=num_sequences)
        indices = out.sequence[:, self.adapter.design_rows]
        if self.kind == "ca_protein_mpnn":
            indices = jnp.asarray(LEGACY_TO_RESTYPE)[indices]
        sequence = jax.nn.one_hot(indices, 20)
        selected = jnp.take_along_axis(out.log_probs, out.sequence[..., None], axis=-1)[..., 0]
        mask = jnp.asarray(inp.designed_mask, bool) & jnp.asarray(inp.residue_mask, bool)
        log_probability = jnp.where(mask[None], selected, 0).sum(-1)
        return DesignedSequence(
            sequence,
            {
                "log_probability": log_probability,
                "mean_log_probability": log_probability / jnp.maximum(mask.sum(), 1),
            },
        )
