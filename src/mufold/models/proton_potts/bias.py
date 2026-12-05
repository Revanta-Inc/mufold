from collections.abc import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from mufold.design.outputs import OutputRequirements
from mufold.design.structure import StructureOutput
from mufold.models.proton_potts.loss import AcidOnLoss


class ProtonPottsMutationBias(eqx.Module):
    acid: AcidOnLoss
    beta: float
    candidate_rows: tuple[int, ...] | None = eqx.field(static=True)
    max_bias: float | None

    def __init__(
        self,
        acid: AcidOnLoss,
        *,
        beta: float = 1.0,
        candidate_rows: Sequence[int] | None = None,
        max_bias: float | None = None,
    ) -> None:
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and nonnegative")
        if max_bias is not None and (not np.isfinite(max_bias) or max_bias <= 0):
            raise ValueError("max_bias must be finite and positive")
        rows = None if candidate_rows is None else tuple(candidate_rows)
        if rows is not None and (
            not rows
            or any(not isinstance(row, (int, np.integer)) or isinstance(row, bool) or row < 0 for row in rows)
            or len(set(rows)) != len(rows)
        ):
            raise ValueError("candidate_rows must contain distinct nonnegative prepared binder rows")
        self.acid, self.beta, self.candidate_rows, self.max_bias = acid, beta, rows, max_bias

    @property
    def requirements(self) -> OutputRequirements:
        return self.acid.requirements

    def __call__(self, output: StructureOutput) -> Array:
        if self.candidate_rows is not None and any(row >= len(output.full_sequence) for row in self.candidate_rows):
            raise ValueError("candidate row is outside the prepared token rows")
        sequence = jax.lax.stop_gradient(output.full_sequence[output.binder_rows])
        deltas = self.acid.mutation_deltas(sequence, output)
        valid_scores = jnp.isfinite(deltas).all()
        bias = -self.beta * deltas
        if self.max_bias is not None:
            bias = jnp.clip(bias, -self.max_bias, self.max_bias)
        if self.candidate_rows is not None:
            rows = jnp.asarray(self.candidate_rows)
            mask = jnp.isin(output.binder_rows, rows)
            bias = jnp.where(mask[:, None], bias, 0.0)
            # Trace-safe failure for a target/nonprotein candidate. Callbacks
            # that raise inside a JIT cannot run on MPS.
            bias = jnp.where(jnp.isin(rows, output.binder_rows).all(), bias, jnp.nan)
        return jax.lax.stop_gradient(jnp.where(valid_scores, bias, jnp.nan))
