from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["DistanceDistribution"]

type Array = jax.Array | np.ndarray


class DistanceDistribution(eqx.Module):
    """A distogram over native token rows, in Angstroms."""

    values: Array  # [N,N,K]
    representation: Literal["logits", "probabilities"] = eqx.field(static=True)
    bins: Array | None
    boundaries: Array | None
    token_mask: Array  # [N]
    token_index: Array  # [N]
    atom_token: Array | None
    asym_id: Array | None

    def __init__(
        self,
        values: Array,
        *,
        representation: Literal["logits", "probabilities"],
        bins: Array | None = None,
        boundaries: Array | None = None,
        token_mask: Array | None = None,
        token_index: Array | None = None,
        atom_token: Array | None = None,
        asym_id: Array | None = None,
    ) -> None:
        n, m, k = values.shape
        if n != m:
            raise ValueError("distance distributions require square token axes [N,N,K]")
        self.values, self.representation = values, representation
        self.bins, self.boundaries = bins, boundaries
        self.token_mask = np.ones(n, bool) if token_mask is None else token_mask.astype(bool)
        self.token_index = np.arange(n) if token_index is None else token_index
        self.atom_token = atom_token
        self.asym_id = asym_id
        for array, shape in (
            (bins, (k,)),
            (boundaries, (k - 1,)),
            (self.token_mask, (n,)),
            (self.token_index, (n,)),
            (asym_id, (n,)),
        ):
            if array is not None and array.shape != shape:
                raise ValueError(f"distribution metadata has shape {array.shape}, expected {shape}")

    @property
    def probabilities(self) -> Array:
        return (
            self.values
            if self.representation == "probabilities"
            else jax.nn.softmax(self.values.astype(jnp.float32), -1)
        )

    @property
    def pair_mask(self) -> Array:
        return self.token_mask[:, None] & self.token_mask[None, :]
