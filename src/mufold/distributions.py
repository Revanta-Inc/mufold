from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["DistanceDistribution"]

type Array = jax.Array | np.ndarray


class DistanceDistribution(eqx.Module):
    """A distogram over native token rows, in Angstroms."""

    logits: Array  # [N,N,K]
    bins: Array | None
    boundaries: Array | None
    token_mask: Array  # [N]
    token_index: Array  # [N]
    atom_token: Array | None
    asym_id: Array | None

    def __init__(
        self,
        logits: Array,
        *,
        bins: Array | None = None,
        boundaries: Array | None = None,
        token_mask: Array | None = None,
        token_index: Array | None = None,
        atom_token: Array | None = None,
        asym_id: Array | None = None,
    ) -> None:
        if logits.ndim != 3:
            raise ValueError(f"distance distributions require 3D logits [N,N,K], got shape {logits.shape}")
        n, m, k = logits.shape
        if n != m:
            raise ValueError("distance distributions require square token axes [N,N,K]")
        self.logits = logits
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

    @classmethod
    def from_metadata(cls, meta: Mapping[str, Any], logits: Array) -> "DistanceDistribution":
        """Construct a :class:`DistanceDistribution` from stage ``metadata()`` and ``[N, N, K]`` logits."""
        as_arr = jnp.asarray if isinstance(logits, jax.Array) else np.asarray
        n = int(logits.shape[0])
        bins = None if meta.get("distogram_bins") is None else as_arr(meta["distogram_bins"], dtype=np.float32)
        boundaries = (
            None if meta.get("distogram_boundaries") is None else as_arr(meta["distogram_boundaries"], dtype=np.float32)
        )
        token_mask = None if meta.get("token_mask") is None else as_arr(meta["token_mask"], dtype=bool)
        token_index = (
            as_arr(meta["token_index"], dtype=np.int32)
            if meta.get("token_index") is not None
            else as_arr(np.arange(n, dtype=np.int32))
        )
        atom_token = None if meta.get("atom_to_token") is None else as_arr(meta["atom_to_token"], dtype=np.int32)
        asym_id = None if meta.get("asym_id") is None else as_arr(meta["asym_id"], dtype=np.int32)
        return cls(
            logits,
            bins=bins,
            boundaries=boundaries,
            token_mask=token_mask,
            token_index=token_index,
            atom_token=atom_token,
            asym_id=asym_id,
        )

    @property
    def probabilities(self) -> Array:
        return jax.nn.softmax(jnp.asarray(self.logits, jnp.float32), axis=-1)

    @property
    def pair_mask(self) -> Array:
        return self.token_mask[:, None] & self.token_mask[None, :]
