from collections.abc import Collection

import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.esmfold2.design_features import ESMC_VOCAB, soft_lm_tokens
from mufold.models.promera.design_features import AA_COLUMNS, AtomTemplates, PromeraDesignFeatures, build_atom_templates
from mufold.soft import DEFAULT_STRAIGHT_THROUGH

__all__ = [
    "AA_COLUMNS",
    "ESMC_VOCAB",
    "AtomTemplates",
    "Promera2DesignFeatures",
    "build_atom_templates",
    "soft_lm_tokens",
]

_ESMC_KEYS = ("esmc_input_ids", "esmc_sequence_id", "esmc_crop_to_input")


class Promera2DesignFeatures(PromeraDesignFeatures):
    """Differentiable sequence + dynamic atom-topology + ESM-C design features for Promera-2."""

    lm_input_ids: jax.Array
    lm_sequence_id: jax.Array
    token_lm_index: jax.Array
    binder_lm_positions: jax.Array

    def __init__(
        self,
        features: dict,
        binder_rows: np.ndarray,
        *,
        atom_names: np.ndarray,
        templates: AtomTemplates | None = None,
        query_window: int = 32,
        straight_through: Collection[str] = DEFAULT_STRAIGHT_THROUGH,
    ) -> None:
        if not set(_ESMC_KEYS).issubset(features):
            raise ValueError("Promera2DesignFeatures requires esmc_input_ids, esmc_sequence_id, and esmc_crop_to_input")
        super().__init__(
            {k: v for k, v in features.items() if k not in _ESMC_KEYS},
            binder_rows,
            atom_names=atom_names,
            templates=templates,
            query_window=query_window,
            straight_through=straight_through,
        )
        lm_ids = np.asarray(features["esmc_input_ids"], dtype=np.int32)
        lm_seq = np.asarray(features["esmc_sequence_id"], dtype=np.int32)
        tok_lm = np.asarray(features["esmc_crop_to_input"], dtype=np.int32)
        positions = tok_lm[np.asarray(self.binder_rows, dtype=np.int32)]
        if (positions < 0).any():
            raise ValueError("every mutable binder residue must map to a valid ESM-C position")
        self.lm_input_ids = jnp.asarray(lm_ids, jnp.int32)
        self.lm_sequence_id = jnp.asarray(lm_seq, jnp.int32)
        self.token_lm_index = jnp.asarray(tok_lm, jnp.int32)
        self.binder_lm_positions = jnp.asarray(positions, jnp.int32)

    def lm_tokens(self, probabilities: jax.Array, *, soft: bool = False, straight_through: bool = False) -> jax.Array:
        """Build hard ESM-C token IDs `[Lm]` or soft token distributions `[Lm, 64]`."""
        return soft_lm_tokens(
            self.lm_input_ids,
            self.binder_lm_positions,
            probabilities,
            soft=soft,
            straight_through=straight_through,
        )

    def __call__(self, probabilities: jax.Array, *, key: jax.Array | None = None) -> dict[str, jax.Array]:
        out = super().__call__(probabilities, key=key)
        return out | {
            "esmc_input_ids": self.lm_tokens(probabilities, soft=False),
            "esmc_sequence_id": self.lm_sequence_id,
            "esmc_crop_to_input": self.token_lm_index,
        }
