from collections.abc import Collection

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.esmfold2.design_features import ESMC_VOCAB, soft_lm_tokens
from mufold.models.promera.config import NUM_TOKENS
from mufold.models.promera.design_features import AA_COLUMNS, AtomTemplates, PromeraDesignFeatures, build_atom_templates
from mufold.soft import encode_soft_channels, inject_soft_sequence, rounded, straight_through_inputs

__all__ = [
    "AA_COLUMNS",
    "DEFAULT_DETACHED",
    "ESMC_VOCAB",
    "AtomTemplates",
    "Promera2DesignFeatures",
    "build_atom_templates",
    "soft_lm_tokens",
]

_ESMC_KEYS = ("esmc_input_ids", "esmc_sequence_id", "esmc_crop_to_input")
DEFAULT_DETACHED = frozenset({"alignment", "profile"})


class Promera2DesignFeatures(PromeraDesignFeatures):
    """Differentiable sequence + dynamic atom-topology + ESM-C design features for Promera-2.

    Matches upstream Promera-2's ``design_inputs`` by default: only ``restype_probabilities`` carries soft
    probabilities and gradients, while ``alignment`` (MSA query row), ``profile``, and ``esmc_input_ids`` receive
    the detached hard argmax sequence. Pass ``detached=()`` (and optionally ``straight_through=...``) to restore
    mufold's standard soft/straight-through channels.
    """

    lm_input_ids: jax.Array
    lm_sequence_id: jax.Array
    token_lm_index: jax.Array
    binder_lm_positions: jax.Array
    detached: frozenset[str] = eqx.field(static=True)

    def __init__(
        self,
        features: dict,
        binder_rows: np.ndarray,
        *,
        atom_names: np.ndarray,
        templates: AtomTemplates | None = None,
        query_window: int = 32,
        straight_through: Collection[str] = (),
        detached: Collection[str] = DEFAULT_DETACHED,
    ) -> None:
        if not set(_ESMC_KEYS).issubset(features):
            raise ValueError("Promera2DesignFeatures requires esmc_input_ids, esmc_sequence_id, and esmc_crop_to_input")
        detached_set = straight_through_inputs(detached)
        super().__init__(
            {k: v for k, v in features.items() if k not in _ESMC_KEYS},
            binder_rows,
            atom_names=atom_names,
            templates=templates,
            query_window=query_window,
            straight_through=straight_through,
        )
        if overlap := sorted(self.straight_through & detached_set):
            raise ValueError(f"sequence inputs cannot be both straight_through and detached: {overlap}")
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
        self.detached = detached_set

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
        if self.detached:
            hard = jax.lax.stop_gradient(rounded(probabilities))
            channels = encode_soft_channels(hard, (), AA_COLUMNS, NUM_TOKENS)
            hard_restype, hard_msa, _ = inject_soft_sequence(
                self.features["restype"],
                self.features["msa"],
                None,
                self.binder_rows,
                channels,
                query_entries=self.query_entries,
            )
            if "residues" in self.detached:
                out["restype_probabilities"] = hard_restype
            if "alignment" in self.detached:
                assert hard_msa is not None
                out["msa_probabilities"] = hard_msa
            if "profile" in self.detached:
                out["profile"] = self.features["profile"].at[self.binder_rows].set(channels.profile)
        return out | {
            "esmc_input_ids": self.lm_tokens(probabilities, soft=False),
            "esmc_sequence_id": self.lm_sequence_id,
            "esmc_crop_to_input": self.token_lm_index,
        }
