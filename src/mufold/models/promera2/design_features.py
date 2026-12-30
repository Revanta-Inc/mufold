from collections.abc import Collection

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.esmfold2.design_features import soft_lm_tokens
from mufold.models.promera.design_features import AtomTemplates, PromeraDesignFeatures, build_atom_templates
from mufold.models.promera2.data.features import ESMC_KEYS
from mufold.soft import straight_through_inputs

__all__ = ["AtomTemplates", "Promera2DesignFeatures", "build_atom_templates"]

_FEATURE = {"residues": "restype_probabilities", "alignment": "msa_probabilities", "profile": "profile"}


class Promera2DesignFeatures(PromeraDesignFeatures):
    """Promera's design features plus the ESM-C input.

    As in upstream's `design_inputs`, the `detached` inputs read the rounded sequence and carry no gradient; the rest
    are soft. Pass `detached=()`, and optionally `straight_through`, for the behaviour of the other ports.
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
        detached: Collection[str] = ("alignment", "profile"),
    ) -> None:
        if missing := [key for key in ESMC_KEYS if key not in features]:
            raise ValueError(f"design needs the ESM-C features {', '.join(missing)}")
        self.detached = straight_through_inputs(detached)
        if overlap := sorted(self.detached & straight_through_inputs(straight_through)):
            raise ValueError(f"sequence inputs cannot be both straight_through and detached: {overlap}")
        super().__init__(
            {k: v for k, v in features.items() if k not in ESMC_KEYS},
            binder_rows,
            atom_names=atom_names,
            templates=templates,
            query_window=query_window,
            straight_through=self.detached | frozenset(straight_through),
        )
        self.lm_input_ids, self.lm_sequence_id, self.token_lm_index = (
            jnp.asarray(features[key], jnp.int32) for key in ESMC_KEYS
        )
        self.binder_lm_positions = self.token_lm_index[self.binder_rows]
        if (self.binder_lm_positions < 0).any():
            raise ValueError("every mutable binder residue must map to a valid ESM-C position")

    def lm_tokens(self, probabilities: jax.Array, *, soft: bool = False, straight_through: bool = False) -> jax.Array:
        """Hard ESM-C token ids `[Lm]`, or soft token distributions `[Lm, 64]`."""
        return soft_lm_tokens(
            self.lm_input_ids, self.binder_lm_positions, probabilities, soft=soft, straight_through=straight_through
        )

    def __call__(self, probabilities: jax.Array, *, key: jax.Array | None = None) -> dict[str, jax.Array]:
        out = super().__call__(probabilities, key=key)
        lm = (self.lm_tokens(probabilities), self.lm_sequence_id, self.token_lm_index)
        detached = {_FEATURE[name]: jax.lax.stop_gradient(out[_FEATURE[name]]) for name in self.detached}
        return out | detached | dict(zip(ESMC_KEYS, lm, strict=True))
