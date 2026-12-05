from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from mufold.prepared import PreparedJob

__all__ = ["PadTo"]


def _check_positive(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"PadTo.{name} must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True, slots=True)
class PadTo:
    """Jobs padded to the same shape can reuse compiled executables. Predictions are trimmed to real tokens and atoms.
    """

    tokens: int
    atoms: int
    msa_rows: int | None = None
    structural_tokens: int | None = None
    chains: int | None = None
    token_atoms: int | None = None
    lm_length: int | None = None
    masked_centering: bool = True

    def __post_init__(self) -> None:
        for name in ("tokens", "atoms", "msa_rows", "structural_tokens", "chains", "token_atoms", "lm_length"):
            object.__setattr__(self, name, _check_positive(name, getattr(self, name)))
        if not isinstance(self.masked_centering, bool):
            raise ValueError(f"PadTo.masked_centering must be a bool, got {self.masked_centering!r}")

    @classmethod
    def fit(
        cls,
        jobs: Iterable[Any],
        *,
        featurize: Callable[[Any], PreparedJob] | None = None,
        atom_multiple: int = 1,
        masked_centering: bool = True,
    ) -> "PadTo":
        """The smallest shape every one of `jobs` fits in."""
        _check_positive("atom_multiple", atom_multiple)
        tokens = atoms = chains = token_atoms = 0
        msa_rows: int | None = None
        structural_tokens: int | None = None
        lm_length: int | None = None

        for item in jobs:
            prepared = featurize(item) if featurize is not None else item
            if not isinstance(prepared, PreparedJob):
                raise TypeError(
                    f"PadTo.fit expects PreparedJob instances, got {type(prepared).__name__}; "
                    "prepare jobs with features_for_job(...) or pass featurize=<port>.features_for_job"
                )
            tokens = max(tokens, prepared.n_allocated_token)
            atoms = max(atoms, prepared.n_allocated_atom)
            chains = max(chains, len(np.unique(prepared.token_chain_id)))
            real_atom_tokens = prepared.atom_token[prepared.atom_mask]
            if len(real_atom_tokens):
                token_atoms = max(token_atoms, int(np.bincount(real_atom_tokens).max()))
            feats = prepared.features
            if "msa" in feats:
                msa_rows = max(msa_rows or 0, int(np.asarray(feats["msa"]).shape[0]))
            if "structural_token_index" in feats:
                structural_tokens = max(structural_tokens or 0, len(feats["structural_token_index"]))
            lm = prepared.lm_pad_length
            if lm is not None:
                lm_length = max(lm_length or 0, lm)

        if not tokens:
            raise ValueError("fit needs at least one job")
        if atom_multiple > 1:
            atoms = -(-atoms // atom_multiple) * atom_multiple
        return cls(
            tokens=tokens,
            atoms=atoms,
            msa_rows=msa_rows or None,
            structural_tokens=structural_tokens or None,
            chains=chains or None,
            token_atoms=token_atoms or None,
            lm_length=lm_length or None,
            masked_centering=masked_centering,
        )
