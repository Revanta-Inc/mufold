import functools
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from mufold.ccd import Component, ConformerStore
from mufold.models.esmfold2.data.constants import RES_TYPE_TO_CCD

__all__ = ["CONFORMER_STORE_NAME", "STORE_ENV", "Ccd", "conformer_store", "default_ccd"]

CONFORMER_STORE_NAME = "ccd.npz"
STORE_ENV = "ESMFOLD2_CCD_STORE"


@functools.cache
def conformer_store(path: Path | str | None = None) -> ConformerStore:
    """Load the converted CCD store, cached for the process."""
    from tensorferry import exists

    from mufold.weights import path as weights_path

    if path is not None:
        return ConformerStore.load(path)
    candidates: list[Path | str] = []
    if os.environ.get(STORE_ENV):
        candidates.append(os.environ[STORE_ENV])
    candidates.append(weights_path("esmfold2", CONFORMER_STORE_NAME))
    for candidate in candidates:
        if exists(candidate):
            return ConformerStore.load(candidate)
    raise FileNotFoundError(
        "no converted CCD store found; looked in "
        + ", ".join(str(c) for c in candidates)
        + "\nInstall the store with python -m mufold.models.esmfold2.convert.conformers weights/esmfold2/ccd.npz"
    )


class Ccd:
    def __init__(
        self,
        store: ConformerStore | None,
        *,
        overrides: Mapping[str, Component] | None = None,
    ) -> None:
        self.store = store
        self._overrides = dict(overrides) if overrides else {}
        self._entries: dict[str, dict[str, np.ndarray] | None] = {}
        self._positions: dict[str, dict[str, np.ndarray]] = {}

    def with_components(self, components: Mapping[str, Component]) -> "Ccd":
        if not components:
            return self
        return Ccd(self.store, overrides={**self._overrides, **components})

    def _entry(self, code: str) -> dict[str, np.ndarray] | None:
        if code not in self._entries:
            custom = self._overrides.get(code)
            if custom is not None:
                self._entries[code] = custom.to_store_entry(keep_hydrogens=False)
            elif self.store is not None:
                self._entries[code] = self.store.get(code)
            else:
                self._entries[code] = None
        return self._entries[code]

    def atoms(self, code: str) -> list[tuple[str, str, int]] | None:
        """`(name, element, formal charge)` per atom."""
        entry = self._entry(code)
        if entry is None:
            return None
        return list(zip(entry["atom_name"].tolist(), entry["element"].tolist(), entry["charge"].tolist(), strict=True))

    def conformer(self, code: str) -> dict[str, np.ndarray] | None:
        """Atom name to float32 position (Computed, else Ideal)."""
        entry = self._entry(code)
        if entry is None:
            return None
        if code not in self._positions:
            self._positions[code] = dict(zip(entry["atom_name"].tolist(), entry["coord"], strict=True))
        return self._positions[code]

    def ligand_atom_pos(self, code: str, atom_name: str) -> np.ndarray | None:
        """One atom's conformer position, or None."""
        conformer = self.conformer(code)
        return conformer.get(atom_name) if conformer else None

    def idealized_atom_pos(self, res_type: int, atom_name: str) -> np.ndarray | None:
        return self.ligand_atom_pos(RES_TYPE_TO_CCD[res_type], atom_name)

    def bonds(self, code: str) -> list[tuple[str, str]] | None:
        """Bonded atom-name pairs, or None if there are none."""
        entry = self._entry(code)
        if entry is None or not len(entry["bonds"]):
            return None
        names = entry["atom_name"].tolist()
        return [(names[i], names[j]) for i, j in entry["bonds"].tolist()]

    def leaving_atoms(self, code: str) -> set[str]:
        """Names flagged `leaving_atom` (OXT, OP3, ...); empty if unknown."""
        entry = self._entry(code)
        if entry is None:
            return set()
        return set(entry["atom_name"][entry["leaving"]].tolist())


@functools.cache
def default_ccd(path: Path | str | None = None) -> Ccd:
    """:class:`Ccd` over :func:`conformer_store`, cached for the process."""
    return Ccd(conformer_store(path))
