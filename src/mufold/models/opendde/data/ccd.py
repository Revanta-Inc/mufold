import functools
import os
from pathlib import Path

import numpy as np

from mufold.ccd import ConformerStore

__all__ = [
    "CONFORMER_STORE_NAME",
    "Component",
    "conformer_store",
    "get_component",
    "leaving_groups",
    "root_dir",
]

CONFORMER_STORE_NAME = "conformers.npz"


class Component:
    __slots__ = ("atom_name", "bonds", "charge", "code", "coord", "element", "leaving", "mask")

    def __init__(self, code: str, **arrays: np.ndarray) -> None:
        self.code = code
        for name, value in arrays.items():
            setattr(self, name, value)

    def __len__(self) -> int:
        return len(self.coord)

    def __repr__(self) -> str:
        return f"Component({self.code!r}, {len(self)} atoms)"

    def select(self, keep: np.ndarray) -> "Component":
        """A copy holding only the atoms `keep` selects, with bonds reindexed."""
        renumber = np.full(len(self.atom_name), -1)
        renumber[np.flatnonzero(keep)] = np.arange(int(np.count_nonzero(keep)))
        bonds = self.bonds[keep[self.bonds].all(axis=-1)] if len(self.bonds) else self.bonds
        return Component(
            self.code,
            atom_name=self.atom_name[keep],
            coord=self.coord[keep],
            charge=self.charge[keep],
            element=self.element[keep],
            mask=self.mask[keep],
            leaving=self.leaving[keep],
            bonds=renumber[bonds] if len(bonds) else bonds,
        )

    def without_hydrogens(self) -> "Component":
        return self.select(~np.isin(self.element, ("H", "D")))


def root_dir() -> Path:
    return Path(os.environ.get("OPENDDE_ROOT_DIR", Path.home() / ".cache" / "opendde"))


@functools.cache
def conformer_store(path: Path | str | None = None) -> ConformerStore:
    """Load the converted conformer store, cached for the process."""
    from tensorferry import exists

    from mufold.weights import path as weights_path

    if path is not None:
        return ConformerStore.load(path)

    candidates = [
        root_dir() / "common" / CONFORMER_STORE_NAME,
        weights_path("opendde", CONFORMER_STORE_NAME),
    ]
    for candidate in candidates:
        if exists(candidate):
            return ConformerStore.load(candidate)
    raise FileNotFoundError(
        "no converted conformer store found; looked in " + ", ".join(str(c) for c in candidates) + "\nBuild one with:\n"
        "    python -m mufold.models.opendde.convert.conformers "
        "$OPENDDE_ROOT_DIR/common/components.cif.rdkit_mol.pkl weights/opendde/conformers.npz"
    )


def get_component(code: str, *, keep_hydrogens: bool = False) -> Component | None:
    """Reference conformer for a CCD code, or None if it is not in the store."""
    entry = conformer_store().get(code)
    if entry is None:
        return None
    component = Component(code, **entry)
    return component if keep_hydrogens else component.without_hydrogens()


def leaving_groups(component: Component) -> dict[str, list[list[str]]]:
    groups: dict[str, list[list[str]]] = {}
    if not len(component.bonds):
        return groups

    # Bond-table order, not atom-index order. Each bond is stored once and
    # appended to both ends, so a center's neighbors arrive as ``get_bonds``
    # would yield them.
    adjacency: dict[int, list[int]] = {}
    for i, j in component.bonds:
        i, j = int(i), int(j)
        adjacency.setdefault(i, []).append(j)
        adjacency.setdefault(j, []).append(i)

    names = component.atom_name
    leaving = component.leaving
    for center in np.flatnonzero(~leaving):
        center = int(center)
        center_name = str(names[center])
        for neighbor in adjacency.get(center, ()):
            if not leaving[neighbor]:
                continue
            # Walk the leaving side, never stepping back through the center.
            seen, stack = {neighbor}, [neighbor]
            while stack:
                current = stack.pop()
                for nxt in adjacency.get(current, ()):
                    if nxt != center and nxt not in seen and leaving[nxt]:
                        seen.add(nxt)
                        stack.append(nxt)
            groups.setdefault(center_name, []).append(sorted(str(names[i]) for i in seen))
    return groups
