import functools
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mufold.ccd import ConformerStore

__all__ = [
    "CONFORMER_STORE",
    "Component",
    "component",
    "conformer_store",
    "leaving_groups",
    "mol_type",
    "one_letter_code",
]

CONFORMER_STORE = ("protenix2", "conformers.npz")
_METADATA = ("chem_types", "one_letter_codes", "has_conformer")


@dataclass(frozen=True, slots=True)
class Component:
    """One CCD component's heavy atoms, in the CIF's order."""

    code: str
    atom_name: np.ndarray  # str
    element: np.ndarray  # upper-case symbol
    leaving: np.ndarray  # bool: pdbx_leaving_atom_flag
    bonds: np.ndarray  # [k, 2] atom indices, intra-component
    coord: np.ndarray  # [n, 3] float32: the RDKit reference conformer (zero where unset)
    charge: np.ndarray  # formal charge, from the conformer's molecule
    mask: np.ndarray  # bool: the conformer's ref_mask
    has_conformer: bool

    def __len__(self) -> int:
        return len(self.atom_name)


@dataclass(frozen=True, slots=True)
class _Store:
    conformers: ConformerStore
    chem_types: np.ndarray
    one_letter_codes: np.ndarray
    has_conformer: np.ndarray


@functools.cache
def conformer_store(path: Path | str | None = None, *, namespace: str = "protenix2") -> _Store:
    """The converted store, cached for the process. Mol-1's covers Protenix's components when Protenix's is absent."""
    from tensorferry import exists, load_arrays

    from mufold.weights import path as weights_path

    if path is None:
        path = weights_path(namespace, CONFORMER_STORE[1])
        if namespace == CONFORMER_STORE[0] and not exists(path):
            path = weights_path("mol1", CONFORMER_STORE[1])
            warnings.warn("no protenix2/conformers.npz: using Mol-1's, whose coordinates differ", stacklevel=2)
    arrays = dict(load_arrays(path).result())
    metadata = {name: np.asarray(arrays.pop(name)) for name in _METADATA}
    return _Store(conformers=ConformerStore(**arrays), **metadata)


def _position(code: str, namespace: str) -> int | None:
    return conformer_store(namespace=namespace).conformers._index.get(code)


@functools.cache
def component(code: str, *, namespace: str = "protenix2") -> Component | None:
    """The component `code`, or None when the CCD has no readable atom table for it."""
    store = conformer_store(namespace=namespace)
    position = _position(code, namespace)
    if position is None:
        return None
    entry = store.conformers.get(code)
    assert entry is not None
    return Component(
        code=code,
        atom_name=entry["atom_name"].astype(str),
        element=entry["element"].astype(str),
        leaving=entry["leaving"].astype(bool),
        bonds=entry["bonds"].astype(np.int64),
        coord=entry["coord"].astype(np.float32),
        charge=entry["charge"].astype(np.int64),
        mask=entry["mask"].astype(bool),
        has_conformer=bool(store.has_conformer[position]),
    )


@functools.cache
def mol_type(code: str, *, namespace: str = "protenix2") -> str:
    position = _position(code, namespace)
    if position is None:
        return "ligand"
    link_type = str(conformer_store(namespace=namespace).chem_types[position])
    if "PEPTIDE" in link_type and link_type != "PEPTIDE-LIKE":
        return "protein"
    if "DNA" in link_type:
        return "dna"
    if "RNA" in link_type:
        return "rna"
    return "ligand"


@functools.cache
def one_letter_code(code: str, *, namespace: str = "protenix2") -> str | None:
    """Returns None when the component has no known one-letter code."""
    position = _position(code, namespace)
    if position is None:
        return None
    letter = str(conformer_store(namespace=namespace).one_letter_codes[position])
    return None if letter == "?" else letter


@functools.cache
def leaving_groups(code: str, *, namespace: str = "protenix2") -> dict[str, list[list[str]]] | None:
    from mufold import atom_array as struc

    comp = component(code, namespace=namespace)
    if comp is None:
        return {}
    bonds = struc.BondList(len(comp), np.column_stack([comp.bonds, np.ones(len(comp.bonds), np.int64)]))
    groups: dict[str, list[list[str]]] = defaultdict(list)
    for center in np.flatnonzero(~comp.leaving):
        neighbors, _ = bonds.get_bonds(int(center))
        for leaving in neighbors:
            if not comp.leaving[leaving]:
                continue
            bonds.remove_bond(int(center), int(leaving))
            group = struc.find_connected(bonds, int(leaving))
            if not np.all(comp.leaving[group]):
                return None
            groups[str(comp.atom_name[center])].append(comp.atom_name[group].tolist())
    return dict(groups)
