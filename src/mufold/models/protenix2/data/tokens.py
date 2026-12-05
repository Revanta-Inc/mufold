import itertools
from dataclasses import dataclass

import numpy as np
from biotite.structure import AtomArray

from mufold.models.protenix2.data.constants import ELEMENT_TOKENS, STD_RESIDUES
from mufold.models.protenix2.data.structure import residue_starts

__all__ = ["Token", "tokenize"]


@dataclass(frozen=True, slots=True)
class Token:
    """One token: its tokenizer value, its atoms (indices into the atom array) and its center atom."""

    value: int
    atom_indices: tuple[int, ...]
    atom_names: tuple[str, ...]
    center_atom_index: int


def tokenize(array: AtomArray) -> list[Token]:
    """Tokens in atom order, with their center atoms."""
    res_name, mol_type = array.res_name, array.get_annotation("mol_type")
    atom_name, element = array.atom_name, array.element
    starts = residue_starts(array.chain_id, array.res_id, array.res_name)

    groups: list[tuple[int, tuple[int, ...]]] = []
    for start, stop in itertools.pairwise(starts.tolist()):
        value = STD_RESIDUES.get(str(res_name[start]))
        if value is not None and mol_type[start] != "ligand":
            groups.append((value, tuple(range(start, stop))))
            continue
        for i in range(start, stop):
            token = ELEMENT_TOKENS.get(str(element[i]))
            if token is None:
                raise ValueError(f"unknown atom element: {element[i]}")
            groups.append((token, (i,)))

    centers = np.flatnonzero(array.get_annotation("center_atom_mask"))
    if len(centers) != len(groups):
        raise ValueError(f"{len(centers)} center atoms for {len(groups)} tokens")
    return [
        Token(value, indices, tuple(str(atom_name[i]) for i in indices), int(center))
        for (value, indices), center in zip(groups, centers, strict=True)
    ]
