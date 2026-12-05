import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

import biotite.structure as struc
import numpy as np
from biotite.structure import AtomArray

from mufold.models.opendde.data.constants import (
    ELEMENTS,
    NUCLEIC_BACKBONE_ATOMS,
    PROTEIN_BACKBONE_ATOMS,
    PURINE_RESIDUES,
    PYRIMIDINE_RESIDUES,
    STD_RESIDUES,
)

__all__ = [
    "NO_TWIN",
    "ROLE_IDS",
    "StructuralToken",
    "Token",
    "tokenize",
    "tokenize_structural",
]

# Roles a structural token can take. `atom` covers ligands, modified residues
# and anything else that does not split.
ROLE_IDS: dict[str, int] = {
    "atom": 0,
    "protein_bb": 1,
    "protein_sc": 2,
    "dna_bb": 3,
    "dna_base": 4,
    "rna_bb": 5,
    "rna_base": 6,
}
NO_TWIN = -1

# Ligand token IDs start after the 31 standard residues and depend on element.
_ELEMENT_TOKEN_OFFSET = 31
_ELEMENT_TOKENS: dict[str, int] = {symbol: _ELEMENT_TOKEN_OFFSET + i for i, symbol in enumerate(ELEMENTS)}

# Which atom is preferred as a token's center, most to least.
_PROTEIN_BB_CENTERS = ("CA", "N", "C")
_PROTEIN_SC_CENTERS = ("CB",)
_NUCLEIC_BB_CENTERS = ("C4'", "C4*", "C1'", "C1*")
_PURINE_CENTERS = ("N9", "C4", "C8", "N7", "C5")
_PYRIMIDINE_CENTERS = ("N1", "C2", "C6", "C5", "C4")
_FALLBACK_BASE_CENTERS = ("C1'", "C1*", "N9", "N1")


@dataclass(frozen=True, slots=True)
class Token:
    restype: int
    atom_indices: tuple[int, ...]
    atom_names: tuple[str, ...]
    center_atom_index: int = -1


@dataclass(frozen=True, slots=True)
class StructuralToken:
    restype: int
    atom_indices: tuple[int, ...]
    atom_names: tuple[str, ...]
    center_atom_index: int
    role: str
    parent_residue_idx: int
    twin_token_idx: int = NO_TWIN

    @property
    def role_id(self) -> int:
        return ROLE_IDS[self.role]


def _annotations(atom_array: AtomArray, *names: str) -> tuple[np.ndarray, ...]:
    return tuple(atom_array.get_annotation(name) for name in names)


def _center_of(pairs: Sequence[tuple[int, str]], preferred: Iterable[str]) -> int:
    by_name = {name: index for index, name in reversed(pairs)}
    for name in preferred:
        if name in by_name:
            return by_name[name]
    return pairs[0][0]


def _partition(token: Token, group: frozenset[str]) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Split a token's atoms by membership of `group`, keeping order."""
    pairs = list(zip(token.atom_indices, token.atom_names, strict=True))
    inside = [p for p in pairs if p[1] in group]
    outside = [p for p in pairs if p[1] not in group]
    # A residue with no recognized backbone stays whole rather than inverting.
    return (inside, outside) if inside else (pairs, [])


def _unzip(pairs: Sequence[tuple[int, str]]) -> tuple[tuple[int, ...], tuple[str, ...]]:
    indices, names = zip(*pairs, strict=True)
    return tuple(indices), tuple(names)


def tokenize(atom_array: AtomArray) -> list[Token]:
    res_names, mol_types, atom_names, elements = _annotations(
        atom_array, "res_name", "mol_type", "atom_name", "element"
    )
    bounds = struc.get_residue_starts(atom_array, add_exclusive_stop=True)

    tokens: list[Token] = []
    for begin, end in itertools.pairwise(bounds):
        restype = STD_RESIDUES.get(str(res_names[begin]))
        if restype is not None and str(mol_types[begin]) != "ligand":
            indices = tuple(range(int(begin), int(end)))
            tokens.append(Token(restype, indices, tuple(str(atom_names[i]) for i in indices)))
            continue

        for i in range(int(begin), int(end)):
            element = str(elements[i]).upper()
            if element not in _ELEMENT_TOKENS:
                raise ValueError(f"unknown element {element!r} at atom index {i}")
            tokens.append(Token(_ELEMENT_TOKENS[element], (i,), (str(atom_names[i]),)))
    return _attach_centers(atom_array, tokens)


def _attach_centers(atom_array: AtomArray, tokens: list[Token]) -> list[Token]:
    (mask,) = _annotations(atom_array, "center_atom_mask")
    centers = np.flatnonzero(mask)
    if len(centers) != len(tokens):
        raise ValueError(f"{len(centers)} center atoms marked but {len(tokens)} tokens produced")
    return [replace(t, center_atom_index=int(c)) for t, c in zip(tokens, centers, strict=True)]


def _split_protein(token: Token, parent: int, res_name: str) -> list[StructuralToken]:
    backbone, sidechain = _partition(token, PROTEIN_BACKBONE_ATOMS)
    # Glycine has no sidechain to speak of, and an empty token would have to be
    # special-cased all the way down the atom layout, so it stays whole.
    if res_name == "GLY":
        backbone = list(zip(token.atom_indices, token.atom_names, strict=True))
        sidechain = []

    parts = [(backbone, "protein_bb", _PROTEIN_BB_CENTERS)]
    if sidechain:
        parts.append((sidechain, "protein_sc", _PROTEIN_SC_CENTERS))
    return _build(token, parent, parts)


def _split_nucleic(token: Token, parent: int, res_name: str, mol_type: str) -> list[StructuralToken]:
    backbone, base = _partition(token, NUCLEIC_BACKBONE_ATOMS)
    if res_name in PURINE_RESIDUES:
        base_centers = _PURINE_CENTERS
    elif res_name in PYRIMIDINE_RESIDUES:
        base_centers = _PYRIMIDINE_CENTERS
    else:
        base_centers = _FALLBACK_BASE_CENTERS

    parts = [(backbone, f"{mol_type}_bb", _NUCLEIC_BB_CENTERS)]
    if base:
        parts.append((base, f"{mol_type}_base", base_centers))
    return _build(token, parent, parts)


def _build(
    token: Token,
    parent: int,
    parts: Sequence[tuple[Sequence[tuple[int, str]], str, Sequence[str]]],
) -> list[StructuralToken]:
    built = []
    for pairs, role, centers in parts:
        indices, names = _unzip(pairs)
        built.append(
            StructuralToken(
                restype=token.restype,
                atom_indices=indices,
                atom_names=names,
                center_atom_index=_center_of(pairs, centers),
                role=role,
                parent_residue_idx=parent,
            )
        )
    if len(built) == 2:
        built = [replace(built[0], twin_token_idx=1), replace(built[1], twin_token_idx=0)]
    return built


def tokenize_structural(atom_array: AtomArray, tokens: Sequence[Token] | None = None) -> list[StructuralToken]:
    tokens = tokenize(atom_array) if tokens is None else tokens
    res_names, mol_types = _annotations(atom_array, "res_name", "mol_type")

    structural: list[StructuralToken] = []
    for parent, token in enumerate(tokens):
        center = token.center_atom_index
        res_name, mol_type = str(res_names[center]), str(mol_types[center])
        # Only a multi-atom standard polymer residue can be split in two.
        splittable = res_name in STD_RESIDUES and mol_type != "ligand" and len(token.atom_indices) > 1
        if splittable and mol_type == "protein":
            produced = _split_protein(token, parent, res_name)
        elif splittable and mol_type in ("dna", "rna"):
            produced = _split_nucleic(token, parent, res_name, mol_type)
        else:
            produced = [
                StructuralToken(
                    restype=token.restype,
                    atom_indices=token.atom_indices,
                    atom_names=token.atom_names,
                    center_atom_index=token.center_atom_index,
                    role="atom",
                    parent_residue_idx=parent,
                )
            ]

        offset = len(structural)
        for t in produced:
            if t.twin_token_idx != NO_TWIN:
                t = replace(t, twin_token_idx=t.twin_token_idx + offset)
            structural.append(t)
    return structural
