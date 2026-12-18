from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from mufold.atom_array import AtomArray, AtomArrayStack, connect_via_residue_names, get_residue_starts

type Frames = AtomArray | AtomArrayStack | Sequence[AtomArray]

_IDENTITY = ("chain_id", "res_id", "ins_code", "res_name", "atom_name", "element", "hetero")


def check_topology(atoms: AtomArray, reference: AtomArray) -> None:
    """Require identical atom identity and order; coordinates and auxiliary annotations may differ."""
    if len(atoms) != len(reference) or any(
        not np.array_equal(atoms.get_annotation(name), reference.get_annotation(name)) for name in _IDENTITY
    ):
        raise ValueError("starting frames must match the prepared atom identity and order")
    if atoms.bonds is not None and reference.bonds is not None:

        def bond_rows(array: AtomArray) -> set[tuple[int, int, int]]:
            assert array.bonds is not None
            return {(min(int(i), int(j)), max(int(i), int(j)), int(kind)) for i, j, kind in array.bonds.as_array()}

        if bond_rows(atoms) != bond_rows(reference):
            raise ValueError("starting frame bonds must match the prepared topology")


def frame_arrays(frames: Frames, *, reference: AtomArray | None = None) -> tuple[AtomArray, np.ndarray]:
    """Return shared topology and [frames, real_atoms, 3] coordinates in Angstroms."""
    if isinstance(frames, AtomArray):
        atoms, coordinates = frames, frames.coord[None]
    elif isinstance(frames, AtomArrayStack):
        if frames.stack_depth() == 0:
            raise ValueError("starting frames must be non-empty")
        atoms, coordinates = frames[0], frames.coord
    else:
        if isinstance(frames, str | bytes) or not isinstance(frames, Sequence) or not len(frames):
            raise TypeError("frames must be an AtomArray, AtomArrayStack, or non-empty sequence of AtomArrays")
        if not all(isinstance(frame, AtomArray) for frame in frames):
            raise TypeError("every frame must be an AtomArray")
        atoms = frames[0]
        for frame in frames[1:]:
            check_topology(frame, atoms)
        coordinates = np.stack([frame.coord for frame in frames])
    if not len(atoms):
        raise ValueError("frames must contain atoms")
    if reference is not None:
        check_topology(atoms, reference)
    return atoms, np.asarray(coordinates, np.float32)


def atom_stack(atoms: AtomArray, coordinates: np.ndarray) -> AtomArrayStack:
    """Copy topology and annotations onto a stack without sharing the caller's arrays."""
    coordinates = np.asarray(coordinates, np.float32)
    result = AtomArrayStack(len(coordinates), len(atoms))
    for name in atoms.get_annotation_categories():
        result.set_annotation(name, atoms.get_annotation(name).copy())
    result.bonds = None if atoms.bonds is None else atoms.bonds.copy()
    result.coord = coordinates.copy()
    return result


@dataclass
class _Chain:
    index: int
    residues: list = field(default_factory=list)

    @property
    def n_residues(self) -> int:
        return len(self.residues)


@dataclass
class _Residue:
    index: int
    name: str
    chain: _Chain
    atoms: list = field(default_factory=list)

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)


@dataclass
class _Atom:
    index: int
    name: str
    element: str
    residue: _Residue


class Topology:
    """Indexed views of an AtomArray's chains, residues, atoms, and declared bonds."""

    def __init__(self, atoms: AtomArray) -> None:
        self.atom_array = atoms
        self.chains: list[_Chain] = []
        self.residues: list[_Residue] = []
        self.atoms: list[_Atom] = []
        chains: dict[str, _Chain] = {}
        starts = get_residue_starts(atoms, add_exclusive_stop=True)
        for start, stop in pairwise(starts):
            chain_id = str(atoms.chain_id[start])
            if chain_id not in chains:
                chains[chain_id] = _Chain(len(chains))
                self.chains.append(chains[chain_id])
            chain = chains[chain_id]
            residue = _Residue(len(self.residues), str(atoms.res_name[start]), chain)
            self.residues.append(residue)
            chain.residues.append(residue)
            for index in range(start, stop):
                atom = _Atom(index, str(atoms.atom_name[index]), str(atoms.element[index]).upper(), residue)
                self.atoms.append(atom)
                residue.atoms.append(atom)
        bonds = atoms.bonds if atoms.bonds is not None else connect_via_residue_names(atoms)
        self.bonds = [(self.atoms[int(i)], self.atoms[int(j)]) for i, j, _ in bonds.as_array()]

    def atom(self, index: int) -> _Atom:
        return self.atoms[index]


class GeometryFrames:
    """Frame-independent topology plus Angstrom coordinates for host geometry checks."""

    def __init__(self, frames: Frames) -> None:
        atoms, self.xyz = frame_arrays(frames)
        self.topology = Topology(atoms)
        self.n_atoms = len(atoms)
        self.n_residues = len(self.topology.residues)

    def __len__(self) -> int:
        return len(self.xyz)
