import functools
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers

from mufold.atom_array import AtomArray, BondList, BondType, connect_via_residue_names
from mufold.atom_array import to_rdkit_mol as to_mol

DEFAULT_BOND_TOLERANCE_ANGSTROM = 0.25
DEFAULT_ANGLE_TOLERANCE_DEGREES = 20.0


def validate_tolerance(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def length_bounds(center: float, tolerance: float) -> tuple[float, float]:
    return max(0.0, center - tolerance), center + tolerance


@dataclass(frozen=True)
class UFFGeometry:
    bonds: np.ndarray
    bond_lengths: np.ndarray
    angles: np.ndarray
    angle_degrees: np.ndarray

    def bond_windows(self, tolerance: float) -> dict[tuple[int, int], tuple[float, float]]:
        validate_tolerance(tolerance, "bond tolerance")
        return {
            (int(i), int(j)): length_bounds(float(center), tolerance)
            for (i, j), center in zip(self.bonds.T, self.bond_lengths, strict=True)
        }


def uff_geometry(atoms: AtomArray) -> UFFGeometry:
    """Resolve UFF parameters in the input atom order, including declared cross-links."""
    topology = atoms.copy()
    # Conversion creates a conformer; its coordinates do not enter parameter lookup.
    topology.coord = np.zeros((len(topology), 3), np.float32)
    bond_list = topology.bonds if topology.bonds is not None else connect_via_residue_names(topology)
    # AtomArray cross-links may specify connectivity alone. Treat these as
    # single bonds for UFF typing without changing the caller's BondList.
    bond_array = bond_list.as_array()
    bond_array[bond_array[:, 2] == BondType.ANY, 2] = BondType.SINGLE
    bond_list = BondList(len(topology), bond_array)
    topology.bonds = bond_list
    molecule = to_mol(topology, kekulize=True)
    Chem.SanitizeMol(molecule)
    molecule = Chem.AddHs(molecule)
    bonds = sorted({(min(int(i), int(j)), max(int(i), int(j))) for i, j, _ in bond_list.as_array()})
    neighbors: dict[int, set[int]] = defaultdict(set)
    lengths = []
    for i, j in bonds:
        neighbors[i].add(j)
        neighbors[j].add(i)
        parameters = rdForceFieldHelpers.GetUFFBondStretchParams(molecule, i, j)
        if parameters is None:
            raise ValueError(f"RDKit UFF has no bond parameters for atom indices {(i, j)}")
        lengths.append(parameters[1])
    angles, values = [], []
    for center, adjacent in sorted(neighbors.items()):
        for i, k in combinations(sorted(adjacent), 2):
            parameters = rdForceFieldHelpers.GetUFFAngleBendParams(molecule, i, center, k)
            if parameters is None:
                raise ValueError(f"RDKit UFF has no angle parameters for atom indices {(i, center, k)}")
            angles.append((i, k, center))
            values.append(parameters[1])
    return UFFGeometry(
        np.asarray(bonds, np.int32).reshape(-1, 2).T,
        np.asarray(lengths, np.float32),
        np.asarray(angles, np.int32).reshape(-1, 3).T,
        np.asarray(values, np.float32),
    )


def covalent_length_bounds(first: str, second: str, tolerance: float) -> tuple[float, float]:
    """Broad fallback for a missing topology bond; the topology check flags that omission."""
    table = Chem.GetPeriodicTable()
    center = table.GetRcovalent(first.capitalize()) + table.GetRcovalent(second.capitalize())
    return length_bounds(center, tolerance)


@functools.cache
def disulfide_length() -> float:
    molecule = Chem.AddHs(Chem.MolFromSmiles("CSSC"))
    parameters = rdForceFieldHelpers.GetUFFBondStretchParams(molecule, 1, 2)
    assert parameters is not None
    return float(parameters[1])
