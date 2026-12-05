from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "CHIRAL_ATOM",
    "CONSTRAINT_DTYPES",
    "PLANAR_BOND",
    "PLANAR_RING_5",
    "PLANAR_RING_6",
    "RDKIT_BOUNDS",
    "STEREO_BOND",
    "Affinity",
    "Constraint",
    "Contact",
    "Pocket",
    "TokenRef",
    "chiral_atom_constraints",
    "empty_constraints",
    "flatness_constraints",
    "geometry_constraints",
    "residue_constraints",
    "stereo_bond_constraints",
]

type TokenRef = tuple[str, int | str]
"""Polymer residues are 1-based. Ligand tokens use atom names."""


@dataclass(frozen=True, slots=True)
class Pocket:
    binder: str
    contacts: Sequence[TokenRef]  # stored as a tuple
    max_distance: float = 6.0
    force: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "contacts", tuple(tuple(c) for c in self.contacts))


@dataclass(frozen=True, slots=True)
class Contact:
    token1: TokenRef
    token2: TokenRef
    max_distance: float = 6.0
    force: bool = False


type Constraint = Pocket | Contact


@dataclass(frozen=True, slots=True)
class Affinity:
    """Predict binding affinity for `binder`, a single-copy ligand chain."""

    binder: str

RDKIT_BOUNDS = np.dtype(
    [
        ("atom_idxs", "2i4"),
        ("is_bond", "?"),
        ("is_angle", "?"),
        ("upper_bound", "f4"),
        ("lower_bound", "f4"),
    ]
)
CHIRAL_ATOM = np.dtype([("atom_idxs", "4i4"), ("is_reference", "?"), ("is_r", "?")])
# is_reference records which stereo bonds are checks.
STEREO_BOND = np.dtype([("atom_idxs", "4i4"), ("is_reference", "?"), ("is_e", "?")])
PLANAR_BOND = np.dtype([("atom_idxs", "6i4")])
PLANAR_RING_5 = np.dtype([("atom_idxs", "5i4")])
PLANAR_RING_6 = np.dtype([("atom_idxs", "6i4")])

CONSTRAINT_DTYPES: dict[str, np.dtype] = {
    "rdkit_bounds_constraints": RDKIT_BOUNDS,
    "chiral_atom_constraints": CHIRAL_ATOM,
    "stereo_bond_constraints": STEREO_BOND,
    "planar_bond_constraints": PLANAR_BOND,
    "planar_ring_5_constraints": PLANAR_RING_5,
    "planar_ring_6_constraints": PLANAR_RING_6,
}


def empty_constraints() -> dict[str, np.ndarray]:
    return {name: np.zeros(0, dtype) for name, dtype in CONSTRAINT_DTYPES.items()}


def geometry_constraints(mol: Any, idx_map: Mapping[int, int]) -> np.ndarray:
    """RDKit bounds for every kept atom pair (i < j)."""
    from rdkit import Chem
    from rdkit.Chem.rdDistGeom import GetMoleculeBoundsMatrix

    if mol.GetNumAtoms() <= 1:
        return np.zeros(0, RDKIT_BOUNDS)

    # Ensure RingInfo is initialized
    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)

    bounds = GetMoleculeBoundsMatrix(
        mol,
        set15bounds=True,
        scaleVDW=True,
        doTriangleSmoothing=True,
        useMacrocycle14config=False,
    )
    bonds = {tuple(sorted(b)) for b in mol.GetSubstructMatches(Chem.MolFromSmarts("*~*"))}
    angles = {tuple(sorted([a[0], a[2]])) for a in mol.GetSubstructMatches(Chem.MolFromSmarts("*~*~*"))}

    rows = []
    upper_i, upper_j = np.triu_indices(mol.GetNumAtoms(), k=1)
    for i, j in zip(upper_i.tolist(), upper_j.tolist(), strict=True):
        if i in idx_map and j in idx_map:
            key = (i, j)
            rows.append(
                (
                    (idx_map[i], idx_map[j]),
                    key in bonds,
                    key in angles,
                    bounds[i, j],
                    bounds[j, i],
                )
            )
    return np.array(rows, dtype=RDKIT_BOUNDS)


def chiral_atom_constraints(mol: Any, idx_map: Mapping[int, int]) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import HybridizationType

    rows = []
    if all(atom.HasProp("_CIPRank") for atom in mol.GetAtoms()):
        for center_idx, orientation in Chem.FindMolChiralCenters(mol, includeUnassigned=False):
            center = mol.GetAtomWithIdx(center_idx)
            neighbors = [(n.GetIdx(), int(n.GetProp("_CIPRank"))) for n in center.GetNeighbors()]
            neighbors = sorted(neighbors, key=lambda n: n[1], reverse=True)
            neighbors = tuple(n[0] for n in neighbors)
            is_r = orientation == "R"

            if len(neighbors) > 4 or center.GetHybridization() != HybridizationType.SP3:
                continue

            atom_idxs = (*neighbors[:3], center_idx)
            if all(i in idx_map for i in atom_idxs):
                rows.append((tuple(idx_map[i] for i in atom_idxs), True, is_r))

            if len(neighbors) == 4:
                for skip_idx in range(3):
                    chiral_set = neighbors[:skip_idx] + neighbors[skip_idx + 1 :]
                    if skip_idx % 2 == 0:
                        atom_idxs = (*chiral_set[::-1], center_idx)
                    else:
                        atom_idxs = (*chiral_set, center_idx)
                    if all(i in idx_map for i in atom_idxs):
                        rows.append((tuple(idx_map[i] for i in atom_idxs), False, is_r))
    return np.array(rows, dtype=CHIRAL_ATOM)


def stereo_bond_constraints(mol: Any, idx_map: Mapping[int, int]) -> np.ndarray:
    from rdkit.Chem.rdchem import BondStereo

    rows = []
    if all(atom.HasProp("_CIPRank") for atom in mol.GetAtoms()):
        for bond in mol.GetBonds():
            stereo = bond.GetStereo()
            if stereo not in {BondStereo.STEREOE, BondStereo.STEREOZ}:
                continue
            start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()

            def ranked(atom_idx: int, other: int) -> list[int]:
                found = [
                    (n.GetIdx(), int(n.GetProp("_CIPRank")))
                    for n in mol.GetAtomWithIdx(atom_idx).GetNeighbors()
                    if n.GetIdx() != other
                ]
                return [n[0] for n in sorted(found, key=lambda n: n[1], reverse=True)]

            start_neighbors, end_neighbors = ranked(start, end), ranked(end, start)
            is_e = stereo == BondStereo.STEREOE

            atom_idxs = (start_neighbors[0], start, end, end_neighbors[0])
            if all(i in idx_map for i in atom_idxs):
                rows.append((tuple(idx_map[i] for i in atom_idxs), True, is_e))

            if len(start_neighbors) == 2 and len(end_neighbors) == 2:
                atom_idxs = (start_neighbors[1], start, end, end_neighbors[1])
                if all(i in idx_map for i in atom_idxs):
                    rows.append((tuple(idx_map[i] for i in atom_idxs), False, is_e))
    return np.array(rows, dtype=STEREO_BOND)


_PLANAR_SMARTS = {
    "planar_bond_constraints": ("[C;X3;^2](*)(*)=[C;X3;^2](*)(*)", PLANAR_BOND),
    "planar_ring_5_constraints": ("[ar5^2]1[ar5^2][ar5^2][ar5^2][ar5^2]1", PLANAR_RING_5),
    "planar_ring_6_constraints": ("[ar6^2]1[ar6^2][ar6^2][ar6^2][ar6^2][ar6^2]1", PLANAR_RING_6),
}


def flatness_constraints(mol: Any, idx_map: Mapping[int, int]) -> dict[str, np.ndarray]:
    from rdkit import Chem

    out = {}
    for name, (smarts, dtype) in _PLANAR_SMARTS.items():
        rows = [
            (tuple(idx_map[i] for i in match),)
            for match in mol.GetSubstructMatches(Chem.MolFromSmarts(smarts))
            if all(i in idx_map for i in match)
        ]
        out[name] = np.array(rows, dtype=dtype)
    return out


def residue_constraints(mol: Any, idx_map: Mapping[int, int]) -> dict[str, np.ndarray]:
    bounds = geometry_constraints(mol, idx_map)
    chiral = chiral_atom_constraints(mol, idx_map)
    stereo = stereo_bond_constraints(mol, idx_map)
    return {
        "rdkit_bounds_constraints": bounds,
        "chiral_atom_constraints": chiral,
        "stereo_bond_constraints": stereo,
        **flatness_constraints(mol, idx_map),
    }
