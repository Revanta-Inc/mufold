from dataclasses import dataclass
from typing import Literal

import numpy as np
from rdkit import Chem
from scipy.spatial import KDTree

from mufold.atom_array import AtomArray, BondType


@dataclass(frozen=True)
class GeometryFinding:
    kind: Literal["strained_bond", "clash"]
    atoms: tuple[int, int]
    distance: float
    description: str


def residue_label(atoms: AtomArray, i: int) -> str:
    return f"{atoms.chain_id[i]}:{atoms.res_id[i]}{atoms.ins_code[i]}:{atoms.res_name[i]}"


def atom_label(atoms: AtomArray, i: int) -> str:
    return f"{residue_label(atoms, i)}:{atoms.atom_name[i]}"


def packing_geometry_findings(atoms: AtomArray, changed_mask: np.ndarray) -> list[GeometryFinding]:
    changed = np.asarray(changed_mask, dtype=bool)
    if changed.shape != (len(atoms),):
        raise ValueError("changed_mask must have one entry per atom")
    if atoms.bonds is None:
        raise ValueError("packing geometry checks require bonds")
    if not np.isfinite(atoms.coord).all():
        raise ValueError("packing geometry checks require finite coordinates")

    periodic = Chem.GetPeriodicTable()
    atomic_numbers = []
    for symbol in atoms.element:
        try:
            number = periodic.GetAtomicNumber(str(symbol).title())
        except RuntimeError as exc:
            raise ValueError(f"unsupported element {symbol!r} in packing geometry") from exc
        if number <= 0:
            raise ValueError(f"unsupported element {symbol!r} in packing geometry")
        atomic_numbers.append(number)
    covalent = np.array([periodic.GetRcovalent(n) for n in atomic_numbers])
    vdw = np.array([periodic.GetRvdw(n) for n in atomic_numbers])
    edges = np.asarray(atoms.bonds.as_array(), dtype=int).reshape(-1, 3)
    neighbors = [set() for _ in range(len(atoms))]
    findings = []

    for a, b, kind in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
        if not (changed[a] or changed[b]) or kind == BondType.COORDINATION:
            continue
        distance = float(np.linalg.norm(atoms.coord[a] - atoms.coord[b]))
        low, high = 0.65 * (covalent[a] + covalent[b]), 1.3 * (covalent[a] + covalent[b]) + 0.15
        if not low <= distance <= high:
            description = (
                f"strained bond {atom_label(atoms, a)}-{atom_label(atoms, b)}: "
                f"{distance:.2f} Å outside {low:.2f}-{high:.2f} Å"
            )
            findings.append(GeometryFinding("strained_bond", (int(a), int(b)), distance, description))

    if not len(atoms):
        return findings
    # Restrict candidate pairs spatially so full receptor structures stay cheap.
    for a, b in sorted(KDTree(atoms.coord).query_pairs(1.3 * float(vdw.max()))):
        if not (changed[a] or changed[b]) or atomic_numbers[a] == 1 or atomic_numbers[b] == 1:
            continue
        if b in neighbors[a] or neighbors[a].intersection(neighbors[b]):
            continue
        distance = float(np.linalg.norm(atoms.coord[a] - atoms.coord[b]))
        minimum = 0.65 * (vdw[a] + vdw[b])
        if distance < minimum:
            description = (
                f"heavy-atom clash {atom_label(atoms, a)}-{atom_label(atoms, b)}: "
                f"{distance:.2f} Å below {minimum:.2f} Å"
            )
            if distance <= 1.3 * (covalent[a] + covalent[b]) + 0.15:
                description += "; supply the bond if these atoms are covalently linked"
            findings.append(GeometryFinding("clash", (int(a), int(b)), distance, description))
    return findings
