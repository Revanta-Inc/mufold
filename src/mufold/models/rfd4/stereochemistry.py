import warnings
from functools import lru_cache
from itertools import pairwise, permutations

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation

from mufold.atom_array import AtomArray, BondType, get_residue_starts
from mufold.atom_array import ccd_residue as residue
from mufold.atom_array import to_rdkit_mol as to_mol
from mufold.models.rfd4.constants import C_CRD, C_CRDGRP, C_INTCRD

_POLYHEDRA = {
    "tetrahedral": np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float32) / np.sqrt(3),
    "square_planar": np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], np.float32),
    "trigonal_bipyramidal": np.array(
        [[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [-0.5, -np.sqrt(3) / 2, 0], [0, 0, 1], [0, 0, -1]], np.float32
    ),
    "octahedral": np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32),
}
_GEOMETRY = {1: "tetrahedral", 2: "tetrahedral", 6: "square_planar", 7: "trigonal_bipyramidal", 8: "octahedral"}
_METALS = frozenset(
    (
        3,
        4,
        11,
        12,
        13,
        19,
        20,
        31,
        37,
        38,
        49,
        50,
        55,
        56,
        81,
        82,
        83,
        87,
        88,
        *range(21, 31),
        *range(39, 49),
        *range(57, 81),
        *range(89, 104),
    )
)


@lru_cache(maxsize=16)
def _templates(geometry: str, n: int) -> tuple[np.ndarray, ...]:
    if not 3 <= n <= len(_POLYHEDRA[geometry]):
        return ()
    template = _POLYHEDRA[geometry][:n]
    result: list[np.ndarray] = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Optimal rotation is not uniquely or poorly defined")
        for perm in permutations(range(n)):
            candidate = template[list(perm)]
            if not any(Rotation.align_vectors(candidate, existing)[1] < 1e-5 for existing in result):
                result.append(candidate)
    return tuple(result)


def _stereo(atoms: AtomArray) -> tuple[dict[str, int], tuple[tuple[str, str], ...]]:
    mol = to_mol(atoms, use_dative_bonds=True)
    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)
    Chem.AssignAtomChiralTagsFromStructure(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    centers = {}
    for atom in mol.GetAtoms():
        tag = int(atom.GetChiralTag())
        if tag not in _GEOMETRY:
            continue
        if tag in (1, 2):
            neighbors = atom.GetNeighbors()
            if atom.GetAtomicNum() in (15, 16) and sum(a.GetAtomicNum() == 8 for a in neighbors) >= 2:
                continue
            if atom.GetIsAromatic() and any(a.GetAtomicNum() in _METALS for a in neighbors):
                continue
            if len(neighbors) >= 3:
                indices = [a.GetIdx() for a in neighbors[:3]]
                vectors = atoms.coord[indices] - atoms.coord[atom.GetIdx()]
                triple = abs(np.dot(vectors[0], np.cross(vectors[1], vectors[2])))
                if triple / max(float(np.linalg.norm(vectors, axis=-1).prod()), 1e-8) < 0.05:
                    continue
        centers[str(atoms.atom_name[atom.GetIdx()])] = tag
    double = tuple(
        (str(atoms.atom_name[b.GetBeginAtomIdx()]), str(atoms.atom_name[b.GetEndAtomIdx()]))
        for b in mol.GetBonds()
        if b.GetStereo()
        in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS)
    )
    return centers, double


@lru_cache(maxsize=256)
def _ccd_stereo(name: str) -> tuple[dict[str, int], tuple[tuple[str, str], ...]]:
    return _stereo(residue(name))


def add_chirality(f: dict[str, np.ndarray], atoms: AtomArray, rows: np.ndarray, slots: np.ndarray) -> None:
    is_atomized = atoms.get_annotation("atomize")
    if not is_atomized.any():
        return
    assert atoms.bonds is not None
    n = len(atoms)
    categories = atoms.get_annotation_categories()
    types = atoms.get_annotation("chiral_type").copy() if "chiral_type" in categories else np.zeros(n, np.int32)
    eligible = (
        atoms.get_annotation("stereogenic_bond_atoms").copy()
        if "stereogenic_bond_atoms" in categories
        else np.zeros(n, bool)
    )
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    for start, stop in pairwise(starts):
        if not is_atomized[start:stop].any():
            continue
        try:
            centers, double = _ccd_stereo(str(atoms.res_name[start]))
        except (KeyError, ValueError, RuntimeError):
            try:
                centers, double = _stereo(atoms[start:stop])
            except (ValueError, RuntimeError):
                raise ValueError(f"could not determine stereochemistry for {atoms.res_name[start]!r}") from None
        by_name = dict(zip(atoms.atom_name[start:stop].tolist(), range(start, stop), strict=True))
        if "chiral_type" not in categories:
            for name, kind in centers.items():
                if name in by_name:
                    types[by_name[name]] = kind
        if "stereogenic_bond_atoms" not in categories:
            for a, b in double:
                if a in by_name and b in by_name:
                    eligible[[by_name[a], by_name[b]]] = True
    vectors = np.zeros((n, 6, 3), np.float32)
    frames = np.full((n, 6, 8), -1, np.int32)
    owners = np.full((n, 6), -1, np.int32)
    occupied: dict[int, list[int]] = {}
    atomized = is_atomized & (np.bincount(rows)[rows] == 1)

    def coordinates(indices: np.ndarray) -> np.ndarray:
        group = f[C_CRDGRP][rows[indices], slots[indices]]
        for name in (C_CRD, C_INTCRD):
            coords = f[name][rows[indices], slots[indices]]
            if np.isfinite(coords).all() and (name == C_CRD or np.all(group == group[0])):
                return coords
        return atoms.coord[indices]

    def pack(anchor: int, origins: tuple[int, int], neighbors: np.ndarray, coords: np.ndarray) -> None:
        for block in range(6):
            if np.any(vectors[neighbors, block]):
                continue
            vectors[neighbors, block] = coords
            if atomized[[*origins, *neighbors]].all():
                frames[anchor, block, : 2 + len(neighbors)] = rows[[*origins, *neighbors]]
                owners[neighbors, block] = rows[anchor] * 6 + block
            for neighbor in neighbors:
                occupied.setdefault(int(neighbor), []).append(block)
            return

    for center in np.flatnonzero(is_atomized & np.isin(types, tuple(_GEOMETRY))):
        neighbors = np.sort(atoms.bonds.get_bonds(int(center))[0])
        templates = _templates(_GEOMETRY[int(types[center])], len(neighbors))
        if not templates:
            continue
        source = coordinates(np.array([center, *neighbors]))
        centered = source[1:] - source[0]
        unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Optimal rotation is not uniquely or poorly defined")
            rotations = [Rotation.align_vectors(unit, t) for t in templates]
        index = int(np.argmin([r[1] for r in rotations]))
        pack(int(center), (int(center), int(center)), neighbors, rotations[index][0].apply(templates[index]))
    for left, right, kind in atoms.bonds.as_array():
        if kind != BondType.DOUBLE or not (eligible[[left, right]] & is_atomized[[left, right]]).all():
            continue
        left, right = sorted((int(left), int(right)))
        ln = sorted(int(i) for i in atoms.bonds.get_bonds(left)[0] if i != right)
        rn = sorted(int(i) for i in atoms.bonds.get_bonds(right)[0] if i != left)
        if not (1 <= len(ln) <= 2 and 1 <= len(rn) <= 2):
            continue
        indices = np.array([left, right, *ln, *rn])
        source = coordinates(indices)
        axis = source[1] - source[0]
        if np.linalg.norm(axis) < 1e-6:
            continue
        axis /= np.linalg.norm(axis)
        substituents = source[[2, 2 + len(ln)]] - source[:2]
        projected = substituents - (substituents @ axis)[:, None] * axis
        lengths = np.linalg.norm(projected, axis=-1)
        if np.any(lengths < 1e-6):
            continue
        cosine = np.dot(projected[0], projected[1]) / np.prod(lengths)
        if abs(cosine) < 0.5:
            continue
        side = 1 if cosine > 0 else -1
        template = np.array(
            [
                [-0.5, 0, 0],
                [0.5, 0, 0],
                *[[-1, np.sqrt(3) / 2, 0], [-1, -np.sqrt(3) / 2, 0]][: len(ln)],
                *[[1, side * np.sqrt(3) / 2, 0], [1, -side * np.sqrt(3) / 2, 0]][: len(rn)],
            ],
            np.float32,
        )
        centered = source - source[:2].mean(0)
        rotation = Rotation.align_vectors(centered, template)[0]
        pack(left, (left, right), indices, rotation.apply(template))
    for atom, blocks in occupied.items():
        for i, block in enumerate(b for b in range(6) if b not in blocks):
            source = sorted(blocks)[i % len(blocks)]
            vectors[atom, block] = vectors[atom, source]
            owners[atom, block] = owners[atom, source]
    _, first = np.unique(rows, return_index=True)
    f["chirality"] = vectors[first].reshape(-1, 18)
    f["chiral_frame_atoms"] = frames[first]
    f["chiral_slot_owner"] = owners[first]
