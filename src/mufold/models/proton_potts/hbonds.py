from itertools import pairwise
from typing import NamedTuple

import numpy as np
from scipy.spatial import KDTree

HA_MAX, DA_MAX, MIN_ANGLE, DISULFIDE_MAX = 3.2, 4.0, 90.0, 2.3
AZIMUTHS = {"cone": (0.0,), "terminal": (0.0, 180.0), "staggered": (60.0, 180.0, 300.0)}

# (residue, atom) -> (model, reference atoms, X-D-H angle in degrees, D-H length in angstrom).
#   bisector:  one H in the plane of two antecedents, opposite to both (planar N-H); the angle is an
#              in-plane rotation of that direction (HBPLUS tilts the backbone H by -4 degrees)
#   terminal:  two in-plane H candidates; references are (antecedent, atom defining the plane)
#   cone:      rotatable group; the H sits on the cone around the antecedent bond, nearest the acceptor
#   staggered: three H at 60/180/300 degrees about the bond; references are (antecedent, second antecedent)
Spec = tuple[str, tuple[str, ...], float, float]
DONORS: dict[tuple[str, str], Spec] = {
    ("ARG", "NE"): ("bisector", ("CD", "CZ"), 0.0, 1.0),
    ("ARG", "NH1"): ("terminal", ("CZ", "NE"), 120.0, 1.0),
    ("ARG", "NH2"): ("terminal", ("CZ", "NE"), 120.0, 1.0),
    ("ASN", "ND2"): ("terminal", ("CG", "CB"), 120.0, 1.0),
    ("GLN", "NE2"): ("terminal", ("CD", "CG"), 120.0, 1.0),
    ("HIS", "ND1"): ("bisector", ("CG", "CE1"), 0.0, 1.0),
    ("HIS", "NE2"): ("bisector", ("CD2", "CE1"), 0.0, 1.0),
    ("TRP", "NE1"): ("bisector", ("CD1", "CE2"), 0.0, 1.0),
    ("LYS", "NZ"): ("staggered", ("CE", "CD"), 112.0, 1.0),
    ("SER", "OG"): ("cone", ("CB",), 110.0, 1.0),
    ("THR", "OG1"): ("cone", ("CB",), 110.0, 1.0),
    ("TYR", "OH"): ("terminal", ("CZ", "CE1"), 110.0, 1.0),
    ("CYS", "SG"): ("cone", ("CB",), 96.0, 1.34),
}
CARBOXYL_DONORS: dict[tuple[str, str], Spec] = {
    (rn, atom): ("terminal", refs, 110.0, 1.0)
    for rn, refs, atoms in (("ASP", ("CG", "CB"), ("OD1", "OD2")), ("GLU", ("CD", "CG"), ("OE1", "OE2")))
    for atom in atoms
}
ACCEPTORS: dict[tuple[str, str], tuple[str, ...]] = {
    ("ASN", "OD1"): ("CG",),
    ("ASP", "OD1"): ("CG",),
    ("ASP", "OD2"): ("CG",),
    ("GLN", "OE1"): ("CD",),
    ("GLU", "OE1"): ("CD",),
    ("GLU", "OE2"): ("CD",),
    ("HIS", "ND1"): ("CG", "CE1"),
    ("HIS", "NE2"): ("CD2", "CE1"),
    ("SER", "OG"): ("CB",),
    ("THR", "OG1"): ("CB",),
    ("TYR", "OH"): ("CZ",),
    ("MET", "SD"): ("CG", "CE"),
    ("CYS", "SG"): ("CB",),
}


class HBond(NamedTuple):
    donor: int  # atom index
    acceptor: int
    da: float  # donor-acceptor distance
    dha: float  # D-H...A angle in degrees
    ha: float  # H...A distance
    hydrogen: np.ndarray  # idealized hydrogen position
    override: bool  # only found because a carboxyl O was allowed to donate


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _angle(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = np.sum(_unit(a - vertex) * _unit(b - vertex), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _perpendicular(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return _unit(v - np.dot(v, axis) * axis)


def _hydrogens(
    model: str, refs: tuple[int, ...], angle: float, length: float, coord: np.ndarray, d: np.ndarray, a: np.ndarray
) -> np.ndarray:
    """Candidate H positions [k,3] of a donor; ``a`` is the acceptor, which only the cone model depends on."""
    axis = _unit(d - coord[refs[0]])
    if model == "bisector":
        other = _unit(d - coord[refs[1]])
        t, n = np.radians(angle), _unit(np.cross(axis, other))
        v = _unit(axis + other)
        rotated = v * np.cos(t) + np.cross(n, v) * np.sin(t) + n * np.dot(n, v) * (1 - np.cos(t))
        return (d + length * rotated)[None]
    side = _perpendicular(a - d if model == "cone" else coord[refs[1]] - coord[refs[0]], axis)
    t, phi = np.radians(AZIMUTHS[model])[:, None], np.radians(180.0 - angle)
    return d + length * (np.cos(phi) * axis + np.sin(phi) * (np.cos(t) * side + np.sin(t) * np.cross(axis, side)))


def find_hbonds(
    coord: np.ndarray, chain: np.ndarray, residue: np.ndarray, resn: np.ndarray, name: np.ndarray
) -> list[HBond]:
    starts = np.flatnonzero(np.diff(residue, prepend=residue[0] - 1))
    index = [{str(name[i]): i for i in range(lo, hi)} for lo, hi in pairwise([*starts, len(name)])]
    donors: dict[int, tuple[str, tuple[int, ...], float, float, bool]] = {}
    acceptors: dict[int, tuple[int, ...]] = {}
    for r, atoms in enumerate(index):
        rn = str(resn[starts[r]])
        prev = index[r - 1].get("C") if r and chain[starts[r - 1]] == chain[starts[r]] else None
        for atom, i in atoms.items():
            if atom == "N" and rn != "PRO" and "CA" in atoms:
                # a residue after a gap still takes the backbone H; only a chain start is an NH3+ group
                if prev is not None:
                    donors[i] = ("bisector", (prev, atoms["CA"]), -4.0, 1.0, False)
                elif "C" in atoms:
                    donors[i] = ("staggered", (atoms["CA"], atoms["C"]), 112.0, 1.0, False)
            for table, override in ((DONORS, False), (CARBOXYL_DONORS, True)):
                if (spec := table.get((rn, atom))) and min(refs := tuple(atoms.get(a, -1) for a in spec[1])) >= 0:
                    donors[i] = (spec[0], refs, spec[2], spec[3], override)
            names = ("C",) if atom in ("O", "OXT") else ACCEPTORS.get((rn, atom), ())
            if names and min(refs := tuple(atoms.get(a, -1) for a in names)) >= 0:
                acceptors[i] = refs
    sulfur = np.flatnonzero((resn == "CYS") & (name == "SG"))
    for i, j in KDTree(coord[sulfur]).query_pairs(DISULFIDE_MAX):  # a disulfide SG carries no hydrogen
        donors.pop(int(sulfur[i]), None)
        donors.pop(int(sulfur[j]), None)
    if not donors or not acceptors:
        return []

    d_idx, a_idx = np.array(sorted(donors)), np.array(sorted(acceptors))
    bonds = []
    for di, partners in zip(
        d_idx.tolist(), KDTree(coord[d_idx]).query_ball_tree(KDTree(coord[a_idx]), DA_MAX), strict=True
    ):
        model, refs, angle, length, override = donors[di]
        d = coord[di]
        fixed = None if model == "cone" else _hydrogens(model, refs, angle, length, coord, d, d)
        for ai in a_idx[partners].tolist():
            a = coord[ai]
            hs = _hydrogens(model, refs, angle, length, coord, d, a) if fixed is None else fixed
            ha = np.linalg.norm(hs - a, axis=1)
            h, dha = hs[ha.argmin()], float(_angle(d, hs[ha.argmin()], a))
            ante = coord[list(acceptors[ai])]
            if ai == di or ha.min() > HA_MAX or dha < MIN_ANGLE or (_angle(ante, a, d) < MIN_ANGLE).any():
                continue
            # H-A-AA is only enforced for single-antecedent acceptors; HBPLUS leaves it open for ring N
            if len(ante) == 1 and _angle(ante[0], a, h) < MIN_ANGLE:
                continue
            bonds.append(HBond(di, ai, float(np.linalg.norm(d - a)), dha, float(ha.min()), h, override))
    return bonds
