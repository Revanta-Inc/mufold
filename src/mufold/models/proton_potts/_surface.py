"""Pure NumPy/SciPy Shrake-Rupley SASA and P-SEA secondary structure annotation."""

from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.spatial import KDTree

__all__ = ["psea_sse", "shrake_rupley_sasa"]

# Single-atom Van der Waals radii (Å): Mantina et al. (2009) for main-group elements, RDKit for transition metals.
_VDW_RADII: dict[str, float] = {
    "H": 1.10,
    "HE": 1.40,
    "LI": 1.81,
    "BE": 1.53,
    "B": 1.92,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "NE": 1.54,
    "NA": 2.27,
    "MG": 1.73,
    "AL": 1.84,
    "SI": 2.10,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "AR": 1.88,
    "K": 2.75,
    "CA": 2.31,
    "GA": 1.87,
    "GE": 2.11,
    "AS": 1.85,
    "SE": 1.90,
    "BR": 1.83,
    "KR": 2.02,
    "RB": 3.03,
    "SR": 2.49,
    "IN": 1.93,
    "SN": 2.17,
    "SB": 2.06,
    "TE": 2.06,
    "I": 1.98,
    "XE": 2.16,
    "CS": 3.43,
    "BA": 2.68,
    "TL": 1.96,
    "PB": 2.02,
    "BI": 2.07,
    "PO": 1.97,
    "AT": 2.02,
    "RN": 2.20,
    "FR": 3.48,
    "RA": 2.83,
    "FE": 2.05,
    "CU": 2.00,
    "ZN": 2.10,
    "MN": 2.05,
    "CO": 2.00,
    "NI": 2.00,
    "MO": 2.10,
    "RU": 2.05,
    "W": 2.10,
    "PT": 2.05,
    "AU": 2.10,
}
_DEFAULT_VDW_RADIUS = 1.80

# Labesse et al. (1997) P-SEA thresholds (distances in Å, angles in radians).
_D3_HELIX = (4.8, 5.8)
_D4_HELIX = (5.8, 7.0)
_R_HELIX = (np.radians(77.0), np.radians(101.0))
_A_HELIX = (np.radians(30.0), np.radians(70.0))

_D2_STRAND = (6.1, 7.3)
_D3_STRAND = (9.0, 10.8)
_D4_STRAND = (11.3, 13.5)
_R_STRAND = (np.radians(110.0), np.radians(138.0))
_A_STRAND = (np.radians(-180.0), np.radians(-125.0), np.radians(145.0), np.radians(180.0))


@lru_cache(maxsize=4)
def _fibonacci_sphere(n: int) -> np.ndarray:
    """Golden-section spiral of `n` approximately equidistant unit vectors (read-only float32)."""
    phi = (3.0 - np.sqrt(5.0)) * np.pi * np.arange(n, dtype=np.float64)
    z = np.linspace(1.0 - 1.0 / n, 1.0 / n - 1.0, n, dtype=np.float64)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    pts = np.empty((n, 3), dtype=np.float32)
    pts[:, 0] = r * np.cos(phi)
    pts[:, 1] = r * np.sin(phi)
    pts[:, 2] = z
    pts.setflags(write=False)
    return pts


def shrake_rupley_sasa(
    coords: np.ndarray,
    elements: np.ndarray | Sequence[str],
    *,
    probe_radius: float = 1.4,
    n_points: int = 1000,
    vdw_radii: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Per-atom Solvent Accessible Surface Area (Å²) via Shrake-Rupley rolling probe.

    Matches ``biotite.structure.sasa(..., vdw_radii="Single")`` on finite, non-coincident atoms
    (or custom per-atom ``vdw_radii`` when provided). Coincident atoms with ``r_j >= r_i`` are
    treated as fully occluded rather than double-counting.
    """
    if n_points < 1:
        raise ValueError(f"n_points must be positive, got {n_points}")
    if probe_radius < 0.0:
        raise ValueError(f"probe_radius must be non-negative, got {probe_radius}")
    xyz = np.asarray(coords, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"coords must have shape (N, 3), got {xyz.shape}")
    n = len(xyz)
    if vdw_radii is None and len(elements) != n:
        raise ValueError(f"elements length {len(elements)} does not match coords length {n}")
    if vdw_radii is not None and len(vdw_radii) != n:
        raise ValueError(f"vdw_radii length {len(vdw_radii)} does not match coords length {n}")
    if n == 0:
        return np.empty(0, dtype=np.float32)

    raw_radii = (
        np.array(
            [_VDW_RADII.get(str(el).strip().upper(), _DEFAULT_VDW_RADIUS) for el in elements],
            dtype=np.float32,
        )
        if vdw_radii is None
        else np.asarray(vdw_radii, dtype=np.float32)
    )
    finite = np.isfinite(xyz).all(axis=-1) & np.isfinite(raw_radii) & (raw_radii >= 0.0)
    radii = raw_radii + np.float32(probe_radius)
    radii_sq = radii * radii

    out = np.full(n, np.nan, dtype=np.float32)
    valid_idx = np.flatnonzero(finite)
    if len(valid_idx) == 0:
        return out

    unit_pts = _fibonacci_sphere(n_points)
    valid_xyz = xyz[valid_idx]
    valid_r = radii[valid_idx]
    valid_r_sq = radii_sq[valid_idx]
    max_r = float(valid_r.max())
    tree = KDTree(valid_xyz)

    area_scale = np.float32(4.0 * np.pi / n_points)
    for local_i, global_i in enumerate(valid_idx):
        ri = valid_r[local_i]
        ri_sq = valid_r_sq[local_i]
        nbrs = np.asarray(tree.query_ball_point(valid_xyz[local_i], float(ri) + max_r), dtype=np.intp)
        nbrs = nbrs[nbrs != local_i]
        exposed = n_points
        if len(nbrs) > 0:
            diff = valid_xyz[nbrs] - valid_xyz[local_i]
            d_sq = np.einsum("ij,ij->i", diff, diff)
            rj = valid_r[nbrs]
            r_sum = ri + rj
            close = d_sq < r_sum * r_sum
            if close.any():
                diff = diff[close]
                d_sq = d_sq[close]
                rj_sq = valid_r_sq[nbrs[close]]
                # Coincident atom with r_j >= r_i completely encloses atom i's probe sphere.
                if ((d_sq == 0.0) & (rj_sq >= ri_sq)).any():
                    exposed = 0
                else:
                    # Point c_i + r_i * u is occluded by j iff ||r_i*u - d_ij||^2 < r_j^2
                    # <=> u . d_ij > (r_i^2 + ||d_ij||^2 - r_j^2) / (2 * r_i).
                    thresh = (ri_sq + d_sq - rj_sq) / (np.float32(2.0) * ri)
                    occluded = (unit_pts @ diff.T > thresh[None, :]).any(axis=1)
                    exposed = n_points - int(occluded.sum())
        out[global_i] = area_scale * ri_sq * exposed
    return out


def _mask_consecutive(mask: np.ndarray, length: int) -> np.ndarray:
    counts = np.zeros(len(mask) - (length - 1), dtype=np.int32)
    for i in range(length):
        counts += mask[i : i + len(counts)]
    seeds = counts == length
    out = np.zeros(len(mask), dtype=bool)
    for i in range(length):
        out[i : i + len(seeds)] |= seeds
    return out


def _extend_region(base: np.ndarray, ext: np.ndarray) -> np.ndarray:
    changes = np.diff(np.concatenate(([False], base)))
    left = np.concatenate(((changes & base)[1:], [False]))
    right = changes & ~base
    return base | ((left | right) & ext)


def _short_strands_with_contacts(
    ca: np.ndarray,
    candidates: np.ndarray,
    *,
    min_contacts: int = 5,
    min_dist: float = 4.2,
    max_dist: float = 5.2,
) -> np.ndarray:
    if not candidates.any():
        return np.zeros(len(candidates), dtype=bool)
    valid = np.isfinite(ca).all(axis=-1)
    valid_ca = ca[valid]
    if len(valid_ca) == 0:
        return np.zeros(len(candidates), dtype=bool)

    tree = KDTree(valid_ca)
    contacts = np.zeros(len(ca), dtype=np.int32)
    for idx in np.flatnonzero(candidates):
        nbrs = tree.query_ball_point(ca[idx], max_dist)
        if nbrs:
            dists = np.linalg.norm(valid_ca[nbrs] - ca[idx], axis=-1)
            contacts[idx] = int(np.count_nonzero(dists > min_dist))

    changes = np.flatnonzero(np.diff(np.concatenate(([False], candidates))))
    bounds = np.append(changes, len(ca))
    out = np.zeros(len(candidates), dtype=bool)
    for start, stop in pairwise(bounds):
        if candidates[start] and int(contacts[start:stop].sum()) >= min_contacts:
            out[start:stop] = True
    return out


def _angles(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    v1 = p0 - p1
    v2 = p2 - p1
    n1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    n2 = np.linalg.norm(v2, axis=-1, keepdims=True)
    cos = np.einsum("ij,ij->i", v1 / n1, v2 / n2)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def _dihedrals(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    v1 = p1 - p0
    v2 = p2 - p1
    v3 = p3 - p2
    v1 = v1 / np.linalg.norm(v1, axis=-1, keepdims=True)
    v2 = v2 / np.linalg.norm(v2, axis=-1, keepdims=True)
    v3 = v3 / np.linalg.norm(v3, axis=-1, keepdims=True)
    n1 = np.cross(v1, v2)
    n2 = np.cross(v2, v3)
    x = np.einsum("ij,ij->i", n1, n2)
    y = np.einsum("ij,ij->i", np.cross(n1, n2), v2)
    return np.arctan2(y, x)


def psea_sse(
    ca_coords: np.ndarray,
    res_ids: np.ndarray | Sequence[int],
    chain_ids: np.ndarray | Sequence[Any],
) -> np.ndarray:
    """Annotate per-residue P-SEA secondary structure ('a' helix, 'b' strand, 'c' coil, '' missing CA).

    Breaks continuity across chain changes and residue-ID gaps while treating insertion codes
    (consecutive residues with equal ``res_id`` in the same chain) as continuous.
    """
    ca = np.asarray(ca_coords, dtype=np.float64)
    if ca.ndim != 2 or ca.shape[1] != 3:
        raise ValueError(f"ca_coords must have shape (N, 3), got {ca.shape}")
    rids = np.asarray(res_ids)
    cids = np.asarray(chain_ids)
    n_res = len(ca)
    if len(rids) != n_res or len(cids) != n_res:
        raise ValueError(f"res_ids ({len(rids)}) and chain_ids ({len(cids)}) must match ca_coords ({n_res})")

    nonfinite = ~np.isfinite(ca).all(axis=-1)
    if nonfinite.any():
        ca = ca.copy()
        ca[nonfinite] = np.nan

    if n_res <= 5:
        sse = np.full(n_res, "c", dtype="<U1")
        sse[nonfinite] = ""
        return sse

    # Insert virtual NaN residues at chain breaks or residue-ID discontinuities (diff == 0 keeps insertion codes).
    diff = rids[1:] - rids[:-1]
    discont = np.flatnonzero((cids[1:] != cids[:-1]) | ((diff != 0) & (diff != 1))) + 1
    padded = np.insert(ca, discont, np.full((len(discont), 3), np.nan), axis=0)
    real = np.insert(np.ones(n_res, dtype=bool), discont, False)

    m = len(padded)
    d2 = np.full(m, np.nan)
    d3 = np.full(m, np.nan)
    d4 = np.full(m, np.nan)
    ri = np.full(m, np.nan)
    ai = np.full(m, np.nan)

    d2[1 : m - 1] = np.linalg.norm(padded[2:m] - padded[0 : m - 2], axis=-1)
    d3[1 : m - 2] = np.linalg.norm(padded[3:m] - padded[0 : m - 3], axis=-1)
    d4[1 : m - 3] = np.linalg.norm(padded[4:m] - padded[0 : m - 4], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ri[1 : m - 1] = _angles(padded[0 : m - 2], padded[1 : m - 1], padded[2:m])
        ai[1 : m - 2] = _dihedrals(padded[0 : m - 3], padded[1 : m - 2], padded[2 : m - 1], padded[3:m])

    relaxed_helix = ((d3 >= _D3_HELIX[0]) & (d3 <= _D3_HELIX[1])) | ((ri >= _R_HELIX[0]) & (ri <= _R_HELIX[1]))
    strict_helix = ((d3 >= _D3_HELIX[0]) & (d3 <= _D3_HELIX[1]) & (d4 >= _D4_HELIX[0]) & (d4 <= _D4_HELIX[1])) | (
        (ri >= _R_HELIX[0]) & (ri <= _R_HELIX[1]) & (ai >= _A_HELIX[0]) & (ai <= _A_HELIX[1])
    )

    relaxed_strand = (d3 >= _D3_STRAND[0]) & (d3 <= _D3_STRAND[1])
    strict_strand = (
        (d2 >= _D2_STRAND[0])
        & (d2 <= _D2_STRAND[1])
        & (d3 >= _D3_STRAND[0])
        & (d3 <= _D3_STRAND[1])
        & (d4 >= _D4_STRAND[0])
        & (d4 <= _D4_STRAND[1])
    ) | (
        (ri >= _R_STRAND[0])
        & (ri <= _R_STRAND[1])
        & (((ai >= _A_STRAND[0]) & (ai <= _A_STRAND[1])) | ((ai >= _A_STRAND[2]) & (ai <= _A_STRAND[3])))
    )

    helix = _extend_region(_mask_consecutive(strict_helix, 5), relaxed_helix)
    strand = _extend_region(
        _mask_consecutive(strict_strand, 4) | _short_strands_with_contacts(padded, _mask_consecutive(strict_strand, 3)),
        relaxed_strand,
    )

    sse = np.full(m, "c", dtype="<U1")
    sse[helix] = "a"
    sse[strand] = "b"
    sse[np.isnan(padded).any(axis=-1)] = ""
    return sse[real]
