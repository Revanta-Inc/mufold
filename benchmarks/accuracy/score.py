"""Deterministic structural accuracy scorer (builtin biotite/rdkit/scipy + optional OpenStructure)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import biotite.structure as struc
import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree

from benchmarks.accuracy._parsing import (
    LigandChain,
    ParsedStructure,
    PolymerChain,
    align_chain_positions,
    apply_rt,
    count_clashes,
    kabsch_align,
    map_polymer_chains,
    parse_structure,
    rmsd,
    shared_rep_arrays,
)
from benchmarks.accuracy.manifest import (
    DEFAULT_MANIFEST_PATH,
    Manifest,
    TargetSpec,
    default_cache_dir,
    ensure_target_files,
    load_manifest,
)

type ScorerBackend = Literal["builtin", "ost"]

_LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
_LDDT_RADIUS = 15.0
_LDDT_PLI_RADIUS = 6.0
_POCKET_RADIUS = 10.0
_FNAT_CUTOFF = 5.0
_IRMSD_CUTOFF = 10.0

_COVALENT_RADII: dict[str, float] = {
    "H": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "BR": 1.20,
    "I": 1.39,
    "SI": 1.11,
    "SE": 1.20,
}
_ATOMIC_NUMBERS: dict[str, int] = {
    "H": 1,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "NA": 11,
    "MG": 12,
    "SI": 14,
    "P": 15,
    "S": 16,
    "CL": 17,
    "K": 19,
    "CA": 20,
    "MN": 25,
    "FE": 26,
    "CO": 27,
    "NI": 28,
    "CU": 29,
    "ZN": 30,
    "SE": 34,
    "BR": 35,
    "I": 53,
}


@dataclass(frozen=True, slots=True)
class InterfaceScore:
    """Pairwise polymer-polymer interface accuracy metrics."""

    chain_a: str
    chain_b: str
    fnat: float
    irmsd: float
    lrmsd: float
    dockq: float
    i_lddt: float
    n_native_contacts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_a": self.chain_a,
            "chain_b": self.chain_b,
            "fnat": round(self.fnat, 4),
            "irmsd": round(self.irmsd, 4),
            "lrmsd": round(self.lrmsd, 4),
            "dockq": round(self.dockq, 4),
            "i_lddt": round(self.i_lddt, 4),
            "n_native_contacts": self.n_native_contacts,
        }


@dataclass(frozen=True, slots=True)
class LigandScore:
    """Symmetry-aware pocket-aligned accuracy metrics for one ligand or ion."""

    chain_id: str
    ccd: str
    n_heavy_atoms: int
    is_ion: bool
    rmsd: float
    lddt_pli: float
    n_pocket_ca: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "ccd": self.ccd,
            "n_heavy_atoms": self.n_heavy_atoms,
            "is_ion": self.is_ion,
            "rmsd": round(self.rmsd, 4),
            "lddt_pli": round(self.lddt_pli, 4),
            "n_pocket_ca": self.n_pocket_ca,
        }


@dataclass(frozen=True, slots=True)
class StructureScore:
    """Complete structural accuracy score for one predicted structure against ground truth."""

    lddt_ca: float
    tm_score: float
    ca_rmsd: float
    dockq: float | None = None
    i_lddt: float | None = None
    ligand_rmsd: float | None = None
    lddt_pli: float | None = None
    clash_count: int = 0
    finite_coords: bool = True
    chain_map: dict[str, str] = field(default_factory=dict)
    interfaces: tuple[InterfaceScore, ...] = ()
    ligands: tuple[LigandScore, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "lddt_ca": round(self.lddt_ca, 4),
            "tm_score": round(self.tm_score, 4),
            "ca_rmsd": round(self.ca_rmsd, 4),
            "dockq": None if self.dockq is None else round(self.dockq, 4),
            "i_lddt": None if self.i_lddt is None else round(self.i_lddt, 4),
            "ligand_rmsd": None if self.ligand_rmsd is None else round(self.ligand_rmsd, 4),
            "lddt_pli": None if self.lddt_pli is None else round(self.lddt_pli, 4),
            "clash_count": self.clash_count,
            "finite_coords": self.finite_coords,
            "chain_map": dict(self.chain_map),
        }
        if self.interfaces:
            out["interfaces"] = [item.to_dict() for item in self.interfaces]
        if self.ligands:
            out["ligands"] = [item.to_dict() for item in self.ligands]
        return out


def compute_lddt_ca(
    true_coords: np.ndarray,
    pred_coords: np.ndarray,
    *,
    total_true_residues: int,
    inclusion_radius: float = _LDDT_RADIUS,
) -> float:
    """Superposition-free lDDT-Cα (0.5 / 1 / 2 / 4 A thresholds, 15 A radius)."""
    if total_true_residues == 0:
        return 1.0
    n = len(true_coords)
    if n < 2:
        return 1.0 if n == total_true_residues else 0.0
    d_true = np.linalg.norm(true_coords[:, None, :] - true_coords[None, :, :], axis=-1)
    d_pred = np.linalg.norm(pred_coords[:, None, :] - pred_coords[None, :, :], axis=-1)
    mask = (d_true < inclusion_radius) & (~np.eye(n, dtype=bool))
    diff = np.abs(d_pred - d_true)

    pair_counts = mask.sum(axis=1)
    per_res = np.zeros(n, dtype=np.float64)
    has_pairs = pair_counts > 0
    if has_pairs.any():
        preserved = np.zeros(n, dtype=np.float64)
        for thr in _LDDT_THRESHOLDS:
            preserved += ((diff < thr) & mask).sum(axis=1)
        per_res[has_pairs] = preserved[has_pairs] / (len(_LDDT_THRESHOLDS) * pair_counts[has_pairs])
    per_res[~has_pairs] = 1.0
    return float(per_res.sum() / total_true_residues)


def compute_tm_score(
    true_coords: np.ndarray,
    pred_coords: np.ndarray,
    *,
    norm_length: int,
) -> tuple[float, float]:
    """Zhang-Skolnick iterative TM-score and global Kabsch Cα RMSD."""
    n = len(true_coords)
    if norm_length == 0:
        return 1.0, 0.0
    if n == 0:
        return 0.0, float("inf")

    d0 = max(0.5, 1.24 * ((norm_length - 15.0) ** (1.0 / 3.0)) - 1.8) if norm_length > 21 else 0.5
    d0_search = max(4.5, min(8.0, d0))

    R_full, t_full = kabsch_align(pred_coords, true_coords)
    global_rmsd = rmsd(apply_rt(pred_coords, R_full, t_full), true_coords)

    def tm_from_rt(R: np.ndarray, t: np.ndarray) -> tuple[float, np.ndarray]:
        dist2 = np.sum((apply_rt(pred_coords, R, t) - true_coords) ** 2, axis=-1)
        return float(np.sum(1.0 / (1.0 + dist2 / (d0 * d0))) / norm_length), np.sqrt(dist2)

    best_tm, dists = tm_from_rt(R_full, t_full)
    if best_tm > 0.9999:
        return min(1.0, best_tm), global_rmsd

    seeds: list[tuple[int, int]] = [(0, n)]
    for frag_len in (n // 2, n // 4, min(n, 16)):
        if frag_len < 4 or frag_len >= n:
            continue
        stride = max(4, frag_len // 2)
        for start in range(0, n - frag_len + 1, stride):
            seeds.append((start, start + frag_len))

    for start, stop in seeds:
        R, t = kabsch_align(pred_coords[start:stop], true_coords[start:stop])
        tm, dists = tm_from_rt(R, t)
        best_tm = max(best_tm, tm)
        for cut in (d0_search + 1.0, d0_search):
            prev_mask: np.ndarray | None = None
            for _ in range(5):
                sel = dists < cut
                if int(sel.sum()) < 3:
                    mask = np.zeros(n, dtype=bool)
                    mask[np.argsort(dists)[: min(4, n)]] = True
                    sel = mask
                if prev_mask is not None and np.array_equal(sel, prev_mask):
                    break
                prev_mask = sel
                R, t = kabsch_align(pred_coords[sel], true_coords[sel])
                tm, dists = tm_from_rt(R, t)
                best_tm = max(best_tm, tm)
    return min(1.0, best_tm), global_rmsd


def _chain_backbone_arrays(
    c_true: PolymerChain,
    c_pred: PolymerChain,
    pos_map: dict[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    t_pts: list[np.ndarray] = []
    p_pts: list[np.ndarray] = []
    for (t_pos, aname), t_xyz in sorted(c_true.bb_coords.items()):
        p_pos = pos_map.get(t_pos)
        if p_pos is not None and (p_pos, aname) in c_pred.bb_coords:
            t_pts.append(t_xyz)
            p_pts.append(c_pred.bb_coords[(p_pos, aname)])
    if not t_pts:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.stack(t_pts, axis=0), np.stack(p_pts, axis=0)


def _compute_interface_pair(
    t1: PolymerChain,
    t2: PolymerChain,
    p1: PolymerChain,
    p2: PolymerChain,
) -> InterfaceScore | None:
    """Compute DockQ (fnat, iRMSD, LRMSD) and interface lDDT for one native chain pair."""
    pos1, pos2 = sorted(t1.res_atoms), sorted(t2.res_atoms)
    if not pos1 or not pos2:
        return None
    map1 = align_chain_positions(t1, p1)
    map2 = align_chain_positions(t2, p2)

    coords2 = np.concatenate([t2.res_atoms[p] for p in pos2], axis=0)
    owner2 = np.concatenate([np.full(len(t2.res_atoms[p]), p, dtype=np.int64) for p in pos2], axis=0)
    tree2 = KDTree(coords2)

    native_contacts: set[tuple[int, int]] = set()
    iface_res1: set[int] = set()
    iface_res2: set[int] = set()

    for r1 in pos1:
        for idxs in tree2.query_ball_point(t1.res_atoms[r1], r=_IRMSD_CUTOFF):
            if idxs:
                iface_res1.add(r1)
                iface_res2.update(int(owner2[idx]) for idx in idxs)
        for idxs in tree2.query_ball_point(t1.res_atoms[r1], r=_FNAT_CUTOFF):
            for idx in idxs:
                native_contacts.add((r1, int(owner2[idx])))

    if not native_contacts:
        return None

    preserved = 0
    for r1, r2 in native_contacts:
        pr1, pr2 = map1.get(r1), map2.get(r2)
        if pr1 is None or pr2 is None:
            continue
        a1, a2 = p1.res_atoms.get(pr1), p2.res_atoms.get(pr2)
        if a1 is None or a2 is None:
            continue
        if float(np.min(np.sum((a1[:, None, :] - a2[None, :, :]) ** 2, axis=-1))) < _FNAT_CUTOFF**2:
            preserved += 1
    fnat = preserved / len(native_contacts)

    t_if_pts: list[np.ndarray] = []
    p_if_pts: list[np.ndarray] = []
    for chain_t, chain_p, pmap, iface_set in ((t1, p1, map1, iface_res1), (t2, p2, map2, iface_res2)):
        for (t_pos, aname), t_xyz in sorted(chain_t.bb_coords.items()):
            p_pos = pmap.get(t_pos)
            if t_pos in iface_set and p_pos is not None and (p_pos, aname) in chain_p.bb_coords:
                t_if_pts.append(t_xyz)
                p_if_pts.append(chain_p.bb_coords[(p_pos, aname)])
    if len(t_if_pts) >= 3:
        t_if, p_if = np.stack(t_if_pts, axis=0), np.stack(p_if_pts, axis=0)
        R_if, t_if_vec = kabsch_align(p_if, t_if)
        irmsd = rmsd(apply_rt(p_if, R_if, t_if_vec), t_if)
    else:
        irmsd = 99.0

    if len(t1.rep_coords) >= len(t2.rep_coords):
        rec_t, rec_p, rec_map, lig_t, lig_p, lig_map = t1, p1, map1, t2, p2, map2
    else:
        rec_t, rec_p, rec_map, lig_t, lig_p, lig_map = t2, p2, map2, t1, p1, map1
    t_rec, p_rec = _chain_backbone_arrays(rec_t, rec_p, rec_map)
    t_lig, p_lig = _chain_backbone_arrays(lig_t, lig_p, lig_map)
    if len(t_rec) >= 3 and len(t_lig) >= 1:
        R_rec, t_rec_vec = kabsch_align(p_rec, t_rec)
        lrmsd = rmsd(apply_rt(p_lig, R_rec, t_rec_vec), t_lig)
    else:
        lrmsd = 99.0

    dockq = (fnat + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0

    t1_pos, t2_pos = sorted(t1.rep_coords), sorted(t2.rep_coords)
    t1_arr = np.stack([t1.rep_coords[p] for p in t1_pos], axis=0)
    t2_arr = np.stack([t2.rep_coords[p] for p in t2_pos], axis=0)
    d_true = np.linalg.norm(t1_arr[:, None, :] - t2_arr[None, :, :], axis=-1)
    pair_i, pair_j = np.nonzero(d_true < _LDDT_RADIUS)
    if len(pair_i) == 0:
        i_lddt = 1.0
    else:
        hits = 0
        for i_idx, j_idx in zip(pair_i.tolist(), pair_j.tolist(), strict=True):
            pr1, pr2 = map1.get(t1_pos[i_idx]), map2.get(t2_pos[j_idx])
            c_a = None if pr1 is None else p1.rep_coords.get(pr1)
            c_b = None if pr2 is None else p2.rep_coords.get(pr2)
            if c_a is None or c_b is None:
                continue
            delta = abs(float(np.linalg.norm(c_a - c_b)) - float(d_true[i_idx, j_idx]))
            hits += sum(1 for thr in _LDDT_THRESHOLDS if delta < thr)
        i_lddt = hits / (len(_LDDT_THRESHOLDS) * len(pair_i))

    return InterfaceScore(
        chain_a=t1.chain_id,
        chain_b=t2.chain_id,
        fnat=float(fnat),
        irmsd=float(irmsd),
        lrmsd=float(lrmsd),
        dockq=float(dockq),
        i_lddt=float(i_lddt),
        n_native_contacts=len(native_contacts),
    )


def _rdkit_topology_from_coords(elements: Sequence[str], coords: np.ndarray) -> Chem.Mol:
    rw = Chem.RWMol()
    for el in elements:
        rw.AddAtom(Chem.Atom(_ATOMIC_NUMBERS.get(el.upper(), 6)))
    n = len(elements)
    if n > 1:
        radii = np.array([_COVALENT_RADII.get(el.upper(), 0.90) for el in elements], dtype=np.float64)
        dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        max_bond = radii[:, None] + radii[None, :] + 0.45
        for i in range(n):
            for j in range(i + 1, n):
                if 0.4 < dists[i, j] <= max_bond[i, j]:
                    rw.AddBond(i, j, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol


def _ligand_atom_isomorphisms(
    truth_lig: LigandChain,
    pred_lig: LigandChain,
    aligned_pred: np.ndarray,
) -> list[tuple[int, ...]]:
    n = len(truth_lig.elements)
    if n != len(pred_lig.elements):
        return []
    if n == 1:
        return [(0,)]

    mol_true = _rdkit_topology_from_coords(truth_lig.elements, truth_lig.coords)
    mol_pred = _rdkit_topology_from_coords(pred_lig.elements, pred_lig.coords)
    matches = mol_true.GetSubstructMatches(mol_pred, uniquify=False, maxMatches=4096)
    if matches:
        return [tuple(int(x) for x in m) for m in matches]

    if set(truth_lig.atom_names) == set(pred_lig.atom_names) and len(set(truth_lig.atom_names)) == n:
        idx_map = {name: i for i, name in enumerate(truth_lig.atom_names)}
        return [tuple(idx_map[name] for name in pred_lig.atom_names)]

    cost = np.linalg.norm(aligned_pred[:, None, :] - truth_lig.coords[None, :, :], axis=-1)
    for i, el_p in enumerate(pred_lig.elements):
        for j, el_t in enumerate(truth_lig.elements):
            if el_p != el_t:
                cost[i, j] = 1e6
    _, col_ind = linear_sum_assignment(cost)
    return [tuple(int(x) for x in col_ind)]


def _compute_ligand_scores(
    truth: ParsedStructure,
    pred: ParsedStructure,
    chain_map: dict[str, str],
) -> tuple[LigandScore, ...]:
    if not truth.ligands:
        return ()

    t_poly_pts: list[np.ndarray] = []
    p_poly_pts: list[np.ndarray] = []
    t_heavy_list: list[np.ndarray] = []
    p_heavy_list: list[np.ndarray] = []
    for tc, pc in chain_map.items():
        ct, cp = truth.polymers[tc], pred.polymers[pc]
        pmap = align_chain_positions(ct, cp)
        for t_pos, p_pos in sorted(pmap.items()):
            if t_pos in ct.rep_coords and p_pos in cp.rep_coords:
                t_poly_pts.append(ct.rep_coords[t_pos])
                p_poly_pts.append(cp.rep_coords[p_pos])
        for (t_pos, aname), t_xyz in ct.res_atom_keys.items():
            p_pos = pmap.get(t_pos)
            if p_pos is not None and (p_pos, aname) in cp.res_atom_keys:
                t_heavy_list.append(t_xyz)
                p_heavy_list.append(cp.res_atom_keys[(p_pos, aname)])

    t_poly_arr = np.stack(t_poly_pts, axis=0) if t_poly_pts else np.empty((0, 3), dtype=np.float64)
    p_poly_arr = np.stack(p_poly_pts, axis=0) if p_poly_pts else np.empty((0, 3), dtype=np.float64)
    R_glob, t_glob = kabsch_align(p_poly_arr, t_poly_arr) if len(t_poly_arr) >= 3 else (np.eye(3), np.zeros(3))
    t_poly_heavy = np.stack(t_heavy_list, axis=0) if t_heavy_list else np.empty((0, 3), dtype=np.float64)
    p_poly_heavy = np.stack(p_heavy_list, axis=0) if p_heavy_list else np.empty((0, 3), dtype=np.float64)

    def comp_key(lig: LigandChain) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(Counter(lig.elements).items()))

    t_by_comp: dict[tuple[tuple[str, int], ...], list[LigandChain]] = {}
    p_by_comp: dict[tuple[tuple[str, int], ...], list[LigandChain]] = {}
    for lig in truth.ligands.values():
        t_by_comp.setdefault(comp_key(lig), []).append(lig)
    for lig in pred.ligands.values():
        p_by_comp.setdefault(comp_key(lig), []).append(lig)

    matched_pairs: list[tuple[LigandChain, LigandChain | None]] = []
    for key, t_list in t_by_comp.items():
        p_list = p_by_comp.get(key, [])
        if not p_list:
            matched_pairs.extend((tl, None) for tl in t_list)
            continue
        cost = np.zeros((len(t_list), len(p_list)), dtype=np.float64)
        for i, tl in enumerate(t_list):
            t_cent = tl.coords.mean(axis=0)
            for j, pl in enumerate(p_list):
                cost[i, j] = float(np.linalg.norm(apply_rt(pl.coords, R_glob, t_glob).mean(axis=0) - t_cent))
        row_ind, col_ind = linear_sum_assignment(cost)
        assigned_t = {int(i): p_list[int(j)] for i, j in zip(row_ind, col_ind, strict=True)}
        matched_pairs.extend((tl, assigned_t.get(i)) for i, tl in enumerate(t_list))

    results: list[LigandScore] = []
    for tl, pl in matched_pairs:
        n_heavy = len(tl.elements)
        is_ion = n_heavy == 1
        if pl is None:
            results.append(LigandScore(tl.chain_id, tl.ccd, n_heavy, is_ion, 99.0, 0.0, 0))
            continue

        if len(t_poly_arr) > 0:
            d_ca = np.min(np.linalg.norm(t_poly_arr[:, None, :] - tl.coords[None, :, :], axis=-1), axis=1)
            pocket_mask = d_ca <= _POCKET_RADIUS
        else:
            pocket_mask = np.zeros(0, dtype=bool)
        n_pocket = int(pocket_mask.sum())
        R_pock, t_pock = (
            kabsch_align(p_poly_arr[pocket_mask], t_poly_arr[pocket_mask]) if n_pocket >= 3 else (R_glob, t_glob)
        )
        aligned_pred = apply_rt(pl.coords, R_pock, t_pock)
        perms = _ligand_atom_isomorphisms(tl, pl, aligned_pred)
        if not perms:
            best_rmsd, best_pli = 99.0, 0.0
        else:
            best_rmsd = min(rmsd(aligned_pred, tl.coords[list(perm)]) for perm in perms)
            if len(t_poly_heavy) > 0:
                d_true_pli = np.linalg.norm(tl.coords[:, None, :] - t_poly_heavy[None, :, :], axis=-1)
                lig_idx, poly_idx = np.nonzero(d_true_pli < _LDDT_PLI_RADIUS)
                if len(lig_idx) == 0:
                    best_pli = 1.0
                else:
                    ref_dists = d_true_pli[lig_idx, poly_idx]
                    best_pli = 0.0
                    for perm in perms:
                        inv = np.empty(n_heavy, dtype=np.int64)
                        for p_i, t_i in enumerate(perm):
                            inv[t_i] = p_i
                        pred_dists = np.linalg.norm(pl.coords[inv[lig_idx]] - p_poly_heavy[poly_idx], axis=-1)
                        delta = np.abs(pred_dists - ref_dists)
                        score = sum(float(np.mean(delta < thr)) for thr in _LDDT_THRESHOLDS) / len(_LDDT_THRESHOLDS)
                        best_pli = max(best_pli, score)
            else:
                best_pli = 1.0

        results.append(LigandScore(tl.chain_id, tl.ccd, n_heavy, is_ion, float(best_rmsd), float(best_pli), n_pocket))
    return tuple(results)


def _score_ost(truth_path: Path, pred_path: Path, target: TargetSpec | None) -> StructureScore:
    ost_bin = shutil.which("ost")
    if ost_bin is None:
        raise RuntimeError(
            "OpenStructure ('ost') binary not found in PATH; install OpenStructure or use --scorer builtin"
        )
    with tempfile.TemporaryDirectory(prefix="mufold-ost-") as tmp:
        out_json = Path(tmp) / "ost_poly.json"
        subprocess.run(
            [
                ost_bin,
                "compare-structures",
                "-m",
                str(pred_path),
                "-r",
                str(truth_path),
                "--lddt",
                "--tm-score",
                "--dockq",
                "-o",
                str(out_json),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(out_json.read_text(encoding="utf-8"))
        dockq_vals = [float(v) for v in (data.get("dockq") or []) if v is not None]
        lig_rmsd: float | None = None
        lddt_pli: float | None = None
        if target is not None and target.has_ligands:
            lig_json = Path(tmp) / "ost_lig.json"
            subprocess.run(
                [
                    ost_bin,
                    "compare-ligand-structures",
                    "-m",
                    str(pred_path),
                    "-r",
                    str(truth_path),
                    "--rmsd",
                    "--lddt-pli",
                    "-o",
                    str(lig_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            ldata = json.loads(lig_json.read_text(encoding="utf-8"))
            rmsds = [float(v) for v in (ldata.get("rmsd") or []) if v is not None]
            plis = [float(v) for v in (ldata.get("lddt_pli") or []) if v is not None]
            lig_rmsd = float(np.median(rmsds)) if rmsds else None
            lddt_pli = float(np.mean(plis)) if plis else None

    pred_parsed = parse_structure(pred_path)
    return StructureScore(
        lddt_ca=float(data.get("lddt", 0.0)),
        tm_score=float(data.get("tm_score", 0.0)),
        ca_rmsd=0.0,
        dockq=float(np.mean(dockq_vals)) if dockq_vals else None,
        ligand_rmsd=lig_rmsd,
        lddt_pli=lddt_pli,
        clash_count=count_clashes(pred_parsed.atoms),
        finite_coords=pred_parsed.finite_coords,
    )


def score_structure(
    truth: Path | struc.AtomArray,
    pred: Path | struc.AtomArray,
    *,
    target: TargetSpec | None = None,
    scorer: ScorerBackend = "builtin",
) -> StructureScore:
    """Score one predicted structure against ground truth."""
    if scorer == "ost":
        if not isinstance(truth, Path) or not isinstance(pred, Path):
            raise TypeError("--scorer ost requires file paths for truth and pred")
        return _score_ost(truth, pred, target)

    t_parsed = parse_structure(truth)
    p_parsed = parse_structure(pred)
    if not p_parsed.finite_coords:
        return StructureScore(
            lddt_ca=0.0,
            tm_score=0.0,
            ca_rmsd=float("inf"),
            dockq=0.0 if len(t_parsed.polymers) > 1 else None,
            i_lddt=0.0 if len(t_parsed.polymers) > 1 else None,
            ligand_rmsd=99.0 if t_parsed.ligands else None,
            lddt_pli=0.0 if t_parsed.ligands else None,
            clash_count=0,
            finite_coords=False,
        )

    chain_map = map_polymer_chains(t_parsed, p_parsed, target=target)
    total_true_res = sum(len(c.rep_coords) for c in t_parsed.polymers.values())

    t_reps: list[np.ndarray] = []
    p_reps: list[np.ndarray] = []
    for tc, pc in chain_map.items():
        tx, px = shared_rep_arrays(t_parsed.polymers[tc], p_parsed.polymers[pc])
        if len(tx) > 0:
            t_reps.append(tx)
            p_reps.append(px)
    if t_reps:
        t_all, p_all = np.concatenate(t_reps, axis=0), np.concatenate(p_reps, axis=0)
        lddt_ca = compute_lddt_ca(t_all, p_all, total_true_residues=total_true_res)
        tm_score, ca_rmsd = compute_tm_score(t_all, p_all, norm_length=total_true_res)
    else:
        lddt_ca, tm_score, ca_rmsd = 0.0, 0.0, float("inf")

    interfaces: list[InterfaceScore] = []
    t_poly_ids = list(t_parsed.polymers)
    for i in range(len(t_poly_ids)):
        for j in range(i + 1, len(t_poly_ids)):
            c1, c2 = t_poly_ids[i], t_poly_ids[j]
            if c1 not in chain_map or c2 not in chain_map:
                continue
            iscore = _compute_interface_pair(
                t_parsed.polymers[c1],
                t_parsed.polymers[c2],
                p_parsed.polymers[chain_map[c1]],
                p_parsed.polymers[chain_map[c2]],
            )
            if iscore is not None:
                interfaces.append(iscore)

    lig_scores = _compute_ligand_scores(t_parsed, p_parsed, chain_map)
    organic = [s for s in lig_scores if not s.is_ion]
    primary_ligs = organic if organic else list(lig_scores)

    return StructureScore(
        lddt_ca=lddt_ca,
        tm_score=tm_score,
        ca_rmsd=ca_rmsd,
        dockq=float(np.mean([s.dockq for s in interfaces])) if interfaces else None,
        i_lddt=float(np.mean([s.i_lddt for s in interfaces])) if interfaces else None,
        ligand_rmsd=float(np.median([s.rmsd for s in primary_ligs])) if primary_ligs else None,
        lddt_pli=float(np.mean([s.lddt_pli for s in primary_ligs])) if primary_ligs else None,
        clash_count=count_clashes(p_parsed.atoms),
        finite_coords=True,
        chain_map=chain_map,
        interfaces=tuple(interfaces),
        ligands=lig_scores,
    )


def primary_rank_key(category: str, score: StructureScore) -> float:
    """Scalar key maximized when selecting the oracle ``best5`` sample for a target category."""
    if not score.finite_coords:
        return -1e9
    if category == "protein_ligand" and score.ligand_rmsd is not None:
        return -score.ligand_rmsd
    if category in ("multimer", "antibody_antigen") and score.dockq is not None:
        return score.dockq
    if category == "protein_nucleic" and score.i_lddt is not None:
        return score.i_lddt
    return score.tm_score


def _find_prediction_groups(preds_dir: Path, target: TargetSpec) -> list[tuple[int | None, Path | None, list[Path]]]:
    """Return ``(seed, confidence_json, pred_files)`` groups for ``target``.

    Prefers the multi-seed layout ``<preds_dir>/<target_id>/seed_<seed>/sample_*.{cif,bcif}``
    (with optional ``confidence.json``), falling back to flat single-group matching.
    """
    stems = {target.target_id.lower(), target.pdb_id.lower()}
    seed_groups: dict[int, tuple[Path | None, list[Path]]] = {}
    for child in sorted(preds_dir.iterdir()) if preds_dir.is_dir() else ():
        if not child.is_dir() or child.name.lower() not in stems:
            continue
        for sub in sorted(child.iterdir()):
            if not sub.is_dir() or not sub.name.startswith("seed_"):
                continue
            try:
                seed = int(sub.name.removeprefix("seed_"))
            except ValueError:
                continue
            cifs = sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in (".bcif", ".cif"))
            if cifs:
                conf = sub / "confidence.json"
                seed_groups[seed] = (conf if conf.is_file() else None, cifs)
    if seed_groups:
        return [(seed, conf, cifs) for seed, (conf, cifs) in sorted(seed_groups.items())]

    flat: list[Path] = []
    for path in sorted(preds_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".bcif", ".cif"):
            continue
        low_stem, low_parent = path.stem.lower(), path.parent.name.lower()
        if low_stem in stems or any(low_stem.startswith((f"{s}_", f"{s}-")) for s in stems) or low_parent in stems:
            flat.append(path)
    if not flat:
        return []
    conf = flat[0].parent / "confidence.json"
    return [(None, conf if conf.is_file() else None, flat)]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score predicted .bcif/.cif structures against frozen truth.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to manifest.json.")
    parser.add_argument("--preds-dir", type=Path, required=True, help="Directory with predicted .bcif/.cif files.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL records path.")
    parser.add_argument("--scorer", choices=("builtin", "ost"), default="builtin", help="Scorer backend.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Frozen bundle cache directory.")
    parser.add_argument("--targets", type=str, default=None, help="Optional comma-separated target IDs.")
    parser.add_argument("--model", type=str, default="external", help="Model label written into JSONL records.")
    parser.add_argument("--precision", type=str, default=None, help="Optional precision label for JSONL records.")
    parser.add_argument("--local-only", action="store_true", help="Do not download missing truth files.")
    return parser.parse_args(argv)


def _merge_confidence(
    pred_files: Sequence[Path],
    sample_scores: Sequence[StructureScore],
    conf_path: Path | None,
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    meta: dict[str, Any] = {}
    conf_by_file: dict[str, dict[str, Any]] = {}
    if conf_path is not None and conf_path.is_file():
        meta = json.loads(conf_path.read_text(encoding="utf-8"))
        for entry in meta.get("samples", []):
            if isinstance(entry, dict) and entry.get("file"):
                conf_by_file[str(entry["file"])] = entry
    merged: list[dict[str, Any]] = []
    for pfile, sc in zip(pred_files, sample_scores, strict=True):
        row = sc.to_dict()
        cent = conf_by_file.get(pfile.name)
        if cent is not None:
            for key in ("ranking_score", "ptm", "iptm", "mean_plddt"):
                if key in cent:
                    row[key] = cent[key]
        merged.append(row)
    ranking = meta.get("ranking")
    top1_idx = int(ranking[0]) if isinstance(ranking, list) and ranking and 0 <= int(ranking[0]) < len(merged) else 0
    return merged, top1_idx, meta


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    manifest: Manifest = load_manifest(args.manifest)
    cache_dir = default_cache_dir() if args.cache_dir is None else args.cache_dir.expanduser()
    wanted = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    targets = manifest.select(suite="full", targets=wanted)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    scored_count = 0
    with args.out.open("w", encoding="utf-8") as handle:
        for target in targets:
            groups = _find_prediction_groups(args.preds_dir, target)
            if not groups:
                continue
            files = ensure_target_files(
                manifest,
                target,
                cache_dir=cache_dir,
                include_msa=False,
                local_only=args.local_only,
            )
            truth_path = files[target.truth_path]
            for seed, conf_path, pred_files in groups:
                sample_scores = [
                    score_structure(truth_path, pfile, target=target, scorer=args.scorer) for pfile in pred_files
                ]
                merged_samples, top1_idx, meta = _merge_confidence(pred_files, sample_scores, conf_path)
                best_idx = max(
                    range(len(sample_scores)), key=lambda i: primary_rank_key(target.category, sample_scores[i])
                )
                top1 = merged_samples[top1_idx]
                best5 = merged_samples[best_idx]
                record: dict[str, Any] = {
                    "schema_version": manifest.schema_version,
                    "status": "ok",
                    "target_id": target.target_id,
                    "pdb_id": target.pdb_id,
                    "category": target.category,
                    "tier": target.tier,
                    "smoke": target.smoke,
                    "num_tokens": target.num_tokens,
                    "model": args.model if args.model != "external" else str(meta.get("model", args.model)),
                    "precision": args.precision or meta.get("precision") or "unknown",
                    "scorer": args.scorer,
                    "num_samples": len(sample_scores),
                    "top1": top1,
                    "best5": best5,
                    "samples": merged_samples,
                    "pred_files": [str(p) for p in pred_files],
                }
                rec_seed = seed if seed is not None else meta.get("seed")
                if rec_seed is not None:
                    record["seed"] = int(rec_seed)
                if "wall_s" in meta:
                    record["wall_s"] = meta["wall_s"]
                handle.write(json.dumps(record) + "\n")
                scored_count += 1
                seed_tag = f" s={rec_seed}" if rec_seed is not None else ""
                dq_s = f"{top1['dockq']:.4f}" if top1.get("dockq") is not None else "-"
                lig_s = f"{top1['ligand_rmsd']:.4f}" if top1.get("ligand_rmsd") is not None else "-"
                print(
                    f"{target.target_id:6s}{seed_tag} | lDDT={top1['lddt_ca']:.4f} | TM={top1['tm_score']:.4f} | "
                    f"DockQ={dq_s:>6} | LigRMSD={lig_s:>6} | clashes={top1['clash_count']}",
                    flush=True,
                )
    print(f"Scored {scored_count} record(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
