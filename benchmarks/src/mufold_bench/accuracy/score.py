"""Deterministic structural accuracy scorer (biotite/rdkit/scipy)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import biotite.structure as struc
import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree

from mufold_bench.accuracy._parsing import (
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
from mufold_bench.accuracy.manifest import (
    DEFAULT_MANIFEST_PATH,
    Manifest,
    TargetSpec,
    default_cache_dir,
    ensure_target_files,
    load_manifest,
)

_LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
_LDDT_RADIUS, _LDDT_PLI_RADIUS, _POCKET_RADIUS = 15.0, 6.0, 10.0
_FNAT_CUTOFF, _IRMSD_CUTOFF = 5.0, 10.0
_COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "P": 1.07, "S": 1.05, "CL": 1.02, "BR": 1.20, "I": 1.39, "SI": 1.11, "SE": 1.20,
}
_ATOMIC_NUMBERS: dict[str, int] = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "NA": 11, "MG": 12, "SI": 14, "P": 15,
    "S": 16, "CL": 17, "K": 19, "CA": 20, "MN": 25, "FE": 26, "CO": 27, "NI": 28, "CU": 29,
    "ZN": 30, "SE": 34, "BR": 35, "I": 53,
}


def _round4(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


class InterfaceScore(NamedTuple):
    chain_a: str
    chain_b: str
    fnat: float
    irmsd: float
    lrmsd: float
    dockq: float
    i_lddt: float
    n_native_contacts: int


class LigandScore(NamedTuple):
    chain_id: str
    ccd: str
    n_heavy_atoms: int
    is_ion: bool
    rmsd: float
    lddt_pli: float
    n_pocket_ca: int


@dataclass(frozen=True, slots=True)
class StructureScore:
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
        out = _round4({
            "lddt_ca": self.lddt_ca, "tm_score": self.tm_score, "ca_rmsd": self.ca_rmsd,
            "dockq": self.dockq, "i_lddt": self.i_lddt, "ligand_rmsd": self.ligand_rmsd,
            "lddt_pli": self.lddt_pli, "clash_count": self.clash_count,
            "finite_coords": self.finite_coords, "chain_map": dict(self.chain_map),
        })
        if self.interfaces:
            out["interfaces"] = [_round4(item._asdict()) for item in self.interfaces]
        if self.ligands:
            out["ligands"] = [_round4(item._asdict()) for item in self.ligands]
        return out


def compute_lddt_ca(
    true_coords: np.ndarray, pred_coords: np.ndarray, *, total_true_residues: int, radius: float = _LDDT_RADIUS
) -> float:
    """Superposition-free lDDT-Ca (0.5 / 1 / 2 / 4 A thresholds, 15 A radius)."""
    if total_true_residues == 0:
        return 1.0
    n = len(true_coords)
    if n < 2:
        return 1.0 if n == total_true_residues else 0.0
    d_true = np.linalg.norm(true_coords[:, None, :] - true_coords[None, :, :], axis=-1)
    d_pred = np.linalg.norm(pred_coords[:, None, :] - pred_coords[None, :, :], axis=-1)
    mask = (d_true < radius) & (~np.eye(n, dtype=bool))
    diff, counts = np.abs(d_pred - d_true), mask.sum(axis=1)
    per_res = np.ones(n, dtype=np.float64)
    if (has := counts > 0).any():
        preserved = sum(((diff < thr) & mask).sum(axis=1) for thr in _LDDT_THRESHOLDS)
        per_res[has] = np.asarray(preserved, dtype=np.float64)[has] / (len(_LDDT_THRESHOLDS) * counts[has])
    return float(per_res.sum() / total_true_residues)


def compute_tm_score(true_coords: np.ndarray, pred_coords: np.ndarray, *, norm_length: int) -> tuple[float, float]:
    """Zhang-Skolnick iterative TM-score and global Kabsch Ca RMSD."""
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

    seeds = [(0, n)] + [
        (s, s + fl) for fl in (n // 2, n // 4, min(n, 16)) if 4 <= fl < n
        for s in range(0, n - fl + 1, max(4, fl // 2))
    ]
    for start, stop in seeds:
        tm, dists = tm_from_rt(*kabsch_align(pred_coords[start:stop], true_coords[start:stop]))
        best_tm = max(best_tm, tm)
        for cut in (d0_search + 1.0, d0_search):
            prev: np.ndarray | None = None
            for _ in range(5):
                sel = dists < cut
                if int(sel.sum()) < 3:
                    sel = np.zeros(n, dtype=bool)
                    sel[np.argsort(dists)[: min(4, n)]] = True
                if prev is not None and np.array_equal(sel, prev):
                    break
                prev = sel
                tm, dists = tm_from_rt(*kabsch_align(pred_coords[sel], true_coords[sel]))
                best_tm = max(best_tm, tm)
    return min(1.0, best_tm), global_rmsd


def _chain_bb(c_true: PolymerChain, c_pred: PolymerChain, pos_map: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
    pairs = [
        (t_xyz, c_pred.bb_coords[(pp, aname)])
        for (tp, aname), t_xyz in sorted(c_true.bb_coords.items())
        if (pp := pos_map.get(tp)) is not None and (pp, aname) in c_pred.bb_coords
    ]
    if not pairs:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs])


def _compute_interface_pair(
    t1: PolymerChain, t2: PolymerChain, p1: PolymerChain, p2: PolymerChain
) -> InterfaceScore | None:
    """Compute DockQ (fnat, iRMSD, LRMSD) and interface lDDT for one native chain pair."""
    pos1, pos2 = sorted(t1.res_atoms), sorted(t2.res_atoms)
    if not pos1 or not pos2:
        return None
    map1, map2 = align_chain_positions(t1, p1), align_chain_positions(t2, p2)
    tree2 = KDTree(np.concatenate([t2.res_atoms[p] for p in pos2]))
    owner2 = np.concatenate([np.full(len(t2.res_atoms[p]), p, dtype=np.int64) for p in pos2])

    contacts: set[tuple[int, int]] = set()
    iface1: set[int] = set()
    iface2: set[int] = set()
    for r1 in pos1:
        for idxs in tree2.query_ball_point(t1.res_atoms[r1], r=_IRMSD_CUTOFF):
            if idxs:
                iface1.add(r1)
                iface2.update(int(owner2[i]) for i in idxs)
        for idxs in tree2.query_ball_point(t1.res_atoms[r1], r=_FNAT_CUTOFF):
            contacts.update((r1, int(owner2[i])) for i in idxs)
    if not contacts:
        return None

    preserved = sum(
        1 for r1, r2 in contacts
        if (pr1 := map1.get(r1)) is not None and (pr2 := map2.get(r2)) is not None
        and (a1 := p1.res_atoms.get(pr1)) is not None and (a2 := p2.res_atoms.get(pr2)) is not None
        and float(np.min(np.sum((a1[:, None, :] - a2[None, :, :]) ** 2, axis=-1))) < _FNAT_CUTOFF**2
    )
    fnat = preserved / len(contacts)

    if_pairs = [
        (t_xyz, cp.bb_coords[(pp, aname)])
        for ct, cp, pm, iset in ((t1, p1, map1, iface1), (t2, p2, map2, iface2))
        for (tp, aname), t_xyz in sorted(ct.bb_coords.items())
        if tp in iset and (pp := pm.get(tp)) is not None and (pp, aname) in cp.bb_coords
    ]
    if len(if_pairs) >= 3:
        t_if, p_if = np.stack([a for a, _ in if_pairs]), np.stack([b for _, b in if_pairs])
        irmsd = rmsd(apply_rt(p_if, *kabsch_align(p_if, t_if)), t_if)
    else:
        irmsd = 99.0

    rec, lig = ((t1, p1, map1), (t2, p2, map2)) if len(t1.rep_coords) >= len(t2.rep_coords) else (
        (t2, p2, map2), (t1, p1, map1)
    )
    t_rec, p_rec = _chain_bb(*rec)
    t_lig, p_lig = _chain_bb(*lig)
    lrmsd = rmsd(apply_rt(p_lig, *kabsch_align(p_rec, t_rec)), t_lig) if len(t_rec) >= 3 and len(t_lig) >= 1 else 99.0
    dockq = (fnat + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0

    t1_pos, t2_pos = sorted(t1.rep_coords), sorted(t2.rep_coords)
    d_true = np.linalg.norm(
        np.stack([t1.rep_coords[p] for p in t1_pos])[:, None, :]
        - np.stack([t2.rep_coords[p] for p in t2_pos])[None, :, :],
        axis=-1,
    )
    pi, pj = np.nonzero(d_true < _LDDT_RADIUS)
    if len(pi) == 0:
        i_lddt = 1.0
    else:
        hits = 0
        for i_idx, j_idx in zip(pi.tolist(), pj.tolist(), strict=True):
            c_a = None if (pr1 := map1.get(t1_pos[i_idx])) is None else p1.rep_coords.get(pr1)
            c_b = None if (pr2 := map2.get(t2_pos[j_idx])) is None else p2.rep_coords.get(pr2)
            if c_a is not None and c_b is not None:
                delta = abs(float(np.linalg.norm(c_a - c_b)) - float(d_true[i_idx, j_idx]))
                hits += sum(delta < thr for thr in _LDDT_THRESHOLDS)
        i_lddt = hits / (len(_LDDT_THRESHOLDS) * len(pi))

    return InterfaceScore(
        t1.chain_id, t2.chain_id, float(fnat), float(irmsd), float(lrmsd), float(dockq), float(i_lddt), len(contacts)
    )


def _rdkit_topology(elements: Sequence[str], coords: np.ndarray) -> Chem.Mol:
    rw = Chem.RWMol()
    for el in elements:
        rw.AddAtom(Chem.Atom(_ATOMIC_NUMBERS.get(el.upper(), 6)))
    n = len(elements)
    if n > 1:
        radii = np.array([_COVALENT_RADII.get(el.upper(), 0.90) for el in elements], dtype=np.float64)
        dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        bonded = (dists > 0.4) & (dists <= radii[:, None] + radii[None, :] + 0.45) & np.triu(np.ones((n, n), bool), 1)
        for i, j in zip(*np.nonzero(bonded), strict=True):
            rw.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    return mol


def _ligand_isomorphisms(
    truth_lig: LigandChain, pred_lig: LigandChain, aligned_pred: np.ndarray
) -> list[tuple[int, ...]]:
    n = len(truth_lig.elements)
    if n != len(pred_lig.elements):
        return []
    if n == 1:
        return [(0,)]
    mol_t = _rdkit_topology(truth_lig.elements, truth_lig.coords)
    mol_p = _rdkit_topology(pred_lig.elements, pred_lig.coords)
    if matches := mol_t.GetSubstructMatches(mol_p, uniquify=False, maxMatches=4096):
        return [tuple(int(x) for x in m) for m in matches]
    if set(truth_lig.atom_names) == set(pred_lig.atom_names) and len(set(truth_lig.atom_names)) == n:
        idx_map = {name: i for i, name in enumerate(truth_lig.atom_names)}
        return [tuple(idx_map[name] for name in pred_lig.atom_names)]
    cost = np.linalg.norm(aligned_pred[:, None, :] - truth_lig.coords[None, :, :], axis=-1)
    cost[np.array(pred_lig.elements)[:, None] != np.array(truth_lig.elements)[None, :]] = 1e6
    return [tuple(int(x) for x in linear_sum_assignment(cost)[1])]


def _compute_ligand_scores(
    truth: ParsedStructure, pred: ParsedStructure, chain_map: dict[str, str]
) -> tuple[LigandScore, ...]:
    if not truth.ligands:
        return ()

    t_poly, p_poly, t_heavy, p_heavy = [], [], [], []
    for tc, pc in chain_map.items():
        ct, cp = truth.polymers[tc], pred.polymers[pc]
        pmap = align_chain_positions(ct, cp)
        for tp, pp in sorted(pmap.items()):
            if tp in ct.rep_coords and pp in cp.rep_coords:
                t_poly.append(ct.rep_coords[tp])
                p_poly.append(cp.rep_coords[pp])
        for (tp, aname), t_xyz in ct.res_atom_keys.items():
            if (pp := pmap.get(tp)) is not None and (pp, aname) in cp.res_atom_keys:
                t_heavy.append(t_xyz)
                p_heavy.append(cp.res_atom_keys[(pp, aname)])

    empty = np.empty((0, 3), dtype=np.float64)
    t_arr, p_arr = (np.stack(t_poly) if t_poly else empty), (np.stack(p_poly) if p_poly else empty)
    R_glob, t_glob = kabsch_align(p_arr, t_arr) if len(t_arr) >= 3 else (np.eye(3), np.zeros(3))
    t_h, p_h = (np.stack(t_heavy) if t_heavy else empty), (np.stack(p_heavy) if p_heavy else empty)

    t_by_c: dict[tuple[tuple[str, int], ...], list[LigandChain]] = {}
    p_by_c: dict[tuple[tuple[str, int], ...], list[LigandChain]] = {}
    for lig in truth.ligands.values():
        t_by_c.setdefault(tuple(sorted(Counter(lig.elements).items())), []).append(lig)
    for lig in pred.ligands.values():
        p_by_c.setdefault(tuple(sorted(Counter(lig.elements).items())), []).append(lig)

    matched: list[tuple[LigandChain, LigandChain | None]] = []
    for key, t_list in t_by_c.items():
        if not (p_list := p_by_c.get(key, [])):
            matched.extend((tl, None) for tl in t_list)
            continue
        p_cents = [apply_rt(pl.coords, R_glob, t_glob).mean(0) for pl in p_list]
        cost = np.array([[float(np.linalg.norm(pc - tl.coords.mean(0))) for pc in p_cents] for tl in t_list])
        assigned = {int(i): p_list[int(j)] for i, j in zip(*linear_sum_assignment(cost), strict=True)}
        matched.extend((tl, assigned.get(i)) for i, tl in enumerate(t_list))

    results: list[LigandScore] = []
    for tl, pl in matched:
        n_h = len(tl.elements)
        if pl is None:
            results.append(LigandScore(tl.chain_id, tl.ccd, n_h, n_h == 1, 99.0, 0.0, 0))
            continue
        pocket = (
            np.min(np.linalg.norm(t_arr[:, None, :] - tl.coords[None, :, :], axis=-1), axis=1) <= _POCKET_RADIUS
            if len(t_arr) > 0 else np.zeros(0, dtype=bool)
        )
        n_pk = int(pocket.sum())
        R_pk, t_pk = kabsch_align(p_arr[pocket], t_arr[pocket]) if n_pk >= 3 else (R_glob, t_glob)
        aligned_pred = apply_rt(pl.coords, R_pk, t_pk)
        perms = _ligand_isomorphisms(tl, pl, aligned_pred)
        if not perms:
            best_rmsd, best_pli = 99.0, 0.0
        else:
            best_rmsd = min(rmsd(aligned_pred, tl.coords[list(perm)]) for perm in perms)
            if len(t_h) > 0:
                d_pli = np.linalg.norm(tl.coords[:, None, :] - t_h[None, :, :], axis=-1)
                li, pi = np.nonzero(d_pli < _LDDT_PLI_RADIUS)
                if len(li) == 0:
                    best_pli = 1.0
                else:
                    ref_d, best_pli = d_pli[li, pi], 0.0
                    for perm in perms:
                        inv = np.empty(n_h, dtype=np.int64)
                        inv[list(perm)] = np.arange(n_h)
                        delta = np.abs(np.linalg.norm(pl.coords[inv[li]] - p_h[pi], axis=-1) - ref_d)
                        sc = sum(float(np.mean(delta < thr)) for thr in _LDDT_THRESHOLDS) / len(_LDDT_THRESHOLDS)
                        best_pli = max(best_pli, sc)
            else:
                best_pli = 1.0
        results.append(LigandScore(tl.chain_id, tl.ccd, n_h, n_h == 1, float(best_rmsd), float(best_pli), n_pk))
    return tuple(results)


def score_structure(
    truth: Path | struc.AtomArray, pred: Path | struc.AtomArray, *, target: TargetSpec | None = None
) -> StructureScore:
    """Score one predicted structure against ground truth."""
    t_p, p_p = parse_structure(truth), parse_structure(pred)
    if not p_p.finite_coords:
        return StructureScore(
            0.0, 0.0, float("inf"),
            dockq=0.0 if len(t_p.polymers) > 1 else None, i_lddt=0.0 if len(t_p.polymers) > 1 else None,
            ligand_rmsd=99.0 if t_p.ligands else None, lddt_pli=0.0 if t_p.ligands else None,
            clash_count=0, finite_coords=False,
        )

    chain_map = map_polymer_chains(t_p, p_p, target=target)
    total_res = sum(len(c.rep_coords) for c in t_p.polymers.values())
    pairs = [
        p for tc, pc in chain_map.items()
        if len((p := shared_rep_arrays(t_p.polymers[tc], p_p.polymers[pc]))[0]) > 0
    ]
    if pairs:
        t_all, p_all = np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs])
        lddt_ca = compute_lddt_ca(t_all, p_all, total_true_residues=total_res)
        tm_score, ca_rmsd = compute_tm_score(t_all, p_all, norm_length=total_res)
    else:
        lddt_ca, tm_score, ca_rmsd = 0.0, 0.0, float("inf")

    t_ids = list(t_p.polymers)
    ifaces = [
        sc for i, c1 in enumerate(t_ids) for c2 in t_ids[i + 1 :]
        if c1 in chain_map and c2 in chain_map
        and (sc := _compute_interface_pair(
            t_p.polymers[c1], t_p.polymers[c2], p_p.polymers[chain_map[c1]], p_p.polymers[chain_map[c2]]
        )) is not None
    ]
    ligs = _compute_ligand_scores(t_p, p_p, chain_map)
    prim = [s for s in ligs if not s.is_ion] or list(ligs)

    return StructureScore(
        lddt_ca=lddt_ca, tm_score=tm_score, ca_rmsd=ca_rmsd,
        dockq=float(np.mean([s.dockq for s in ifaces])) if ifaces else None,
        i_lddt=float(np.mean([s.i_lddt for s in ifaces])) if ifaces else None,
        ligand_rmsd=float(np.median([s.rmsd for s in prim])) if prim else None,
        lddt_pli=float(np.mean([s.lddt_pli for s in prim])) if prim else None,
        clash_count=count_clashes(p_p.atoms), finite_coords=True,
        chain_map=chain_map, interfaces=tuple(ifaces), ligands=ligs,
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
    stems = {target.target_id.lower(), target.pdb_id.lower()}
    seed_groups: dict[int, tuple[Path | None, list[Path]]] = {}
    for child in sorted(preds_dir.iterdir()) if preds_dir.is_dir() else ():
        if not child.is_dir() or child.name.lower() not in stems:
            continue
        for sub in sorted(child.iterdir()):
            if (
                sub.is_dir() and sub.name.startswith("seed_") and sub.name[5:].lstrip("-").isdigit()
                and (cifs := sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in (".bcif", ".cif")))
            ):
                conf = sub / "confidence.json"
                seed_groups[int(sub.name[5:])] = (conf if conf.is_file() else None, cifs)
    if seed_groups:
        return [(s, c, files) for s, (c, files) in sorted(seed_groups.items())]

    flat = [
        p for p in sorted(preds_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in (".bcif", ".cif")
        and (
            p.stem.lower() in stems or p.parent.name.lower() in stems
            or any(p.stem.lower().startswith((f"{s}_", f"{s}-")) for s in stems)
        )
    ]
    if not flat:
        return []
    conf = flat[0].parent / "confidence.json"
    return [(None, conf if conf.is_file() else None, flat)]


def _merge_confidence(
    pred_files: Sequence[Path], sample_scores: Sequence[StructureScore], conf_path: Path | None
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    meta = json.loads(conf_path.read_text("utf-8")) if conf_path is not None and conf_path.is_file() else {}
    by_file = {str(e["file"]): e for e in meta.get("samples", []) if isinstance(e, dict) and e.get("file")}
    merged: list[dict[str, Any]] = []
    for pfile, sc in zip(pred_files, sample_scores, strict=True):
        row = sc.to_dict()
        if (cent := by_file.get(pfile.name)) is not None:
            row.update({k: cent[k] for k in ("ptm", "iptm", "mean_plddt") if k in cent})
        merged.append(row)
    ranking = meta.get("ranking")
    top1_idx = int(ranking[0]) if isinstance(ranking, list) and ranking and 0 <= int(ranking[0]) < len(merged) else 0
    return merged, top1_idx, meta


def accuracy_record_to_rows(rec: Mapping[str, Any], *, runner: str | None = None) -> list[dict[str, Any]]:
    """Flatten one target-seed accuracy record into sample-level rows for ``ACCURACY_TABLE``."""
    from mufold_bench._store import meta_defaults

    tid = str(rec["target_id"]).strip().lower()
    samples, status = rec.get("samples") or [], str(rec.get("status", "ok"))
    base = {
        **rec, **meta_defaults(rec),
        "runner": runner or str(rec.get("runner") or ("upstream" if rec.get("kernel") is None else "mufold")),
        "model": str(rec["model"]).strip().lower(), "precision": str(rec["precision"]).strip().lower(),
        "scorer": str(rec.get("scorer") or "builtin"), "target_id": tid,
        "pdb_id": str(rec.get("pdb_id") or tid.upper()), "category": str(rec.get("category") or ""),
        "tier": str(rec.get("tier") or ""), "smoke": bool(rec.get("smoke", False)),
        "num_samples": rec.get("num_samples") or len(samples), "status": status,
    }
    if status != "ok" or not samples:
        return [{**base, "sample_idx": -1, "is_top1": False, "is_best_of_k": False, "finite_coords": False}]

    rank_by_idx = {int(s_idx): r for r, s_idx in enumerate(rec.get("ranking") or range(len(samples)))}
    best5, keys = rec.get("best5"), ("tm_score", "lddt_ca", "dockq", "ligand_rmsd")
    best_idx = (
        next((i for i, s in enumerate(samples) if all(s.get(k) == best5.get(k) for k in keys)), 0)
        if isinstance(best5, Mapping) else 0
    )
    return [
        {
            **base, **sample, "sample_idx": idx, "rank": rank_by_idx.get(idx, idx),
            "is_top1": rank_by_idx.get(idx, idx) == 0, "is_best_of_k": idx == best_idx,
            "finite_coords": bool(sample.get("finite_coords", True)),
        }
        for idx, sample in enumerate(samples)
    ]


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(description="Score predicted .bcif/.cif structures against frozen truth.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    p.add_argument("--preds-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--targets", type=str, default=None)
    p.add_argument("--model", type=str, default="external")
    p.add_argument("--precision", type=str, default=None)
    p.add_argument("--runner", type=str, default="upstream")
    p.add_argument("--local-only", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    from mufold_bench._store import ACCURACY_TABLE, upsert_parquet

    args = build_parser().parse_args(argv)
    manifest: Manifest = load_manifest(args.manifest)
    cache_dir = default_cache_dir() if args.cache_dir is None else args.cache_dir.expanduser()
    wanted = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None

    all_rows, scored = [], 0
    for target in manifest.select(suite="full", targets=wanted):
        if not (groups := _find_prediction_groups(args.preds_dir, target)):
            continue
        truth_path = ensure_target_files(
            manifest, target, cache_dir=cache_dir, include_msa=False, local_only=args.local_only
        )[target.truth_path]
        for seed, conf_path, pred_files in groups:
            scores = [score_structure(truth_path, pf, target=target) for pf in pred_files]
            merged, top1_idx, meta = _merge_confidence(pred_files, scores, conf_path)
            best_idx = max(range(len(scores)), key=lambda i: primary_rank_key(target.category, scores[i]))
            top1, rec_seed = merged[top1_idx], (seed if seed is not None else meta.get("seed"))
            record: dict[str, Any] = {
                "schema_version": manifest.schema_version, "runner": args.runner, "status": "ok",
                "target_id": target.target_id, "pdb_id": target.pdb_id, "category": target.category,
                "tier": target.tier, "smoke": target.smoke, "num_tokens": target.num_tokens,
                "model": args.model if args.model != "external" else str(meta.get("model", args.model)),
                "precision": args.precision or meta.get("precision") or "unknown",
                "kernel": None if args.runner == "upstream" else meta.get("kernel"),
                "scorer": "builtin", "seed": int(rec_seed) if rec_seed is not None else 0,
                "num_samples": len(scores), "top1": top1, "best5": merged[best_idx],
                "samples": merged, "ranking": meta.get("ranking") or list(range(len(merged))),
                **({"wall_s": meta["wall_s"]} if "wall_s" in meta else {}),
            }
            all_rows.extend(accuracy_record_to_rows(record, runner=args.runner))
            scored += 1
            seed_tag = f" s={rec_seed}" if rec_seed is not None else ""
            dq = f"{top1['dockq']:.4f}" if top1.get("dockq") is not None else "-"
            lig = f"{top1['ligand_rmsd']:.4f}" if top1.get("ligand_rmsd") is not None else "-"
            print(
                f"{target.target_id:6s}{seed_tag} | lDDT={top1['lddt_ca']:.4f} | TM={top1['tm_score']:.4f} | "
                f"DockQ={dq:>6} | LigRMSD={lig:>6} | clashes={top1['clash_count']}",
                flush=True,
            )
    upsert_parquet(args.out, all_rows, ACCURACY_TABLE)
    print(f"Scored {scored} record(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
