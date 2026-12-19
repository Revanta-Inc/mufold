"""Structure parsing, Kabsch superposition, optimal chain assignment, and clash detection."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import biotite.sequence as seq
import biotite.sequence.align as align
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree

from mufold_bench.accuracy.manifest import EntityKind, TargetSpec

type PolyKind = Literal["protein", "dna", "rna"]

_CLASH_CUTOFF = 1.1
_AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
}
_DNA_RES, _RNA_RES = frozenset(("DA", "DC", "DG", "DT")), frozenset(("A", "C", "G", "U"))
_PROTEIN_BB, _NUCLEIC_BB = frozenset(("N", "CA", "C", "O")), frozenset(("P", "O5'", "C5'", "C4'", "C3'", "O3'"))
_WATER_RES = ("HOH", "DOD")
_ALIGN_ALPHA = seq.Alphabet(list("ACDEFGHIKLMNPQRSTVWYXUBZ"))
_ALIGN_MAT = np.full((len(_ALIGN_ALPHA), len(_ALIGN_ALPHA)), -10, dtype=np.int32)
np.fill_diagonal(_ALIGN_MAT, 5)
for _wc in ("X", "N"):
    _wi = _ALIGN_ALPHA.encode(_wc)
    _ALIGN_MAT[_wi, :] = _ALIGN_MAT[:, _wi] = 0
    _ALIGN_MAT[_wi, _wi] = 2
_ALIGN_SUBMAT = align.SubstitutionMatrix(_ALIGN_ALPHA, _ALIGN_ALPHA, _ALIGN_MAT)


@dataclass(slots=True)
class PolymerChain:
    chain_id: str
    kind: PolyKind
    seq_signature: str
    pos_order: tuple[int, ...]
    rep_coords: dict[int, np.ndarray]
    bb_coords: dict[tuple[int, str], np.ndarray]
    res_atoms: dict[int, np.ndarray]
    res_atom_keys: dict[tuple[int, str], np.ndarray]


@dataclass(slots=True)
class LigandChain:
    chain_id: str
    ccd: str
    elements: tuple[str, ...]
    atom_names: tuple[str, ...]
    coords: np.ndarray


@dataclass(slots=True)
class ParsedStructure:
    atoms: struc.AtomArray
    polymers: dict[str, PolymerChain]
    ligands: dict[str, LigandChain]
    finite_coords: bool


def _heavy_atoms(atoms: struc.AtomArray) -> struc.AtomArray:
    mask = (atoms.element != "H") & (atoms.element != "D") & (~np.isin(atoms.res_name, _WATER_RES))
    return cast(struc.AtomArray, atoms[mask])


def _chain_labels(atoms: struc.AtomArray) -> np.ndarray:
    cats = atoms.get_annotation_categories()
    return atoms.get_annotation("label_asym_id").astype(str) if "label_asym_id" in cats else atoms.chain_id.astype(str)


def _read_atom_array(path: Path) -> tuple[struc.AtomArray, dict[str, PolyKind]]:
    container = pdbx.BinaryCIFFile.read(path) if path.suffix.lower() == ".bcif" else pdbx.CIFFile.read(path)
    block = container.block
    extra = [c for c in ("label_entity_id", "label_asym_id", "label_seq_id") if c in block["atom_site"]]
    atoms = pdbx.get_structure(container, model=1, extra_fields=extra)
    assert isinstance(atoms, struc.AtomArray)
    ep_kind: dict[str, PolyKind] = {}
    if "entity_poly" in block and "entity_id" in block["entity_poly"] and "type" in block["entity_poly"]:
        ep = block["entity_poly"]
        poly_map: tuple[tuple[str, PolyKind], ...] = (("peptide", "protein"), ("deoxy", "dna"), ("ribo", "rna"))
        for eid, pt in zip(ep["entity_id"].as_array(str), ep["type"].as_array(str), strict=True):
            low = str(pt).lower()
            for tok, kind in poly_map:
                if tok in low:
                    ep_kind[str(eid)] = kind
                    break
    return atoms, ep_kind


def _classify_chain(sub: struc.AtomArray, entity_poly_kind: dict[str, PolyKind]) -> EntityKind:
    cats = sub.get_annotation_categories()
    if "mol_type" in cats and (val := str(sub.get_annotation("mol_type")[0]).lower()) in (
        "protein", "dna", "rna", "ligand"
    ):
        return val
    if "label_entity_id" in cats and (eid := str(sub.get_annotation("label_entity_id")[0])) in entity_poly_kind:
        return entity_poly_kind[eid]
    res = {str(r).upper() for r in np.unique(sub.res_name)}
    if res <= _DNA_RES:
        return "dna"
    if res <= _RNA_RES:
        return "rna"
    return "protein" if (res & _AA3_TO_1.keys() and not bool(np.all(sub.hetero))) else "ligand"


def _res_letter(kind: PolyKind, rname: str) -> str:
    if kind == "protein":
        return _AA3_TO_1.get(rname, "X")
    return (rname[-1] if rname in _DNA_RES else "N") if kind == "dna" else (rname if rname in _RNA_RES else "N")


def parse_structure(
    path: Path | Any, entity_poly_kind: dict[str, PolyKind] | None = None
) -> ParsedStructure:
    if not isinstance(path, (str, Path)):
        atoms = path.to_biotite() if hasattr(path, "to_biotite") else path.copy()
        ep_kind = entity_poly_kind or {}
    else:
        atoms, ep_kind = _read_atom_array(Path(path))
    atoms = _heavy_atoms(atoms)
    finite = bool(len(atoms) == 0 or np.isfinite(atoms.coord).all())
    chain_labels = _chain_labels(atoms)
    cats = atoms.get_annotation_categories()
    lseq_raw = atoms.get_annotation("label_seq_id").astype(str) if "label_seq_id" in cats else None

    polymers: dict[str, PolymerChain] = {}
    ligands: dict[str, LigandChain] = {}
    for cid in dict.fromkeys(chain_labels.tolist()):
        mask = chain_labels == cid
        sub = cast(struc.AtomArray, atoms[mask])
        kind = _classify_chain(sub, ep_kind)
        if kind == "ligand":
            starts = struc.get_residue_starts(sub, add_exclusive_stop=True)
            for idx, (s, e) in enumerate(itertools.pairwise(starts)):
                frag = sub[s:e]
                key = cid if len(starts) == 2 else f"{cid}:{idx + 1}"
                ligands[key] = LigandChain(
                    key, str(frag.res_name[0]).upper(), tuple(str(el).upper() for el in frag.element),
                    tuple(str(a) for a in frag.atom_name), np.asarray(frag.coord, dtype=np.float64),
                )
            continue

        sub_lseq = lseq_raw[mask] if lseq_raw is not None else None
        seq_pos = (
            sub_lseq.astype(np.int64)
            if sub_lseq is not None and all(v.isdigit() and int(v) > 0 for v in sub_lseq)
            else np.asarray(sub.res_id, dtype=np.int64)
        )
        rep, bb, r_atoms, r_keys = {}, {}, {}, {}
        bb_names = _PROTEIN_BB if kind == "protein" else _NUCLEIC_BB
        rep_names = ("CA",) if kind == "protein" else ("C3'", "C1'", "P")
        seq_chars: list[tuple[int, str]] = []
        for pos in sorted({int(p) for p in seq_pos.tolist()}):
            rsub = sub[seq_pos == pos]
            seq_chars.append((pos, _res_letter(kind, str(rsub.res_name[0]).upper())))
            rcoords = np.asarray(rsub.coord, dtype=np.float64)
            r_atoms[pos] = rcoords
            for aname, xyz in zip((str(a) for a in rsub.atom_name), rcoords, strict=True):
                r_keys[(pos, aname)] = xyz
                if aname in bb_names:
                    bb[(pos, aname)] = xyz
            if (found := next(((pos, p) for p in rep_names if (pos, p) in r_keys), None)) is not None:
                rep[pos] = r_keys[found]
        polymers[cid] = PolymerChain(
            cid, kind, "".join(c for _, c in seq_chars), tuple(p for p, _ in seq_chars), rep, bb, r_atoms, r_keys
        )
    return ParsedStructure(atoms=atoms, polymers=polymers, ligands=ligands, finite_coords=finite)


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(R, t)`` minimizing ``||(mobile @ R.T + t) - target||_F`` without reflection."""
    mob, tgt = np.asarray(mobile, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if len(mob) == 0:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    mob_mean, tgt_mean = mob.mean(axis=0), tgt.mean(axis=0)
    if len(mob) < 3:
        return np.eye(3, dtype=np.float64), tgt_mean - mob_mean
    U, _, Vt = np.linalg.svd((mob - mob_mean).T @ (tgt - tgt_mean))
    R = Vt.T @ np.diag([1.0, 1.0, -1.0 if np.linalg.det(Vt.T @ U.T) < 0.0 else 1.0]) @ U.T
    return R, tgt_mean - mob_mean @ R.T


def apply_rt(coords: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return coords @ R.T + t


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return 0.0 if len(a) == 0 else float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def align_chain_positions(c_true: PolymerChain, c_pred: PolymerChain) -> dict[int, int]:
    """Map truth residue positions to predicted residue positions via global sequence alignment."""
    if c_true.seq_signature == c_pred.seq_signature and c_true.pos_order == c_pred.pos_order:
        return {p: p for p in c_true.pos_order}
    if not c_true.pos_order or not c_pred.pos_order:
        return {}
    t_str = "".join(ch if ch in _ALIGN_ALPHA else "X" for ch in c_true.seq_signature)
    p_str = "".join(ch if ch in _ALIGN_ALPHA else "X" for ch in c_pred.seq_signature)
    alns = align.align_optimal(
        seq.GeneralSequence(_ALIGN_ALPHA, t_str), seq.GeneralSequence(_ALIGN_ALPHA, p_str),
        _ALIGN_SUBMAT, gap_penalty=(-6, -1), terminal_penalty=False,
    )
    if not alns:
        return {}
    return {c_true.pos_order[int(a)]: c_pred.pos_order[int(b)] for a, b in alns[0].trace if a >= 0 and b >= 0}


def shared_rep_arrays(c_true: PolymerChain, c_pred: PolymerChain) -> tuple[np.ndarray, np.ndarray]:
    pairs = [
        (tp, pp) for tp, pp in sorted(align_chain_positions(c_true, c_pred).items())
        if tp in c_true.rep_coords and pp in c_pred.rep_coords
    ]
    if not pairs:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.stack([c_true.rep_coords[tp] for tp, _ in pairs]), np.stack([c_pred.rep_coords[pp] for _, pp in pairs])


def _seq_match_score(obs_seq: str, full_seq: str) -> float:
    if obs_seq == full_seq:
        return 1.0
    if obs_seq in full_seq:
        return 0.95 + 0.05 * (len(obs_seq) / max(len(full_seq), 1))
    return sum((Counter(obs_seq) & Counter(full_seq)).values()) / max(len(obs_seq), len(full_seq), 1)


def _entity_groups(
    chains: dict[str, PolymerChain], target: TargetSpec | None, *, is_truth: bool
) -> dict[str, list[str]]:
    if target is None:
        assigned = {cid: f"{c.kind}:{c.seq_signature}" for cid, c in chains.items()}
    else:
        poly_e = [(i, e) for i, e in enumerate(target.entities) if e.kind != "ligand"]
        if is_truth:
            by_cid = {cid: f"entity:{i}:{e.kind}" for i, e in poly_e for cid in e.chain_ids}
            assigned = {cid: by_cid.get(cid, f"{c.kind}:{c.seq_signature}") for cid, c in chains.items()}
        else:
            assigned, rem, unmatched = {}, {i: len(e.chain_ids) for i, e in poly_e}, []
            for cid, ch in chains.items():
                m = next(
                    (i for i, e in poly_e if e.kind == ch.kind and e.sequence == ch.seq_signature and rem[i] > 0), None
                )
                if m is not None:
                    assigned[cid], rem[m] = f"entity:{m}:{ch.kind}", rem[m] - 1
                else:
                    unmatched.append(cid)
            for cid in unmatched:
                ch = chains[cid]
                cands = [
                    (_seq_match_score(ch.seq_signature, e.sequence) + (0.05 if rem[i] > 0 else 0.0), i)
                    for i, e in poly_e if e.kind == ch.kind and e.sequence is not None
                ]
                if cands:
                    _, best = max(cands, key=lambda x: x[0])
                    assigned[cid], rem[best] = f"entity:{best}:{ch.kind}", max(0, rem[best] - 1)
                else:
                    assigned[cid] = f"{ch.kind}:{ch.seq_signature}"
    by_g: dict[str, list[str]] = {}
    for cid, g in assigned.items():
        by_g.setdefault(g, []).append(cid)
    return by_g


def map_polymer_chains(
    truth: ParsedStructure, pred: ParsedStructure, target: TargetSpec | None = None
) -> dict[str, str]:
    """Find optimal truth_chain_id -> pred_chain_id bijection across identical-sequence copies."""
    t_by_g = _entity_groups(truth.polymers, target, is_truth=True)
    p_by_g = _entity_groups(pred.polymers, target, is_truth=False)
    groups = [g for g in t_by_g if g in p_by_g]
    if not groups:
        return {}
    if all(len(t_by_g[g]) == 1 and len(p_by_g[g]) == 1 for g in groups):
        return {t_by_g[g][0]: p_by_g[g][0] for g in groups}

    anchor_g = max(groups, key=lambda g: (len(truth.polymers[t_by_g[g][0]].rep_coords), -len(t_by_g[g])))
    anchor_t = t_by_g[anchor_g][0]
    best_map, best_rmsd = {}, float("inf")
    for anchor_p in p_by_g[anchor_g]:
        t_anc, p_anc = shared_rep_arrays(truth.polymers[anchor_t], pred.polymers[anchor_p])
        R, t_vec = kabsch_align(p_anc, t_anc) if len(t_anc) >= 3 else (np.eye(3), np.zeros(3))
        cand_map: dict[str, str] = {}
        for g in groups:
            tl, pl = t_by_g[g], p_by_g[g]
            if len(tl) == 1 and len(pl) == 1:
                cand_map[tl[0]] = pl[0]
                continue
            cost = np.full((len(tl), len(pl)), 1e6, dtype=np.float64)
            for i, tc in enumerate(tl):
                for j, pc in enumerate(pl):
                    tx, px = shared_rep_arrays(truth.polymers[tc], pred.polymers[pc])
                    if len(tx) > 0:
                        cost[i, j] = float(np.mean(np.linalg.norm(apply_rt(px, R, t_vec) - tx, axis=-1)))
            for i, j in zip(*linear_sum_assignment(cost), strict=True):
                cand_map[tl[int(i)]] = pl[int(j)]
        pairs = [
            p for tc, pc in cand_map.items()
            if len((p := shared_rep_arrays(truth.polymers[tc], pred.polymers[pc]))[0]) > 0
        ]
        if not pairs:
            continue
        t_cat, p_cat = np.concatenate([a for a, _ in pairs]), np.concatenate([b for _, b in pairs])
        if (score_rmsd := rmsd(apply_rt(p_cat, *kabsch_align(p_cat, t_cat)), t_cat)) < best_rmsd:
            best_rmsd, best_map = score_rmsd, cand_map
    return best_map


def count_clashes(atoms: struc.AtomArray, *, cutoff: float = _CLASH_CUTOFF) -> int:
    """Count non-bonded heavy-atom pairs across distinct residues closer than ``cutoff`` Angstroms."""
    heavy = _heavy_atoms(atoms)
    if len(heavy) < 2 or not np.isfinite(heavy.coord).all():
        return 0
    chains = _chain_labels(heavy)
    res_ids, anames = np.asarray(heavy.res_id, dtype=np.int64), heavy.atom_name.astype(str)
    clashes = 0
    for i, j in KDTree(np.asarray(heavy.coord, dtype=np.float64)).query_pairs(r=cutoff):
        if chains[i] == chains[j]:
            if res_ids[i] == res_ids[j]:
                continue
            pair = {str(anames[i]), str(anames[j])}
            if abs(int(res_ids[i]) - int(res_ids[j])) == 1 and pair in ({"C", "N"}, {"O3'", "P"}):
                continue
        clashes += 1
    return clashes
