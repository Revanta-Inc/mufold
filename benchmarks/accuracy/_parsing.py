"""Structure parsing, Kabsch superposition, optimal chain assignment, and clash detection."""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import biotite.sequence as seq
import biotite.sequence.align as align
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree

from benchmarks.accuracy.manifest import EntityKind, TargetSpec

type PolyKind = Literal["protein", "dna", "rna"]

_CLASH_CUTOFF = 1.1
_AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
}
_DNA_RES = frozenset({"DA", "DC", "DG", "DT"})
_RNA_RES = frozenset({"A", "C", "G", "U"})
_PROTEIN_BB = frozenset({"N", "CA", "C", "O"})
_NUCLEIC_BB = frozenset({"P", "O5'", "C5'", "C4'", "C3'", "O3'"})
_WATER_RES = frozenset({"HOH", "DOD"})
_ALIGN_ALPHA = seq.Alphabet(list("ACDEFGHIKLMNPQRSTVWYXUBZ"))
_ALIGN_MAT = np.full((len(_ALIGN_ALPHA), len(_ALIGN_ALPHA)), -10, dtype=np.int32)
np.fill_diagonal(_ALIGN_MAT, 5)
for _wc in ("X", "N"):
    if _wc in _ALIGN_ALPHA:
        _wi = _ALIGN_ALPHA.encode(_wc)
        _ALIGN_MAT[_wi, :] = 0
        _ALIGN_MAT[:, _wi] = 0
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


def _read_atom_array(path: Path) -> tuple[struc.AtomArray, dict[str, PolyKind]]:
    if path.suffix.lower() == ".bcif":
        container: pdbx.BinaryCIFFile | pdbx.CIFFile = pdbx.BinaryCIFFile.read(path)
    else:
        container = pdbx.CIFFile.read(path)
    block = container.block
    site = block["atom_site"]
    extra = [col for col in ("label_entity_id", "label_asym_id", "label_seq_id") if col in site]
    atoms = pdbx.get_structure(container, model=1, extra_fields=extra)
    assert isinstance(atoms, struc.AtomArray)

    entity_poly_kind: dict[str, PolyKind] = {}
    if "entity_poly" in block:
        ep = block["entity_poly"]
        if "entity_id" in ep and "type" in ep:
            for eid, ptype in zip(ep["entity_id"].as_array(str), ep["type"].as_array(str), strict=True):
                low = str(ptype).lower()
                if "peptide" in low:
                    entity_poly_kind[str(eid)] = "protein"
                elif "deoxy" in low:
                    entity_poly_kind[str(eid)] = "dna"
                elif "ribo" in low:
                    entity_poly_kind[str(eid)] = "rna"
    return atoms, entity_poly_kind


def _classify_chain(sub: struc.AtomArray, entity_poly_kind: dict[str, PolyKind]) -> EntityKind:
    cats = sub.get_annotation_categories()
    if "mol_type" in cats:
        val = str(sub.get_annotation("mol_type")[0]).lower()
        if val == "protein":
            return "protein"
        if val == "dna":
            return "dna"
        if val == "rna":
            return "rna"
        if val == "ligand":
            return "ligand"
    if "label_entity_id" in cats:
        eid = str(sub.get_annotation("label_entity_id")[0])
        if eid in entity_poly_kind:
            return entity_poly_kind[eid]
    res_names = {str(r).upper() for r in np.unique(sub.res_name)}
    if res_names <= _DNA_RES:
        return "dna"
    if res_names <= _RNA_RES:
        return "rna"
    if res_names & set(_AA3_TO_1) and not bool(np.all(sub.hetero)):
        return "protein"
    return "ligand"


def parse_structure(
    path: Path | struc.AtomArray,
    entity_poly_kind: dict[str, PolyKind] | None = None,
) -> ParsedStructure:
    if isinstance(path, struc.AtomArray):
        atoms = path.copy()
        ep_kind = entity_poly_kind or {}
    else:
        atoms, ep_kind = _read_atom_array(path)

    heavy_mask = (atoms.element != "H") & (atoms.element != "D") & (~np.isin(atoms.res_name, tuple(_WATER_RES)))
    atoms = atoms[heavy_mask]
    finite = bool(len(atoms) == 0 or np.isfinite(atoms.coord).all())

    cats = atoms.get_annotation_categories()
    has_lasym = "label_asym_id" in cats
    has_lseq = "label_seq_id" in cats
    chain_labels = atoms.get_annotation("label_asym_id").astype(str) if has_lasym else atoms.chain_id.astype(str)
    lseq_raw = atoms.get_annotation("label_seq_id").astype(str) if has_lseq else None

    polymers: dict[str, PolymerChain] = {}
    ligands: dict[str, LigandChain] = {}

    for cid in dict.fromkeys(chain_labels.tolist()):
        mask = chain_labels == cid
        sub = atoms[mask]
        kind = _classify_chain(sub, ep_kind)
        if kind == "ligand":
            res_starts = struc.get_residue_starts(sub, add_exclusive_stop=True)
            for idx, (s, e) in enumerate(itertools.pairwise(res_starts)):
                frag = sub[s:e]
                key = cid if len(res_starts) == 2 else f"{cid}:{idx + 1}"
                ligands[key] = LigandChain(
                    chain_id=key,
                    ccd=str(frag.res_name[0]).upper(),
                    elements=tuple(str(el).upper() for el in frag.element),
                    atom_names=tuple(str(a) for a in frag.atom_name),
                    coords=np.asarray(frag.coord, dtype=np.float64),
                )
            continue

        if lseq_raw is not None:
            sub_lseq = lseq_raw[mask]
            if all(val.isdigit() and int(val) > 0 for val in sub_lseq):
                seq_pos = sub_lseq.astype(np.int64)
            else:
                seq_pos = np.asarray(sub.res_id, dtype=np.int64)
        else:
            seq_pos = np.asarray(sub.res_id, dtype=np.int64)

        rep_coords: dict[int, np.ndarray] = {}
        bb_coords: dict[tuple[int, str], np.ndarray] = {}
        res_atoms: dict[int, np.ndarray] = {}
        res_atom_keys: dict[tuple[int, str], np.ndarray] = {}
        bb_names = _PROTEIN_BB if kind == "protein" else _NUCLEIC_BB
        seq_chars: list[tuple[int, str]] = []

        for pos in sorted({int(p) for p in seq_pos.tolist()}):
            rsub = sub[seq_pos == pos]
            rname = str(rsub.res_name[0]).upper()
            if kind == "protein":
                ch = _AA3_TO_1.get(rname, "X")
            elif kind == "dna":
                ch = rname[-1] if rname in _DNA_RES else "N"
            else:
                ch = rname if rname in _RNA_RES else "N"
            seq_chars.append((pos, ch))

            rcoords = np.asarray(rsub.coord, dtype=np.float64)
            res_atoms[pos] = rcoords
            for aname, xyz in zip((str(a) for a in rsub.atom_name), rcoords, strict=True):
                res_atom_keys[(pos, aname)] = xyz
                if aname in bb_names:
                    bb_coords[(pos, aname)] = xyz

            if kind == "protein":
                if (pos, "CA") in res_atom_keys:
                    rep_coords[pos] = res_atom_keys[(pos, "CA")]
            else:
                for preferred in ("C3'", "C1'", "P"):
                    if (pos, preferred) in res_atom_keys:
                        rep_coords[pos] = res_atom_keys[(pos, preferred)]
                        break

        polymers[cid] = PolymerChain(
            chain_id=cid,
            kind=kind,
            seq_signature="".join(ch for _, ch in seq_chars),
            pos_order=tuple(pos for pos, _ in seq_chars),
            rep_coords=rep_coords,
            bb_coords=bb_coords,
            res_atoms=res_atoms,
            res_atom_keys=res_atom_keys,
        )

    return ParsedStructure(atoms=atoms, polymers=polymers, ligands=ligands, finite_coords=finite)


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(R, t)`` minimizing ``||(mobile @ R.T + t) - target||_F`` without reflection."""
    mob = np.asarray(mobile, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if len(mob) == 0:
        return np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    mob_mean = mob.mean(axis=0)
    tgt_mean = tgt.mean(axis=0)
    if len(mob) < 3:
        return np.eye(3, dtype=np.float64), tgt_mean - mob_mean
    H = (mob - mob_mean).T @ (tgt - tgt_mean)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = Vt.T @ S @ U.T
    t = tgt_mean - mob_mean @ R.T
    return R, t


def apply_rt(coords: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return coords @ R.T + t


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def align_chain_positions(c_true: PolymerChain, c_pred: PolymerChain) -> dict[int, int]:
    """Map truth residue positions to predicted residue positions via global sequence alignment."""
    if c_true.seq_signature == c_pred.seq_signature and c_true.pos_order == c_pred.pos_order:
        return {p: p for p in c_true.pos_order}
    if not c_true.pos_order or not c_pred.pos_order:
        return {}
    t_str = "".join(ch if ch in _ALIGN_ALPHA else "X" for ch in c_true.seq_signature)
    p_str = "".join(ch if ch in _ALIGN_ALPHA else "X" for ch in c_pred.seq_signature)
    alns = align.align_optimal(
        seq.GeneralSequence(_ALIGN_ALPHA, t_str),
        seq.GeneralSequence(_ALIGN_ALPHA, p_str),
        _ALIGN_SUBMAT,
        gap_penalty=(-6, -1),
        terminal_penalty=False,
    )
    if not alns:
        return {}
    trace = alns[0].trace
    return {c_true.pos_order[int(a)]: c_pred.pos_order[int(b)] for a, b in trace if int(a) >= 0 and int(b) >= 0}


def shared_rep_arrays(c_true: PolymerChain, c_pred: PolymerChain) -> tuple[np.ndarray, np.ndarray]:
    pos_map = align_chain_positions(c_true, c_pred)
    pairs = [
        (t_pos, p_pos)
        for t_pos, p_pos in sorted(pos_map.items())
        if t_pos in c_true.rep_coords and p_pos in c_pred.rep_coords
    ]
    if not pairs:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return (
        np.stack([c_true.rep_coords[tp] for tp, _ in pairs], axis=0),
        np.stack([c_pred.rep_coords[pp] for _, pp in pairs], axis=0),
    )


def _seq_match_score(obs_seq: str, full_seq: str) -> float:
    if obs_seq == full_seq:
        return 1.0
    if obs_seq in full_seq:
        return 0.95 + 0.05 * (len(obs_seq) / max(len(full_seq), 1))
    c1, c2 = Counter(obs_seq), Counter(full_seq)
    return sum((c1 & c2).values()) / max(len(obs_seq), len(full_seq), 1)


def _entity_group_for_chains(
    chains: dict[str, PolymerChain],
    target: TargetSpec | None,
    *,
    is_truth: bool,
) -> dict[str, str]:
    if target is None:
        return {cid: f"{c.kind}:{c.seq_signature}" for cid, c in chains.items()}

    poly_entities = [(idx, e) for idx, e in enumerate(target.entities) if e.kind != "ligand"]
    if is_truth:
        by_cid: dict[str, str] = {}
        for idx, e in poly_entities:
            for cid in e.chain_ids:
                by_cid[cid] = f"entity:{idx}:{e.kind}"
        return {cid: by_cid.get(cid, f"{c.kind}:{c.seq_signature}") for cid, c in chains.items()}

    assigned: dict[str, str] = {}
    remaining = {idx: len(e.chain_ids) for idx, e in poly_entities}
    unmatched: list[str] = []
    for cid, chain in chains.items():
        matched_idx = next(
            (
                idx
                for idx, e in poly_entities
                if e.kind == chain.kind and e.sequence == chain.seq_signature and remaining[idx] > 0
            ),
            None,
        )
        if matched_idx is not None:
            assigned[cid] = f"entity:{matched_idx}:{chain.kind}"
            remaining[matched_idx] -= 1
        else:
            unmatched.append(cid)

    for cid in unmatched:
        chain = chains[cid]
        best_idx: int | None = None
        best_score = -1.0
        for idx, e in poly_entities:
            if e.kind != chain.kind or e.sequence is None:
                continue
            score = _seq_match_score(chain.seq_signature, e.sequence) + (0.05 if remaining[idx] > 0 else 0.0)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx is not None:
            assigned[cid] = f"entity:{best_idx}:{chain.kind}"
            remaining[best_idx] = max(0, remaining[best_idx] - 1)
        else:
            assigned[cid] = f"{chain.kind}:{chain.seq_signature}"
    return assigned


def map_polymer_chains(
    truth: ParsedStructure,
    pred: ParsedStructure,
    target: TargetSpec | None = None,
) -> dict[str, str]:
    """Find optimal truth_chain_id -> pred_chain_id bijection across identical-sequence copies."""
    t_groups = _entity_group_for_chains(truth.polymers, target, is_truth=True)
    p_groups = _entity_group_for_chains(pred.polymers, target, is_truth=False)

    t_by_group: dict[str, list[str]] = {}
    for cid, g in t_groups.items():
        t_by_group.setdefault(g, []).append(cid)
    p_by_group: dict[str, list[str]] = {}
    for cid, g in p_groups.items():
        p_by_group.setdefault(g, []).append(cid)

    if all(len(cids) <= 1 for cids in t_by_group.values()) and all(len(cids) <= 1 for cids in p_by_group.values()):
        return {t_cids[0]: p_by_group[g][0] for g, t_cids in t_by_group.items() if t_cids and p_by_group.get(g)}

    candidate_groups = [g for g in t_by_group if g in p_by_group]
    if not candidate_groups:
        return {}
    anchor_group = max(
        candidate_groups,
        key=lambda g: (len(truth.polymers[t_by_group[g][0]].rep_coords), -len(t_by_group[g])),
    )
    anchor_t = t_by_group[anchor_group][0]

    best_map: dict[str, str] = {}
    best_rmsd = float("inf")
    for anchor_p in p_by_group[anchor_group]:
        t_anc, p_anc = shared_rep_arrays(truth.polymers[anchor_t], pred.polymers[anchor_p])
        R, t_vec = kabsch_align(p_anc, t_anc) if len(t_anc) >= 3 else (np.eye(3, dtype=np.float64), np.zeros(3))

        cand_map: dict[str, str] = {}
        for g in candidate_groups:
            t_list, p_list = t_by_group[g], p_by_group[g]
            if len(t_list) == 1 and len(p_list) == 1:
                cand_map[t_list[0]] = p_list[0]
                continue
            cost = np.full((len(t_list), len(p_list)), 1e6, dtype=np.float64)
            for i, tc in enumerate(t_list):
                for j, pc in enumerate(p_list):
                    t_xyz, p_xyz = shared_rep_arrays(truth.polymers[tc], pred.polymers[pc])
                    if len(t_xyz) > 0:
                        cost[i, j] = float(np.mean(np.linalg.norm(apply_rt(p_xyz, R, t_vec) - t_xyz, axis=-1)))
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind, strict=True):
                cand_map[t_list[int(i)]] = p_list[int(j)]

        t_all, p_all = [], []
        for tc, pc in cand_map.items():
            tx, px = shared_rep_arrays(truth.polymers[tc], pred.polymers[pc])
            if len(tx) > 0:
                t_all.append(tx)
                p_all.append(px)
        if not t_all:
            continue
        t_cat, p_cat = np.concatenate(t_all, axis=0), np.concatenate(p_all, axis=0)
        Rj, tj = kabsch_align(p_cat, t_cat)
        score_rmsd = rmsd(apply_rt(p_cat, Rj, tj), t_cat)
        if score_rmsd < best_rmsd:
            best_rmsd = score_rmsd
            best_map = cand_map

    return best_map


def count_clashes(atoms: struc.AtomArray, *, cutoff: float = _CLASH_CUTOFF) -> int:
    """Count non-bonded heavy-atom pairs across distinct residues closer than ``cutoff`` Angstroms."""
    heavy = atoms[(atoms.element != "H") & (atoms.element != "D") & (~np.isin(atoms.res_name, tuple(_WATER_RES)))]
    if len(heavy) < 2 or not np.isfinite(heavy.coord).all():
        return 0
    coords = np.asarray(heavy.coord, dtype=np.float64)
    cats = heavy.get_annotation_categories()
    chains = (
        heavy.get_annotation("label_asym_id").astype(str) if "label_asym_id" in cats else heavy.chain_id.astype(str)
    )
    res_ids = np.asarray(heavy.res_id, dtype=np.int64)
    anames = heavy.atom_name.astype(str)

    tree = KDTree(coords)
    clashes = 0
    for i, j in tree.query_pairs(r=cutoff):
        if chains[i] == chains[j]:
            if res_ids[i] == res_ids[j]:
                continue
            if abs(int(res_ids[i]) - int(res_ids[j])) == 1 and (
                {str(anames[i]), str(anames[j])} in ({"C", "N"}, {"O3'", "P"})
            ):
                continue
        clashes += 1
    return clashes
