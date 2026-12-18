import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from mufold.atom_array import AtomArray, filter_amino_acids, get_chain_starts, get_residue_starts
from mufold.models.proton_potts._surface import shrake_rupley_sasa
from mufold.nn.alphafold3.confidence import _pairwise_count_below

__all__ = [
    "DISORDER_THRESHOLD",
    "FRAME_ANGLE_THRESHOLD",
    "SANDER_MAX_ACC",
    "ConfidenceSummary",
    "RankingMetrics",
    "build_ref_conformer_frames",
    "calculate_iptm",
    "calculate_ptm",
    "compute_chain_pair_iptm_matrix",
    "compute_chain_ptm",
    "compute_contact_probs",
    "compute_disorder",
    "compute_gpde",
    "compute_has_clash",
    "compute_interface_confidence",
    "compute_ligand_iptm",
    "compute_ranking_score",
    "probs_to_expected_error",
    "rank_samples",
    "smooth_rasa",
    "summarize_confidence",
]

FRAME_ANGLE_THRESHOLD = 25.0
DISORDER_THRESHOLD = 0.581
RASA_WINDOW = 25
SANDER_MAX_ACC: dict[str, float] = {
    "ALA": 106.0,
    "ARG": 248.0,
    "ASN": 157.0,
    "ASP": 163.0,
    "CYS": 135.0,
    "GLN": 198.0,
    "GLU": 194.0,
    "GLY": 84.0,
    "HIS": 184.0,
    "ILE": 169.0,
    "LEU": 164.0,
    "LYS": 205.0,
    "MET": 188.0,
    "PHE": 197.0,
    "PRO": 136.0,
    "SER": 130.0,
    "THR": 142.0,
    "TRP": 227.0,
    "TYR": 222.0,
    "VAL": 142.0,
}
DEFAULT_MAX_ACC = 113.0


@dataclass(frozen=True, slots=True)
class ConfidenceSummary:
    ranking_score: float
    ptm: float
    iptm: float | None
    avg_plddt: float
    gpde: float
    has_clash: bool
    fraction_disordered: float
    complex_iplddt: float
    complex_ipde: float | None
    chain_ptm: dict[str, float]
    chain_pair_iptm: dict[str, dict[str, float]]
    ligand_iptm: dict[str, float]
    plddt_atom: np.ndarray  # [N] in [0, 1]
    pae: np.ndarray  # [T, T] in Angstroms
    pde: np.ndarray  # [T, T] in Angstroms


@dataclass(frozen=True, slots=True)
class RankingMetrics:
    ranking_score: float
    ptm: float
    iptm: float | None
    n_chains: int
    chain_ids: list[int]
    chain_ptm: np.ndarray
    chain_pair_iptm: np.ndarray
    chain_is_ligand: list[bool]


def _bin_centers(min_bin: float, max_bin: float, no_bins: int) -> np.ndarray:
    width = (max_bin - min_bin) / float(no_bins)
    return np.linspace(min_bin, max_bin, no_bins + 1, dtype=np.float64)[:-1] + 0.5 * width


def build_ref_conformer_frames(
    ref_pos: np.ndarray,
    ref_space_uid: np.ndarray,
    frame_atom_index: np.ndarray,
    atom_to_token_map: np.ndarray,
    asym_id: np.ndarray,
    *,
    ref_mask: np.ndarray | None = None,
    angle_threshold: float = FRAME_ANGLE_THRESHOLD,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Prediction-independent token frames matching SimpleFold2's ``build_ref_conformer_frames``."""
    pos = np.asarray(ref_pos, dtype=np.float64)
    n_atoms = len(pos)
    uid = np.asarray(ref_space_uid, dtype=np.int64).reshape(-1)
    atom_asym = np.asarray(asym_id, dtype=np.int64)[np.asarray(atom_to_token_map, dtype=np.int64)]
    idx = np.asarray(frame_atom_index, dtype=np.int64).copy()
    usable = (
        np.ones(n_atoms, dtype=bool) if ref_mask is None else np.asarray(ref_mask, dtype=bool).copy()
    ) & np.isfinite(pos).all(axis=-1)
    valid = idx[:, 0] != idx[:, 2]
    lo, hi = math.cos(math.radians(180.0 - angle_threshold)), math.cos(math.radians(angle_threshold))

    for t in np.flatnonzero(~valid):
        b_idx = int(idx[t, 1])
        if not (0 <= b_idx < n_atoms and usable[b_idx]):
            continue
        cand = usable & (uid == uid[b_idx])
        cand[b_idx] = False
        cand_idx = np.flatnonzero(cand)
        if len(cand_idx) < 2:
            continue
        order = np.argsort(np.linalg.norm(pos[cand_idx] - pos[b_idx], axis=-1), kind="stable")[:2]
        a_idx, c_idx = sorted((int(cand_idx[order[0]]), int(cand_idx[order[1]])))
        idx[t] = (a_idx, b_idx, c_idx)
        u, v = pos[a_idx] - pos[b_idx], pos[c_idx] - pos[b_idx]
        cos_ang = float(np.dot(u, v) / (math.sqrt(eps + float(np.dot(u, u))) * math.sqrt(eps + float(np.dot(v, v)))))
        valid[t] = lo < cos_ang < hi

    chain_of = atom_asym[np.clip(idx, 0, max(n_atoms - 1, 0))]
    valid &= (chain_of[:, 0] == chain_of[:, 1]) & (chain_of[:, 1] == chain_of[:, 2])
    return idx, valid


def _tm_matrix(
    pae_prob: np.ndarray,
    has_frame: np.ndarray,
    min_bin: float,
    max_bin: float,
    no_bins: int,
    token_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    hf, prob = np.asarray(has_frame, dtype=bool), np.asarray(pae_prob, dtype=np.float64)
    if token_mask is not None:
        m = np.asarray(token_mask, dtype=bool)
        prob, hf = prob[np.ix_(m, m)], hf[m]
    if not hf.any():
        return np.zeros((0, 0), np.float64), hf
    d0 = 1.24 * (max(len(hf), 19) - 15) ** (1.0 / 3.0) - 1.8
    return np.sum(prob / (1.0 + (_bin_centers(min_bin, max_bin, no_bins) / d0) ** 2), axis=-1), hf


def calculate_ptm(
    pae_prob: np.ndarray,
    has_frame: np.ndarray,
    *,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
    token_mask: np.ndarray | None = None,
) -> float:
    token_ptm, hf = _tm_matrix(pae_prob, has_frame, min_bin, max_bin, no_bins, token_mask)
    if not hf.any():
        return 0.0
    return float((np.sum(token_ptm * hf[None, :], axis=-1) / max(float(hf.sum()), 1.0))[hf].max())


def calculate_iptm(
    pae_prob: np.ndarray,
    has_frame: np.ndarray,
    asym_id: np.ndarray,
    *,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
    token_mask: np.ndarray | None = None,
    eps: float = 1e-8,
) -> float:
    token_ptm, hf = _tm_matrix(pae_prob, has_frame, min_bin, max_bin, no_bins, token_mask)
    if not hf.any():
        return 0.0
    asym = np.asarray(asym_id)[np.asarray(token_mask, dtype=bool)] if token_mask is not None else np.asarray(asym_id)
    mask = (asym[None, :] != asym[:, None]) & hf[None, :]
    return float((np.sum(token_ptm * mask, axis=-1) / (eps + mask.sum(axis=-1)))[hf].max())


def compute_chain_ptm(
    pae_prob: np.ndarray,
    has_frame: np.ndarray,
    asym_id: np.ndarray,
    *,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
) -> tuple[list[int], np.ndarray]:
    hf, asym = np.asarray(has_frame, dtype=bool), np.asarray(asym_id, dtype=np.int64)
    chain_ids = [int(c) for c in np.unique(asym[hf])]
    vals = [
        calculate_ptm(pae_prob, hf, min_bin=min_bin, max_bin=max_bin, no_bins=no_bins, token_mask=(asym == c))
        for c in chain_ids
    ]
    return chain_ids, np.array(vals, dtype=np.float32)


def compute_chain_pair_iptm_matrix(
    pae_prob: np.ndarray,
    has_frame: np.ndarray,
    asym_id: np.ndarray,
    *,
    is_ligand: np.ndarray | None = None,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
    eps: float = 1e-8,
) -> tuple[list[int], np.ndarray, list[bool]]:
    hf, asym = np.asarray(has_frame, dtype=bool), np.asarray(asym_id, dtype=np.int64)
    chain_ids = [int(c) for c in np.unique(asym[hf])]
    n = len(chain_ids)
    matrix, masks = np.zeros((n, n), dtype=np.float32), [asym == cid for cid in chain_ids]
    for i in range(n):
        for j in range(i + 1, n):
            matrix[i, j] = matrix[j, i] = calculate_iptm(
                pae_prob,
                hf,
                asym,
                min_bin=min_bin,
                max_bin=max_bin,
                no_bins=no_bins,
                token_mask=masks[i] | masks[j],
                eps=eps,
            )
    lig = np.asarray(is_ligand, dtype=bool) if is_ligand is not None else None
    chain_is_lig = [bool((m & lig).sum() * 2 >= m.sum()) for m in masks] if lig is not None else []
    return chain_ids, matrix, chain_is_lig


def compute_ligand_iptm(
    chain_pair_iptm: np.ndarray, chain_ids: list[int], chain_is_ligand: list[bool]
) -> dict[int, float]:
    lig_idxs = [i for i, flag in enumerate(chain_is_ligand) if flag]
    poly_idxs = [i for i, flag in enumerate(chain_is_ligand) if not flag]
    if not lig_idxs or not poly_idxs:
        return {}
    rows = chain_pair_iptm[np.ix_(lig_idxs, poly_idxs)]
    return {int(chain_ids[i]): float(rows[k].mean()) for k, i in enumerate(lig_idxs)}


def compute_has_clash(
    atom_coords: np.ndarray,
    atom_asym_id: np.ndarray,
    atom_is_polymer: np.ndarray,
    *,
    threshold: float = 1.1,
    violation_abs: int = 100,
    violation_frac: float = 0.5,
) -> bool:
    coords = np.asarray(atom_coords, dtype=np.float32)
    asym, is_poly = np.asarray(atom_asym_id, dtype=np.int64), np.asarray(atom_is_polymer, dtype=bool)
    finite = np.isfinite(coords).all(axis=-1)
    chains = [
        c
        for aid in np.unique(asym)
        if bool(((asym != aid) | is_poly).all()) and len(c := coords[(asym == aid) & finite])
    ]
    for i in range(len(chains)):
        for j in range(i + 1, len(chains)):
            clashes = _pairwise_count_below(chains[i], chains[j], threshold)
            if clashes > violation_abs or (clashes / min(len(chains[i]), len(chains[j]))) > violation_frac:
                return True
    return False


def probs_to_expected_error(probs: np.ndarray, bin_min: float, bin_max: float, no_bins: int) -> np.ndarray:
    return np.sum(np.asarray(probs, dtype=np.float64) * _bin_centers(bin_min, bin_max, no_bins), axis=-1).astype(
        np.float32
    )


def compute_contact_probs(
    distogram_logits: np.ndarray,
    *,
    bin_min: float = 2.0,
    bin_max: float = 22.0,
    no_bins: int = 64,
    contact_threshold: float = 8.0,
) -> np.ndarray:
    probs = softmax(np.asarray(distogram_logits, dtype=np.float64), axis=-1)
    bin_ends = np.linspace(bin_min, bin_max, no_bins + 1, dtype=np.float64)[1:]
    return probs[..., bin_ends <= contact_threshold].sum(axis=-1).astype(np.float32)


def compute_gpde(
    pde_logits: np.ndarray, distogram_logits: np.ndarray, *, eps: float = 1e-8
) -> tuple[float, np.ndarray, np.ndarray]:
    pde = probs_to_expected_error(
        softmax(np.asarray(pde_logits, dtype=np.float64), axis=-1), 0.0, 32.0, pde_logits.shape[-1]
    )
    contact_probs = compute_contact_probs(distogram_logits, no_bins=distogram_logits.shape[-1])
    cp64 = contact_probs.astype(np.float64)
    return float(np.sum(cp64 * pde.astype(np.float64)) / (np.sum(cp64) + eps)), pde, contact_probs


def smooth_rasa(res_rasa: np.ndarray, window: int = RASA_WINDOW) -> np.ndarray:
    if window <= 1 or res_rasa.size < window:
        return res_rasa
    half_w = (window - 1) // 2
    return np.convolve(np.pad(res_rasa, (half_w, half_w), mode="reflect"), np.ones(window), mode="valid") / window


# Tsai et al. (1999) ProtOr united-atom VdW radii (Å) for standard protein heavy atoms.
_PROTOR_C_SP2_0H = frozenset(
    {
        ("ARG", "CZ"),
        ("ASN", "CG"),
        ("ASP", "CG"),
        ("GLN", "CD"),
        ("GLU", "CD"),
        ("HIS", "CG"),
        ("PHE", "CG"),
        ("TRP", "CG"),
        ("TRP", "CD2"),
        ("TRP", "CE2"),
        ("TYR", "CG"),
        ("TYR", "CZ"),
    }
)
_PROTOR_C_SP2_1H = frozenset(
    {
        ("HIS", "CD2"),
        ("HIS", "CE1"),
        ("PHE", "CD1"),
        ("PHE", "CD2"),
        ("PHE", "CE1"),
        ("PHE", "CE2"),
        ("PHE", "CZ"),
        ("TRP", "CD1"),
        ("TRP", "CE3"),
        ("TRP", "CZ2"),
        ("TRP", "CZ3"),
        ("TRP", "CH2"),
        ("TYR", "CD1"),
        ("TYR", "CD2"),
        ("TYR", "CE1"),
        ("TYR", "CE2"),
    }
)
_PROTOR_O_OH = frozenset({"OXT", "OG", "OG1", "OH"})
_PROTOR_O_OH_PAIR = frozenset({("ASP", "OD2"), ("GLU", "OE2")})


def _protor_vdw_radii(atoms: AtomArray) -> np.ndarray:
    """ProtOr VdW radii (Å) matching Biotite's ``vdw_radius_protor`` for protein heavy atoms."""
    radii = np.full(len(atoms), np.nan, dtype=np.float32)
    for i, (res, name, elem) in enumerate(
        zip(atoms.res_name.tolist(), atoms.atom_name.tolist(), atoms.element.tolist(), strict=True)
    ):
        el = str(elem).strip().upper()
        rn, an = str(res), str(name)
        if el == "C":
            if an == "C" or (rn, an) in _PROTOR_C_SP2_0H:
                radii[i] = 1.61
            elif (rn, an) in _PROTOR_C_SP2_1H:
                radii[i] = 1.76
            else:
                radii[i] = 1.88
        elif el == "N":
            radii[i] = 1.64
        elif el == "O":
            radii[i] = 1.46 if (an in _PROTOR_O_OH or (rn, an) in _PROTOR_O_OH_PAIR) else 1.42
        elif el == "S":
            radii[i] = 1.77
    return radii


def compute_disorder(atom_array: AtomArray, coords: np.ndarray, threshold: float = DISORDER_THRESHOLD) -> float:
    """Fraction of protein residues with smoothed RASA above ``threshold``."""
    protein_mask = filter_amino_acids(atom_array)
    if not np.any(protein_mask) or not np.isfinite(xyz := np.asarray(coords, dtype=np.float32)[protein_mask]).all():
        return 0.0
    work = atom_array[protein_mask].copy()
    work.coord = xyz
    values = []
    for c_lo, c_hi in itertools.pairwise(get_chain_starts(work, add_exclusive_stop=True).tolist()):
        chain = work[c_lo:c_hi]
        if len(chain) == 0:
            continue
        atom_sasa = np.nan_to_num(
            shrake_rupley_sasa(chain.coord, chain.element, vdw_radii=_protor_vdw_radii(chain)), nan=0.0
        )
        res_starts = get_residue_starts(chain, add_exclusive_stop=True)
        res_sasa = np.add.reduceat(atom_sasa, res_starts[:-1]).astype(np.float64)
        max_acc = np.array(
            [SANDER_MAX_ACC.get(str(nm), DEFAULT_MAX_ACC) for nm in chain.res_name[res_starts[:-1]]], np.float64
        )
        values.append(smooth_rasa(np.clip(res_sasa / np.maximum(max_acc, 1e-8), 0.0, 1.0)))
    return float(np.mean(np.concatenate(values) > threshold)) if values else 0.0


def compute_ranking_score(
    pae_logits: np.ndarray,
    has_frame: np.ndarray,
    asym_id: np.ndarray,
    *,
    has_clash: bool,
    disorder: float,
    is_ligand: np.ndarray,
    pae_probs: np.ndarray | None = None,
    ptm_weight: float = 0.2,
    iptm_weight: float = 0.8,
    disorder_weight: float = 0.5,
    has_clash_weight: float = 100.0,
) -> RankingMetrics:
    probs = softmax(np.asarray(pae_logits, dtype=np.float64), axis=-1) if pae_probs is None else pae_probs
    hf, asym = np.asarray(has_frame, dtype=bool), np.asarray(asym_id, dtype=np.int64)
    ptm, iptm = calculate_ptm(probs, hf), calculate_iptm(probs, hf, asym)
    n_chains = len(np.unique(asym[hf])) if hf.any() else 0
    chain_ids, chain_ptm = compute_chain_ptm(probs, hf, asym) if n_chains >= 1 else ([], np.zeros(0, np.float32))
    chain_pair_iptm, chain_is_ligand = np.zeros((0, 0), np.float32), []
    if n_chains <= 1:
        base = ptm
    else:
        base = iptm_weight * iptm + ptm_weight * ptm
        chain_ids, chain_pair_iptm, chain_is_ligand = compute_chain_pair_iptm_matrix(
            probs, hf, asym, is_ligand=is_ligand
        )
    return RankingMetrics(
        float(base + disorder_weight * disorder - has_clash_weight * float(has_clash)),
        ptm,
        iptm if n_chains > 1 else None,
        n_chains,
        chain_ids,
        chain_ptm,
        chain_pair_iptm,
        chain_is_ligand,
    )


def compute_interface_confidence(
    plddt_atom: np.ndarray,
    pde: np.ndarray,
    contact_probs: np.ndarray,
    token_coords: np.ndarray,
    asym_id: np.ndarray,
    atom_to_token_map: np.ndarray,
    is_ligand_token: np.ndarray,
    *,
    contact_threshold: float = 8.0,
    ligand_weight: float = 20.0,
    interface_weight: float = 10.0,
    other_weight: float = 1.0,
) -> tuple[float, float | None]:
    tc, asym = np.asarray(token_coords, dtype=np.float32), np.asarray(asym_id, dtype=np.int64)
    valid = np.isfinite(tc).all(axis=-1)
    diff_chain = (asym[:, None] != asym[None, :]) & valid[:, None] & valid[None, :]
    is_iface = (
        (np.sum((tc[:, None, :] - tc[None, :, :]) ** 2, axis=-1) < contact_threshold * contact_threshold) & diff_chain
    ).any(axis=-1)
    w_tok = np.where(
        np.asarray(is_ligand_token, dtype=bool), ligand_weight, np.where(is_iface, interface_weight, other_weight)
    ) * valid.astype(np.float64)
    w_atom = w_tok[np.clip(np.asarray(atom_to_token_map, dtype=np.int64), 0, max(len(asym) - 1, 0))]
    iplddt = float(np.sum(np.asarray(plddt_atom, dtype=np.float64) * w_atom) / (np.sum(w_atom) + 1e-7))
    w_pair = np.asarray(contact_probs, dtype=np.float64) * diff_chain.astype(np.float64)
    denom = float(w_pair.sum())
    ipde = float(np.sum(np.asarray(pde, dtype=np.float64) * w_pair) / (denom + 1e-7)) if denom > 0.0 else None
    return iplddt, ipde


def summarize_confidence(
    *,
    atom_array: AtomArray,
    coords: np.ndarray,
    plddt: np.ndarray,
    pae_logits: np.ndarray,
    pde_logits: np.ndarray,
    distogram_logits: np.ndarray,
    has_frame: np.ndarray,
    asym_id: np.ndarray,
    atom_to_token_map: np.ndarray,
    token_rep_atom_idxs: np.ndarray,
    is_ligand: np.ndarray,
    is_polymer: np.ndarray,
) -> ConfidenceSummary:
    """Compute all SimpleFold2 confidence metrics for one sample."""
    x = np.asarray(coords, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    plddt_01 = np.asarray(plddt, dtype=np.float32)
    plddt_100 = plddt_01 * 100.0
    a2t, asym = np.asarray(atom_to_token_map, dtype=np.int64), np.asarray(asym_id, dtype=np.int64)
    atom_asym = asym[a2t]

    gpde, pde, contact_probs = compute_gpde(pde_logits, distogram_logits)
    pae_probs = softmax(np.asarray(pae_logits, dtype=np.float64), axis=-1)
    pae = probs_to_expected_error(pae_probs, 0.0, 32.0, pae_logits.shape[-1])
    has_clash = compute_has_clash(x, atom_asym, np.asarray(is_polymer, dtype=bool)[a2t])
    disorder = compute_disorder(atom_array, x)
    ranking = compute_ranking_score(
        pae_logits, has_frame, asym, has_clash=has_clash, disorder=disorder, is_ligand=is_ligand, pae_probs=pae_probs
    )
    complex_iplddt, complex_ipde = compute_interface_confidence(
        plddt_100, pde, contact_probs, x[np.asarray(token_rep_atom_idxs, dtype=np.int64)], asym, a2t, is_ligand
    )

    chain_ids_arr = np.asarray(atom_array.chain_id)
    labels = {int(a): str(chain_ids_arr[int(np.argmax(atom_asym == a))]) for a in np.unique(atom_asym)}
    named_ids = [labels[c] for c in ranking.chain_ids]
    chain_ptm_map = {c: float(v) for c, v in zip(named_ids, ranking.chain_ptm, strict=True)}
    chain_pair_map: dict[str, dict[str, float]] = {}
    ligand_iptm_map: dict[str, float] = {}
    if ranking.chain_pair_iptm.size:
        chain_pair_map = {
            a: {b: float(ranking.chain_pair_iptm[i, j]) for j, b in enumerate(named_ids) if j != i}
            for i, a in enumerate(named_ids)
        }
        ligand_iptm_map = {
            labels[a]: v
            for a, v in compute_ligand_iptm(ranking.chain_pair_iptm, ranking.chain_ids, ranking.chain_is_ligand).items()
        }

    return ConfidenceSummary(
        ranking.ranking_score,
        ranking.ptm,
        ranking.iptm,
        float(plddt_100.mean()),
        gpde,
        has_clash,
        disorder,
        complex_iplddt,
        complex_ipde,
        chain_ptm_map,
        chain_pair_map,
        ligand_iptm_map,
        plddt_01,
        pae,
        pde,
    )


def rank_samples(summaries: list[ConfidenceSummary]) -> np.ndarray:
    """Sample indices sorted by decreasing ``ranking_score`` (stable on ties)."""
    scores = np.array(
        [-s.ranking_score if np.isfinite(s.ranking_score) else float("inf") for s in summaries], np.float64
    )
    return np.argsort(scores, kind="stable").astype(np.int64)
