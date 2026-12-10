from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from jaxtyping import Bool, Float, Int

from mufold.models.esmfold2.data.constants import MOL_TYPE_NONPOLYMER
from mufold.models.esmfold2.model.heads import PAE_RANGE, PLDDT_RANGE, bin_centers

__all__ = [
    "EPS_EXPERIMENTAL",
    "EPS_RELEASE",
    "ConfidenceSummary",
    "categorical_mean",
    "has_af3_clash",
    "rank_samples",
    "summarize_confidence",
]

# Released and experimental checkpoints use different epsilon values.
EPS_RELEASE = 1e-6
EPS_EXPERIMENTAL = 1e-5
# A token is at an interface when its representative atom is within this of another chain's (ipLDDT weight 1).
CONTACT_DISTANCE = 8.0
LIGAND_IPLDDT_WEIGHT = 2.0
# Polymer-polymer atom pairs closer than this count towards the AF3 clash flag.
AF3_CLASH_THRESHOLD = 1.1


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, np.float32)
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def categorical_mean(logits: np.ndarray, start: float, end: float) -> np.ndarray:
    return _softmax(logits) @ bin_centers(logits.shape[-1], start, end)


def _tm_expected(pae_logits: np.ndarray, token_mask: np.ndarray) -> np.ndarray:
    n_bins = pae_logits.shape[-1]
    bin_width = np.float32(PAE_RANGE[1] / n_bins)
    centers = (np.arange(n_bins, dtype=np.float32) + np.float32(0.5)) * bin_width
    n_res = np.float32(token_mask.astype(np.float32).sum())
    d0 = np.float32(1.24) * np.power(max(n_res, np.float32(19)) - np.float32(15), np.float32(1 / 3)) - np.float32(1.8)
    per_bin = np.float32(1) / (np.float32(1) + (centers / d0) ** 2)
    return (_softmax(pae_logits) * per_bin).sum(axis=-1)


def _ptm_iptm(
    tm_expected: np.ndarray, token_mask: np.ndarray, asym_id: np.ndarray, eps: float
) -> tuple[float, float, np.ndarray]:
    eps32 = np.float32(eps)
    mask = token_mask.astype(np.float32)
    tm_f32 = np.asarray(tm_expected, np.float32)
    row_sum = tm_f32 @ mask
    mask_sum = np.float32(mask.sum())
    ptm_per_row = (row_sum * mask) / (mask * mask_sum + eps32)

    present_chains = np.unique(asym_id)
    n_chains = int(present_chains.size)
    table = np.zeros((n_chains, n_chains), np.float32)
    if n_chains == 0:
        return 0.0, 0.0, table
    if n_chains == 1:
        if mask_sum > 0:
            mean_over_c0 = row_sum / (mask_sum + eps32)
            table[0, 0] = max(mean_over_c0[token_mask].max(), np.float32(0))
        return float(ptm_per_row.max()), 0.0, table

    same_chain_sum = np.zeros_like(row_sum)
    same_chain_count = np.zeros_like(row_sum)
    for i1, c1 in enumerate(present_chains):
        c1_mask = asym_id == c1
        columns = c1_mask.astype(np.float32) * mask
        col_sum = np.float32(columns.sum())
        if col_sum == 0:
            continue
        tm_over_c1 = tm_f32 @ columns
        same_chain_sum = np.where(c1_mask, tm_over_c1, same_chain_sum)
        same_chain_count = np.where(c1_mask, col_sum, same_chain_count)
        mean_over_c1 = tm_over_c1 / (col_sum + eps32)
        for i2, c2 in enumerate(present_chains):
            rows = (asym_id == c2) & token_mask
            if rows.any():
                table[i1, i2] = max(mean_over_c1[rows].max(), np.float32(0))
    iptm_per_row = ((row_sum - same_chain_sum) * mask) / ((mask_sum - same_chain_count) * mask + eps32)
    return float(ptm_per_row.max()), float(iptm_per_row.max()), table


def has_af3_clash(
    coords: Float[np.ndarray, "atoms 3"],
    chain_id: Int[np.ndarray, " atoms"],
    is_ligand: Bool[np.ndarray, " atoms"],
    threshold: float = AF3_CLASH_THRESHOLD,
) -> bool:
    """AF3's clash flag over the given atoms: two chains with >100 or >50% clashing polymer atoms."""
    from scipy.spatial import KDTree

    coords = np.asarray(coords, np.float32)
    polymer = ~np.asarray(is_ligand, bool)
    chains = np.unique(chain_id[polymer])
    if chains.size < 2:
        return False
    chain_coords = [coords[(chain_id == c) & polymer] for c in chains]
    # Strict `< threshold` matches the original pairwise norm comparison.
    strict_r = float(np.nextafter(np.float32(threshold), np.float32(0.0)))
    trees = [KDTree(c) for c in chain_coords]
    for i in range(len(chain_coords)):
        first = chain_coords[i]
        for j in range(i + 1, len(chain_coords)):
            second = chain_coords[j]
            total = int(trees[i].count_neighbors(trees[j], strict_r))
            if total > 100 or total / min(len(first), len(second)) > 0.5:
                return True
    return False


def _token_plddt(
    plddt_per_atom: np.ndarray, atom_to_token: np.ndarray, atom_mask: np.ndarray, n_tokens: int
) -> np.ndarray:
    """Per-token pLDDT: the mean over the token's real atoms (zero for a token with none)."""
    total = np.bincount(atom_to_token, weights=plddt_per_atom * atom_mask, minlength=n_tokens).astype(np.float32)
    count = np.bincount(atom_to_token, weights=atom_mask, minlength=n_tokens).astype(np.float32)
    return total / np.maximum(count, np.float32(1e-6))


def _iplddt_token_weights(rep_xyz: np.ndarray, asym_id: np.ndarray, is_ligand: np.ndarray) -> np.ndarray:
    """ipLDDT weight per token from its representative atom ``rep_xyz``: 2 for a ligand, else the contact flag."""
    if asym_id.size == 0 or bool(np.all(asym_id == asym_id[0])):
        return np.where(is_ligand.astype(bool), np.float32(LIGAND_IPLDDT_WEIGHT), np.float32(0.0))
    sq_distances = np.square(rep_xyz[:, None, :] - rep_xyz[None, :, :]).sum(axis=-1)
    inter_chain = (asym_id[:, None] != asym_id[None, :]).astype(np.float32)
    near_contact = (sq_distances < np.float32(CONTACT_DISTANCE * CONTACT_DISTANCE)).astype(np.float32)
    interface = (near_contact * inter_chain * (1.0 - is_ligand)[:, None]).max(axis=-1)
    return np.where(is_ligand.astype(bool), np.float32(LIGAND_IPLDDT_WEIGHT), interface)


@dataclass(frozen=True, slots=True)
class ConfidenceSummary:
    plddt: np.ndarray
    plddt_per_atom: np.ndarray
    plddt_ca: np.ndarray
    complex_plddt: float
    complex_iplddt: float
    pae: np.ndarray
    pde: np.ndarray | None
    ptm: float
    iptm: float
    pair_chains_iptm: np.ndarray
    has_clash: bool
    ranking_score: float

    def to_json(self) -> dict[str, Any]:
        """Plain Python values in the field order (arrays as nested lists)."""
        values = {field.name: getattr(self, field.name) for field in fields(self)}
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in values.items()}


def summarize_confidence(
    *,
    plddt_logits: Float[np.ndarray, "atoms plddt_bins"] | None = None,
    pae_logits: Float[np.ndarray, "n n pae_bins"] | None = None,
    x_pred: Float[np.ndarray, "atoms 3"],
    distogram_atom_idx: Int[np.ndarray, " n"],
    token_attention_mask: np.ndarray,
    atom_to_token: Int[np.ndarray, " atoms"],
    atom_attention_mask: np.ndarray,
    asym_id: Int[np.ndarray, " n"],
    mol_type: Int[np.ndarray, " n"],
    pde_logits: Float[np.ndarray, "n n pde_bins"] | None = None,
    plddt_per_atom: Float[np.ndarray, " atoms"] | None = None,
    pae: Float[np.ndarray, "n n"] | None = None,
    pde: Float[np.ndarray, "n n"] | None = None,
    tm_expected: Float[np.ndarray, "n n"] | None = None,
    eps: float = EPS_RELEASE,
) -> ConfidenceSummary:
    """Accepts either logits or precomputed expectations. The experimental head omits PDE."""
    eps32 = np.float32(eps)
    x_pred = np.asarray(x_pred, np.float32)
    rep_idx = np.asarray(distogram_atom_idx).astype(np.int64)
    atom_to_token = np.asarray(atom_to_token).astype(np.int64)
    token_mask = np.asarray(token_attention_mask).astype(bool)
    atom_mask = np.asarray(atom_attention_mask).astype(bool)
    asym_id = np.asarray(asym_id).astype(np.int64)
    n_tokens = len(token_mask)
    atom_mask_f = atom_mask.astype(np.float32)

    if plddt_per_atom is None:
        if plddt_logits is None:
            raise ValueError("summarize_confidence requires plddt_logits or plddt_per_atom")
        plddt_per_atom = categorical_mean(plddt_logits, *PLDDT_RANGE)
    else:
        plddt_per_atom = np.asarray(plddt_per_atom, np.float32)
    plddt = _token_plddt(plddt_per_atom, atom_to_token, atom_mask_f, n_tokens)
    complex_plddt = (plddt_per_atom * atom_mask_f).sum() / (atom_mask_f.sum() + eps32)

    is_ligand = (np.asarray(mol_type) == MOL_TYPE_NONPOLYMER).astype(np.float32)
    iplddt_weight = _iplddt_token_weights(x_pred[rep_idx], asym_id, is_ligand)
    atom_iplddt_weight = atom_mask_f * iplddt_weight[atom_to_token]
    complex_iplddt = (plddt_per_atom * atom_iplddt_weight).sum() / (atom_iplddt_weight.sum() + eps32)

    if tm_expected is None:
        if pae_logits is None:
            raise ValueError("summarize_confidence requires pae_logits or tm_expected")
        tm_expected = _tm_expected(pae_logits, token_mask)
    else:
        tm_expected = np.asarray(tm_expected, np.float32)
    ptm, iptm, pair_chains_iptm = _ptm_iptm(tm_expected, token_mask, asym_id, eps)

    ligand_atom = is_ligand[atom_to_token].astype(bool)
    has_clash = has_af3_clash(x_pred[atom_mask], asym_id[atom_to_token][atom_mask], ligand_atom[atom_mask])
    ranking = np.float32(0.8) * np.float32(iptm) + np.float32(0.2) * np.float32(ptm) - np.float32(100 * has_clash)

    if pae is None:
        if pae_logits is None:
            raise ValueError("summarize_confidence requires pae_logits or pae")
        pae_arr = categorical_mean(pae_logits, *PAE_RANGE)
    else:
        pae_arr = np.asarray(pae, np.float32)
    if pde is not None:
        pde_arr: np.ndarray | None = np.asarray(pde, np.float32)
    elif pde_logits is not None:
        pde_arr = categorical_mean(pde_logits, *PAE_RANGE)
    else:
        pde_arr = None

    return ConfidenceSummary(
        plddt=plddt,
        plddt_per_atom=plddt_per_atom,
        plddt_ca=plddt_per_atom[rep_idx],
        complex_plddt=float(complex_plddt),
        complex_iplddt=float(complex_iplddt),
        pae=pae_arr,
        pde=pde_arr,
        ptm=ptm,
        iptm=iptm,
        pair_chains_iptm=pair_chains_iptm,
        has_clash=has_clash,
        ranking_score=float(ranking),
    )


def rank_samples(summaries: list[ConfidenceSummary]) -> np.ndarray:
    """Sample indices from best to worst ``ranking_score``; ties keep sample order."""
    scores = np.array([s.ranking_score for s in summaries])
    return np.argsort(-scores, kind="stable")
