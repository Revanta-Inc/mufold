from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from mufold.nn.alphafold3.confidence import (
    AF3_CLASH_THRESHOLD,
    PAE_BINS,
    PDE_BINS,
    PLDDT_BINS,
    BinSpec,
    chain_gpde_tables,
    chain_plddt_tables,
    chain_ptm_tables,
    compute_iptm,
    compute_ptm,
    contiguous_chain_ids,
    has_af3_clash,
    logits_to_score,
    softmax,
)

__all__ = [
    "AF3_CLASH_THRESHOLD",
    "CONTACT_THRESHOLD",
    "DISTOGRAM_BINS",
    "PAE_BINS",
    "PDE_BINS",
    "PLDDT_BINS",
    "BinSpec",
    "SummaryConfidence",
    "contact_probabilities",
    "has_af3_clash",
    "logits_to_score",
    "rank_samples",
    "summarize_sample",
]


DISTOGRAM_BINS = BinSpec(2.25, 25.75, 96)
# Contact probabilities weight gPDE: the mass below the native 8 A bin boundary.
CONTACT_THRESHOLD = 8.0


def contact_probabilities(distogram_logits: np.ndarray, bins: BinSpec = DISTOGRAM_BINS) -> np.ndarray:
    breaks = np.linspace(bins.min_bin, bins.max_bin, bins.no_bins - 1, dtype=np.float32)
    tops = np.concatenate([breaks, np.array([np.inf], np.float32)])
    return softmax(distogram_logits)[..., tops <= CONTACT_THRESHOLD].sum(axis=-1)


@dataclass(frozen=True, slots=True)
class SummaryConfidence:
    plddt: float
    gpde: float
    ptm: float
    iptm: float
    chain_gpde: np.ndarray
    chain_pair_gpde: np.ndarray
    chain_ptm: np.ndarray
    chain_iptm: np.ndarray
    chain_pair_iptm: np.ndarray
    chain_pair_iptm_global: np.ndarray
    chain_plddt: np.ndarray
    chain_pair_plddt: np.ndarray
    has_clash: bool
    disorder: float
    ranking_score: float
    num_recycles: int
    plddt_per_atom: np.ndarray = field(repr=False)  # 0-1
    pae: np.ndarray = field(repr=False)  # Angstroms
    pde: np.ndarray = field(repr=False)  # Angstroms

    def to_json(self) -> dict[str, Any]:
        values = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in {"plddt_per_atom", "pae", "pde"}}
        values["plddt"] = float(self.plddt * 100.0)
        return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in values.items()}


def summarize_sample(
    *,
    plddt_logits: np.ndarray | None = None,
    pae_logits: np.ndarray | None = None,
    pde_logits: np.ndarray | None = None,
    contact_probs: np.ndarray,
    coords: np.ndarray,
    asym_id: np.ndarray,
    has_frame: np.ndarray,
    atom_to_token_idx: np.ndarray,
    is_ligand: np.ndarray,
    num_recycles: int,
    reduced: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | tuple[np.ndarray, np.ndarray]] | None = None,
) -> SummaryConfidence:
    asym_id = contiguous_chain_ids(np.asarray(asym_id))
    has_frame = np.asarray(has_frame).astype(bool)
    atom_to_token_idx = np.asarray(atom_to_token_idx)
    is_ligand = np.asarray(is_ligand).astype(np.int64)
    contact = np.asarray(contact_probs, np.float32)

    token_is_ligand = np.zeros(len(asym_id), np.int64)
    np.add.at(token_is_ligand, atom_to_token_idx, is_ligand)
    token_is_ligand = token_is_ligand > 0

    if reduced is not None:
        atom_plddt, token_pair_pde, pae_mat, pae_source = reduced
    else:
        if plddt_logits is None or pde_logits is None or pae_logits is None:
            raise ValueError("summarize_sample requires plddt_logits, pde_logits, and pae_logits when reduced is None")
        atom_plddt = logits_to_score(plddt_logits, PLDDT_BINS)
        token_pair_pde = logits_to_score(pde_logits, PDE_BINS)
        pae_source = softmax(pae_logits)
        pae_mat = pae_source @ PAE_BINS.centers()

    ptm = compute_ptm(pae_source, has_frame)
    iptm = compute_iptm(pae_source, has_frame, asym_id)
    has_clash = has_af3_clash(coords, asym_id, atom_to_token_idx, is_ligand)
    disorder = 0.0
    ranking = np.float32(0.8) * np.float32(iptm) + np.float32(0.2) * np.float32(ptm)
    ranking += np.float32(0.5 * disorder) - np.float32(100 * has_clash)

    return SummaryConfidence(
        plddt=float(atom_plddt.mean()),
        gpde=float((token_pair_pde * contact).sum() / contact.sum()),
        ptm=ptm,
        iptm=iptm,
        **chain_gpde_tables(token_pair_pde, contact, asym_id),
        **chain_ptm_tables(pae_source, has_frame, asym_id, token_is_ligand),
        **chain_plddt_tables(atom_plddt, asym_id, atom_to_token_idx),
        has_clash=has_clash,
        disorder=disorder,
        ranking_score=float(ranking),
        num_recycles=num_recycles,
        plddt_per_atom=atom_plddt,
        pae=pae_mat,
        pde=token_pair_pde,
    )


def rank_samples(summaries: list[SummaryConfidence]) -> np.ndarray:
    """Sample indices from best to worst ranking score."""
    scores = np.array([s.ranking_score for s in summaries])
    return np.argsort(-scores, kind="stable")
