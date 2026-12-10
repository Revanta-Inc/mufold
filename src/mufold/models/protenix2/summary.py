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
    "chain_pair_pae",
    "contact_probabilities",
    "has_af3_clash",
    "logits_to_score",
    "rank_samples",
    "sample_ranks",
    "summarize_sample",
]


DISTOGRAM_BINS = BinSpec(2.3125, 21.6875, 64)
# Contact probabilities weight gPDE: the mass in bins whose centers lie below 8 A.
CONTACT_THRESHOLD = 8.0


def contact_probabilities(
    distogram_logits: np.ndarray, bins: BinSpec = DISTOGRAM_BINS, threshold: float = CONTACT_THRESHOLD
) -> np.ndarray:
    below = int((bins.centers() < threshold).sum())
    return softmax(distogram_logits)[..., :below].sum(axis=-1)


def chain_pair_pae(token_pair_pae: np.ndarray, asym_id: np.ndarray, has_frame: np.ndarray) -> dict[str, np.ndarray]:
    """Rows and columns correspond to the first and second chain respectively. Only framed token pairs contribute."""
    n_chain = int(asym_id.max()) + 1
    framed = has_frame[:, None] & has_frame[None, :]
    mean = np.full((n_chain, n_chain), np.nan, np.float32)
    least = np.full((n_chain, n_chain), np.nan, np.float32)
    for a in range(n_chain):
        rows = asym_id == a
        for b in range(n_chain):
            cols = asym_id == b
            valid = np.flatnonzero(framed[rows][:, cols])
            if not valid.any():
                continue
            values = token_pair_pae[rows][:, cols].reshape(-1)[valid]
            least[a, b] = values.min()
            # Unit contact weights make this a float64 mean with a 1e-8 denominator offset.
            mean[a, b] = np.float32(values.astype(np.float64).mean() / (1.0 + 1e-8))
    return {"chain_pair_pae_mean": mean, "chain_pair_pae_min": least}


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
    chain_pair_pae_mean: np.ndarray
    chain_pair_pae_min: np.ndarray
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
    raw_asym_id = np.asarray(asym_id)
    asym_id = contiguous_chain_ids(raw_asym_id)
    has_frame = np.asarray(has_frame).astype(bool)
    atom_to_token_idx = np.asarray(atom_to_token_idx).astype(np.int64)
    is_ligand = np.asarray(is_ligand).astype(np.int64)
    contact = np.asarray(contact_probs, np.float32)

    token_is_ligand = np.zeros(len(asym_id), np.int64)
    np.add.at(token_is_ligand, atom_to_token_idx, is_ligand)
    token_is_ligand = token_is_ligand > 0

    if reduced is not None:
        atom_plddt, token_pair_pde, token_pair_pae, pae_source = reduced
    else:
        if plddt_logits is None or pde_logits is None or pae_logits is None:
            raise ValueError("summarize_sample requires plddt_logits, pde_logits, and pae_logits when reduced is None")
        atom_plddt = logits_to_score(plddt_logits, PLDDT_BINS)
        token_pair_pde = logits_to_score(pde_logits, PDE_BINS)
        pae_source = softmax(pae_logits)
        token_pair_pae = pae_source @ PAE_BINS.centers()

    ptm = compute_ptm(pae_source, has_frame)
    iptm = compute_iptm(pae_source, has_frame, raw_asym_id)
    has_clash = has_af3_clash(coords, raw_asym_id, atom_to_token_idx, is_ligand)
    disorder = np.float32(0.0)
    ranking = (
        np.float32(0.8) * np.float32(iptm)
        + np.float32(0.2) * np.float32(ptm)
        + np.float32(0.5) * disorder
        - np.float32(100 * int(has_clash))
    )

    return SummaryConfidence(
        plddt=float(atom_plddt.astype(np.float64).mean()),
        gpde=float((token_pair_pde * contact).sum() / contact.sum()),
        ptm=float(ptm),
        iptm=float(iptm),
        **chain_gpde_tables(token_pair_pde, contact, asym_id),
        **chain_ptm_tables(pae_source, has_frame, asym_id, token_is_ligand),
        **chain_plddt_tables(atom_plddt, asym_id, atom_to_token_idx),
        **chain_pair_pae(token_pair_pae, asym_id, has_frame),
        has_clash=has_clash,
        disorder=float(disorder),
        ranking_score=float(ranking),
        num_recycles=int(num_recycles),
        plddt_per_atom=atom_plddt,
        pae=token_pair_pae,
        pde=token_pair_pde,
    )


def rank_samples(summaries: list[SummaryConfidence]) -> np.ndarray:
    """Sample indices from best to worst ranking score."""
    scores = np.array([s.ranking_score for s in summaries], np.float32)
    return np.argsort(-scores, kind="stable")


def sample_ranks(summaries: list[SummaryConfidence]) -> np.ndarray:
    return np.argsort(rank_samples(summaries), kind="stable")
