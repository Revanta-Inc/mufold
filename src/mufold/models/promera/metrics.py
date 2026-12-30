from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
from scipy.special import expit

from mufold.nn.alphafold3.confidence import compute_iptm, compute_ptm

__all__ = ["ContactStats", "Summary", "compute_contact_stats", "compute_ipsae", "rank_samples", "summarize_sample"]

type ChainPair = tuple[str, str]


@dataclass(frozen=True, slots=True)
class ContactStats:
    """One chain pair's predicted contacts (``iCS``): CA-distance < 8 A."""

    n_pred_contacts: int
    avg_contact_prob: float


@dataclass(frozen=True, slots=True)
class Summary:
    plddt: float
    ptm: float
    iptm: float | None
    chain_plddt: dict[str, float]
    chain_ptm: dict[str, float]
    chain_pair_iptm: dict[ChainPair, float]
    chain_pair_ipsae: dict[ChainPair, float]
    contacts: dict[ChainPair, ContactStats]
    msa_depth: dict[str, int] = field(default_factory=dict)

    @property
    def ranking_score(self) -> float:
        return self.ptm if self.iptm is None else 0.8 * self.iptm + 0.2 * self.ptm

    def to_json(self) -> dict:
        return {
            "plddt": self.plddt,
            "ptm": self.ptm,
            "iptm": self.iptm,
            "ranking_score": self.ranking_score,
            "chain_plddt": self.chain_plddt,
            "chain_ptm": self.chain_ptm,
            "msa_depth": self.msa_depth,
            "chain_pair_iptm": {f"{a}:{b}": value for (a, b), value in self.chain_pair_iptm.items()},
            "chain_pair_ipsae": {f"{a}:{b}": value for (a, b), value in self.chain_pair_ipsae.items()},
            "contacts": {
                f"{a}:{b}": {"n_pred_contacts": value.n_pred_contacts, "avg_contact_prob": value.avg_contact_prob}
                for (a, b), value in self.contacts.items()
            },
        }


def rank_samples(summaries: Iterable[Any]) -> np.ndarray:
    """Sample indices by `ranking_score`, best first; ties keep sample order."""
    return np.argsort(-np.asarray([s.ranking_score for s in summaries], np.float64), kind="stable")


def _ipsae_d0(n: float) -> float:
    n = float(max(n, 0))
    d0 = 1.24 * (n - 15) ** (1 / 3) - 1.8 if n > 27 else 1.0
    return max(1.0, d0)


def compute_ipsae(
    pae: np.ndarray, asym_id: np.ndarray, frame_mask: np.ndarray, pae_cutoff: float = 10.0
) -> dict[ChainPair, float]:
    pae = np.asarray(pae, dtype=float)
    frame_mask = np.asarray(frame_mask, dtype=bool)[: pae.shape[0]]
    asym_id = np.asarray(asym_id)[: pae.shape[0]]
    unique_ids = np.unique(asym_id)
    if len(unique_ids) < 2:
        return {}
    directed = {}
    for id1 in unique_ids:
        for id2 in unique_ids:
            if id1 == id2 or not (frame_mask[asym_id == id1].any() or frame_mask[asym_id == id2].any()):
                continue
            best = 0.0
            for row in pae[np.ix_(asym_id == id1, asym_id == id2)]:
                valid = row < pae_cutoff
                if not valid.any():
                    continue
                d0 = _ipsae_d0(int(valid.sum()))
                best = max(best, float((1.0 / (1.0 + (row[valid] / d0) ** 2)).mean()))
            directed[(id1, id2)] = best
    return {
        (str(a), str(b)): max(directed.get((a, b), 0.0), directed.get((b, a), 0.0))
        for a in unique_ids
        for b in unique_ids
        if a < b and ((a, b) in directed or (b, a) in directed)
    }


def pae_scores(
    pae: np.ndarray, asym_id: np.ndarray, frame_mask: np.ndarray, *, ptm_arr: np.ndarray, pair_ptm_arr: np.ndarray
) -> dict[str, Any]:
    """The PAE-derived fields of a `Summary`."""
    asym_id = np.asarray(asym_id)
    frame_mask = np.asarray(frame_mask, dtype=bool)
    tm = (ptm_arr, pair_ptm_arr)
    chains = {str(i): asym_id == i for i in np.unique(asym_id)}
    pairs = {(a, b): chains[a] | chains[b] for a, b in combinations(chains, 2)}
    return {
        "ptm": compute_ptm(tm, frame_mask),
        "iptm": compute_iptm(tm, frame_mask, asym_id) if pairs else None,
        "chain_ptm": {c: compute_ptm(tm, frame_mask, sel) for c, sel in chains.items() if frame_mask[sel].any()},
        "chain_pair_iptm": {
            pair: compute_iptm(tm, frame_mask, asym_id, sel) for pair, sel in pairs.items() if frame_mask[sel].any()
        },
        "chain_pair_ipsae": compute_ipsae(pae, asym_id, frame_mask),
    }


def summarize_sample(
    pae: np.ndarray,
    plddt: np.ndarray,
    contact_logits: np.ndarray,
    pred_dist: np.ndarray,
    asym_id: np.ndarray,
    frame_mask: np.ndarray,
    msa_depth: dict[str, int] | None = None,
    *,
    ptm_arr: np.ndarray,
    pair_ptm_arr: np.ndarray,
) -> Summary:
    asym_id = np.asarray(asym_id)
    return Summary(
        **pae_scores(pae, asym_id, frame_mask, ptm_arr=ptm_arr, pair_ptm_arr=pair_ptm_arr),
        plddt=float(plddt.mean()),
        chain_plddt={str(i): float(plddt[asym_id == i].mean()) for i in np.unique(asym_id)},
        contacts=compute_contact_stats(contact_logits, pred_dist, asym_id),
        msa_depth=dict(msa_depth or {}),
    )


def compute_contact_stats(
    contact_logits: np.ndarray, pred_dist: np.ndarray, asym_id: np.ndarray
) -> dict[ChainPair, ContactStats]:
    asym_id = np.asarray(asym_id)
    stats = {}
    ids = np.unique(asym_id).tolist()
    for ci in ids:
        for cj in ids:
            if ci >= cj:
                continue
            pair = (asym_id == ci)[:, None] & (asym_id == cj)[None, :]
            contact = (pred_dist < 8.0) & pair
            n = int(contact.sum())
            if n == 0:
                continue
            stats[(str(ci), str(cj))] = ContactStats(n, float(expit(contact_logits[contact]).mean()))
    return stats
