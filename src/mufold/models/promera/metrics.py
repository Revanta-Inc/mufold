from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit, softmax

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


def rank_samples(summaries: "list[Summary] | tuple[Summary, ...]") -> np.ndarray:
    """Sample indices, best first; ties keep sample order."""
    return np.argsort(-np.asarray([s.ranking_score for s in summaries], np.float64), kind="stable")


def tm_function(d: np.ndarray, n_res: int) -> np.ndarray:
    d0 = 1.24 * (max(n_res, 19) - 15) ** (1 / 3) - 1.8
    return 1 / (1 + (d / d0) ** 2)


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


def summarize_sample(
    pae: np.ndarray,
    plddt: np.ndarray,
    pae_logits: np.ndarray | None,
    contact_logits: np.ndarray,
    pred_dist: np.ndarray,
    asym_id: np.ndarray,
    frame_mask: np.ndarray,
    msa_depth: dict[str, int] | None = None,
    *,
    ptm_arr: np.ndarray | None = None,
    pair_ptm_arr: np.ndarray | None = None,
) -> Summary:
    pae_value = np.arange(0.25, 32, 0.5)
    asym_id = np.asarray(asym_id)
    frame_mask = np.asarray(frame_mask, dtype=bool)
    n_res = len(asym_id)
    if ptm_arr is None:
        if pae_logits is None:
            raise ValueError("summarize_sample requires pae_logits or ptm_arr")
        ptm_arr = (softmax(pae_logits, axis=-1) * tm_function(pae_value, n_res)).sum(-1)
    unique_ids = np.unique(asym_id)
    diff_chain = asym_id[:, None] != asym_id[None, :]
    iptm = None
    if len(unique_ids) > 1:
        iptm_vec = (ptm_arr * diff_chain).sum(-1) / diff_chain.sum(-1)
        iptm = float(iptm_vec[frame_mask].max())
    chain_ptm: dict[str, float] = {}
    chain_pair_iptm: dict[ChainPair, float] = {}
    for i1 in unique_ids:
        for i2 in unique_ids:
            if i1 > i2:
                continue
            sel = (asym_id == i1) | (asym_id == i2)
            sel_frames = frame_mask[sel]
            if not sel_frames.any():
                continue
            sz = int(sel.sum())
            if pair_ptm_arr is not None:
                sub_ptm = pair_ptm_arr[sel][:, sel]
            else:
                if pae_logits is None:
                    raise ValueError("summarize_sample requires pae_logits or pair_ptm_arr")
                sub = pae_logits[sel][:, sel]
                sub_ptm = (softmax(sub, axis=-1) * tm_function(pae_value, sz)).sum(-1)
            if i1 == i2:
                chain_ptm[str(i1)] = float(sub_ptm.mean(-1)[sel_frames].max())
            else:
                dc = diff_chain[sel][:, sel]
                chain_pair_iptm[(str(i1), str(i2))] = float(((sub_ptm * dc).sum(-1) / dc.sum(-1))[sel_frames].max())
    return Summary(
        plddt=float(plddt.mean()),
        ptm=float(ptm_arr.mean(-1)[frame_mask].max()),
        iptm=iptm,
        chain_plddt={str(i): float(plddt[asym_id == i].mean()) for i in unique_ids},
        chain_ptm=chain_ptm,
        chain_pair_iptm=chain_pair_iptm,
        chain_pair_ipsae=compute_ipsae(pae, asym_id, frame_mask) if len(unique_ids) > 1 else {},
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
