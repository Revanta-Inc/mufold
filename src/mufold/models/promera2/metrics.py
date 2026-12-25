from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from mufold.models.promera.metrics import compute_ipsae, rank_samples
from mufold.nn.alphafold3.confidence import compute_iptm, compute_ptm

__all__ = ["Summary", "compute_ipsae", "rank_samples", "summarize_sample"]

type ChainPair = tuple[str, str]


@dataclass(frozen=True, slots=True)
class Summary:
    """PAE-based sample confidence summary (Promera-2 has no pLDDT or PDE head)."""

    ptm: float
    iptm: float | None
    chain_ptm: dict[str, float]
    chain_pair_iptm: dict[ChainPair, float]
    chain_pair_ipsae: dict[ChainPair, float]
    msa_depth: dict[str, int] = field(default_factory=dict)

    @property
    def ranking_score(self) -> float:
        return self.ptm if self.iptm is None else 0.8 * self.iptm + 0.2 * self.ptm

    def to_json(self) -> dict:
        return {
            "ptm": self.ptm,
            "iptm": self.iptm,
            "ranking_score": self.ranking_score,
            "chain_ptm": self.chain_ptm,
            "msa_depth": self.msa_depth,
            "chain_pair_iptm": {f"{a}:{b}": value for (a, b), value in self.chain_pair_iptm.items()},
            "chain_pair_ipsae": {f"{a}:{b}": value for (a, b), value in self.chain_pair_ipsae.items()},
        }


def summarize_sample(
    pae: np.ndarray,
    asym_id: np.ndarray,
    frame_mask: np.ndarray,
    msa_depth: dict[str, int] | None = None,
    *,
    ptm_arr: np.ndarray,
    pair_ptm_arr: np.ndarray,
) -> Summary:
    asym_id = np.asarray(asym_id)
    frame_mask = np.asarray(frame_mask, dtype=bool)
    tm = (ptm_arr, pair_ptm_arr)
    chains = {str(i): asym_id == i for i in np.unique(asym_id)}
    pairs = {(a, b): chains[a] | chains[b] for a, b in combinations(chains, 2)}
    return Summary(
        ptm=compute_ptm(tm, frame_mask),
        iptm=compute_iptm(tm, frame_mask, asym_id) if pairs else None,
        chain_ptm={chain: compute_ptm(tm, frame_mask, sel) for chain, sel in chains.items() if frame_mask[sel].any()},
        chain_pair_iptm={
            pair: compute_iptm(tm, frame_mask, asym_id, sel) for pair, sel in pairs.items() if frame_mask[sel].any()
        },
        chain_pair_ipsae=compute_ipsae(pae, asym_id, frame_mask),
        msa_depth=dict(msa_depth or {}),
    )
