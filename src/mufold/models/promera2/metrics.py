from dataclasses import dataclass, field

import numpy as np

from mufold.models.promera.metrics import ChainPair, pae_scores

__all__ = ["Summary", "summarize_sample"]


@dataclass(frozen=True, slots=True)
class Summary:
    """Promera's sample summary without the scores of its pLDDT and contact heads."""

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
    msa_depth: dict[str, int],
    *,
    ptm_arr: np.ndarray,
    pair_ptm_arr: np.ndarray,
) -> Summary:
    scores = pae_scores(pae, asym_id, frame_mask, ptm_arr=ptm_arr, pair_ptm_arr=pair_ptm_arr)
    return Summary(**scores, msa_depth=dict(msa_depth))
