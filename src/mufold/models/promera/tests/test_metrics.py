import numpy as np

from mufold.models.promera.metrics import summarize_sample


def sample(chains, framed, *, seed=0):
    rng = np.random.default_rng(seed)
    n = len(chains)
    return summarize_sample(
        pae=rng.uniform(0, 30, (n, n)),
        plddt=rng.uniform(0, 1, n),
        pae_logits=rng.normal(size=(n, n, 64)),
        contact_logits=rng.normal(size=(n, n)),
        pred_dist=rng.uniform(2, 20, (n, n)),
        asym_id=np.array(chains),
        frame_mask=np.array(framed),
        msa_depth={"A": 3},
    )


def test_chain_pairs_are_tuples_of_ids_and_skip_pairs_without_a_frame():
    summary = sample(["A"] * 4 + ["B"] * 3 + ["L"] * 2 + ["M"] * 2, [True] * 7 + [False] * 4)
    assert summary.iptm is not None
    pairs = {("A", "B"), ("A", "L"), ("A", "M"), ("B", "L"), ("B", "M")}
    assert set(summary.chain_pair_iptm) == pairs == set(summary.chain_pair_ipsae)
    assert set(summary.chain_ptm) == {"A", "B"}
    assert set(summary.chain_plddt) == {"A", "B", "L", "M"}
    assert all(isinstance(k, tuple) and k[0] < k[1] for k in summary.contacts)
    assert summary.msa_depth == {"A": 3}


def test_a_single_chain_has_no_interface_scores():
    summary = sample(["A"] * 6, [True] * 6)
    assert summary.iptm is None
    assert not summary.chain_pair_iptm
    assert not summary.chain_pair_ipsae
    assert summary.ranking_score == summary.ptm
