import jax.numpy as jnp
import numpy as np
from scipy.special import softmax

from mufold.models.promera.metrics import summarize_sample
from mufold.nn.alphafold3.confidence import compute_iptm, compute_ptm, contiguous_chain_ids, pae_tm_matrices


def sample(chains, framed, *, pad=4):
    rng = np.random.default_rng(0)
    n, asym_id = len(chains), np.array(chains)
    probs = softmax(np.pad(rng.normal(size=(n, n, 64)), ((0, pad), (0, pad), (0, 0))), axis=-1)
    ptm_arr, pair_ptm_arr = pae_tm_matrices(
        jnp.asarray(probs, jnp.float32),
        jnp.asarray(np.pad(contiguous_chain_ids(asym_id), (0, pad))),
        jnp.arange(n + pad) < n,
    )
    summary = summarize_sample(
        pae=rng.uniform(0, 30, (n, n)),
        plddt=rng.uniform(0, 1, n),
        contact_logits=rng.normal(size=(n, n)),
        pred_dist=rng.uniform(2, 20, (n, n)),
        asym_id=asym_id,
        frame_mask=np.array(framed),
        msa_depth={"A": 3},
        ptm_arr=np.asarray(ptm_arr[:n, :n]),
        pair_ptm_arr=np.asarray(pair_ptm_arr[:n, :n]),
    )
    return summary, probs[:n, :n]


def test_scores_match_the_probabilities_and_skip_chains_without_a_frame():
    chains = np.array(["A"] * 23 + ["B"] * 9 + ["L"] * 2 + ["M"] * 2)
    framed = np.arange(36) < 32
    summary, probs = sample(chains, framed)
    pairs = [("A", "B"), ("A", "L"), ("A", "M"), ("B", "L"), ("B", "M")]
    want = {(a, b): compute_iptm(probs, framed, chains, (chains == a) | (chains == b)) for a, b in pairs}
    np.testing.assert_allclose(summary.ptm, compute_ptm(probs, framed), rtol=1e-5)
    np.testing.assert_allclose(summary.iptm, compute_iptm(probs, framed, chains), rtol=1e-5)
    assert summary.chain_ptm.keys() == {"A", "B"}
    for chain, value in summary.chain_ptm.items():
        np.testing.assert_allclose(value, compute_ptm(probs, framed, chains == chain), rtol=1e-5)
    assert summary.chain_pair_iptm.keys() == want.keys() == summary.chain_pair_ipsae.keys()
    for pair, value in summary.chain_pair_iptm.items():
        np.testing.assert_allclose(value, want[pair], rtol=1e-5)
    assert summary.chain_plddt.keys() == {"A", "B", "L", "M"}
    assert all(isinstance(k, tuple) and k[0] < k[1] for k in summary.contacts)
    assert summary.msa_depth == {"A": 3}


def test_a_single_chain_has_no_interface_scores():
    summary, _ = sample(["A"] * 6, [True] * 6)
    assert summary.iptm is None
    assert not summary.chain_pair_iptm
    assert not summary.chain_pair_ipsae
    assert summary.ranking_score == summary.ptm


def test_a_job_without_frames_scores_zero():
    summary, _ = sample(["L"] * 3 + ["M"] * 2, [False] * 5)
    assert summary.ptm == summary.iptm == summary.ranking_score == 0
    assert not summary.chain_ptm
    assert not summary.chain_pair_iptm
