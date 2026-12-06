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


def test_device_reduced_pae_tm_matches_host(monkeypatch):
    import jax.numpy as jnp

    from mufold.nn.alphafold3 import confidence as af3_conf

    monkeypatch.setattr(af3_conf, "_on_gpu", lambda _: True)
    rng = np.random.default_rng(11)
    chains = np.array(["A"] * 12 + ["B"] * 9 + ["L"] * 3)
    framed = np.array([True] * 21 + [False] * 3)
    n = len(chains)
    pae = rng.uniform(0, 30, (n, n))
    plddt = rng.uniform(0, 1, n)
    pae_logits = rng.normal(size=(1, n, n, 64)).astype(np.float32)
    contact_logits = rng.normal(size=(n, n))
    pred_dist = rng.uniform(2, 20, (n, n))

    tm_tables = af3_conf.reduce_pae_tm_on_device(jnp.asarray(pae_logits), chains)
    assert tm_tables is not None
    got = summarize_sample(pae, plddt, None, contact_logits, pred_dist, chains, framed, tm_tables=tm_tables[0])
    want = summarize_sample(pae, plddt, pae_logits[0], contact_logits, pred_dist, chains, framed)
    np.testing.assert_allclose(got.ptm, want.ptm, rtol=1e-5, atol=1e-5)
    assert got.iptm is not None
    assert want.iptm is not None
    np.testing.assert_allclose(got.iptm, want.iptm, rtol=1e-5, atol=1e-5)
    for key in want.chain_ptm:
        np.testing.assert_allclose(got.chain_ptm[key], want.chain_ptm[key], rtol=1e-5, atol=1e-5)
    for key in want.chain_pair_iptm:
        np.testing.assert_allclose(got.chain_pair_iptm[key], want.chain_pair_iptm[key], rtol=1e-5, atol=1e-5)
