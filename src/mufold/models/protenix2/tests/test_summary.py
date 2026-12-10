import numpy as np
import pytest

from mufold.models.protenix2.summary import (
    DISTOGRAM_BINS,
    PAE_BINS,
    PDE_BINS,
    PLDDT_BINS,
    SummaryConfidence,
    chain_pair_pae,
    contact_probabilities,
    has_af3_clash,
    logits_to_score,
    rank_samples,
    sample_ranks,
    summarize_sample,
)
from mufold.models.protenix2.tests._fixtures import load_fixture, needs

CASES = ["clash", "complex", "quirk", "termini"]
BINS = {"plddt": PLDDT_BINS, "pae": PAE_BINS, "pde": PDE_BINS, "distogram": DISTOGRAM_BINS}


def _summaries(fx: dict[str, np.ndarray]) -> list[SummaryConfidence]:
    contact = contact_probabilities(fx["in.distogram_logits"])
    return [
        summarize_sample(
            plddt_logits=fx["in.plddt_logits"][i],
            pae_logits=fx["in.pae_logits"][i],
            pde_logits=fx["in.pde_logits"][i],
            contact_probs=contact,
            coords=fx["in.coords"][i],
            asym_id=fx["in.asym_id"],
            has_frame=fx["in.has_frame"],
            atom_to_token_idx=fx["in.atom_to_token_idx"],
            is_ligand=fx["in.is_ligand"],
            num_recycles=int(fx["in.num_recycles"]),
        )
        for i in range(len(fx["in.coords"]))
    ]


@needs("summary")
@pytest.mark.parametrize("head", list(BINS))
def test_bin_centers_match_reference(head):
    np.testing.assert_allclose(BINS[head].centers(), load_fixture("summary", "complex")[f"out.bins.{head}"], atol=1e-7)


@needs("summary")
@pytest.mark.parametrize("case", CASES)
def test_contact_probabilities_match_reference(case):
    fx = load_fixture("summary", case)
    np.testing.assert_allclose(contact_probabilities(fx["in.distogram_logits"]), fx["out.contact_probs"], atol=1e-6)


def test_contact_counts_the_bins_whose_centers_are_below_8_angstrom():
    centers = DISTOGRAM_BINS.centers()
    assert centers[18] < 8.0 < centers[19]
    logits = np.full((2, 1, 64), -1e4, np.float32)
    logits[0, 0, 18] = logits[1, 0, 19] = 0.0
    np.testing.assert_allclose(contact_probabilities(logits)[:, 0], [1.0, 0.0])


@needs("summary")
@pytest.mark.parametrize("case", CASES)
def test_summary_matches_reference(case):
    fx = load_fixture("summary", case)
    for sample, summary in enumerate(_summaries(fx)):
        for key, value in summary.to_json().items():
            ref = fx[f"out.summary.{key}"][sample]
            ours = np.asarray(value)
            assert ours.shape == ref.shape, key
            if ref.dtype.kind in "biu":
                np.testing.assert_array_equal(ours, ref, err_msg=key)
            else:
                np.testing.assert_allclose(ours, ref, rtol=2e-6, atol=1e-6, err_msg=f"{key} (sample {sample})")


@needs("summary")
def test_summary_keys_are_in_reference_order():
    fx = load_fixture("summary", "complex")
    assert list(_summaries(fx)[0].to_json()) == fx["out.summary_keys"].tolist()


@needs("summary")
@pytest.mark.parametrize("case", CASES)
def test_ranks_match_reference(case):
    fx = load_fixture("summary", case)
    summaries = _summaries(fx)
    np.testing.assert_array_equal(sample_ranks(summaries), fx["out.rank"])
    np.testing.assert_array_equal(rank_samples(summaries), np.argsort(fx["out.rank"]))


def test_chain_pair_pae_index_zero_quirk_without_fixtures():
    pae = np.arange(16, dtype=np.float32).reshape(4, 4)
    asym = np.array([0, 0, 1, 1])
    first = chain_pair_pae(pae, asym, np.array([True, False, True, False]))
    assert np.isnan(first["chain_pair_pae_mean"]).all()
    assert np.isnan(first["chain_pair_pae_min"]).all()
    second = chain_pair_pae(pae, asym, np.array([False, True, False, True]))
    np.testing.assert_allclose(second["chain_pair_pae_min"], [[5, 7], [13, 15]])
    np.testing.assert_allclose(second["chain_pair_pae_mean"], [[5, 7], [13, 15]], rtol=1e-7)


def test_one_token_polymer_chain_counts_as_a_ligand():
    rng = np.random.default_rng(0)
    n_token = 7
    asym = np.array([0, 0, 0, 1, 1, 1, 2])
    summary = summarize_sample(
        plddt_logits=rng.normal(size=(n_token, 50)).astype(np.float32),
        pae_logits=rng.normal(size=(n_token, n_token, 64)).astype(np.float32),
        pde_logits=rng.normal(size=(n_token, n_token, 64)).astype(np.float32),
        contact_probs=np.full((n_token, n_token), 0.5, np.float32),
        coords=np.arange(n_token * 3, dtype=np.float32).reshape(n_token, 3) * 10,
        asym_id=asym,
        has_frame=np.ones(n_token, np.int64),
        atom_to_token_idx=np.arange(n_token),
        is_ligand=np.zeros(n_token, np.int64),
        num_recycles=1,
    )
    chain_iptm, table = summary.chain_iptm, summary.chain_pair_iptm_global
    assert len(set(chain_iptm.tolist())) == 3
    assert table[0, 1] == (chain_iptm[0] + chain_iptm[1]) * np.float32(0.5)
    assert table[0, 2] == table[2, 0] == table[1, 2] == chain_iptm[2]


def test_a_chain_of_mixed_ligand_and_polymer_atoms_is_an_error():
    coords = np.zeros((4, 3), np.float32)
    with pytest.raises(ValueError, match="mixes"):
        has_af3_clash(coords, np.array([0, 1]), np.array([0, 0, 1, 1]), np.array([0, 1, 0, 0]))


@needs("summary")
@pytest.mark.parametrize("case", CASES)
def test_full_data_scores_match_reference(case):
    fx = load_fixture("summary", case)
    for sample in range(len(fx["in.coords"])):
        for key, logits, bins in (
            ("atom_plddt", "plddt_logits", PLDDT_BINS),
            ("token_pair_pde", "pde_logits", PDE_BINS),
            ("token_pair_pae", "pae_logits", PAE_BINS),
        ):
            ours = logits_to_score(fx[f"in.{logits}"][sample], bins)
            np.testing.assert_allclose(ours, fx[f"out.full.{key}"][sample], rtol=1e-6, atol=1e-6, err_msg=key)


def test_summary_json_keeps_nan_and_plain_types():
    rng = np.random.default_rng(1)
    n_token = 3
    summary = summarize_sample(
        plddt_logits=rng.normal(size=(n_token, 50)).astype(np.float32),
        pae_logits=rng.normal(size=(n_token, n_token, 64)).astype(np.float32),
        pde_logits=rng.normal(size=(n_token, n_token, 64)).astype(np.float32),
        contact_probs=np.full((n_token, n_token), 0.5, np.float32),
        coords=np.arange(n_token * 3, dtype=np.float32).reshape(n_token, 3) * 10,
        asym_id=np.array([0, 0, 1]),
        has_frame=np.array([1, 1, 0]),
        atom_to_token_idx=np.arange(n_token),
        is_ligand=np.array([0, 0, 1]),
        num_recycles=10,
    )
    values = summary.to_json()
    assert 0.0 <= summary.plddt <= 1.0
    assert values["plddt"] == pytest.approx(summary.plddt * 100.0)
    assert isinstance(values["has_clash"], bool)
    assert isinstance(values["num_recycles"], int)
    assert isinstance(values["plddt"], float)
    assert isinstance(values["chain_pair_pae_mean"], list)
    assert np.isnan(values["chain_pair_pae_mean"][1][1])
    assert not np.isnan(values["chain_pair_pae_mean"][0][0])


def test_device_reduced_summary_matches_host(monkeypatch):
    import jax.numpy as jnp

    from mufold.nn.alphafold3 import confidence as af3_conf

    rng = np.random.default_rng(7)
    n_tok = 25
    asym_id = np.array([10] * 12 + [20] * 10 + [30] * 3)
    common = {
        "asym_id": asym_id,
        "has_frame": np.array([1] * 22 + [0] * 3),
        "atom_to_token_idx": np.arange(n_tok),
        "is_ligand": np.array([0] * 22 + [1] * 3),
        "num_recycles": 4,
    }
    inputs = {
        "distogram": jnp.asarray(rng.normal(size=(n_tok, n_tok, 64)).astype(np.float32)),
        "plddt": jnp.asarray(rng.normal(size=(2, n_tok, 50)).astype(np.float32)),
        "pae": jnp.asarray(rng.normal(size=(2, n_tok, n_tok, 64)).astype(np.float32)),
        "pde": jnp.asarray(rng.normal(size=(2, n_tok, n_tok, 64)).astype(np.float32)),
        "coords": jnp.asarray(rng.normal(size=(2, n_tok, 3)).astype(np.float32) * 10),
        "asym_id": asym_id,
        "contact_mask": DISTOGRAM_BINS.centers() < 8.0,
    }
    monkeypatch.setattr(af3_conf, "_on_gpu", lambda _: True)
    c_gpu, x_gpu, s_gpu = af3_conf.prepare_summary_inputs(**inputs)
    monkeypatch.setattr(af3_conf, "_on_gpu", lambda _: False)
    c_cpu, x_cpu, s_cpu = af3_conf.prepare_summary_inputs(**inputs)
    for i in range(2):
        got = summarize_sample(**s_gpu[i], contact_probs=c_gpu, coords=x_gpu[i], **common)
        want = summarize_sample(**s_cpu[i], contact_probs=c_cpu, coords=x_cpu[i], **common)
        for field in ("plddt", "gpde", "ptm", "iptm", "ranking_score", "chain_ptm", "chain_pair_iptm", "pae", "pde"):
            np.testing.assert_allclose(getattr(got, field), getattr(want, field), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("lengths", "framed_flags", "ligand_flags"),
    [
        ([10], [1], [0]),
        ([12, 8, 3], [1, 1, 0], [0, 0, 1]),
        ([4, 5, 6, 7, 8, 9, 10], [1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 1]),
    ],
    ids=["single_chain", "polymer_na_ligand", "seven_chain_heteromer"],
)
def test_reduced_af3_confidence_matches_host_across_chain_counts(lengths, framed_flags, ligand_flags):
    import jax.numpy as jnp

    from mufold.models.opendde.summary import summarize_sample as opendde_summarize
    from mufold.nn.alphafold3 import confidence as af3_conf
    from mufold.nn.alphafold3.heads import ConfidencePredictions

    rng = np.random.default_rng(19)
    asym_id = np.concatenate([np.full(n, idx * 3 + 1, np.int64) for idx, n in enumerate(lengths)])
    has_frame = np.concatenate([np.full(n, f, np.int64) for n, f in zip(lengths, framed_flags, strict=True)])
    is_ligand = np.concatenate([np.full(n, lig, np.int64) for n, lig in zip(lengths, ligand_flags, strict=True)])
    n_tok = len(asym_id)
    pad = 4
    plddt = rng.normal(size=(2, n_tok + pad, 50)).astype(np.float32)
    pae = rng.normal(size=(2, n_tok + pad, n_tok + pad, 64)).astype(np.float32)
    pde = rng.normal(size=(2, n_tok + pad, n_tok + pad, 64)).astype(np.float32)
    disto = rng.normal(size=(n_tok, n_tok, 64)).astype(np.float32)
    coords = rng.normal(size=(2, n_tok, 3)).astype(np.float32) * 10
    tok_mask = np.arange(n_tok + pad) < n_tok
    padded_aid = np.concatenate([asym_id, np.zeros(pad, np.int64)])

    preds = ConfidencePredictions(plddt=jnp.asarray(plddt), pae=jnp.asarray(pae), pde=jnp.asarray(pde), resolved=None)
    reduced = af3_conf.reduce_af3_confidence(preds, jnp.asarray(padded_aid), jnp.asarray(tok_mask))
    reduced = af3_conf.cut_af3_confidence(reduced, n_tok, n_tok)
    raw = ConfidencePredictions(
        plddt=jnp.asarray(plddt[:, :n_tok]),
        pae=jnp.asarray(pae[:, :n_tok, :n_tok]),
        pde=jnp.asarray(pde[:, :n_tok, :n_tok]),
        resolved=None,
    )
    contact_mask = DISTOGRAM_BINS.centers() < 8.0
    c_red, x_red, s_red = af3_conf.prepare_af3_summary_inputs(
        distogram=disto, confidence=reduced, coords=coords, asym_id=asym_id, contact_mask=contact_mask
    )
    c_raw, x_raw, s_raw = af3_conf.prepare_af3_summary_inputs(
        distogram=disto, confidence=raw, coords=coords, asym_id=asym_id, contact_mask=contact_mask
    )
    common = {
        "asym_id": asym_id,
        "has_frame": has_frame,
        "atom_to_token_idx": np.arange(n_tok),
        "is_ligand": is_ligand,
        "num_recycles": 2,
    }
    for summarize in (summarize_sample, opendde_summarize):
        for i in range(2):
            got = summarize(**s_red[i], contact_probs=c_red, coords=x_red[i], **common)
            want = summarize(**s_raw[i], contact_probs=c_raw, coords=x_raw[i], **common)
            for field in (
                "plddt",
                "gpde",
                "ptm",
                "iptm",
                "ranking_score",
                "chain_ptm",
                "chain_pair_iptm",
                "pae",
                "pde",
            ):
                np.testing.assert_allclose(getattr(got, field), getattr(want, field), rtol=1e-5, atol=1e-5)
