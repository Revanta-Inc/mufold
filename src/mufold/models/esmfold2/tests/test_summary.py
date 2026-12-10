import numpy as np
import pytest

from mufold.models.esmfold2.summary import (
    EPS_EXPERIMENTAL,
    EPS_RELEASE,
    ConfidenceSummary,
    has_af3_clash,
    rank_samples,
    summarize_confidence,
)
from mufold.models.esmfold2.tests import _fixtures as fx_

AREA = "heads"
TOL = {"atol": 2e-6, "rtol": 1e-5}

SUMMARY_FIXTURES = (
    "summary_release",
    "summary_release_samples",
    "summary_release_gapped",
    "summary_release_single_chain",
    "summary_release_padded_chain",
    "summary_experimental",
    "summary_experimental_gapped",
)

needs_fixtures = fx_.needs(AREA)


def summarize(inp, sample=None, *, experimental=False) -> ConfidenceSummary:
    def take(key):
        value = np.asarray(inp[key]) if key in inp else None
        return value if sample is None or value is None else value[sample]

    return summarize_confidence(
        plddt_logits=take("plddt_logits"),
        pae_logits=take("pae_logits"),
        pde_logits=take("pde_logits"),
        x_pred=take("x_pred"),
        distogram_atom_idx=np.asarray(inp["distogram_atom_idx"]),
        token_attention_mask=np.asarray(inp["token_attention_mask"]),
        atom_to_token=np.asarray(inp["atom_to_token"]),
        atom_attention_mask=np.asarray(inp["atom_attention_mask"]),
        asym_id=np.asarray(inp["asym_id"]),
        mol_type=np.asarray(inp["mol_type"]),
        eps=EPS_EXPERIMENTAL if experimental else EPS_RELEASE,
    )


def as_outputs(summary: ConfidenceSummary) -> dict[str, np.ndarray]:
    values = summary.to_json()
    return {k: np.asarray(v, np.float32) for k, v in values.items() if v is not None and not isinstance(v, bool)}


def run_summary(fx, inp, *, experimental):
    n_samples = inp["x_pred"].shape[0] if inp["x_pred"].ndim == 3 else None
    if n_samples is None:
        return as_outputs(summarize(inp, experimental=experimental))
    per_sample = [as_outputs(summarize(inp, i, experimental=experimental)) for i in range(n_samples)]
    return {k: np.stack([s[k] for s in per_sample]) for k in per_sample[0]}


RUNNERS = {
    name: (lambda fx, inp, name=name: run_summary(fx, inp, experimental="experimental" in name))
    for name in SUMMARY_FIXTURES
}


@needs_fixtures
@pytest.mark.parametrize("name", SUMMARY_FIXTURES)
def test_matches_torch_reference(name):
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx))
    worst = fx_.compare(out, fx, **TOL)
    print(f"{name}: worst abs deviation {worst:.2e}")


def toy(n_tokens=3, n_bins=64):
    return {
        "plddt_logits": np.zeros((n_tokens, 50), np.float32),
        "pae_logits": np.zeros((n_tokens, n_tokens, n_bins), np.float32),
        "x_pred": np.arange(n_tokens, dtype=np.float32)[:, None] * np.array([20, 0, 0], np.float32),
        "distogram_atom_idx": np.arange(n_tokens),
        "token_attention_mask": np.ones(n_tokens, bool),
        "atom_to_token": np.arange(n_tokens),
        "atom_attention_mask": np.ones(n_tokens, bool),
        "asym_id": np.arange(n_tokens),
        "mol_type": np.zeros(n_tokens, np.int64),
    }


def plddt_logits_for(values):
    logits = np.full((len(values), 50), -1e4, np.float32)
    logits[np.arange(len(values)), (np.asarray(values) * 50).astype(int)] = 0.0
    return logits


def center(value):
    return (int(value * 50) + 0.5) / 50


def test_a_ligand_contact_counts_for_the_protein_token_but_ligand_tokens_are_not_contact_tested():
    inp = toy(3)
    inp["plddt_logits"] = plddt_logits_for([0.1, 0.5, 0.9])
    inp["x_pred"] = np.array([[0, 0, 0], [3, 0, 0], [100, 0, 0]], np.float32)
    inp["mol_type"] = np.array([0, 3, 0])
    summary = summarize_confidence(**inp)
    protein, ligand = center(0.1), center(0.5)
    assert summary.complex_iplddt == pytest.approx((protein * 1 + ligand * 2) / 3, abs=1e-6)


def test_padded_tokens_still_count_in_the_interface_test():
    inp = toy(3)
    inp["plddt_logits"] = plddt_logits_for([0.1, 0.5, 0.9])
    inp["x_pred"] = np.array([[0, 0, 0], [50, 0, 0], [999, 0, 0]], np.float32)
    inp["asym_id"] = np.array([0, 1, 1])
    inp["token_attention_mask"] = np.array([True, True, False])
    inp["distogram_atom_idx"] = np.array([0, 1, 0])
    inp["atom_attention_mask"] = np.array([True, True, False])
    summary = summarize_confidence(**inp)
    assert summary.complex_iplddt == pytest.approx(center(0.1), abs=1e-6)


def test_pair_chains_iptm_is_sized_by_present_chains():
    inp = toy(4)
    inp["asym_id"] = np.array([0, 0, 1, 5])
    inp["token_attention_mask"] = np.array([True, True, True, False])
    summary = summarize_confidence(**inp)
    table = summary.pair_chains_iptm
    assert table.shape == (3, 3)
    assert np.all(table[2] == 0)
    assert np.all(table[:, 2] == 0)
    assert np.all(table[:2, :2] > 0)

    single = toy(3)
    single["asym_id"] = np.array([5, 5, 5])
    single_table = summarize_confidence(**single).pair_chains_iptm
    assert single_table.shape == (1, 1)
    assert single_table[0, 0] > 0


def peaked_pae(n_tokens, bin_index, n_bins=64):
    logits = np.full((n_tokens, n_tokens, n_bins), -1e4, np.float32)
    logits[..., bin_index] = 0.0
    return logits


def test_d0_is_floored_at_the_19_token_value():
    n_tokens = 10
    inp = toy(n_tokens)
    inp["pae_logits"] = peaked_pae(n_tokens, 0)
    inp["asym_id"] = np.zeros(n_tokens, np.int64)
    summary = summarize_confidence(**inp)
    d0 = 1.24 * (19 - 15) ** (1 / 3) - 1.8
    assert summary.ptm == pytest.approx(1 / (1 + (0.25 / d0) ** 2) * n_tokens / (n_tokens + 1e-6), rel=1e-5)
    np.testing.assert_allclose(summary.pae, 0.25, atol=1e-5)


def clash_inputs(overlap_atoms, n_atoms=20, ligand_b=False):
    first = np.arange(n_atoms, dtype=np.float32)[:, None] * np.array([5, 0, 0], np.float32)
    second = first + np.float32(3000)
    second[:overlap_atoms] = first[:overlap_atoms] + np.float32(0.01)
    coords = np.concatenate([first, second])
    chain = np.repeat([0, 1], n_atoms)
    is_ligand = np.concatenate([np.zeros(n_atoms, bool), np.full(n_atoms, ligand_b)])
    return coords, chain, is_ligand


@pytest.mark.parametrize(
    ("overlap_atoms", "ligand_b", "expected"), [(5, False, False), (12, False, True), (20, True, False)]
)
def test_clash_flag_agrees_with_the_opendde_port(overlap_atoms, ligand_b, expected):
    from mufold.models.opendde.summary import has_af3_clash as opendde_clash

    coords, chain, is_ligand = clash_inputs(overlap_atoms, ligand_b=ligand_b)
    assert has_af3_clash(coords, chain, is_ligand) is expected
    assert opendde_clash(coords, chain, np.arange(len(chain)), is_ligand.astype(np.int64)) is expected


def test_clash_flag_counts_atoms_beyond_a_hundred():
    coords, chain, is_ligand = clash_inputs(101, n_atoms=400)
    assert has_af3_clash(coords, chain, is_ligand)
    coords, chain, is_ligand = clash_inputs(100, n_atoms=400)
    assert not has_af3_clash(coords, chain, is_ligand)


def test_clash_flag_ignores_ligand_atoms_of_a_mixed_chain():
    coords, chain, is_ligand = clash_inputs(15)
    assert has_af3_clash(coords, chain, is_ligand)
    is_ligand = is_ligand.copy()
    is_ligand[20:35] = True
    assert not has_af3_clash(coords, chain, is_ligand)


def test_ranking_score_is_the_opendde_formula_with_a_clash_penalty():
    inp = toy(40)
    inp["asym_id"] = np.repeat([0, 1], 20)
    same_chain = inp["asym_id"][:, None] == inp["asym_id"][None, :]
    inp["pae_logits"] = np.where(same_chain[..., None], peaked_pae(40, 63), peaked_pae(40, 0))
    clean = summarize_confidence(**inp)
    assert not clean.has_clash
    assert clean.iptm > 1.5 * clean.ptm
    assert clean.ranking_score == pytest.approx(0.8 * clean.iptm + 0.2 * clean.ptm, abs=1e-6)

    clashing = summarize_confidence(**inp | {"x_pred": np.zeros((40, 3), np.float32)})
    assert clashing.has_clash
    assert clashing.ranking_score == pytest.approx(0.8 * clashing.iptm + 0.2 * clashing.ptm - 100, abs=1e-4)


def test_rank_samples_orders_best_first_and_keeps_ties_in_order():
    def with_score(score):
        base = summarize_confidence(**toy(3))
        return ConfidenceSummary(**{**{f: getattr(base, f) for f in base.__slots__}, "ranking_score": score})

    order = rank_samples([with_score(0.2), with_score(0.9), with_score(0.2), with_score(0.5)])
    assert order.tolist() == [1, 3, 0, 2]
