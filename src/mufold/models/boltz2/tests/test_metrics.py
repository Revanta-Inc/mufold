import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.boltz2.metrics import (
    CONFIDENCE_KEYS,
    compute_ptms,
    confidence_features,
    confidence_score,
    confidence_summary,
    plddt_aggregates,
    predicted_frames,
)
from mufold.models.boltz2.tests._fixtures import features, load_fixture
from mufold.tests._fixtures import highest_precision as highest_precision


def test_frame_tables_reject_a_non_boltz2_ligand_layout() -> None:
    raw = features(load_fixture("confidence", "ptms"), "in.feat.")
    bad = dict(raw)
    a2t = np.asarray(raw["atom_to_token"]).copy()
    lig = np.flatnonzero(np.asarray(raw["asym_id"]) == 1)
    ion_atom = np.asarray(raw["token_to_rep_atom"])[np.flatnonzero(raw["asym_id"] == 2)[0]].argmax()
    a2t[ion_atom] = 0
    a2t[ion_atom, lig[0]] = 1
    bad["atom_to_token"] = a2t
    with pytest.raises(ValueError, match="one token per atom"):
        confidence_features(bad)


def test_padded_chain_ids_add_empty_rows() -> None:
    fx = load_fixture("confidence", "ptms")
    raw = features(fx, "in.feat.")
    exact = {k: jnp.asarray(v) for k, v in (raw | confidence_features(raw)).items()}
    padded = {k: jnp.asarray(v) for k, v in (raw | confidence_features(raw, num_chains=9)).items()}
    logits, x = jnp.asarray(fx["in.pae_logits"][0]), jnp.asarray(fx["in.x_pred"][0])
    want = np.asarray(compute_ptms(logits, x, exact)["pair_chains_iptm"])
    got = np.asarray(compute_ptms(logits, x, padded)["pair_chains_iptm"])
    assert got.shape == (9, 9)
    np.testing.assert_array_equal(got[:7, :7], want)
    assert not got[7:].any()
    assert not got[:, 7:].any()
    with pytest.raises(ValueError, match="exceed"):
        confidence_features(raw, num_chains=3)


@pytest.mark.parametrize("n", [1, 2])
def test_fewer_than_three_tokens_keep_their_input_frames(n: int) -> None:
    feats = {
        "asym_id": np.zeros(n, np.int32),
        "token_pad_mask": np.ones(n),
        "atom_pad_mask": np.ones(3 * n),
        "atom_to_token": np.repeat(np.arange(n), 3),
        "mol_type": np.zeros(n, np.int32),
        "frames_idx": np.arange(3 * n).reshape(1, n, 3),
    }
    feats = {k: jnp.asarray(v) for k, v in (feats | confidence_features(feats)).items()}
    np.testing.assert_array_equal(predicted_frames(jnp.ones((3 * n, 3)), feats), feats["frames_idx"][0])


def test_padded_tokens_are_not_interface_partners() -> None:
    d = jnp.array([[0.0, 20.0, 20.0], [20.0, 0.0, 3.0], [20.0, 3.0, 0.0]])
    plddt = jnp.array([0.9, 0.5, 0.0])
    feats = {
        "token_pad_mask": jnp.array([1.0, 1.0, 0.0]),
        "asym_id": jnp.array([0, 1, 0]),
        "mol_type": jnp.array([0, 0, 0]),
    }
    got = plddt_aggregates(plddt, d, feats)
    unpadded = {k: v[:2] for k, v in feats.items()}
    want = plddt_aggregates(plddt[:2], d[:2, :2], unpadded)
    for key in want:
        assert float(got[key]) == float(want[key]), key
    assert float(want["complex_iplddt"]) == pytest.approx(0.7)


def test_confidence_score_falls_back_to_ptm_only_when_every_iptm_is_zero() -> None:
    plddt, ptm = np.array([0.8, 0.6], np.float32), np.array([0.7, 0.9], np.float32)
    single_chain = confidence_score(plddt, np.zeros(2, np.float32), ptm)
    np.testing.assert_array_equal(single_chain, (4 * plddt + ptm) / 5)
    one_zero = np.array([0.0, 0.4], np.float32)
    mixed = confidence_score(plddt, one_zero, ptm)
    np.testing.assert_array_equal(mixed, (4 * plddt + one_zero) / 5)
    assert mixed.dtype == np.float32


def test_confidence_summary_matches_the_writer_layout() -> None:
    table = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3) / 100
    outputs: dict[str, np.ndarray] = {
        key: np.array([0.1, 0.2], np.float32) + i for i, key in enumerate(CONFIDENCE_KEYS)
    }
    outputs["pair_chains_iptm"] = table
    summary = confidence_summary(outputs, 1, np.array([0, 2, -1]))
    assert list(summary) == [*CONFIDENCE_KEYS, "chains_ptm", "pair_chains_iptm"]
    assert summary["ptm"] == float(np.float32(1.2))
    assert summary["chains_ptm"] == {0: float(table[1, 0, 0]), 2: float(table[1, 1, 1])}
    assert summary["pair_chains_iptm"][0][2] == float(table[1, 0, 1])
    assert set(summary["pair_chains_iptm"]) == {0, 2}
