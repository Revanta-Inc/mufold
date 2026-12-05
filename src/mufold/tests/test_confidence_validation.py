import numpy as np
import pytest

from mufold.design.validation import backbone_aligned_errors, confidence_calibration


def backbone(n=6):
    template = np.array([[-1, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0]], float)
    return template[None] + np.arange(n)[:, None, None] * np.array([3.0, 0.2, 0.1])


def test_aligned_error_ignores_independent_global_rigid_transforms():
    reference = backbone()
    rotation, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    predicted = np.stack([reference @ rotation + 7, reference @ rotation.T - 3])
    errors = backbone_aligned_errors(predicted, reference + 23)
    np.testing.assert_allclose(errors, 0, atol=1e-12)


def test_aligned_error_detects_relative_domain_motion_and_masks_degenerate_frames():
    reference = backbone()
    predicted = reference.copy()
    predicted[3:] += np.array([15, 0, 0])
    errors = backbone_aligned_errors(predicted, reference)
    np.testing.assert_allclose(errors[:3, :3], 0, atol=1e-12)
    np.testing.assert_allclose(errors[3:, 3:], 0, atol=1e-12)
    np.testing.assert_allclose(errors[:3, 3:], 15, atol=1e-12)
    np.testing.assert_allclose(errors[3:, :3], 15, atol=1e-12)
    predicted[0, :3] = 0
    masked = backbone_aligned_errors(predicted, reference)
    assert np.isnan(masked[0]).all()
    assert np.isnan(masked[:, 0]).all()
    assert np.isfinite(masked[1:, 1:]).all()


def test_calibration_keeps_out_of_range_errors_and_uses_last_class_for_nll():
    observed = np.full((2, 3, 3), 100.0)
    pae = np.full_like(observed, 31.75)
    logits = np.zeros((*observed.shape, 64))
    logits[..., -1] = 20
    report = confidence_calibration(pae, logits, observed, ~np.eye(3, dtype=bool))
    assert report["pairs"] == 12
    assert report["observed_mean"] == 100
    assert report["capped_observed_mean"] == 32
    assert report["observed_above_range_fraction"] == 1
    assert report["spearman"] is None
    assert report["nll"] < 1e-6
    assert sum(row["pairs"] for row in report["reliability"]) == 12


def test_calibration_excludes_unknown_errors_and_handles_an_empty_selection():
    observed = np.array([[np.nan, 1.25], [1.25, np.nan]])
    pae = np.full((2, 2), 1.25)
    logits = np.zeros((2, 2, 64))
    logits[..., 2] = 20
    report = confidence_calibration(pae, logits, observed, np.ones((2, 2), bool))
    assert report["pairs"] == 2
    assert report["mae_against_capped"] == 0
    assert report["nll"] < 1e-6
    assert confidence_calibration(pae, logits, observed, np.zeros((2, 2), bool)) == {"pairs": 0}


def test_aligned_error_rows_are_alignment_frames_and_columns_are_positions():
    reference = backbone(3)
    predicted = reference.copy()
    ca = predicted[0, 1].copy()
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    predicted[0] = (predicted[0] - ca) @ rotation + ca
    errors = backbone_aligned_errors(predicted, reference)
    assert (errors[0, 1:] > 1).all()
    np.testing.assert_allclose(errors[1:], 0, atol=1e-12)


def test_sample_ranking_is_reported_separately_from_pairwise_correlation():
    observed = np.broadcast_to(np.arange(1, 5)[:, None, None], (4, 2, 2)).astype(float)
    pae = 5 - observed
    logits = np.zeros((4, 2, 2, 64))
    report = confidence_calibration(pae, logits, observed, np.ones((2, 2), bool))
    assert report["sample_rank_spearman"] == pytest.approx(-1)
    assert report["sample_predicted_means"] == [4, 3, 2, 1]
    assert report["sample_observed_means"] == [1, 2, 3, 4]
