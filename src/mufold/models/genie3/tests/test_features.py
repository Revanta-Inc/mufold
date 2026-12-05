import numpy as np
import pytest

from mufold.models.genie3.features import features_from_length, pad_features
from mufold.models.genie3.tests._fixtures import fixture_path


@pytest.mark.parametrize("name", ["unconditional", "binder_bhrf1", "motif_1LDB_atom14", "motif_rsvf"])
@pytest.mark.parametrize("pad", [0, 1, 2, 3, 8])
def test_padding_preserves_real_features_and_masks_dummy_frames(name, pad):
    if name == "unconditional":
        features = features_from_length(40)
    else:
        with np.load(fixture_path("genie3_conditions", f"{name}.npz")) as fixture:
            features = {key: fixture[key] for key in features_from_length(3)}
    original = {key: value.copy() for key, value in features.items()}
    n = len(features["token_mask"])

    padded = pad_features(features, n + pad)

    assert set(padded) == set(features)
    for key, value in features.items():
        assert padded[key].shape == (n + pad, *value.shape[1:]), key
        assert padded[key].dtype == value.dtype, key
        np.testing.assert_array_equal(padded[key][:n], original[key], err_msg=key)
        np.testing.assert_array_equal(value, original[key], err_msg=key)
        if key.endswith("_mask"):
            np.testing.assert_array_equal(padded[key][n:], 0, err_msg=key)
        if key.startswith("token_frame_"):
            assert np.all(padded[key][n:] >= n), key
            assert np.all(padded[key][n:] < n + pad), key
    assert not np.isin(padded["asym_id"][n:], features["asym_id"]).any()


def test_padding_can_extend_an_already_padded_input():
    features = pad_features(features_from_length(40), 41)
    padded = pad_features(features, 42)
    for key, value in features.items():
        np.testing.assert_array_equal(padded[key][:41], value, err_msg=key)
    assert padded["token_mask"].sum() == 40


def test_padding_cannot_truncate_real_tokens():
    with pytest.raises(ValueError, match="cannot pad 40 tokens down to 39"):
        pad_features(features_from_length(40), 39)


@pytest.mark.parametrize("n_ca", [1, 2])
def test_a_chain_too_short_for_frames_is_rejected(n_ca):
    from mufold.models.genie3.features import features_from_length

    feats = features_from_length(8)
    asym = np.asarray(feats["asym_id"]).copy()
    asym[-n_ca:] = 1
    short = {k: np.asarray(v).copy() for k, v in feats.items()}
    short["asym_id"] = asym
    with pytest.raises(ValueError, match=f"chain 1 has {n_ca} C-alpha"):
        _rebuild_frames(short)


def _rebuild_frames(features: dict) -> dict:
    from mufold.models.genie3.features import _add_frame_indices

    _add_frame_indices(features)
    return features
