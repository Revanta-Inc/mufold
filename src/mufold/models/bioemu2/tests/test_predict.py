import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.data import Assembly, JobFeatures, Protein, features_for_job, pad_features
from mufold.models.bioemu2.distogram import DISTOGRAM_GRID, distogram_bin_centers, distogram_boundaries
from mufold.models.bioemu2.predict import compilation_cache, load_model, precompile, predict
from mufold.output import write_prediction
from mufold.padding import PadTo
from mufold.tests.test_stages import patch_fake_stages

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    f = dict(np.load(FIXTURES / "model.npz"))
    weights = {k.removeprefix("weight."): v for k, v in f.items() if k.startswith("weight.")}
    dest = tmp_path_factory.mktemp("bioemu2") / "test.safetensors"
    save_file(weights, str(dest))
    return dest


@pytest.fixture(scope="module")
def model(checkpoint):
    return load_model(checkpoint, config=tiny_config()).result()


def test_shared_prediction_samples_and_export_without_confidence(model, tmp_path):
    job = Assembly([Protein("GW", ids="B"), Protein("DC", ids="T")], name="complex")
    result = predict(model, job, key=4, sampling_steps=2, num_samples=2, kernel="xla")
    assert result.n_sample == 2
    assert result.best == 0
    np.testing.assert_array_equal(result.ranking, [0, 1])
    assert result.confidence is None
    samples = result.samples()
    for sample in samples:
        assert sample.plddt_atom is None
        assert sample.plddt_token is None
        assert "b_factor" not in sample.atoms.get_annotation_categories()
        assert sample.pae is None
        assert sample.iptm is None
        assert np.isfinite(sample.atoms.coord).all()
        assert sample.chain_ids == ("B", "T")
    distogram = result.distogram_distribution
    np.testing.assert_array_equal(distogram.bins, distogram_bin_centers(5))
    np.testing.assert_array_equal(distogram.boundaries, distogram_boundaries(5))
    assert distogram.logits.shape == (4, 4, 5)
    np.testing.assert_array_equal(distogram.token_index, np.arange(4))
    np.testing.assert_array_equal(distogram.asym_id, [0, 0, 1, 1])
    manifest = write_prediction(result, tmp_path, name=job.name)
    assert len(manifest.samples) == 2
    first = manifest.samples[0]
    assert first.confidence is not None
    with np.load(first.confidence, allow_pickle=False) as arrays:
        assert {"plddt_atom", "plddt_token", "pae"}.isdisjoint(arrays.files)
        np.testing.assert_array_equal(arrays["atom_token"], samples[0].atom_token)
    summary = json.loads(first.summary.read_text())
    assert summary["mean_plddt"] is None
    metadata = json.loads(manifest.path.read_text())["metadata"]
    assert metadata["ranking_policy"] == "sampling_order"
    assert metadata["distogram_grid"] == DISTOGRAM_GRID
    assert metadata["distogram_grid_provisional"] is True


def test_pending_loading_and_precompilation_share_cached_executables(checkpoint):
    job = Assembly([Protein("GW")], name="precompile")
    pending = load_model(checkpoint, config=tiny_config())
    compilation_cache.clear()
    precompile(pending, job, sampling_steps=2, kernel="xla")
    assert len(compilation_cache) == 1
    result = predict(pending, job, sampling_steps=2, kernel="xla")
    assert result.n_sample == 1
    assert len(compilation_cache) == 1


def test_fixed_sequence_propagation_and_input_validation(model, monkeypatch):
    job = features_for_job(Assembly([Protein("GW", ids="A")], name="propagate"), window_size=4)
    x0 = np.random.default_rng(5).normal(size=(job.n_atom, 3)).astype(np.float32)
    result = predict(model, job, key=7, starting_coordinates=x0, lag_time_ns=1, sampling_steps=2, kernel="xla")
    assert result.metadata["lag_time_ns"] == 1
    assert np.isfinite(result.coordinates).all()
    with pytest.raises(ValueError, match="both"):
        predict(model, job, starting_coordinates=x0, sampling_steps=2)
    with pytest.raises(ValueError, match="positive"):
        predict(model, job, starting_coordinates=x0, lag_time_ns=-1, sampling_steps=2)
    with pytest.raises(ValueError, match="every real atom"):
        predict(model, job, starting_coordinates=x0[:-1], lag_time_ns=1, sampling_steps=2)
    with pytest.raises(TypeError, match="unexpected prediction options"):
        predict(model, job, unknown_option=True)  # type: ignore[call-arg]
    stats = patch_fake_stages(monkeypatch, predict, "_executables")
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "1")
    features = dict(pad_features(job, PadTo(tokens=3, atoms=job.n_allocated_atom), window_size=4).features)
    features["token_pad_mask"] = np.array([True, False, True])
    features["token_idx_at_atom"] = np.where(features["token_idx_at_atom"] == 1, 2, features["token_idx_at_atom"])
    gapped = predict(
        model,
        JobFeatures("g", features, job.atom_array, job.chains),
        sampling_steps=2,
        num_samples=1,
        kernel="xla",
        pad_to=PadTo(tokens=4, atoms=job.n_allocated_atom),
    )
    dist = gapped.distogram_distribution
    assert stats["calls"] == [1, 1]
    assert stats["slice_views"] >= 1
    assert isinstance(gapped.coordinates, np.ndarray)
    assert isinstance(gapped.distogram_logits, np.ndarray)
    assert isinstance(dist.atom_token, np.ndarray)
    assert gapped.distogram_logits.shape[:2] == (2, 2)
    assert dist.token_mask.tolist() == [True, True]
    assert int(dist.atom_token.max()) == 1
    assert gapped.samples()[0].n_atom == job.n_atom
