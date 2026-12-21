import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from mufold import Assembly, Protein
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.data import JobFeatures, features_for_job, pad_features
from mufold.models.bioemu2.distogram import DISTOGRAM_GRID, distogram_bin_centers, distogram_boundaries
from mufold.models.bioemu2.predict import load_model, predict
from mufold.output import write_prediction
from mufold.padding import PadTo
from mufold.tests.test_stages import patch_fake_stages

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    weights = {
        k.removeprefix("weight."): v for k, v in np.load(FIXTURES / "model.npz").items() if k.startswith("weight.")
    }
    dest = tmp_path_factory.mktemp("bioemu2") / "test.safetensors"
    save_file(weights, str(dest))
    return load_model(dest, config=tiny_config()).result()


def test_distogram_grid_and_export_metadata_without_confidence(model, tmp_path):
    result = predict(
        model,
        Assembly([Protein("GW", ids="B"), Protein("DC", ids="T")]),
        key=4,
        sampling_steps=2,
        num_samples=2,
        kernel="xla",
    )
    dist = result.distogram_distribution
    np.testing.assert_array_equal(dist.bins, distogram_bin_centers(5))
    np.testing.assert_array_equal(dist.boundaries, distogram_boundaries(5))
    assert dist.logits.shape == (4, 4, 5)
    np.testing.assert_array_equal(dist.token_index, np.arange(4))
    np.testing.assert_array_equal(dist.asym_id, [0, 0, 1, 1])

    manifest = write_prediction(result, tmp_path, name="complex")
    assert len(manifest.samples) == 2
    assert manifest.samples[0].confidence is not None
    with np.load(manifest.samples[0].confidence, allow_pickle=False) as arrays:
        assert {"plddt_atom", "plddt_token", "pae"}.isdisjoint(arrays.files)
        np.testing.assert_array_equal(arrays["atom_token"], result.samples()[0].atom_token)
    assert "plddt" not in json.loads(manifest.samples[0].summary.read_text())
    meta = json.loads(manifest.path.read_text())["metadata"]
    assert meta["ranking_policy"] == "sampling_order"
    assert meta["distogram_grid"] == DISTOGRAM_GRID
    assert meta["distogram_grid_provisional"] is True


def test_fixed_sequence_propagation_and_input_validation(model, monkeypatch):
    job = features_for_job(Assembly([Protein("GW", ids="A")]), window_size=4)
    x0 = np.random.default_rng(5).normal(size=(job.n_atom, 3)).astype(np.float32)
    result = predict(model, job, key=7, starting_coordinates=x0, lag_time_ns=1, sampling_steps=2, kernel="xla")
    assert result.metadata["lag_time_ns"] == 1
    assert np.isfinite(result.coordinates).all()
    for match, kw in (
        ("both", {"starting_coordinates": x0}),
        ("positive", {"starting_coordinates": x0, "lag_time_ns": -1}),
        ("every real atom", {"starting_coordinates": x0[:-1], "lag_time_ns": 1}),
    ):
        with pytest.raises(ValueError, match=match):
            predict(model, job, sampling_steps=2, **kw)
    with pytest.raises(TypeError, match="unexpected prediction options"):
        predict(model, job, unknown_option=True)  # type: ignore[call-arg]

    stats = patch_fake_stages(monkeypatch, predict, "_executables")
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "1")
    features = dict(pad_features(job, PadTo(tokens=3, atoms=job.n_allocated_atom), window_size=4).features)
    features["token_pad_mask"] = np.array([True, False, True])
    features["token_idx_at_atom"] = np.where(features["token_idx_at_atom"] == 1, 2, features["token_idx_at_atom"])
    gapped = predict(
        model,
        JobFeatures(features, job.atom_array, job.chains),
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


def test_readout_superposition_returns_fp32_under_bf16_autocast():
    import jax
    import jax.numpy as jnp

    from mufold.models.bioemu2.model.diffusion import ReadoutSuperposition
    from mufold.nn.precision import autocast

    readout = ReadoutSuperposition(atom_s=16, token_s=32, key=jax.random.key(0))
    a = jax.random.normal(jax.random.key(1), (4, 32), jnp.float32)
    q = jax.random.normal(jax.random.key(2), (12, 16), jnp.float32)
    ids = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 3)
    mask = jnp.ones((12,), dtype=bool)
    with autocast(jnp.bfloat16):
        out = readout(a, q, ids, mask)
    assert out.shape == (12, 3)
    assert out.dtype == jnp.float32
