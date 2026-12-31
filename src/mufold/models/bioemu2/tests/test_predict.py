import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file
from tensorferry import exists

from mufold import Assembly, PadTo, Protein, RoundedResidue, SoftInputs, SoftSequence
from mufold.design import BinderTargetContact, SampledBinderTargetContact, batch_value_and_grad
from mufold.design.validation import check_directional_derivatives, tangent_direction
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.data import JobFeatures, features_for_job, pad_features
from mufold.models.bioemu2.design import BioEmu2DesignLoss
from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures, binder_rows_of_chain
from mufold.models.bioemu2.distogram import DISTOGRAM_GRID, distogram_bin_centers, distogram_boundaries
from mufold.models.bioemu2.model.diffusion import ReadoutSuperposition
from mufold.models.bioemu2.predict import compilation_cache, load_model, precompile, predict
from mufold.nn.precision import autocast
from mufold.output import write_prediction
from mufold.tests._helpers import one_hot_sequence, soft_probabilities
from mufold.tests.test_stages import patch_fake_stages
from mufold.weights import repo_path

FAST = {"recycling_steps": 0, "sampling_steps": 2, "num_samples": 1, "kernel": "xla"}


@pytest.fixture(scope="module")
def model(tiny_weights, tmp_path_factory):
    dest = tmp_path_factory.mktemp("bioemu2") / "test.safetensors"
    save_file(tiny_weights, str(dest))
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
    readout = ReadoutSuperposition(atom_s=16, token_s=32, key=jax.random.key(0))
    a = jax.random.normal(jax.random.key(1), (4, 32), jnp.float32)
    q = jax.random.normal(jax.random.key(2), (12, 16), jnp.float32)
    ids = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 3)
    mask = jnp.ones((12,), dtype=bool)
    with autocast(jnp.bfloat16):
        out = readout(a, q, ids, mask)
    assert out.shape == (12, 3)
    assert out.dtype == jnp.float32


def test_pad_to_matches_unpadded_and_reuses_compiled_cache(model):
    short, long = Assembly([Protein("GW", ids="A")]), Assembly([Protein("GWDC", ids="A")])
    pad = PadTo.fit([features_for_job(job, window_size=4) for job in (short, long)], atom_multiple=4)
    unpadded = predict(model, short, key=7, **FAST)
    compilation_cache.clear()
    precompile(model, short, key=7, pad_to=pad, **FAST)
    padded_short, padded_long = (predict(model, job, key=7, pad_to=pad, **FAST) for job in (short, long))
    assert len(compilation_cache) == 1
    assert padded_long.distogram_logits.shape[:2] == (4, 4)
    np.testing.assert_allclose(padded_short.distogram_logits, unpadded.distogram_logits, atol=1e-4, rtol=1e-4)


def test_soft_inputs_one_hot_parity_and_continuous_perturbation(model):
    job = Assembly([Protein("GW", ids="A"), Protein("DC", ids="B")])
    hard = predict(model, job, key=11, **FAST)
    one_hot = SoftInputs(SoftSequence("A", one_hot_sequence("GW")))
    same = predict(model, job, key=11, soft_inputs=one_hot, **FAST)
    np.testing.assert_allclose(same.distogram_logits, hard.distogram_logits, atol=1e-5, rtol=1e-5)
    assert same.rounded_residues == (RoundedResidue("A", 1, "G"), RoundedResidue("A", 2, "W"))
    assert same.metadata["rounded_residues"] == [residue.as_dict() for residue in same.rounded_residues]

    mixture = SoftInputs(SoftSequence("A", [{"G": 0.6, "A": 0.4}], positions=[1]), straight_through=())
    mixed = predict(model, job, key=11, soft_inputs=mixture, **FAST)
    assert np.isfinite(mixed.distogram_logits).all()
    assert not np.allclose(mixed.distogram_logits, hard.distogram_logits, atol=1e-6)
    assert mixed.rounded_residues == (RoundedResidue("A", 1, "G"),)


def test_soft_inputs_keep_the_atoms_of_an_unknown_base_sequence(model):
    job = Assembly([Protein("XX", ids="A"), Protein("GX", ids="B")])
    soft = SoftInputs(SoftSequence("A", one_hot_sequence("GW")), atom_topology="base_sequence")
    result = predict(model, job, key=5, soft_inputs=soft, **FAST)
    assert np.isfinite(result.coordinates).all()
    assert result.job.atom_array.res_name[result.job.atom_array.chain_id == "A"].tolist() == ["UNK"] * 10
    assert result.rounded_residues == (RoundedResidue("A", 1, "G"), RoundedResidue("A", 2, "W"))


@pytest.mark.parametrize("weights", ["tiny", pytest.param("released", marks=pytest.mark.slow)])
def test_batched_design_gradient_matches_finite_differences(weights, tiny_weights, tmp_path):
    fp32 = {"precision": "fp32", "sampler_precision": "fp32"}
    if weights == "tiny":
        save_file(tiny_weights, str(tmp_path / "tiny.safetensors"))
        designer = load_model(tmp_path / "tiny.safetensors", config=tiny_config(), **fp32).result()
    elif exists(repo_path("bioemu2", "bioemu2-preview.safetensors.index.json")):
        designer = load_model(**fp32).result()
    else:
        pytest.skip("released BioEmu2 weights are not available")
    window = designer.config.atoms_per_window_queries
    job = features_for_job(Assembly([Protein("DH", ids="T"), Protein("GW", ids="B")]), window_size=window)
    features = BioEmu2DesignFeatures(
        job, binder_rows_of_chain(job, "B"), window_size=window, straight_through=frozenset()
    )
    loss = BioEmu2DesignLoss(
        designer,
        features,
        output_loss=BinderTargetContact() + SampledBinderTargetContact(),
        sampling_steps=2,
        batch_size=None,
        coordinate_gradients=True,
        stop_recycling_gradient=False,
        trunk_precision="fp32",
        sampler_precision="fp32",
    )
    x = jnp.stack([soft_probabilities("GW"), soft_probabilities("AK")])
    keys = jax.random.split(jax.random.key(23), 2)
    _, gradient = batch_value_and_grad(loss, x, keys)
    assert np.all(np.linalg.norm(gradient, axis=(1, 2)) > 1e-6)
    direction = tangent_direction(jax.random.normal(jax.random.key(15), x.shape))
    check_directional_derivatives(
        lambda p: jnp.sum(batch_value_and_grad(loss, p, keys)[0][0]),
        x,
        gradient,
        direction,
        epsilons=(0.003,),
        preserve_argmax=True,
        atol=1e-3,
        rtol=0.02,
    )
