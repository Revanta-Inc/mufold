import importlib
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.models.bioemu2.propagation as propagation
from mufold import Assembly, Protein
from mufold.atom_array import AtomArrayStack
from mufold.convert import load_weights
from mufold.models.bioemu2._structure import atom_stack
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.data import features_for_job
from mufold.models.bioemu2.model import BioEmu2
from mufold.models.bioemu2.predict import compilation_cache, embed, predict
from mufold.models.bioemu2.sampler import sampler_from_preset
from mufold.tests.test_stages import FakeCudaArray


@pytest.fixture(scope="module")
def model():
    with np.load(Path(__file__).parent / "fixtures/model.npz") as fixture:
        weights = {name.removeprefix("weight."): value for name, value in fixture.items() if name.startswith("weight.")}
    shape = eqx.filter_eval_shape(BioEmu2, tiny_config(), key=jax.random.key(0))
    return load_weights(shape, weights)


@pytest.fixture
def prepared():
    return features_for_job(Assembly([Protein("GW", ids="A")]), window_size=4)


@pytest.fixture
def starting(prepared):
    rng = np.random.default_rng(78)
    frames = rng.normal(size=(3, prepared.n_atom, 3)).astype(np.float32)
    frames *= np.arange(1, 4)[:, None, None]
    frames += np.arange(3)[:, None, None] * 10
    return atom_stack(prepared.atom_array, frames)


def test_join_steps_preserves_identity_times_annotations_and_copies(starting):
    steps = [starting, atom_stack(starting[0], starting.coord * 2), atom_stack(starting[0], starting.coord * 4)]
    trajectories = propagation.join_trajectory_steps(steps, lag_time_ns=2.5)
    assert len(trajectories) == 3
    for index, trajectory in enumerate(trajectories):
        assert len(trajectory) == 3
        np.testing.assert_array_equal(trajectory.time_ps, [0, 2500, 5000])
        np.testing.assert_array_equal(trajectory.coordinates, np.stack([step.coord[index] for step in steps]))
        np.testing.assert_array_equal(trajectory.atoms.atom_name, starting.atom_name)
        assert trajectory.atoms.bonds == starting.bonds
    trajectories[0].atoms.coord[:] = 0
    assert np.any(starting.coord[0])


@pytest.mark.parametrize("lag", [0, -1, np.nan, np.inf, 1e-100, 1e100])
def test_invalid_lags_rejected_without_model_work(starting, lag):
    with pytest.raises(ValueError, match="lag_time_ns"):
        propagation.join_trajectory_steps([starting], lag_time_ns=lag)


def test_join_rejects_empty_mismatched_and_reordered_frames(starting):
    with pytest.raises(ValueError, match="at least one"):
        propagation.join_trajectory_steps([], lag_time_ns=1)
    with pytest.raises(ValueError, match="every step"):
        propagation.join_trajectory_steps([starting, starting[:2]], lag_time_ns=1)
    with pytest.raises(ValueError, match="identity and order"):
        propagation.join_trajectory_steps([starting, starting[:, ::-1]], lag_time_ns=1)
    with pytest.raises(ValueError, match="non-empty"):
        propagation.join_trajectory_steps([AtomArrayStack(0, starting.array_length())], lag_time_ns=1)
    with pytest.raises(TypeError, match="AtomArray"):
        propagation.join_trajectory_steps(["start.cif"], lag_time_ns=1)


def _rotating_sampler(model, features, trunk, *, num_samples, **options):
    del model, trunk, options
    assert features["coords_cond"].shape[0] == num_samples
    rotation = jnp.asarray([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], jnp.float32)
    return 2 * features["coords_cond"] @ rotation


def test_each_condition_is_centered_padded_chunked_and_aligned(model, prepared, starting, monkeypatch):
    predict_module = importlib.import_module("mufold.models.bioemu2.predict")

    monkeypatch.setattr(predict_module, "sample_structures", _rotating_sampler)
    compilation_cache.clear()
    embeddings = embed(model, prepared, recycling_steps=0, kernel="xla")
    observed = []
    original = propagation._sample_executable

    def record(model, features, trunk, key, options):
        observed.append(jax.tree.map(np.asarray, features))
        return original(model, features, trunk, key, options)

    monkeypatch.setattr(propagation, "_sample_executable", record)
    initial = starting.coord.copy()
    result = propagation.propagate_with_embeddings(
        model,
        embeddings,
        x0=starting,
        lag_time_ns=2,
        batch_size=2,
        sampling_steps=2,
    )
    assert [len(call["coords_cond"]) for call in observed] == [2, 1]
    centered = initial - initial.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(np.concatenate([f["coords_cond"][:, prepared.atom_mask] for f in observed]), centered)
    assert all(not call["coords_cond"][:, ~prepared.atom_mask].any() for call in observed)
    assert all(call["dt"] == 2000 and call["is_dynamics_conditioned"] for call in observed)
    np.testing.assert_allclose(result.coord, initial.mean(axis=1, keepdims=True) + 2 * centered, atol=2e-5)
    np.testing.assert_array_equal(starting.coord, initial)
    compilation_cache.clear()


def test_rollout_embeds_once_and_uses_each_previous_frame(model, prepared, starting, monkeypatch, caplog):
    predict_module = importlib.import_module("mufold.models.bioemu2.predict")

    monkeypatch.setattr(predict_module, "sample_structures", _rotating_sampler)
    original_embed, calls = propagation.embed, []

    def count(*args, **options):
        calls.append(1)
        return original_embed(*args, **options)

    monkeypatch.setattr(propagation, "embed", count)
    compilation_cache.clear()
    trajectories = propagation.simulate_trajectory(
        model,
        prepared,
        x0=starting,
        lag_time_ns=1.5,
        num_trajectory_steps=3,
        recycling_steps=0,
        kernel="xla",
        sampling_steps=2,
        batch_size=2,
    )
    assert len(calls) == 1
    assert len(trajectories) == 3
    for index, trajectory in enumerate(trajectories):
        centered = starting.coord[index] - starting.coord[index].mean(axis=0)
        for step in range(4):
            np.testing.assert_allclose(
                trajectory.coordinates[step], starting.coord[index].mean(axis=0) + 2**step * centered, atol=2e-4
            )
        np.testing.assert_array_equal(trajectory.time_ps, [0, 1500, 3000, 4500])
        assert len(trajectory.physicality.passed) == 4
        assert trajectory.physicality.stats["bad_bonds_backbone"].shape == (4,)
    assert "All frames are retained" in caplog.text
    compilation_cache.clear()


@pytest.mark.parametrize("sampler", ["edm_fk", "edm_fkc"])
def test_rollout_rejects_resampling_before_embedding(sampler, starting, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("invalid rollout should not embed")

    monkeypatch.setattr(propagation, "embed", fail)
    with pytest.raises(ValueError, match="resampling enabled"):
        propagation.simulate_trajectory(None, None, x0=starting, lag_time_ns=1, num_trajectory_steps=2, sampler=sampler)


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_rollout_requires_positive_integer_steps(steps, starting):
    with pytest.raises(ValueError, match="positive integer"):
        propagation.simulate_trajectory(None, None, x0=starting, lag_time_ns=1, num_trajectory_steps=steps)


def test_resampling_condition_groups_and_batch_boundaries(model, prepared, starting, monkeypatch):
    embeddings = embed(model, prepared, recycling_steps=0, kernel="xla")
    config = replace(sampler_from_preset("edm_fk"), resampling_group_size=2)
    with pytest.raises(ValueError, match="identical starting"):
        propagation.propagate_with_embeddings(model, embeddings, x0=starting, lag_time_ns=1, sampler=config)
    grouped = atom_stack(starting[0], starting.coord[[0, 0, 1, 1]])
    with pytest.raises(ValueError, match="multiple"):
        propagation.propagate_with_embeddings(
            model, embeddings, x0=grouped, lag_time_ns=1, sampler=config, batch_size=3
        )
    predict_module = importlib.import_module("mufold.models.bioemu2.predict")

    monkeypatch.setattr(predict_module, "sample_structures", _rotating_sampler)
    compilation_cache.clear()
    result = propagation.propagate_with_embeddings(
        model, embeddings, x0=grouped, lag_time_ns=1, sampler=config, potentials=(), batch_size=2, sampling_steps=2
    )
    assert result.stack_depth() == 4
    compilation_cache.clear()


def test_native_sampling_reuses_embeddings_and_supports_distinct_frames(model, prepared, starting, monkeypatch):
    embeddings = embed(model, prepared, recycling_steps=0, kernel="xla")

    def no_trunk(*args, **kwargs):
        pytest.fail("reusing embeddings must not rerun the sequence trunk")

    monkeypatch.setattr(BioEmu2, "trunk", no_trunk)
    result = propagation.propagate_with_embeddings(
        model, embeddings, x0=starting[:2], lag_time_ns=3, sampling_steps=2, key=8
    )
    assert result.coord.shape == starting[:2].coord.shape
    assert np.isfinite(result.coord).all()
    np.testing.assert_allclose(result.coord.mean(axis=1), starting[:2].coord.mean(axis=1), atol=2e-5)
    repeated = propagation.propagate_with_embeddings(
        model, embeddings, x0=starting[:2], lag_time_ns=3, sampling_steps=2, key=8
    )
    np.testing.assert_array_equal(result.coord, repeated.coord)
    pad = np.zeros((1, prepared.n_allocated_atom, 3), np.float32)
    pad[:, prepared.atom_mask] = starting.coord[:1] + 1.0
    monkeypatch.setattr(propagation, "_sample_executable", lambda *a, **kw: lambda *_x: FakeCudaArray(pad))
    out = propagation.propagate_with_embeddings(model, embeddings, x0=starting[:1], lag_time_ns=1, sampling_steps=2)
    np.testing.assert_allclose(out.coord, starting.coord[:1] + 1.0)


def test_guided_prediction_has_dynamic_potential_parameters(model, prepared):
    from mufold.models.bioemu2.potentials import DistancePotential

    sampler = replace(sampler_from_preset("edm_gd"), num_gd_steps=1, alignment_reverse_diff=False)

    def run(bound):
        potential = DistancePotential([[0], [1]], upper=bound, parameters={"guidance_weight": 0.1})
        return predict(
            model, prepared, recycling_steps=0, sampling_steps=3, sampler=sampler, potentials=(potential,), kernel="xla"
        )

    compilation_cache.clear()
    tight = run(0.1)
    n_compiled = len(compilation_cache)
    loose = run(10000)
    assert len(compilation_cache) == n_compiled
    assert not np.array_equal(tight.coordinates, loose.coordinates)
    assert np.isfinite(tight.coordinates).all()


@pytest.mark.parametrize("algorithm", ["edm_gd", "edm_fk", "edm_fkc"])
def test_default_guidance_runs_with_native_model(model, prepared, starting, algorithm):
    sampler = replace(sampler_from_preset(algorithm), num_gd_steps=1)
    result = predict(
        model,
        prepared,
        starting_coordinates=starting.coord[0],
        lag_time_ns=1,
        recycling_steps=0,
        sampling_steps=3,
        num_samples=2,
        sampler=sampler,
        kernel="xla",
    )
    assert result.n_sample == 2
    assert np.isfinite(result.coordinates).all()


def test_rollout_can_draw_separate_trajectories_from_one_frame(model, prepared, starting, monkeypatch):
    predict_module = importlib.import_module("mufold.models.bioemu2.predict")

    monkeypatch.setattr(predict_module, "sample_structures", _rotating_sampler)
    compilation_cache.clear()
    trajectories = propagation.simulate_trajectory(
        model,
        prepared,
        x0=starting[0],
        lag_time_ns=1,
        num_trajectory_steps=2,
        num_samples=2,
        recycling_steps=0,
        kernel="xla",
        sampling_steps=2,
    )
    assert len(trajectories) == 2
    assert all(len(trajectory) == 3 for trajectory in trajectories)
    compilation_cache.clear()
