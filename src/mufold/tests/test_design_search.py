from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import BatchLoss
from mufold.design.search import BeamSearchResult, Candidates, DesignedSequence, Refolded, beam_search, sample_sequence


class Walk(eqx.Module):
    num_steps: int = eqx.field(static=True, default=4)

    def init(self, *, key):
        return jax.random.normal(key, (2,))

    def advance(self, state, start, stop, *, key):
        keys = jax.random.split(key, self.num_steps)
        return jax.lax.fori_loop(start, stop, lambda i, x: x + jax.random.normal(keys[i], x.shape), state)

    def denoised(self, state, step):
        return jnp.full_like(state, step.astype(state.dtype))

    def output(self, state):
        return state


class Distance(BatchLoss):
    def __call__(self, x, *, key):
        values = jnp.square(x).sum(-1)
        return values, {"distance": values}


def test_result_records_every_round_and_its_lineage():
    result = beam_search(Walk(), Distance(), key=jax.random.key(0), checkpoints=(1, 2, 4), beam_width=3, n_branch=2)
    assert result.steps.tolist() == [1, 2, 4]
    assert result.values.shape == result.parents.shape == (3, 6)
    assert result.samples.shape == (3, 6, 2)
    np.testing.assert_allclose(result.aux["distance"], result.values)
    assert (result.parents[0] == -1).all()
    for r in (1, 2):
        survivors = np.argsort(result.values[r - 1], kind="stable")[:3]
        np.testing.assert_array_equal(result.parents[r], np.repeat(survivors, 2))


def test_best_ranks_the_whole_pool():
    result = beam_search(Walk(), Distance(), key=jax.random.key(1), checkpoints=(2, 4), beam_width=2, n_branch=3)
    best = result.best(3)
    flat = np.sort(result.values.reshape(-1))[:3]
    np.testing.assert_allclose(best.values, flat)
    np.testing.assert_allclose(best.samples, result.samples[best.round, best.index])
    np.testing.assert_allclose(best.aux["distance"], best.values)


def test_one_compilation_serves_every_interval_and_lookahead():
    traces = []

    class CountedWalk(Walk):
        def advance(self, state, start, stop, *, key):
            traces.append("advance")
            return super().advance(state, start, stop, key=key)

    beam_search(CountedWalk(num_steps=6), Distance(), key=jax.random.key(2), checkpoints=(1, 3, 4, 6))
    assert traces == ["advance"]


def test_denoised_lookahead_scores_the_estimate_until_the_last_round():
    result = beam_search(
        Walk(), Distance(), key=jax.random.key(3), checkpoints=(1, 3, 4), beam_width=2, n_branch=2, lookahead="denoised"
    )
    np.testing.assert_array_equal(result.samples[0], 1.0)
    np.testing.assert_array_equal(result.samples[1], 3.0)
    assert not np.isin(result.samples[2], (1.0, 3.0, 4.0)).all()


def test_batched_advance_matches_vmapped():
    kwargs: dict[str, Any] = {"key": jax.random.key(4), "checkpoints": (2, 4), "beam_width": 2, "n_branch": 3}
    full = beam_search(Walk(), Distance(), **kwargs)
    chunked = beam_search(Walk(), Distance(), batch_size=4, **kwargs)
    np.testing.assert_allclose(chunked.values, full.values, rtol=1e-6)


def test_nonfinite_candidates_never_survive():
    class Poisoned(BatchLoss):
        def __call__(self, x, *, key):
            values = jnp.square(x).sum(-1)
            return values.at[::2].set(jnp.nan), {}

    result = beam_search(Walk(), Poisoned(), key=jax.random.key(5), checkpoints=(1, 2, 4), beam_width=2, n_branch=4)
    assert (result.parents[1:] % 2 == 1).all()
    assert np.isfinite(result.best(2).values).all()


@pytest.mark.parametrize("checkpoints", [(), (0, 4), (2, 2, 4), (1, 3), (1, 5)])
def test_checkpoints_must_increase_to_the_last_step(checkpoints):
    with pytest.raises(ValueError, match="checkpoints must increase strictly"):
        beam_search(Walk(), Distance(), key=jax.random.key(0), checkpoints=checkpoints)


def test_refolded_scores_the_designed_sequence_and_keeps_it():
    def designer(sample, *, key):
        return jax.nn.one_hot((sample > 0).astype(int) + 3, 20)

    class Count(BatchLoss):
        def __call__(self, x, *, key):
            assert x.shape == (5, 2, 20)
            return x[..., 4].sum(-1), {"fours": x[..., 4].sum(-1)}

    samples = jnp.asarray([[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0], [2.0, 2.0]])
    values, aux = Refolded(designer, Count())(samples, key=jax.random.split(jax.random.key(0), 5))
    np.testing.assert_array_equal(values, [2, 1, 0, 1, 2])
    np.testing.assert_array_equal(aux["sequence"], np.where(np.asarray(samples) > 0, 4, 3))
    np.testing.assert_array_equal(aux["loss"]["fours"], values)


def test_round_hook_can_persist_partial_results_before_a_later_failure(tmp_path):
    records = []

    def on_round(record):
        assert isinstance(record.values, np.ndarray)
        assert isinstance(record.samples, np.ndarray)
        assert isinstance(record.aux["distance"], np.ndarray)
        records.append(record)
        partial = BeamSearchResult.from_rounds(records)
        np.savez(tmp_path / "partial.npz", steps=partial.steps, samples=partial.samples, values=partial.values)
        if record.round == 1:
            raise RuntimeError("interrupted after saving")

    with pytest.raises(RuntimeError, match="interrupted after saving"):
        beam_search(Walk(), Distance(), key=jax.random.key(6), checkpoints=(1, 2, 4), on_round=on_round)
    assert [record.round for record in records] == [0, 1]
    with np.load(tmp_path / "partial.npz") as saved:
        np.testing.assert_array_equal(saved["steps"], [1, 2])
        np.testing.assert_array_equal(saved["samples"][1], records[1].samples)
        np.testing.assert_array_equal(saved["values"][1], records[1].values)
    expected = np.argsort(records[0].values, kind="stable")[:4]
    np.testing.assert_array_equal(records[1].parents, np.repeat(expected, 4))


def test_host_rounds_reproduce_the_returned_result():
    records = []
    result = beam_search(Walk(), Distance(), key=jax.random.key(7), checkpoints=(2, 4), on_round=records.append)
    restored = BeamSearchResult.from_rounds(records)
    for actual, expected in zip(jax.tree.leaves(restored), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("reward_batch_size", [1, 4, 20])
def test_chunked_rewards_preserve_keys_values_and_nested_aux(reward_batch_size):
    batches = []

    def reward(samples, *, key):
        batches.append(samples.shape[0])
        random = jax.vmap(lambda k: jax.random.uniform(k))(key)
        values = jnp.square(samples).sum(-1) + random
        return values, {"random": random, "nested": {"sample": samples, "empty": jnp.zeros((len(samples), 0))}}

    kwargs = {"key": jax.random.key(8), "checkpoints": (2, 4), "beam_width": 2, "n_branch": 3}
    full = beam_search(Walk(), reward, **kwargs)
    batches.clear()
    chunked = beam_search(Walk(), reward, reward_batch_size=reward_batch_size, **kwargs)
    assert batches
    assert batches == [min(reward_batch_size, 6)]
    for actual, expected in zip(jax.tree.leaves(chunked), jax.tree.leaves(full), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


class SplitNoise(Walk):
    def init(self, *, key):
        return jnp.stack((jax.random.normal(key), jnp.float32(0)))

    def advance(self, state, start, stop, *, key):
        keys = jax.random.split(key, self.num_steps)
        return jax.lax.fori_loop(start, stop, lambda i, x: x.at[1].add(jax.random.normal(keys[i])), state)


def test_start_and_draw_keys_vary_independently():
    def run(start_seed, draw_seed):
        return beam_search(
            SplitNoise(),
            Distance(),
            key=jax.random.key(draw_seed),
            start_key=jax.random.key(start_seed),
            checkpoints=(2, 4),
            beam_width=1,
            n_branch=1,
        ).samples[-1, 0]

    baseline = run(10, 11)
    new_draws = run(10, 12)
    new_starts = run(13, 11)
    assert baseline[0] == new_draws[0]
    assert baseline[1] != new_draws[1]
    assert baseline[0] != new_starts[0]
    assert baseline[1] == new_starts[1]


def test_explicit_default_start_key_preserves_original_random_streams():
    key = jax.random.key(14)
    kwargs = {"key": key, "checkpoints": (2, 4)}
    implicit = beam_search(Walk(), Distance(), **kwargs)
    explicit = beam_search(Walk(), Distance(), start_key=jax.random.split(key)[0], **kwargs)
    np.testing.assert_array_equal(explicit.samples, implicit.samples)
    np.testing.assert_array_equal(explicit.values, implicit.values)


def test_resample_keeps_each_backbones_best_redesign_and_original_provenance():
    def designer(sample, *, key):
        indices = jax.random.randint(key, sample.shape, 0, 20)
        return DesignedSequence(jax.nn.one_hot(indices, 20), {"indices": indices})

    class Indices(BatchLoss):
        def __call__(self, x, *, key):
            indices = x.argmax(-1)
            return -indices.sum(-1).astype(jnp.float32), {"sum": indices.sum(-1)}

    candidates = Candidates(np.zeros((3, 2), np.float32), np.zeros(3), {}, np.array([2, 0, 1]), np.array([4, 3, 2]))
    oracle = Refolded(designer, Indices())
    key, n = jax.random.key(15), 5
    full_values, full_aux = oracle(jnp.repeat(candidates.samples, n, axis=0), key=jax.random.split(key, 3 * n))
    grouped = np.asarray(full_values).reshape(3, n)
    draws = np.argsort(grouped, axis=1, kind="stable")[:, 0]
    values = grouped[np.arange(3), draws]
    order = np.argsort(values, kind="stable")
    selected = (np.arange(3) * n + draws)[order]

    result = oracle.resample(candidates, n, key=key, batch_size=2)
    assert len(result.values) == 3
    np.testing.assert_array_equal(result.values, values[order])
    np.testing.assert_array_equal(result.aux["sequence"], np.asarray(full_aux["sequence"])[selected])
    np.testing.assert_array_equal(result.aux["designer"]["indices"], result.aux["sequence"])
    np.testing.assert_array_equal(result.round, candidates.round[order])
    np.testing.assert_array_equal(result.index, candidates.index[order])


class SequenceSample(eqx.Module):
    sequence: jax.Array
    coordinates: jax.Array


class SequencedWalk(Walk):
    def output(self, state):
        return SequenceSample(jax.nn.one_hot((state > 0).astype(int), 20), state)


def test_sequence_bearing_trajectory_uses_the_same_search_and_oracle():
    class Ones(BatchLoss):
        def __call__(self, x, *, key):
            return x[..., 1].sum(-1), {}

    result = beam_search(
        SequencedWalk(),
        Refolded(sample_sequence, Ones()),
        key=jax.random.key(16),
        checkpoints=(2, 4),
        reward_batch_size=1,
    )
    np.testing.assert_array_equal(result.aux["sequence"], result.samples.sequence.argmax(-1))
    np.testing.assert_array_equal(result.values, result.samples.sequence[..., 1].sum(-1))


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"reward_batch_size": -1}, {"lookahead_steps": 0}])
def test_invalid_batch_sizes_and_lookahead_budgets_fail_before_running(kwargs):
    with pytest.raises(ValueError, match="positive"):
        beam_search(Walk(), Distance(), key=jax.random.key(0), checkpoints=(4,), **kwargs)


def test_coarse_lookahead_requires_an_implementation_and_rollout_mode():
    with pytest.raises(ValueError, match="lookahead method"):
        beam_search(Walk(), Distance(), key=jax.random.key(0), checkpoints=(2, 4), lookahead_steps=2)
    with pytest.raises(ValueError, match="lookahead='rollout'"):
        beam_search(
            Walk(), Distance(), key=jax.random.key(0), checkpoints=(2, 4), lookahead="denoised", lookahead_steps=2
        )


def test_chunked_oracle_preserves_internal_sequential_evaluation_and_callback_support(on_cpu):
    batches = []

    def oracle(x, *, key):
        batches.append(x.shape[0])

        def one(row):
            return jax.pure_callback(
                lambda a: np.asarray(np.square(a).sum(), np.float32), jax.ShapeDtypeStruct((), jnp.float32), row
            )

        # An outer vmap would batch the oracle's unsupported callback.
        values = jax.lax.map(one, x)
        return values, {"mean": values.mean()}

    result = beam_search(
        Walk(), oracle, key=jax.random.key(40), checkpoints=(2, 4), beam_width=2, n_branch=3, reward_batch_size=4
    )
    assert batches == [4]
    np.testing.assert_allclose(result.values, np.square(result.samples).sum(-1), rtol=1e-6)
    assert result.best(3).aux["mean"].shape == (3,)


def test_refolded_combinations_differentiate_sample_pytrees():
    def designer(sample, *, key):
        return jax.nn.softmax(sample.sequence, axis=-1)

    class Fours(BatchLoss):
        def __call__(self, x, *, key):
            return x[..., 4].sum(-1), {}

    oracle = Refolded(designer, Fours())
    combined = oracle + 2.0 * oracle
    sample = SequenceSample(jnp.ones((3, 2, 20)), jnp.ones((3, 2, 3)))
    keys = jax.random.split(jax.random.key(43), 3)
    (_, _), actual = combined.value_and_grad(sample, key=keys)
    expected = jax.grad(lambda x: combined(x, key=keys)[0].sum())(sample)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_best_excludes_denoised_estimates_unless_explicitly_requested():
    result = beam_search(Walk(), Distance(), key=jax.random.key(44), checkpoints=(1, 3, 4), lookahead="denoised")
    np.testing.assert_array_equal(result.finished, [False, False, True])
    best = result.best(100)
    assert (best.round == 2).all()
    assert best.finished.all()
    estimates = result.best(100, include_estimates=True)
    assert not estimates.finished.all()
    assert len(estimates.values) == result.values.size


def test_shared_auxiliary_arrays_are_broadcast_before_ranking_and_resampling():
    def designer(sample, *, key):
        return jax.nn.one_hot((sample > 0).astype(int) + 3, 20)

    class Shared(BatchLoss):
        def __call__(self, x, *, key):
            values = x[..., 4].sum(-1)
            return values, {"mean": values.mean(), "metadata": jnp.arange(5)}

    oracle = Refolded(designer, Shared())
    result = beam_search(Walk(), oracle, key=jax.random.key(45), checkpoints=(2, 4), beam_width=2, n_branch=2)
    best = result.best(3)
    assert best.aux["loss"]["mean"].shape == (3,)
    np.testing.assert_array_equal(best.aux["loss"]["metadata"], np.tile(np.arange(5), (3, 1)))
    redesigned = oracle.resample(best, 3, key=jax.random.key(46), batch_size=2)
    assert redesigned.aux["loss"]["mean"].shape == (3,)
    saved = result._replace(aux={"mean": result.values.mean(-1)})
    selected = saved.best(3)
    np.testing.assert_array_equal(selected.aux["mean"], saved.aux["mean"][selected.round])


@pytest.mark.parametrize("pool", [False, True])
def test_unknown_one_hot_rows_are_recorded_as_unknown(pool):
    def designer(sample, *, key):
        return jnp.zeros((3, 2, 20) if pool else (2, 20))

    class Norm(BatchLoss):
        def __call__(self, x, *, key):
            return jnp.square(x).sum((-2, -1)), {}

    values, aux = Refolded(designer, Norm())(jnp.zeros((3, 2)), key=jax.random.split(jax.random.key(47), 3))
    np.testing.assert_array_equal(values, 0)
    np.testing.assert_array_equal(aux["sequence"], 20)


def test_sequence_pool_keeps_finite_winners_their_metrics_and_first_ties():
    def designer(sample, *, key):
        return DesignedSequence(jax.nn.one_hot(sample, 20), {"letters": sample, "shared": jnp.float32(7)})

    class Indices(BatchLoss):
        def __call__(self, x, *, key):
            indices = x.argmax(-1)
            random = jax.vmap(jax.random.uniform)(key)
            values = indices.sum(-1).astype(jnp.float32) + random
            values = jnp.where(indices[:, 0] == 19, jnp.nan, values)
            return values, {"letters": indices, "random": random, "shared": jnp.arange(5)}

    samples = jnp.array([[[0, 0], [1, 1], [2, 2]], [[5, 5], [1, 1], [3, 3]], [[19, 0], [2, 2], [1, 1]], [[1, 1]] * 3])
    keys = jax.random.split(jax.random.key(60), 4)
    values, aux = eqx.filter_jit(lambda x, k: Refolded(designer, Indices())(x, key=k))(samples, keys)
    winners = np.array([0, 1, 2, 0])
    expected = np.asarray(samples)[np.arange(4), winners]
    np.testing.assert_array_equal(aux["sequence_index"], winners)
    np.testing.assert_array_equal(aux["sequence"], expected)
    np.testing.assert_array_equal(aux["loss"]["letters"], expected)
    np.testing.assert_array_equal(aux["designer"]["letters"], expected)
    np.testing.assert_array_equal(aux["designer"]["shared"], 7)
    np.testing.assert_array_equal(aux["loss"]["shared"], np.tile(np.arange(5), (4, 1)))
    np.testing.assert_allclose(values, expected.sum(-1) + aux["loss"]["random"], rtol=1e-6)
    native_values, _ = Refolded(lambda sample, key: jax.nn.one_hot(sample[0], 20), Indices())(samples, key=keys)
    np.testing.assert_array_equal(np.asarray(values)[[0, 3]], np.asarray(native_values)[[0, 3]])


def test_sequence_pool_resampling_draws_fresh_alternatives_and_keeps_the_best_per_backbone():
    def designer(sample, *, key):
        alternatives = jax.random.randint(key, (2, 2), 1, 20)
        indices = jnp.concatenate((jnp.zeros((1, 2), jnp.int32), alternatives))
        return DesignedSequence(jax.nn.one_hot(indices, 20), {"letters": indices})

    class Indices(BatchLoss):
        def __call__(self, x, *, key):
            return -x.argmax(-1).sum(-1).astype(jnp.float32), {}

    candidates = Candidates(np.zeros((3, 2), np.float32), np.zeros(3), {}, np.array([2, 0, 1]), np.array([4, 3, 2]))
    oracle = Refolded(designer, Indices())
    key, n = jax.random.key(62), 5
    full_values, full_aux = oracle(jnp.repeat(candidates.samples, n, axis=0), key=jax.random.split(key, 3 * n))
    grouped = np.asarray(full_values).reshape(3, n)
    draws = np.argmin(grouped, axis=1)
    values = grouped[np.arange(3), draws]
    order = np.argsort(values, kind="stable")
    selected = (np.arange(3) * n + draws)[order]
    result = oracle.resample(candidates, n, key=key, batch_size=2)
    np.testing.assert_array_equal(result.values, values[order])
    np.testing.assert_array_equal(result.aux["sequence"], np.asarray(full_aux["sequence"])[selected])
    np.testing.assert_array_equal(result.aux["sequence"], result.aux["designer"]["letters"])
    np.testing.assert_array_equal(result.round, candidates.round[order])
    np.testing.assert_array_equal(result.index, candidates.index[order])
    assert np.all(result.aux["sequence_index"] > 0)


def test_from_rounds_accepts_a_single_pass_iterator():
    records = []
    expected = beam_search(Walk(), Distance(), key=jax.random.key(48), checkpoints=(2, 4), on_round=records.append)
    actual = BeamSearchResult.from_rounds(record for record in records)
    np.testing.assert_array_equal(actual.steps, expected.steps)
    np.testing.assert_array_equal(actual.values, expected.values)
    with pytest.raises(ValueError, match="at least one"):
        BeamSearchResult.from_rounds(iter(()))


def test_numpy_integer_controls_are_static_and_fractional_controls_are_rejected():
    result = beam_search(
        Walk(),
        Distance(),
        key=jax.random.key(49),
        checkpoints=np.array([2, 4], dtype=np.int64),
        beam_width=np.int64(2),
        n_branch=np.int64(3),
        batch_size=np.int64(4),
        reward_batch_size=np.int64(4),
    )
    assert result.best(np.int64(2)).values.shape == (2,)
    with pytest.raises(ValueError, match="integer"):
        beam_search(Walk(), Distance(), key=jax.random.key(0), checkpoints=(1.5, 4))
    with pytest.raises(ValueError, match="integer"):
        beam_search(Walk(), Distance(), key=jax.random.key(0), checkpoints=(4,), reward_batch_size=1.5)
