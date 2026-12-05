from types import SimpleNamespace
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import DesignedSequence, InverseFolding


def test_pool_forwards_the_key_and_count_once_and_marks_original_metrics_unavailable():
    calls = []

    def sampler(sample, *, key, num_sequences):
        calls.append((jax.random.key_data(key), num_sequences))
        sequence = jax.nn.one_hot(jnp.tile(jnp.array([3, 4]), (num_sequences, 1)), 20)
        return DesignedSequence(sequence, {"log_probability": -jnp.arange(num_sequences, dtype=jnp.float32)})

    sample = SimpleNamespace(sequence=jax.nn.one_hot(jnp.array([0, 1]), 20))
    key = jax.random.key(0)
    result = InverseFolding(sampler, num_sequences=3, include_original=True)(sample, key=key)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], jax.random.key_data(key))
    assert calls[0][1] == 3
    np.testing.assert_array_equal(result.sequence.argmax(-1), [[0, 1], [3, 4], [3, 4], [3, 4]])
    assert np.isnan(result.aux["log_probability"][0])
    np.testing.assert_array_equal(result.aux["log_probability"][1:], [0, -1, -2])
    assert np.isnan(result.aux["mean_log_probability"]).all()


class Sampler(eqx.Module):
    logits: jax.Array

    def __call__(self, sample, *, key, num_sequences):
        sequence = jax.random.categorical(key, self.logits, shape=(num_sequences, len(sample)))
        return DesignedSequence(jax.nn.one_hot(sequence, 20), {})


def test_jitted_vmap_reads_backend_parameters_and_supports_samples_without_sequences(on_cpu):
    sampler = Sampler(jnp.full(20, -100.0).at[0].set(100))
    designer = InverseFolding(sampler, num_sequences=cast(int, np.int64(2)))
    samples = jnp.zeros((3, 4, 3))
    keys = jax.random.split(jax.random.key(1), 3)
    evaluate = eqx.filter_jit(lambda d: jax.vmap(lambda s, k: d(s, key=k))(samples, keys))
    first = evaluate(designer)
    changed = eqx.tree_at(lambda d: d.sampler.logits, designer, jnp.full(20, -100.0).at[19].set(100))
    second = evaluate(changed)
    assert first.sequence.shape == (3, 2, 4, 20)
    np.testing.assert_array_equal(first.sequence.argmax(-1), 0)
    np.testing.assert_array_equal(second.sequence.argmax(-1), 19)
    assert all(np.isnan(value).all() for value in second.aux.values())


def test_including_an_original_requires_a_matching_sample_sequence():
    sampler = Sampler(jnp.zeros(20))
    with pytest.raises(ValueError, match=r"include_original requires sample\.sequence"):
        InverseFolding(sampler, include_original=True)(jnp.zeros((2, 3)), key=jax.random.key(2))


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_pool_rejects_invalid_draw_counts(count):
    with pytest.raises(ValueError, match="num_sequences must be"):
        InverseFolding(Sampler(jnp.zeros(20)), num_sequences=count)


def test_pool_rejects_invalid_original_flag():
    with pytest.raises(ValueError, match="include_original must be a bool"):
        InverseFolding(Sampler(jnp.zeros(20)), include_original=cast(bool, 1))


@pytest.mark.parametrize("bad_metrics", [False, True])
def test_pool_rejects_backend_results_that_do_not_match_the_draw_count(bad_metrics):
    def sampler(sample, *, key, num_sequences):
        n = num_sequences if bad_metrics else 1
        return DesignedSequence(jnp.zeros((n, 3, 20)), {"log_probability": jnp.zeros(1)})

    with pytest.raises(ValueError, match="num_sequences"):
        InverseFolding(sampler, num_sequences=2)(jnp.zeros((3, 3)), key=jax.random.key(3))
