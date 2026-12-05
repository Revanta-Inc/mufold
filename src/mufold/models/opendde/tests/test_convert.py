import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file

from mufold.convert import load_weights
from mufold.convert.load import tree_keys
from mufold.nn.attention import Attention
from mufold.nn.trimul import TriangleMultiplicativeUpdate


@pytest.fixture
def trimul():
    return TriangleMultiplicativeUpdate(4, 4, outgoing=True, key=jax.random.key(0))


def test_sequence_indices_render_as_torch_does():
    key = jax.random.key(0)
    stack = [Attention(4, 4, 4, 2, 2, key=key) for _ in range(2)]
    keys = {name for name, _ in tree_keys(stack)}
    assert "1.linear_q.weight" in keys
    assert "0.linear_o.weight" in keys


def test_round_trip_through_mapping(trimul):
    source = {name: np.asarray(leaf) + 1.0 for name, leaf in tree_keys(trimul)}
    loaded = load_weights(trimul, source)
    for name, leaf in tree_keys(loaded):
        np.testing.assert_array_equal(leaf, source[name])


def test_round_trip_through_safetensors_file(trimul, tmp_path):
    path = tmp_path / "w.safetensors"
    source = {name: np.asarray(leaf) + 2.0 for name, leaf in tree_keys(trimul)}
    save_file(source, str(path))

    loaded = load_weights(trimul, path)
    for name, leaf in tree_keys(loaded):
        np.testing.assert_array_equal(leaf, source[name])


def test_non_strict_tolerates_partial_checkpoints(trimul):
    original = dict(tree_keys(trimul))
    source = {name: np.asarray(leaf) + 3.0 for name, leaf in original.items()}
    del source["linear_a_p.weight"]

    loaded = dict(tree_keys(load_weights(trimul, source, strict=False)))
    np.testing.assert_array_equal(loaded["linear_a_p.weight"], original["linear_a_p.weight"])
    np.testing.assert_array_equal(loaded["linear_g.weight"], source["linear_g.weight"])


def test_dtype_override_casts_on_load(trimul):
    source = {name: np.asarray(leaf) for name, leaf in tree_keys(trimul)}
    loaded = load_weights(trimul, source, dtype=jnp.bfloat16)
    assert all(leaf.dtype == jnp.bfloat16 for _, leaf in tree_keys(loaded))
