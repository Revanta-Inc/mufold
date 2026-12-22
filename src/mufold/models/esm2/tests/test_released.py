from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest
import tensorferry as tf
from tensorferry import exists, is_url, join

from mufold.convert import tree_keys
from mufold.models.esm2 import build, embed_sequence, load
from mufold.models.esm2.weights import CHECKPOINTS, UNUSED_KEYS, fetch
from mufold.weights import repo_path

from ._fixtures import load_fixture, needs

pytestmark = [pytest.mark.parity, needs("released")]

TOLERANCE = {"esm2_t6_8M_UR50D": 1e-4, "esm2_t33_650M_UR50D": 5e-4}
WEIGHTS = repo_path("esm2")


def released_checkpoint(name: str) -> str | Path:
    if is_url(WEIGHTS):
        suffix = ".safetensors.index.json" if CHECKPOINTS[name].sharded else ".safetensors"
        if exists(location := join(WEIGHTS, name + suffix)):
            return location
    else:
        try:
            return fetch(name, WEIGHTS, verify=False, local_only=True)
        except FileNotFoundError:
            pass
    pytest.skip(f"missing released checkpoint for {name}")


@pytest.mark.parametrize("name", sorted(TOLERANCE))
def test_released_embeddings_match_extract_esm_embedding(name, fp32_reference):
    fx = load_fixture("released", name)
    model = load(released_checkpoint(name), CHECKPOINTS[name].config)
    embed = eqx.filter_jit(embed_sequence)
    for label, sequence in zip(fx["meta.labels"], fx["meta.sequences"], strict=True):
        expected = fx[f"out.{label}"]
        got = np.asarray(jax.block_until_ready(embed(model, str(sequence))))[0]
        assert got.shape == expected.shape
        np.testing.assert_allclose(got, expected, atol=TOLERANCE[name], rtol=1e-3)


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_every_released_key_lands_on_a_slot(name):
    published = set(tf.index(released_checkpoint(name)))
    wanted = {key for key, _ in tree_keys(build(CHECKPOINTS[name].config))}
    assert wanted - published == set(), "the port asks for keys the checkpoint lacks"
    assert published - wanted == set(UNUSED_KEYS), "undeclared keys in the checkpoint"
