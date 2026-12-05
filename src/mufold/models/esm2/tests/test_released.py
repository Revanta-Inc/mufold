import time
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest
import tensorferry as tf
from tensorferry import exists, is_url, join

from mufold.models.esm2 import embed_sequence, load_esm2
from mufold.models.esm2.weights import CHECKPOINTS, fetch
from mufold.weights import repo_path

from ._fixtures import load_fixture, names, needs

pytestmark = [pytest.mark.parity, needs("released")]

TOLERANCE = {"esm2_t6_8M_UR50D": 1e-4, "esm2_t33_650M_UR50D": 5e-4}
WEIGHTS = repo_path("esm2")


def available_checkpoint(name: str) -> str | Path | None:
    if is_url(WEIGHTS):
        suffix = ".safetensors.index.json" if CHECKPOINTS[name].sharded else ".safetensors"
        location = join(WEIGHTS, name + suffix)
        if exists(location):
            return location
    else:
        try:
            return fetch(name, WEIGHTS, verify=False, local_only=True)
        except FileNotFoundError:
            pass
    return None


def released_checkpoint(name: str) -> str | Path:
    checkpoint = available_checkpoint(name)
    if checkpoint is None:
        pytest.skip(f"missing released checkpoint for {name}")
    return checkpoint


@pytest.mark.parametrize("name", sorted(TOLERANCE))
def test_released_embeddings_match_extract_esm_embedding(name, fp32_reference):
    if name not in names("released"):
        pytest.skip(f"no released fixture for {name}")
    if name == "esm2_t33_650M_UR50D":
        pytest.importorskip("safetensors")
    source = released_checkpoint(name)

    fx = load_fixture("released", name)
    model = load_esm2(source, name=name)
    assert model.config == CHECKPOINTS[name].config
    embed = eqx.filter_jit(embed_sequence)
    for label, sequence in zip(fx["meta.labels"], fx["meta.sequences"], strict=True):
        expected = fx[f"out.{label}"]
        got = np.asarray(jax.block_until_ready(embed(model, str(sequence))))[0]
        assert got.shape == expected.shape
        np.testing.assert_allclose(got, expected, atol=TOLERANCE[name], rtol=1e-3)


@pytest.mark.slow
def test_650m_forward_cost():
    name = "esm2_t33_650M_UR50D"
    source = released_checkpoint(name)
    fx = load_fixture("released", name)
    sequence = str(max(fx["meta.sequences"], key=len))
    model = load_esm2(source, name=name)
    embed = eqx.filter_jit(embed_sequence)
    jax.block_until_ready(embed(model, sequence))
    start = time.perf_counter()
    out = jax.block_until_ready(embed(model, sequence))
    elapsed = time.perf_counter() - start
    assert out.shape == (1, len(sequence) + 2, 1280)
    assert elapsed < 120, f"a {len(sequence)}-residue forward took {elapsed:.1f}s"


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_every_released_key_lands_on_a_slot(name):
    from mufold.convert import tree_keys
    from mufold.models.esm2.model import build
    from mufold.models.esm2.weights import UNUSED_KEYS

    source = released_checkpoint(name)
    published = set(tf.index(source))
    wanted = {key for key, _ in tree_keys(build(CHECKPOINTS[name].config))}
    assert wanted - published == set(), "the port asks for keys the checkpoint lacks"
    assert published - wanted == set(UNUSED_KEYS), "undeclared keys in the checkpoint"
