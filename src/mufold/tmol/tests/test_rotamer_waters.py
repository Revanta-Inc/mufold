import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol._rotamer_waters import RotamerWaterBuilder
from mufold.tmol.tests.test_packing import packing_system

pytestmark = pytest.mark.usefixtures("on_cpu")


def _check_water_cache():
    _, system = packing_system("catalog")
    maps = system.topology.atom_maps
    original = np.asarray(system.coordinates)
    shifted = original + np.random.default_rng(73).normal(0, 0.02, original.shape).astype(np.float32)
    width = max(map(len, maps))
    offsets = np.r_[1, 1 + np.cumsum(np.full(len(maps), 2))].astype(np.int32)
    offsets[-1] = 0
    counts = np.r_[np.full(len(maps), 2), 1].astype(np.int32)
    coordinates = np.zeros((1 + 2 * len(maps), width, 3), np.float32)
    for r, mapping in enumerate(maps):
        coordinates[offsets[r] : offsets[r] + 2, : len(mapping)] = np.stack((shifted[mapping], original[mapping]))
    builder = RotamerWaterBuilder(system.scorer.lkball, maps)
    for translation in (np.zeros(3, np.float32), np.asarray([2, -1, 0.5], np.float32)):
        _, features = builder(
            jnp.asarray(coordinates + translation), offsets, counts, jnp.asarray(original + translation)
        )
        features = np.asarray(features)
        for phase in range(2):
            assignment = (np.arange(len(maps)) + phase) % 2
            pose = original.copy()
            for r, mapping in enumerate(maps):
                pose[mapping] = coordinates[offsets[r] + assignment[r], : len(mapping)] + translation
            expected = np.asarray(system.scorer.lkball.waters(jnp.asarray(pose)))
            for r, mapping in enumerate(maps):
                actual = features[offsets[r] + assignment[r], : len(mapping), 3:].reshape(-1, 4, 3)
                np.testing.assert_allclose(actual, expected[mapping], atol=3e-5, rtol=1e-6)
    assert len(builder.cache) == 1


def test_all_templates_reuse_topology_and_update_live_rotamer_waters():
    _check_water_cache()


@pytest.mark.skipif("mps" not in os.environ.get("JAX_PLATFORMS", ""), reason="requires explicit MPS execution")
def test_all_templates_reuse_rotamer_waters_on_actual_metal():
    with jax.default_device(jax.devices("mps")[0]):
        _check_water_cache()
