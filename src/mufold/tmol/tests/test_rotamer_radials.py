import os
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import Beta2016, ScoreFunction, prepare
from mufold.tmol._rotamer_radials import RotamerRadialBuilder
from mufold.tmol._rotamer_tables import TableRequest
from mufold.tmol._rotamer_waters import RotamerWaterBuilder
from mufold.tmol.packing import _PairScore
from mufold.tmol.tests.test_hbond import fixture
from mufold.tmol.tests.test_nonbonded import structure

pytestmark = pytest.mark.usefixtures("on_cpu")


def _bridge_shift(system):
    lk = system.scorer.lkball
    xyz = np.asarray(system.coordinates)
    waters, valid = np.asarray(lk.waters(system.coordinates)), np.asarray(lk.water_valid)
    a, b = system.topology.atom_maps
    for i in a:
        for j in b:
            for si in np.flatnonzero(valid[i]):
                for sj in np.flatnonzero(valid[j]):
                    shift = waters[i, si] - waters[j, sj]
                    distance = np.linalg.norm(xyz[i] - xyz[j] - shift)
                    if 3.8 < distance < 4.8:
                        return shift
    raise AssertionError("no polar contact can exercise the native bridge ramp")


def _check_radials(name, beta, monkeypatch, host_reduce=False, query_limit=32):
    from mufold.tmol import _rotamer_radials

    monkeypatch.setattr(_rotamer_radials, "_CONTACT_BATCH_SIZE", 64)
    monkeypatch.setattr(_rotamer_radials, "_MAX_QUERY_PAIRS", query_limit)
    data = fixture(name)
    system = prepare(structure(data), score_function="beta2016")
    assert system.topology is not None
    maps = system.topology.atom_maps
    assert len(maps) == 2
    scorer = (
        system.scorer if beta else ScoreFunction(system.scorer.nonbonded, system.scorer.hbond, system.scorer.cartbonded)
    )
    region = np.zeros(len(system.coordinates), bool)
    region[maps[0]] = True
    model, reverse = _PairScore(scorer, region, ~region), _PairScore(scorer, ~region, region)
    selected = np.asarray([0, len(data["coordinates"]) // 2, len(data["coordinates"]) - 1])
    conformers = [data["coordinates"][selected][:, m] for m in maps]
    conformers[0] = np.concatenate((conformers[0], conformers[0][:1]))
    conformers[1] = np.concatenate((conformers[1], conformers[1][:1] + _bridge_shift(system)))
    n = len(conformers[0])
    width = max(map(len, maps))
    rotamer_offsets = np.asarray([1, 1 + n, 0], np.int32)
    counts = np.asarray([n, n, 1], np.int32)
    coordinates = np.zeros((1 + 2 * n, width, 3), np.float32)
    for r, mapping in enumerate(maps):
        coordinates[rotamer_offsets[r] : rotamer_offsets[r] + n, : len(mapping)] = conformers[r]
    water_builder = RotamerWaterBuilder(cast(Beta2016, system.scorer).lkball, maps)

    def features(poses):
        buffer = coordinates.copy()
        for r, mapping in enumerate(maps):
            buffer[rotamer_offsets[r] : rotamer_offsets[r] + n, : len(mapping)] = poses[r]
        if beta:
            return water_builder(jnp.asarray(buffer), rotamer_offsets, counts, system.coordinates)[1]
        return jnp.asarray(buffer)

    requests = (
        TableRequest(model, 0, 1),
        TableRequest(reverse, 1, 0),
        TableRequest(model, 0, 1, right_current=True),
        TableRequest(model, 0, 1, left_current=True),
        TableRequest(model, 0, 1, left_current=True, right_current=True),
    )
    offsets = np.asarray([0, n * n, 2 * n * n, 2 * n * n + n, 2 * n * n + 2 * n, 2 * n * n + 2 * n + 1], np.int32)
    poses = np.broadcast_to(np.asarray(system.coordinates), (n, n, *system.coordinates.shape)).copy()
    poses[:, :, maps[0]], poses[:, :, maps[1]] = conformers[0][:, None], conformers[1][None, :]

    def reference(xyz):
        nb = model.nonbonded.values(xyz)
        if beta:
            assert model.lkball is not None
            return jnp.concatenate((nb, model.lkball.values(xyz)))
        return nb

    expected = np.asarray(jax.jit(jax.vmap(reference))(jnp.asarray(poses.reshape(-1, *system.coordinates.shape))))
    if beta:
        assert np.max(expected[:, -1]) > 0.1
    builder = RotamerRadialBuilder(scorer, maps, host_reduce=host_reduce)

    def collect(output):
        if not builder.stage_host_reduce:
            return np.asarray(output)
        parts = tuple(value for _, value in builder.pending_values)
        values = jax.device_get(jnp.concatenate(parts)) if parts else np.empty(0, np.float32)
        return builder.reduce(np.zeros(int(offsets[-1]), np.float32), values)

    point_features = features(conformers)
    for column, term in enumerate([0, 1, 2, 3, *([10, 11, 12, 13] if beta else [])]):
        weights = jnp.zeros_like(scorer.weights).at[term].set(1)
        output, replacements = builder.evaluate(
            requests, {}, conformers, rotamer_offsets, offsets, point_features, int(offsets[-1]), weights
        )
        actual = collect(output)
        table = actual[: n * n].reshape(n, n)
        np.testing.assert_allclose(table, expected[:, column].reshape(n, n), atol=2e-4, rtol=3e-5)
        np.testing.assert_allclose(actual[n * n : 2 * n * n].reshape(n, n), table.T, atol=2e-4, rtol=3e-5)
        np.testing.assert_allclose(actual[2 * n * n : 2 * n * n + n], table[:, -1], atol=2e-4, rtol=3e-5)
        np.testing.assert_allclose(actual[2 * n * n + n : offsets[-2]], table[-1], atol=2e-4, rtol=3e-5)
        np.testing.assert_allclose(actual[offsets[-2]], table[-1, -1], atol=2e-4, rtol=3e-5)
        if column < 4:
            np.testing.assert_allclose(
                np.diag(table)[:3], data["interface_values"][selected, column], atol=2e-4, rtol=3e-5
            )
        assert builder.last_launches > 1
        assert len(cast(_PairScore, replacements[0]).nonbonded.pair_i) == 0
        assert len(model.nonbonded.pair_i) > 0
    moved = conformers[0], conformers[1] + 100
    far, _ = builder.evaluate(requests, {}, moved, rotamer_offsets, offsets, features(moved), int(offsets[-1]), weights)
    assert builder.last_contacts == 0
    np.testing.assert_array_equal(collect(far), 0)
    return builder


@pytest.mark.parity
@pytest.mark.parametrize("name", ["sp2", "sp3", "ring"])
@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("host_reduce", [False, True])
def test_shared_radial_tables_match_native_and_live_geometry(name, beta, host_reduce, monkeypatch):
    _check_radials(name, beta, monkeypatch, host_reduce)


def test_large_sparse_output_falls_back_without_an_intermediate_transfer(monkeypatch):
    from mufold.tmol import _rotamer_radials

    monkeypatch.setattr(_rotamer_radials, "_MAX_EMITTED_CONTACTS", 64)
    _check_radials("sp2", True, monkeypatch, host_reduce=True)


def test_cached_contact_shells_rescore_live_weights_and_coordinates(monkeypatch):
    builder = _check_radials("sp2", True, monkeypatch, host_reduce=True, query_limit=4096)
    assert builder.pair_contacts.hits > 0


@pytest.mark.skipif("mps" not in os.environ.get("JAX_PLATFORMS", ""), reason="requires explicit MPS execution")
@pytest.mark.parametrize("name", ["sp2", "sp3", "ring"])
def test_shared_radial_tables_on_actual_metal(name, monkeypatch):
    with jax.default_device(jax.devices("mps")[0]):
        _check_radials(name, True, monkeypatch, host_reduce=True)


@pytest.mark.skipif("mps" not in os.environ.get("JAX_PLATFORMS", ""), reason="requires explicit MPS execution")
def test_cached_contact_shells_rescore_on_actual_metal(monkeypatch):
    with jax.default_device(jax.devices("mps")[0]):
        builder = _check_radials("sp2", True, monkeypatch, host_reduce=True, query_limit=4096)
        assert builder.pair_contacts.hits > 0
