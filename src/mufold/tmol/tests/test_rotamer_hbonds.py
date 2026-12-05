import os
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import prepare
from mufold.tmol._rotamer_hbonds import RotamerHBondBuilder
from mufold.tmol._rotamer_tables import TableRequest
from mufold.tmol.packing import _PairScore
from mufold.tmol.tests.test_hbond import fixture
from mufold.tmol.tests.test_nonbonded import structure

pytestmark = pytest.mark.usefixtures("on_cpu")


def _check_sparse_contacts(name, monkeypatch):
    from mufold.tmol import _rotamer_hbonds

    monkeypatch.setattr(_rotamer_hbonds, "_CONTACT_BATCH_SIZE", 64)
    data = fixture(name)
    system = prepare(structure(data))
    assert system.topology is not None
    maps = system.topology.atom_maps
    assert len(maps) == 2
    region = np.zeros(len(system.coordinates), bool)
    region[maps[0]] = True
    model = _PairScore(system.scorer, region, ~region)
    reverse = _PairScore(system.scorer, ~region, region)
    conformers = tuple(data["coordinates"][:, m] for m in maps)
    n = len(conformers[0])
    size = n * n
    requests = (TableRequest(model, 0, 1), TableRequest(reverse, 1, 0), TableRequest(model, 0, 1, right_current=True))
    offsets = np.asarray([0, size, 2 * size, 2 * size + n], np.int32)
    builder = RotamerHBondBuilder(system.scorer.hbond, maps)
    weights = system.scorer.weights.at[4].set(1.7)
    output, replacements = builder.evaluate(
        requests, conformers, offsets, int(offsets[-1]), weights, np.dtype("float32")
    )
    actual = np.asarray(output)
    table = actual[:size].reshape(n, n)
    assert builder.last_contacts > 64
    assert builder.last_launches > 1
    assert len(cast(_PairScore, replacements[0]).hbond.pair_donor) == 0
    assert len(model.hbond.pair_donor) > 0
    assert 2 in replacements
    np.testing.assert_allclose(actual[2 * size : 2 * size + n], table[:, -1], atol=5e-5, rtol=3e-5)
    assert np.max(np.abs(data["interface_values"][:, -1])) > 0.5
    np.testing.assert_allclose(np.diag(table), 1.7 * data["interface_values"][:, -1], atol=5e-5, rtol=3e-5)
    np.testing.assert_allclose(actual[size : 2 * size].reshape(n, n), table.T, atol=5e-5, rtol=3e-5)
    poses = np.broadcast_to(np.asarray(system.coordinates), (n, n, *system.coordinates.shape)).copy()
    poses[:, :, maps[0]] = conformers[0][:, None]
    poses[:, :, maps[1]] = conformers[1][None, :]
    reference = jax.jit(jax.vmap(model.hbond))(jnp.asarray(poses.reshape(-1, *system.coordinates.shape)))
    np.testing.assert_allclose(table, 1.7 * np.asarray(reference).reshape(n, n), atol=5e-5, rtol=3e-5)
    moved = conformers[0], conformers[1] + 100
    far, _ = builder.evaluate(requests, moved, offsets, int(offsets[-1]), weights, np.dtype("float32"))
    assert builder.last_contacts == 0
    np.testing.assert_array_equal(far, 0)
    weights = weights.at[4].set(0.75)
    again, _ = builder.evaluate(requests, conformers, offsets, int(offsets[-1]), weights, np.dtype("float32"))
    np.testing.assert_allclose(
        np.asarray(again)[:size].reshape(n, n), 0.75 * np.asarray(reference).reshape(n, n), atol=5e-5, rtol=3e-5
    )


@pytest.mark.parity
@pytest.mark.parametrize("name", ["sp2", "sp3", "ring"])
def test_sparse_hbond_tables_match_native_nonzero_contacts_and_live_weights(name, monkeypatch):
    _check_sparse_contacts(name, monkeypatch)


@pytest.mark.skipif("mps" not in os.environ.get("JAX_PLATFORMS", ""), reason="requires explicit MPS execution")
@pytest.mark.parametrize("name", ["sp2", "sp3", "ring"])
def test_sparse_hbond_tables_on_actual_metal(name, monkeypatch):
    with jax.default_device(jax.devices("mps")[0]):
        _check_sparse_contacts(name, monkeypatch)
