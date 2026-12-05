import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol._radial_parameters import RadialParameters
from mufold.tmol.nonbonded import Nonbonded, database
from mufold.tmol.potentials import lj_score, lk_directed_score

pytestmark = pytest.mark.usefixtures("on_cpu")


def test_prepared_all_atom_type_pairs_preserve_values_and_distance_gradients():
    count = len(database()["atom_types"])
    source = Nonbonded(np.arange(count), np.zeros(count), np.full((count, count), 5), np.full((count, count), 5))
    prepared = RadialParameters(source)
    i, j, distance = np.meshgrid(
        np.arange(count), np.arange(count), np.asarray([0.2, 1, 2.5, 3.7, 4.2, 4.5, 5.9, 6, 6.1]), indexing="ij"
    )
    i, j, distance = (
        jnp.asarray(i.reshape(-1)),
        jnp.asarray(j.reshape(-1)),
        jnp.asarray(distance.reshape(-1), jnp.float32),
    )
    left, right = ({k: v[index] for k, v in source.type_params.items()} for index in (i, j))

    def original(r, path):
        atr, rep = lj_score(r, path, left, right, source.lj_globals)
        return jnp.stack(
            (
                atr,
                rep,
                lk_directed_score(r, path, left, right, source.lj_globals),
                lk_directed_score(r, path, right, left, source.lj_globals),
            ),
            -1,
        )

    def cached(r, path):
        atr, rep = prepared.lj_score(r, path, i, j)
        return jnp.stack((atr, rep, prepared.directed(r, path, i, j), prepared.directed(r, path, j, i)), -1)

    weights = jnp.asarray([0.8, 0.33, 0.4, 0.7])
    expected_gradient = jax.jit(jax.grad(lambda r, p: jnp.sum(original(r, p) * weights)))
    actual_gradient = jax.jit(jax.grad(lambda r, p: jnp.sum(cached(r, p) * weights)))
    for path in (3, 4, 5):
        np.testing.assert_allclose(
            jax.jit(cached)(distance, path), jax.jit(original)(distance, path), atol=2e-4, rtol=3e-5
        )
        np.testing.assert_allclose(
            actual_gradient(distance, path), expected_gradient(distance, path), atol=0.001, rtol=5e-5
        )


@pytest.mark.parametrize("interface", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_heavy_only_solvation_retains_all_other_pair_energies_and_gradients(interface, prepared):
    count = len(database()["atom_types"])
    rng = np.random.default_rng(63)
    paths = np.full((count, count), 5, np.int32)
    np.fill_diagonal(paths, 0)
    source = Nonbonded(np.arange(count), rng.normal(0, 0.2, count), paths, paths)
    if interface:
        region = np.arange(count) % 2 == 0
        source = source.interface(region, ~region)
    radial = RadialParameters(source) if prepared else None
    i, j = np.asarray(source.pair_i), np.asarray(source.pair_j)
    hydrogen = np.asarray(source.type_params["is_hydrogen"])
    keep = ~(hydrogen[i] | hydrogen[j])
    heavy = jnp.asarray(i[keep]), jnp.asarray(j[keep])
    xyz = jnp.asarray(rng.normal(0, 4, (count, 3)), jnp.float32)
    weights = jnp.asarray([0.8, 0.33, 0.4, 0.7])

    def reference(x):
        values = source.sparse_values(x, radial=radial)
        return jnp.dot(weights, values), values

    def compact(x):
        values = source.sparse_values(x, radial=radial, isotropic_pairs=heavy)
        return jnp.dot(weights, values), values

    expected = jax.jit(jax.value_and_grad(reference, has_aux=True))(xyz)
    actual = jax.jit(jax.value_and_grad(compact, has_aux=True))(xyz)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=0.003, rtol=3e-5)
