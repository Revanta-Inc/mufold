import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import TERMS, HBond, prepare
from mufold.tmol.hbond import _polynomial, _polynomial_table, hbond_database

from ._fixtures import load_fixture
from .test_nonbonded import structure

CASES = ("sp2", "sp3", "ring", "peptide")
pytestmark = pytest.mark.usefixtures("on_cpu")


def fixture(name):
    return load_fixture("hbond", name)


def scorer(data, tile_size=32):
    return HBond(len(data["atom_type"]), data["donors"], data["acceptors"], data["hbond_paths"], tile_size=tile_size)


@eqx.filter_jit
def evaluate(system, xyz):
    return jax.value_and_grad(system)(xyz)


@pytest.mark.parity
@pytest.mark.parametrize("name", CASES)
def test_energies_and_all_coordinate_gradients(name):
    data = fixture(name)
    system = scorer(data)
    actual, gradient = jax.vmap(lambda x: evaluate(system, x))(jnp.asarray(data["coordinates"]))
    np.testing.assert_allclose(actual, data["values"][:, -1], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(gradient, data["gradients"][:, -1], atol=3e-5, rtol=3e-5)


@pytest.mark.parity
@pytest.mark.parametrize("name", CASES)
def test_preparation_bases_and_interface_gradients(name):
    data = fixture(name)
    prepared = prepare(structure(data))
    hbond = prepared.scorer.hbond
    np.testing.assert_array_equal(hbond.donors[: hbond.n_donors], data["donors"])
    np.testing.assert_array_equal(hbond.acceptors[: hbond.n_acceptors], data["acceptors"])
    interface = prepared.scorer.interface(data["region"], ~data["region"]).hbond
    actual, gradient = jax.vmap(lambda x: evaluate(interface, x))(jnp.asarray(data["coordinates"]))
    np.testing.assert_allclose(actual, data["interface_values"][:, -1], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(gradient, data["interface_term_gradients"][:, -1], atol=3e-5, rtol=3e-5)


def test_unified_score_uses_explicit_hbond_weight():
    data = fixture("sp2")
    weights = np.array([0, 0, 0, 0, 2, 0, 0, 0, 0, 0], np.float32)
    system = prepare(structure(data), weights=weights, score_function="subset")
    actual, gradient = evaluate(system.scorer, system.coordinates)
    np.testing.assert_allclose(actual, 2 * data["values"][0, -1], atol=3e-5, rtol=3e-5)
    np.testing.assert_allclose(gradient, 2 * data["gradients"][0, -1], atol=5e-5, rtol=3e-5)
    assert tuple(system.scorer.terms(system.coordinates)) == TERMS
    np.testing.assert_allclose(system.scorer.values(system.coordinates)[4], data["values"][0, -1], atol=2e-5)
    with pytest.raises(ValueError, match="ten finite"):
        prepare(structure(data), weights=np.ones(4), score_function="subset")


@pytest.mark.parity
@pytest.mark.parametrize("name", CASES)
def test_all_five_terms_and_weighted_gradients_together(name):
    data = fixture(name)
    prepared = prepare(structure(data), weights=np.array([1, 0.55, 1, 1, 1, 0, 0, 0, 0, 0]), score_function="subset")
    for system, key in (
        (prepared.scorer, ""),
        (prepared.scorer.interface(data["region"], ~data["region"]), "interface_"),
    ):
        xyz = jnp.asarray(data["coordinates"])
        values = eqx.filter_jit(lambda s, x: jax.vmap(s.values)(x))(system, xyz)
        actual, gradient = jax.vmap(lambda x, system=system: evaluate(system, x))(xyz)
        weights = np.asarray(system.weights)[:5]
        expected_gradient = data["interface_gradients"] if key else data["weighted_gradients"]
        np.testing.assert_allclose(values[:, :5], data[f"{key}values"], atol=2e-4, rtol=2e-5)
        np.testing.assert_allclose(actual, data[f"{key}values"] @ weights, atol=2e-4, rtol=2e-5)
        # Clashes amplify cancellation in the summed repulsive forces.
        np.testing.assert_allclose(gradient, expected_gradient, atol=1e-3, rtol=2e-5)


def test_tiling_padding_translation_rotation_and_autodiff():
    data = fixture("sp2")
    xyz = jnp.asarray(data["coordinates"][3])
    base, derivative = evaluate(scorer(data), xyz)
    for tile in (1, 3, 17):
        actual, gradient = eqx.filter_jit(lambda s, x: jax.value_and_grad(s.tiled_value)(x))(scorer(data, tile), xyz)
        np.testing.assert_allclose(actual, base, atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(gradient, derivative, atol=2e-6, rtol=2e-5)
        assert np.isfinite(gradient).all()
    rotation = jnp.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], jnp.float32)
    transformed, gradient = evaluate(scorer(data), xyz @ rotation.T + jnp.array([2, -1, 3]))
    np.testing.assert_allclose(transformed, base, atol=3e-5, rtol=3e-5)
    np.testing.assert_allclose(gradient @ rotation, derivative, atol=3e-5, rtol=3e-5)
    np.testing.assert_allclose(derivative.sum(0), 0, atol=2e-6)


def test_excluded_pairs_and_empty_families_have_finite_zero_gradients():
    data = fixture("sp2")
    xyz = jnp.asarray(data["coordinates"][0])
    excluded = np.full_like(data["hbond_paths"], 4)
    for donors, acceptors, paths in (
        (data["donors"], data["acceptors"], excluded),
        (np.empty((0, 3), np.int32), data["acceptors"], data["hbond_paths"][:0]),
        (data["donors"], np.empty((0, 5), np.int32), data["hbond_paths"][:, :0]),
    ):
        system = HBond(len(xyz), donors, acceptors, paths)
        value, gradient = evaluate(system, xyz)
        np.testing.assert_array_equal(value, 0)
        np.testing.assert_array_equal(gradient, 0)


def test_reference_interresidue_ordinal_count_pair_quirk_is_preserved():
    data = fixture("peptide")
    h = np.flatnonzero((data["atom_name"] == "HZ1") & (data["res_id"] == 2))[0]
    a = np.flatnonzero((data["atom_name"] == "OD1") & (data["res_id"] == 3))[0]
    donor = np.flatnonzero(data["donors"][:, 0] == h)[0]
    acceptor = np.flatnonzero(data["acceptors"][:, 0] == a)[0]
    assert data["paths"][h, a] == 5
    assert data["hbond_paths"][donor, acceptor] < 5
    prepared = prepare(structure(data))
    np.testing.assert_array_equal(
        prepared.scorer.hbond.eligible[: len(data["donors"]), : len(data["acceptors"])], data["hbond_paths"] >= 5
    )


@pytest.mark.parametrize("name", ["AHdist", "cosBAH", "cosAHD"])
def test_polynomial_basis_conversion_matches_original_double_precision_table(name):
    source = hbond_database()["polynomials"][name]
    coefficients = np.asarray(source["coeffs"])
    ranges, bounds = np.asarray(source["range"]), np.asarray(source["bound"])
    table = _polynomial_table(source)
    low, high = ranges[..., 0].astype(np.float32), ranges[..., 1].astype(np.float32)
    grid = np.linspace(0, 1, 65)[:, None, None]
    x = np.concatenate(
        (
            (low + grid * (high - low)).astype(np.float32),
            np.stack(
                (
                    np.nextafter(low, -np.inf),
                    low,
                    np.nextafter(low, np.inf),
                    np.nextafter(high, -np.inf),
                    high,
                    np.nextafter(high, np.inf),
                )
            ),
        )
    )
    y = np.broadcast_to(coefficients[..., 0], x.shape).copy()
    dy = np.zeros_like(y)
    for i in range(1, 11):
        dy = dy * x + y
        y = y * x + coefficients[..., i]
    below, above = x < ranges[..., 0], x > ranges[..., 1]
    expected = np.where(below, bounds[..., 0], np.where(above, bounds[..., 1], y))
    expected_derivative = np.where(below | above, 0, dy)
    actual, derivative = jax.jit(
        jax.vmap(lambda t: jax.jvp(lambda z: _polynomial(z, table), (t,), (jnp.ones_like(t),)))
    )(jnp.asarray(x))
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)
    np.testing.assert_allclose(derivative, expected_derivative, atol=1e-5, rtol=1e-5)
