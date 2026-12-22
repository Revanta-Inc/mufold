import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import complete_atoms, prepare
from mufold.tmol.cartbonded import _dihedral
from mufold.tmol.tests.test_nonbonded import structure

from ._fixtures import load_fixture

pytestmark = pytest.mark.usefixtures("on_cpu")


def fixture(name):
    return load_fixture("cartbonded", name)


@eqx.filter_jit
def evaluate(system, coordinates):
    return jax.vmap(lambda x: (system.values(x), jax.jacrev(system.values)(x)))(coordinates)


def planar_atoms(system, coordinates, kind=2):
    quads = np.asarray(coordinates, np.float64)[:, np.asarray(system.indices[kind])]
    a = np.cross(quads[:, :, 0] - quads[:, :, 1], quads[:, :, 1] - quads[:, :, 2])
    b = np.cross(quads[:, :, 3] - quads[:, :, 2], quads[:, :, 1] - quads[:, :, 2])
    sine = np.linalg.norm(np.cross(a, b), axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    mask = np.zeros((len(coordinates), system.n_atoms), bool)
    for frame, selected in enumerate(sine < 0.01):
        mask[frame, np.asarray(system.indices[kind])[selected].ravel()] = True
    return mask


def assert_bonded_gradients(system, coordinates, actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(actual[:, [0, 1, 3]], expected[:, [0, 1, 3]], atol=3e-4, rtol=3e-5)
    # Apply the acos roundoff allowance only to affected torsion atoms.
    for kind, allowance in ((2, 5e-2), (4, 5e-3)):
        planar = planar_atoms(system, coordinates, kind)
        np.testing.assert_allclose(actual[:, kind][~planar], expected[:, kind][~planar], atol=1e-3, rtol=3e-5)
        np.testing.assert_allclose(actual[:, kind][planar], expected[:, kind][planar], atol=allowance, rtol=3e-5)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["catalog", "peptide_split"])
def test_bonded_terms_and_coordinate_gradients(name):
    data = fixture(name)
    system = prepare(structure(data)).scorer.cartbonded
    xyz = jnp.asarray(data["coordinates"])
    values, gradients = evaluate(system, xyz)
    np.testing.assert_allclose(values, data["values"], atol=2e-3, rtol=2e-5)
    assert_bonded_gradients(system, xyz, gradients, data["gradients"])
    region = data["chain_id"] == "C0"
    interface = system.interface(region, ~region)
    values, gradients = evaluate(interface, xyz)
    np.testing.assert_allclose(values, data["interface_values"], atol=2e-4, rtol=2e-5)
    assert_bonded_gradients(interface, xyz, gradients, data["interface_term_gradients"])
    if name == "peptide_split":
        assert np.any(data["interface_values"] > 0.1)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["catalog", "peptide_split"])
def test_bonded_float64_reference_separates_planar_rounding_from_formula_errors(name):
    data = fixture(name)
    with jax.enable_x64():
        system = prepare(structure(data)).scorer.cartbonded
        values, gradients = evaluate(system, jnp.asarray(data["coordinates"], jnp.float64))
    np.testing.assert_allclose(values, data["values_float64"], atol=1e-8, rtol=1e-9)
    np.testing.assert_allclose(gradients, data["gradients_float64"], atol=2e-5, rtol=1e-8)


@pytest.mark.parity
def test_all_terms_and_weighted_gradients_without_disulfides():
    data = fixture("mixed")
    prepared = prepare(structure(data), score_function="subset")
    for system, prefix in (
        (prepared.scorer, ""),
        (prepared.scorer.interface(data["region"], ~data["region"]), "interface_"),
    ):
        values, gradients = evaluate(system, jnp.asarray(data["coordinates"]))
        np.testing.assert_allclose(values[:, :10], data[f"{prefix}values"], atol=3e-4, rtol=2e-5)
        np.testing.assert_array_equal(values[:, 10], 0)
        expected = data[f"{prefix}term_gradients" if prefix else "gradients"]
        np.testing.assert_allclose(gradients[:, :5], expected[:, :5], atol=3e-3, rtol=3e-5)
        assert_bonded_gradients(system.cartbonded, data["coordinates"], gradients[:, 5:10], expected[:, -5:])
        weighted = eqx.filter_jit(lambda s, x: jax.vmap(jax.value_and_grad(s))(x))
        energy, force = weighted(system, jnp.asarray(data["coordinates"]))
        np.testing.assert_allclose(
            energy, data[f"{prefix}values"] @ np.asarray(system.weights)[:10], atol=5e-4, rtol=2e-5
        )
        expected_force = data[f"{prefix}gradients" if prefix else "weighted_gradients"]
        planar = planar_atoms(system.cartbonded, data["coordinates"])
        np.testing.assert_allclose(np.asarray(force)[~planar], expected_force[~planar], atol=3e-3, rtol=3e-5)
        np.testing.assert_allclose(np.asarray(force)[planar], expected_force[planar], atol=3e-2, rtol=3e-5)


def test_atom_order_invariance_and_observed_coordinate_vjp():
    data = fixture("mixed")
    atoms = structure(data)
    prepared = prepare(atoms)
    reversed_system = prepare(atoms[::-1])
    original, original_grad = evaluate(prepared.scorer.cartbonded, jnp.asarray(data["coordinates"]))
    values, gradients = evaluate(reversed_system.scorer.cartbonded, jnp.asarray(data["coordinates"][:, ::-1]))
    np.testing.assert_allclose(values, original, atol=2e-4, rtol=2e-5)
    np.testing.assert_allclose(gradients[:, :, ::-1], original_grad, atol=1e-4, rtol=2e-5)
    partial = atoms[data["observed"]]
    completed = complete_atoms(partial)
    system = prepare(completed.atoms, score_function="subset").scorer
    value, gradient = eqx.filter_jit(lambda s, b, x: jax.vmap(jax.value_and_grad(lambda y: s(b(y))))(x))(
        system, completed.builder, jnp.asarray(data["input_coordinates"])
    )
    np.testing.assert_allclose(value, data["completion_values"] @ np.asarray(system.weights)[:10], atol=2e-3, rtol=2e-5)
    np.testing.assert_allclose(gradient, data["completion_gradients"], atol=4e-2, rtol=3e-5)
    assert np.isfinite(value).all()
    assert np.isfinite(gradient).all()
    assert gradient.shape == data["input_coordinates"].shape


def test_planar_torsions_have_native_value_and_finite_analytic_derivatives():
    points = jnp.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, -1, 0]], jnp.float32)
    value, grad = jax.value_and_grad(lambda x: _dihedral(*x))(points)
    np.testing.assert_allclose(value, -np.pi, atol=2e-7)
    assert np.isfinite(grad).all()
    rotated = points.at[3, 1].set(1)
    value, grad = jax.value_and_grad(lambda x: _dihedral(*x))(rotated)
    np.testing.assert_allclose(value, 0, atol=2e-7)
    assert np.isfinite(grad).all()


def test_disjoint_chain_interface_has_zero_bonded_energy_and_force():
    data = fixture("mixed")
    system = prepare(structure(data)).scorer.cartbonded.interface(data["region"], ~data["region"])
    values, gradients = evaluate(system, jnp.zeros_like(jnp.asarray(data["coordinates"])))
    np.testing.assert_array_equal(values, 0)
    np.testing.assert_array_equal(gradients, 0)
