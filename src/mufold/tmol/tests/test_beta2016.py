import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.tmol import BETA2016_TERMS, Beta2016, prepare
from mufold.tmol.tests.test_nonbonded import structure

from ._fixtures import load_fixture

pytestmark = pytest.mark.usefixtures("on_cpu")


def fixture(group, name):
    return load_fixture(group, name)


@eqx.filter_jit
def evaluate(scorer, coordinates):
    return jax.vmap(lambda x: (scorer.values(x), jax.jacrev(scorer.values)(x)))(coordinates)


def test_beta2016_provenance_and_compatible_subset():
    data = fixture("lkball", "mixed")
    system = prepare(structure(data), score_function="beta2016")
    assert tuple(system.scorer.terms(system.coordinates)) == BETA2016_TERMS
    with pytest.raises(ValueError, match="score_function"):
        prepare(structure(data), score_function="other")
    with pytest.raises(ValueError, match="twenty-one"):
        prepare(structure(data), score_function="beta2016", weights=np.ones(10))


@pytest.mark.parity
@pytest.mark.parametrize("name", ["mixed", "catalog"])
def test_lkball_scores_water_bridges_and_all_coordinate_derivatives(name):
    data = fixture("lkball", name)
    full = prepare(structure(data), score_function="beta2016").scorer
    assert isinstance(full, Beta2016)
    scorer = full.lkball
    for component, prefix in ((scorer, ""), (scorer.interface(data["region"], ~data["region"]), "interface_")):
        values, gradients = evaluate(component, jnp.asarray(data["coordinates"]))
        np.testing.assert_allclose(values, data[f"{prefix}values"], atol=2e-4, rtol=2e-5)
        expected = data[f"{prefix}term_gradients"] if prefix else data["gradients"]
        np.testing.assert_allclose(gradients, expected, atol=5e-5, rtol=5e-5)
    if name == "catalog":
        assert data["values"][-1, -1] > 0.1
        assert np.max(np.abs(data["gradients"][:, -1])) > 0.1


def test_small_lkball_pair_kernel_matches_tiled_values_and_derivatives():
    data = fixture("fast_relax", "beta2016")
    full = prepare(structure(data), score_function="beta2016").scorer
    assert isinstance(full, Beta2016)
    scorer = full.lkball
    xyz = jnp.asarray(data["coordinates"])
    actual = evaluate(scorer, xyz)
    tiled = eqx.filter_jit(lambda s, x: jax.vmap(lambda y: (s.tiled_values(y), jax.jacrev(s.tiled_values)(y)))(x))(
        scorer, xyz
    )
    for a, b in zip(actual, tiled, strict=True):
        np.testing.assert_allclose(a, b, atol=5e-5, rtol=5e-5)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["mixed", "catalog", "peptide_split"])
def test_statistical_float64_native_parity_including_ideal_rotamer_boundaries(name):
    data = fixture("statistical", name)
    with jax.enable_x64():
        full = prepare(structure(data), score_function="beta2016").scorer
        assert isinstance(full, Beta2016)
        scorer = full.statistical
        values, gradients = evaluate(scorer, jnp.asarray(data["coordinates"], jnp.float64))
        actual_values, actual_gradients = np.asarray(values), np.asarray(gradients)
    np.testing.assert_allclose(actual_values, data["values_float64"], atol=1e-5, rtol=2e-8)
    np.testing.assert_allclose(actual_gradients, data["gradients_float64"], atol=2e-5, rtol=2e-7)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["mixed", "catalog", "peptide_split"])
def test_statistical_float32_perturbed_structures_and_interfaces(name):
    data = fixture("statistical", name)
    full = prepare(structure(data), score_function="beta2016").scorer
    assert isinstance(full, Beta2016)
    scorer = full.statistical
    # Signed-acos roundoff near ideal torsions can switch branches.
    for component, prefix in ((scorer, ""), (scorer.interface(data["region"], ~data["region"]), "interface_")):
        values, gradients = evaluate(component, jnp.asarray(data["coordinates"][1:]))
        expected_values = data[f"{prefix}values"][1:]
        expected_gradients = data[f"{prefix}term_gradients"][1:] if prefix else data["gradients"][1:]
        for term, (atol_e, atol_g) in enumerate(
            ((0.001, 0.04), (2e-5, 5e-5), (2e-5, 5e-5), (0.03, 0.02), (0.0002, 0.007), (3e-6, 0))
        ):
            np.testing.assert_allclose(np.asarray(values)[:, term], expected_values[:, term], atol=atol_e, rtol=2e-5)
            np.testing.assert_allclose(
                np.asarray(gradients)[:, term], expected_gradients[:, term], atol=atol_g, rtol=3e-5
            )
    if name == "peptide_split":
        assert np.any(np.abs(data["interface_values"][:, :2]) > 0.1)


@pytest.mark.parity
def test_full_beta2016_native_terms_and_weighted_coordinate_gradient():
    data = fixture("fast_relax", "beta2016")
    system = prepare(structure(data), score_function="beta2016")
    values, gradients = evaluate(system.scorer, jnp.asarray(data["coordinates"]))
    np.testing.assert_allclose(values[:, :20], data["values"], atol=5e-4, rtol=3e-5)
    np.testing.assert_allclose(gradients[:, :20], data["gradients"], atol=0.005, rtol=5e-5)
    value, gradient = eqx.filter_jit(lambda s, x: jax.value_and_grad(s)(x))(system.scorer, system.coordinates)
    np.testing.assert_allclose(value, data["values"][0] @ np.asarray(system.scorer.weights)[:20], atol=5e-4, rtol=2e-5)
    np.testing.assert_allclose(gradient, data["weighted_gradients"][0], atol=0.005, rtol=5e-5)
