import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import AtomArray, BondList, BondType

from mufold.tmol import Nonbonded, prepare
from mufold.tmol.nonbonded import TERMS, database

from ._fixtures import load_fixture

pytestmark = pytest.mark.usefixtures("on_cpu")


def fixture(name="charged_complex"):
    return load_fixture("", name)


def scorer(data, tile_size=32):
    return Nonbonded(data["atom_type"], data["charges"], data["paths"], data["elec_paths"], tile_size=tile_size)


def structure(data):
    atoms = AtomArray(len(data["atom_type"]))
    for name in ("atom_name", "res_name", "chain_id", "res_id", "ins_code", "element", "hetero", "tmol_residue_type"):
        atoms.set_annotation(name, data[name])
    atoms.coord = data["coordinates"][0].copy()
    edges = np.column_stack((data["bonds"], np.full(len(data["bonds"]), BondType.SINGLE)))
    atoms.bonds = BondList(len(atoms), edges)
    return atoms


@eqx.filter_jit
def evaluate(system, coordinates):
    return system.values(coordinates), jax.jacrev(system.values)(coordinates)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["charged_complex", "aromatic_complex"])
def test_full_pose_terms_and_coordinate_gradients(name):
    data = fixture(name)
    system = scorer(data)
    actual, gradient = jax.vmap(lambda x: evaluate(system, x))(jnp.asarray(data["coordinates"]))
    np.testing.assert_allclose(actual, data["values"], atol=2e-4, rtol=2e-5)
    np.testing.assert_allclose(gradient, data["gradients"], atol=2e-4, rtol=2e-5)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["charged_complex", "aromatic_complex"])
def test_interface_terms_and_gradient_match_block_pair_reference(name):
    data = fixture(name)
    system = scorer(data)
    interface = system.interface(data["region"], ~data["region"])
    assert np.asarray(system.region_a)[: system.n_atoms].all()
    values, derivatives = jax.vmap(lambda x: evaluate(interface, x))(jnp.asarray(data["coordinates"]))
    gradient = np.einsum("ftnc,t->fnc", np.asarray(derivatives), np.asarray(system.weights))
    np.testing.assert_allclose(values, data["interface_values"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(gradient, data["interface_gradients"], atol=2e-5, rtol=2e-5)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["charged_complex", "aromatic_complex"])
def test_atomarray_preparation_matches_reference_topology_and_typing(name):
    data = fixture(name)
    atoms = structure(data)
    before = atoms.copy()
    prepared = prepare(atoms)
    n = len(atoms)
    table = database()["type_params"]
    for key, actual in prepared.scorer.nonbonded.type_params.items():
        np.testing.assert_array_equal(actual[:n], np.asarray(table[key])[data["atom_type"]].astype(actual.dtype))
    np.testing.assert_array_equal(prepared.scorer.nonbonded.charges[:n], data["charges"])
    np.testing.assert_array_equal(prepared.scorer.nonbonded.paths[:n, :n], data["paths"])
    np.testing.assert_array_equal(prepared.scorer.nonbonded.elec_paths[:n, :n], data["elec_paths"])
    np.testing.assert_array_equal(prepared.coordinates, before.coord)
    np.testing.assert_array_equal(atoms.coord, before.coord)
    np.testing.assert_array_equal(atoms.bonds.as_array(), before.bonds.as_array())
    actual = eqx.filter_jit(lambda s, x: s.nonbonded.values(x))(prepared.scorer, prepared.coordinates)
    np.testing.assert_allclose(actual, data["values"][0], atol=2e-4, rtol=2e-5)


def test_tiling_padding_and_batching_do_not_change_scores_or_gradients():
    data = fixture()
    coordinates = jnp.asarray(data["coordinates"][:2])
    original = jax.vmap(lambda x: evaluate(scorer(data), x))(coordinates)
    for tile in (17, 128):
        tiled = scorer(data, tile)
        actual = eqx.filter_jit(lambda s, x: jax.vmap(lambda y: (s.tiled_values(y), jax.jacrev(s.tiled_values)(y)))(x))(
            tiled, coordinates
        )
        for a, b in zip(actual, original, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-3, rtol=3e-5)
            assert np.isfinite(a).all()


def test_score_is_weighted_named_terms_and_translation_invariant():
    data = fixture()
    system = scorer(data)
    xyz = jnp.asarray(data["coordinates"][0])
    terms = system.terms(xyz)
    assert tuple(terms) == TERMS
    expected = jnp.dot(jnp.stack(list(terms.values())), system.weights)
    np.testing.assert_allclose(system(xyz), expected)
    base, gradient = evaluate(system, xyz)
    translated, _ = evaluate(system, xyz + jnp.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(translated, base, atol=1e-3, rtol=3e-5)
    np.testing.assert_allclose(gradient.sum(axis=1), 0, atol=2e-4)


def test_interface_masks_are_disjoint_and_original_is_unchanged():
    data = fixture()
    system = scorer(data)
    with pytest.raises(ValueError, match="disjoint"):
        system.interface(data["region"], data["region"])
    with pytest.raises(ValueError, match="nonempty boolean"):
        system.interface(np.zeros_like(data["region"]), ~data["region"])
    with pytest.raises(ValueError, match="nonempty boolean"):
        system.interface(data["region"].astype(int), ~data["region"])
    interface = system.interface(data["region"], ~data["region"])
    reverse = system.interface(~data["region"], data["region"])
    xyz = jnp.asarray(data["coordinates"][2])
    np.testing.assert_allclose(interface.values(xyz), reverse.values(xyz))
    assert np.asarray(system.region_a)[: system.n_atoms].all()


def test_complete_atom_preparation_is_independent_of_atom_and_residue_order():
    data = fixture()
    atoms = structure(data)
    atoms.del_annotation("tmol_residue_type")
    reference = prepare(atoms)
    reversed_atoms = atoms[::-1]
    reverse = prepare(reversed_atoms)
    value, gradient = eqx.filter_jit(lambda s, x: jax.value_and_grad(s)(x))(reference.scorer, reference.coordinates)
    reversed_value, reversed_gradient = eqx.filter_jit(lambda s, x: jax.value_and_grad(s)(x))(
        reverse.scorer, reverse.coordinates
    )
    np.testing.assert_allclose(reversed_value, value, atol=1e-3, rtol=2e-5)
    np.testing.assert_allclose(reversed_gradient[::-1], gradient, atol=1e-3, rtol=2e-5)


def test_numbering_gaps_require_explicit_bonds():
    atoms = structure(fixture())
    atoms.res_id[atoms.res_id == 2] = 12
    prepared = prepare(atoms)
    atoms.bonds = None
    with pytest.raises(ValueError, match="numbering gaps"):
        prepare(atoms)
    assert np.isfinite(prepared.scorer(prepared.coordinates))


def test_standard_ordered_peptide_links_can_be_prepared_without_a_bond_list():
    data = fixture()
    atoms = structure(data)
    atoms.bonds = None
    prepared = prepare(atoms)
    np.testing.assert_array_equal(prepared.scorer.nonbonded.paths[: len(atoms), : len(atoms)], data["paths"])


@pytest.mark.parametrize("mutation", ["hydrogens", "duplicates", "unknown", "nonfinite", "bond"])
def test_preparation_rejects_incomplete_or_inconsistent_chemistry(mutation):
    atoms = structure(fixture())
    if mutation == "hydrogens":
        atoms = atoms[atoms.element != "H"]
    elif mutation == "duplicates":
        atoms.atom_name[1] = atoms.atom_name[0]
    elif mutation == "unknown":
        atoms.res_name[atoms.res_id == atoms.res_id[0]] = "UNK"
    elif mutation == "nonfinite":
        atoms.coord[0, 0] = np.nan
    else:
        atoms.bonds.add_bond(0, len(atoms) - 1, BondType.SINGLE)
    with pytest.raises(ValueError, match=r"template|duplicate atom|finite coordinates"):
        prepare(atoms)
