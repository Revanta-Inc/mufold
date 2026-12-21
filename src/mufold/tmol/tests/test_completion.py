import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.atom_array import BondType
from mufold.tmol import complete_atoms, prepare
from mufold.tmol.nonbonded import database

from ._fixtures import load_fixture
from .test_nonbonded import structure

CASES = ("catalog", "partial", "backup", "collinear")
pytestmark = pytest.mark.usefixtures("on_cpu")


def fixture(name):
    return load_fixture("completion", name)


def input_atoms(data):
    atoms = structure(data)[data["input_indices"]]
    atoms.coord = data["input_coordinates"][0].copy()
    return atoms


def keys(atoms):
    return list(zip(atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.atom_name, strict=True))


def native_order(completed, data):
    original = structure(data)
    lookup = {key: i for i, key in enumerate(keys(original))}
    return np.asarray([lookup[key] for key in keys(completed.atoms)])


@eqx.filter_jit
def evaluate(builder, coordinates, cotangent):
    return jax.value_and_grad(lambda x: jnp.sum(builder(x) * cotangent))(coordinates)


@pytest.mark.parity
@pytest.mark.parametrize("name", CASES)
def test_native_placements_and_vjp_through_added_atoms(name):
    data = fixture(name)
    atoms = input_atoms(data)
    completed = complete_atoms(atoms)
    order = native_order(completed, data)
    coordinates = jnp.asarray(data["input_coordinates"])
    output = eqx.filter_jit(lambda b, x: jax.vmap(b)(x))(completed.builder, coordinates)
    expected = data["coordinates"][:, order]
    np.testing.assert_allclose(output, expected, atol=2e-5, rtol=2e-6)
    cotangent = jnp.asarray(data["cotangent"][order])
    _, gradient = jax.vmap(lambda x: evaluate(completed.builder, x, cotangent))(coordinates)
    np.testing.assert_allclose(gradient, data["vjp"], atol=2e-5, rtol=2e-5)
    np.testing.assert_array_equal(np.asarray(output)[:, completed.input_to_output], data["input_coordinates"])
    np.testing.assert_array_equal(completed.added, data["added"][order])
    assert np.isfinite(gradient).all()
    if name == "backup":
        assert np.any(completed.builder.used_backup)


def test_annotations_bonds_and_source_coordinates_are_preserved():
    data = fixture("partial")
    atoms = input_atoms(data)
    atoms.set_annotation("atom_id", np.arange(len(atoms)) + 100)
    atoms.set_annotation("b_factor", np.full(len(atoms), 20.0))
    atoms.set_annotation("occupancy", np.full(len(atoms), 0.8))
    atoms.set_annotation("label_atom_id", np.asarray([f"source_{i}" for i in range(len(atoms))]))
    atoms.box = np.eye(3, dtype=np.float32) * 100
    before = atoms.copy()
    completed = complete_atoms(atoms)
    output, mapping = completed.atoms, completed.input_to_output
    np.testing.assert_array_equal(atoms.coord, before.coord)
    np.testing.assert_array_equal(atoms.bonds.as_array(), before.bonds.as_array())
    for annotation in atoms.get_annotation_categories():
        np.testing.assert_array_equal(output.get_annotation(annotation)[mapping], atoms.get_annotation(annotation))
    np.testing.assert_array_equal(output.box, atoms.box)
    assert len(np.unique(output.atom_id)) == len(output)
    assert np.all(output.b_factor[completed.added] == 0)
    assert np.all(output.occupancy[completed.added] == 1)
    np.testing.assert_array_equal(
        output.get_annotation("label_atom_id")[completed.added], output.atom_name[completed.added]
    )
    assert output.bonds is not None
    bonds = {tuple(row[:2]): row[2] for row in output.bonds.as_array()}
    for a, b, kind in atoms.bonds.as_array():
        assert bonds[tuple(sorted((mapping[a], mapping[b])))] == kind
    for i in np.flatnonzero(completed.added & (output.element == "H")):
        neighbors, kinds = output.bonds.get_bonds(int(i))
        assert len(neighbors) == 1
        assert kinds[0] == BondType.SINGLE
        assert output.element[neighbors[0]] != "H"
    complete_again = complete_atoms(output)
    assert not complete_again.added.any()
    np.testing.assert_array_equal(complete_again.atoms.coord, output.coord)
    output.coord[0] += 1
    np.testing.assert_array_equal(atoms.coord, before.coord)


def test_completion_is_independent_of_input_order_and_uses_explicit_connectivity():
    atoms = input_atoms(fixture("partial"))
    completed = complete_atoms(atoms)
    reversed_result = complete_atoms(atoms[::-1])
    lookup = dict(zip(keys(reversed_result.atoms), reversed_result.atoms.coord, strict=True))
    np.testing.assert_allclose([lookup[k] for k in keys(completed.atoms)], completed.atoms.coord, atol=1e-6)
    xyz = jnp.asarray(atoms.coord)
    cotangent = jnp.asarray(np.random.default_rng(7).normal(size=completed.atoms.coord.shape), jnp.float32)
    _, grad = evaluate(completed.builder, xyz, cotangent)
    translations = np.array([1, -2, 3], np.float32)
    translated = eqx.filter_jit(lambda b, x: b(x))(completed.builder, xyz + translations)
    np.testing.assert_allclose(translated, completed.atoms.coord + translations, atol=3e-5, rtol=2e-6)
    np.testing.assert_allclose(grad.sum(0), np.asarray(cotangent).sum(0), atol=2e-5)


def test_standard_peptides_can_be_inferred_without_a_bond_list():
    atoms = input_atoms(fixture("partial"))
    explicit = complete_atoms(atoms)
    atoms.bonds = None
    inferred = complete_atoms(atoms, residue_types=[None] * len(explicit.residue_types))
    np.testing.assert_array_equal(inferred.atoms.coord, explicit.atoms.coord)
    assert inferred.atoms.bonds is not None
    assert explicit.atoms.bonds is not None
    np.testing.assert_array_equal(inferred.atoms.bonds.as_array()[:, :2], explicit.atoms.bonds.as_array()[:, :2])


def test_collinear_anchors_use_native_parent_only_jacobian():
    data = fixture("collinear")
    completed = complete_atoms(input_atoms(data))
    cotangent = jnp.zeros_like(jnp.asarray(completed.atoms.coord)).at[completed.builder.added_indices].set(1)
    _, gradient = evaluate(completed.builder, jnp.asarray(data["input_coordinates"][0]), cotangent)
    expected = np.zeros_like(data["input_coordinates"][0])
    expected[int(completed.builder.ancestors[0, 0])] = 1
    np.testing.assert_array_equal(gradient, expected)


def test_coincident_construction_anchors_are_rejected():
    atoms = input_atoms(fixture("collinear"))
    atoms.coord[atoms.atom_name == "CB"] = atoms.coord[atoms.atom_name == "CA"]
    with pytest.raises(ValueError, match="coincident"):
        complete_atoms(atoms)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["partial", "backup"])
def test_complete_inputs_feed_native_differentiable_scoring(name):
    data = fixture(name)
    atoms = input_atoms(data)
    completed = complete_atoms(atoms)
    system = prepare(completed.atoms, weights=np.array([1, 0.55, 1, 1, 1, 0, 0, 0, 0, 0]), score_function="subset")
    objective = eqx.filter_jit(lambda s, b, x: jax.value_and_grad(lambda y: s(b(y)))(x))
    value, gradient = jax.vmap(lambda x: objective(system.scorer, completed.builder, x))(
        jnp.asarray(data["input_coordinates"])
    )
    np.testing.assert_allclose(
        value, data["score_values"] @ np.asarray(system.scorer.weights)[:5], atol=2e-4, rtol=2e-5
    )
    np.testing.assert_allclose(gradient, data["score_gradients"], atol=1e-3, rtol=3e-5)
    assert gradient.shape == data["input_coordinates"].shape
    assert np.isfinite(gradient).all()
    assert np.max(np.abs(gradient)) > 0.1


def test_histidine_completion_requires_a_selected_tautomer():
    data = fixture("catalog")
    full = input_atoms(data)
    neutral = next(
        name
        for name, record in database()["residues"].items()
        if name.split(":")[0] == "HIS" and not record["connections"]
    )
    index = np.flatnonzero(full.get_annotation("tmol_residue_type") == neutral)
    atoms = full[index]
    atoms.del_annotation("tmol_residue_type")
    atoms.bonds = None
    with pytest.raises(ValueError, match="ambiguous histidine"):
        complete_atoms(atoms)
    selected = next(
        name for name in database()["residues"] if name.startswith("HIS_D:") and "nterm" in name and "cterm" in name
    )
    chosen = complete_atoms(atoms, residue_types=[selected])
    assert "HD1" in chosen.atoms.atom_name
    assert "HE2" not in chosen.atoms.atom_name


@pytest.mark.parametrize("mutation", ["missing_cb", "duplicate", "element", "nonfinite", "crosslink", "gap"])
def test_completion_rejects_unsupported_or_inconsistent_inputs(mutation):
    atoms = input_atoms(fixture("partial"))
    if mutation == "missing_cb":
        atoms = atoms[~((atoms.atom_name == "CB") & (atoms.res_id == 1))]
    elif mutation == "duplicate":
        atoms.atom_name[1] = atoms.atom_name[0]
    elif mutation == "element":
        atoms.element[0] = "S"
    elif mutation == "nonfinite":
        atoms.coord[0] = np.nan
    elif mutation == "crosslink":
        atoms.bonds.add_bond(0, len(atoms) - 1, BondType.SINGLE)
    else:
        atoms.bonds = None
        atoms.res_id[atoms.res_id == 2] = 20
    with pytest.raises(ValueError, match=r"template|duplicate|element|finite|peptide|gaps"):
        complete_atoms(atoms)
