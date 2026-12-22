from io import StringIO

import equinox as eqx
import jax
import numpy as np
import pytest

from mufold import cif as pdbx
from mufold.atom_array import AtomArray, BondType, connect_via_residue_names, get_residue_starts
from mufold.design.conditions import BinderDesign, Gap, Motif, MotifScaffolding, Place, Range, Span
from mufold.models.rfd4.config import SamplerConfig
from mufold.models.rfd4.constants import (
    ATOM_NAMES,
    C_CRDGRP,
    C_IDXGRP,
    C_INTCRD,
    C_SEQ,
    PROBABILITY_KEYS,
    RESIDUE_INDEX,
)
from mufold.models.rfd4.data import features_from_backbone, features_from_condition, prepare_features
from mufold.models.rfd4.generate import to_atom_array, to_cif
from mufold.models.rfd4.search import trajectory
from mufold.models.rfd4.tests.test_parity import fixture


def protein():
    atoms = AtomArray(15)
    atoms.chain_id[:] = "T"
    atoms.res_id = np.repeat([11, 12, 13], 5)
    atoms.res_name[:] = "ALA"
    atoms.atom_name = np.tile(["N", "CA", "C", "CB", "O"], 3)
    atoms.element = np.tile(["N", "C", "C", "C", "O"], 3)
    anchors = np.array([[0, 0, 0], [3.6, 1, 0], [7, 0.2, 1]], np.float32)
    offsets = np.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [1.4, -0.5, 0]], np.float32)
    atoms.coord = (anchors[:, None] + offsets[None]).reshape(-1, 3)
    return atoms


def disulfide_protein(chains="TTT"):
    atoms = AtomArray(18)
    atoms.chain_id = np.repeat(list(chains), 6)
    atoms.res_id = np.repeat([11, 12, 13], 6)
    atoms.res_name[:] = "CYS"
    atoms.atom_name = np.tile(["N", "CA", "C", "CB", "O", "SG"], 3)
    atoms.element = np.tile(["N", "C", "C", "C", "O", "S"], 3)
    atoms.coord = np.arange(54, dtype=np.float32).reshape(18, 3)
    atoms.bonds = connect_via_residue_names(atoms)
    atoms.bonds.add_bond(5, 17, BondType.SINGLE)
    return atoms


def compare_features(f, reference, *, tolerance):
    """Identifier labels and each internal frame's rotation are arbitrary."""
    mask = f[C_CRDGRP] > 0
    u, _, vh = np.linalg.svd(f[C_INTCRD][mask].T @ reference[C_INTCRD][mask])
    rotation = u @ vh
    assert not mask.any() or np.linalg.det(rotation) > 0.999
    for name in f.keys() & reference.keys():
        actual, expected = f[name], reference[name]
        if name in ("chain_iid", "molecule_iid", "molecule_entity_id", C_IDXGRP):
            actual, expected = (ids[:, None] == ids[None] for ids in (actual, expected))
        elif name in (C_INTCRD, "chirality"):
            actual, expected = actual.reshape(-1, 3) @ rotation, expected.reshape(-1, 3)
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance, equal_nan=True, err_msg=name)


@pytest.mark.parametrize("mode", ["binder", "motif"])
def test_supplied_disulfide_conditions_bonds_paths_and_incident_counts(mode):
    atoms = disulfide_protein()
    original = atoms.copy()
    if mode == "binder":
        condition = BinderDesign(atoms, Range(4, 4))
        rows = np.arange(4, 7)
    else:
        condition = MotifScaffolding((Motif(atoms, (Span("T", 11, 13),)),), (Place(0),))
        rows = np.arange(3)
    f = features_from_condition(condition)
    first, _, last = rows
    assert f["bond_mask"][first, last]
    assert f["bond_order"][first, last] == 1
    assert not f["is_aromatic"][first, last]
    np.testing.assert_array_equal(f["token_bond_path_length"][np.ix_(rows, rows)], 1 - np.eye(3, dtype=int))
    assert f["canonical_polymer_ordering"][last, first] == 0
    sg_slot = ATOM_NAMES[RESIDUE_INDEX["CYS"]].tolist().index("SG")
    np.testing.assert_array_equal(f["incident_bond_type_counts"][rows, sg_slot, 1], [2, 1, 2])
    np.testing.assert_array_equal(atoms.coord, original.coord)
    np.testing.assert_array_equal(atoms.bonds.as_array(), original.bonds.as_array())


@pytest.mark.parametrize("mode", ["binder", "backbone"])
def test_disulfides_between_chains_join_them_into_one_molecule(mode):
    atoms = disulfide_protein("TTU")
    if mode == "binder":
        f = features_from_condition(BinderDesign(atoms, Range(4, 4)))
    else:
        f = features_from_backbone(atoms, fixed_mask=np.ones(3, bool))
    linked = f["bond_mask"][-3:, -3:]
    np.testing.assert_array_equal(linked, [[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(f["token_bond_path_length"][-3:, -3:], [[0, 1, 1], [1, 0, 2], [1, 2, 0]])
    for name in ("molecule_iid", "molecule_entity_id", C_IDXGRP):
        assert len(np.unique(f[name][-3:])) == 1, name
    assert len(np.unique(f["chain_iid"][-3:])) == 2


def test_disulfide_between_separate_motif_spans_survives_layout():
    atoms = disulfide_protein()
    motif = Motif(atoms, (Span("T", 11, 11), Span("T", 13, 13)))
    condition = MotifScaffolding((motif,), (Place(0, 0), Gap(Range(2, 2)), Place(0, 1)))
    f = features_from_condition(condition)
    np.testing.assert_array_equal(f["design_rows"], np.arange(4))
    np.testing.assert_array_equal(f[C_SEQ] != 0, [True, False, False, True])
    np.testing.assert_array_equal(f[C_CRDGRP][[0, 3], :5], 1)
    assert f["bond_mask"][0, 3]
    assert f["token_bond_path_length"][0, 3] == 1
    assert f["token_bond_path_length"][1, 3] == 2


def test_inserted_residues_are_distinct_neighbors_and_metadata_survives_padding():
    atoms = protein()
    atoms.res_id = np.repeat([11, 11, 12], 5)
    atoms.ins_code = np.repeat(["", "A", ""], 5)
    f = features_from_condition(BinderDesign(atoms, Range(4, 4)), pad_to=9)
    np.testing.assert_array_equal(f["token_bond_path_length"][4:7, 4:7], [[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    np.testing.assert_array_equal(f["canonical_polymer_ordering"][4:7, 4:7], [[0, -1, 0], [1, 0, -1], [0, 1, 0]])
    np.testing.assert_array_equal(f["residue_index"][4:7], [11, 11, 12])
    np.testing.assert_array_equal(f["insertion_code"][4:], [0, ord("A"), 0, 0, 0])
    prepared = prepare_features(f, pad_to=10)
    np.testing.assert_array_equal(prepared["insertion_code"][:9], f["insertion_code"])


def test_binder_exports_fixed_sequence_chains_and_insertion_codes(tiny_model, on_cpu):
    atoms = protein()
    atoms.res_id = np.repeat([11, 11, 12], 5)
    atoms.ins_code = np.repeat(["", "A", ""], 5)
    run = trajectory(
        tiny_model,
        BinderDesign(atoms, Range(4, 4)),
        key=jax.random.key(0),
        cfg=SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=0),
        pad_to=9,
    )
    sample = eqx.filter_jit(lambda r: r.output(r.init(key=jax.random.key(1))))(run)
    np.testing.assert_array_equal(sample.residue_type[4:7], RESIDUE_INDEX["ALA"])
    sample = eqx.tree_at(lambda s: s.atom_mask, sample, sample.atom_mask.at[4:7, 36].set(True))
    exported = to_atom_array(sample)
    assert "OXT" not in exported.atom_name
    assert to_cif(sample) == to_cif(sample, run=run)
    cif = pdbx.CIFFile.read(StringIO(to_cif(sample)))
    for structure in (exported, pdbx.get_structure(cif, model=1)):
        assert set(structure.chain_id) == {"A", "B"}
        target = structure[structure.chain_id == "B"]
        starts = get_residue_starts(target)
        np.testing.assert_array_equal(target.res_id[starts], [11, 11, 12])
        np.testing.assert_array_equal(target.ins_code[starts], ["", "A", ""])
    seq = cif["rfd4"]["entity_poly_seq"]
    np.testing.assert_array_equal(seq["num"].as_array(int)[seq["entity_id"].as_array() == "2"], [1, 2, 3])


def test_binder_maps_native_atom_slots_conditioning_probabilities_and_graph():
    condition = BinderDesign(protein(), Range(4, 4), interface=(Span("T", 12, 12),))
    f = features_from_condition(condition, pad_to=9)
    np.testing.assert_array_equal(f["design_rows"], np.arange(4))
    np.testing.assert_array_equal(f[C_SEQ][:7], [0] * 4 + [RESIDUE_INDEX["ALA"]] * 3)
    assert ATOM_NAMES[RESIDUE_INDEX["ALA"], 3] == "CB"
    assert ATOM_NAMES[RESIDUE_INDEX["ALA"], 4] == "O"
    np.testing.assert_array_equal(f[C_CRDGRP][4, :5], [1, 1, 1, -1, 1])
    assert f["condition_hotspot_1_atom"][5].sum() == 5
    np.testing.assert_allclose(np.nanmean(f[C_INTCRD][4:7], axis=(0, 1)), 0, atol=1e-6)
    assert np.isnan(f[PROBABILITY_KEYS[0]][:4]).all()
    np.testing.assert_array_equal(f[PROBABILITY_KEYS[0]][4:7], 1)
    np.testing.assert_array_equal(f["token_bond_path_length"][4:7, 4:7], [[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    assert f["canonical_polymer_ordering"][5, 4] == 1
    assert f["canonical_polymer_ordering"][4, 5] == -1
    assert not f["padding_mask"][7:].any()


def test_invalid_inputs_fail_before_compilation():
    with pytest.raises(ValueError, match="pad_to"):
        features_from_condition(6, pad_to=5)
    with pytest.raises(ValueError, match="positive"):
        features_from_condition(0)
    with pytest.raises(ValueError, match="absent"):
        features_from_condition(BinderDesign(protein(), Range(4, 4), interface=(Span("T", 100, 100),)))
    f = features_from_condition(4)
    f[C_SEQ][0] = RESIDUE_INDEX["ALA"]
    f[PROBABILITY_KEYS[0]][0] = 0
    with pytest.raises(ValueError, match="conflict"):
        prepare_features(f)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["unconditional", "binder"])
def test_input_pipeline_matches_reference_except_independent_rigid_rotations_and_id_labels(name):
    ref = fixture(f"pipeline_{name}")
    condition = 6
    if name == "binder":
        target = AtomArray(len(ref["target_coordinates"]))
        target.coord = ref["target_coordinates"]
        for field in ("atom_name", "res_name", "res_id", "chain_id", "element"):
            setattr(target, field, ref[f"target_{field}"])
        condition = BinderDesign(target, Range(4, 4), interface=(Span("A", 18, 18),))
    compare_features(features_from_condition(condition, rng=np.random.default_rng(0)), ref, tolerance=2e-5)


def test_unresolved_sidechain_slots_are_retained_without_nan_alignment(tiny_model, on_cpu):
    atoms = protein()
    atoms.coord[3] = np.nan
    run = trajectory(
        tiny_model,
        BinderDesign(atoms, Range(4, 4)),
        key=jax.random.key(5),
        cfg=SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=0),
    )
    assert run.features["atom37_mask"][4, 3]
    assert run.features[C_CRDGRP][4, 3] == -1
    sample = eqx.filter_jit(lambda r: r.output(r.init(key=jax.random.key(6))))(run)
    assert np.isfinite(sample.coordinates).all()
