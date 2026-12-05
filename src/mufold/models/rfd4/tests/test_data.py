from dataclasses import replace
from io import StringIO
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest
from biotite.structure import AtomArray, BondType, connect_via_residue_names, get_residue_count, get_residue_starts
from biotite.structure.io import pdbx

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
from mufold.models.rfd4.data import features_from_condition, prepare_features
from mufold.models.rfd4.generate import generate, to_atom_array, to_cif
from mufold.models.rfd4.search import trajectory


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


def disulfide_protein():
    atoms = AtomArray(18)
    atoms.chain_id[:] = "T"
    atoms.res_id = np.repeat([11, 12, 13], 6)
    atoms.res_name[:] = "CYS"
    atoms.atom_name = np.tile(["N", "CA", "C", "CB", "O", "SG"], 3)
    atoms.element = np.tile(["N", "C", "C", "C", "O", "S"], 3)
    atoms.coord = np.arange(54, dtype=np.float32).reshape(18, 3)
    atoms.bonds = connect_via_residue_names(atoms)
    atoms.bonds.add_bond(5, 17, BondType.SINGLE)
    return atoms


@pytest.mark.parametrize("mode", ["binder", "motif"])
def test_supplied_disulfide_conditions_bonds_paths_and_incident_counts(mode):
    atoms = disulfide_protein()
    original_bonds = atoms.bonds.as_array().copy()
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
    np.testing.assert_array_equal(atoms.bonds.as_array(), original_bonds)


def test_disulfide_between_separate_motif_spans_survives_layout():
    atoms = disulfide_protein()
    motif = Motif(atoms, (Span("T", 11, 11), Span("T", 13, 13)))
    condition = MotifScaffolding((motif,), (Place(0, 0), Gap(Range(2, 2)), Place(0, 1)))
    f = features_from_condition(condition)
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


def test_generate_exports_binder_chains_and_insertion_codes_without_a_trajectory(tiny_model, on_cpu):
    atoms = protein()
    atoms.res_id = np.repeat([11, 11, 12], 5)
    atoms.ins_code = np.repeat(["", "A", ""], 5)
    sample = generate(
        tiny_model,
        BinderDesign(atoms, Range(4, 4)),
        key=jax.random.key(31),
        cfg=SamplerConfig(num_steps=2, tail_steps=0, recycling_steps=0),
        pad_to=9,
        precision="fp32",
    )
    exported = to_atom_array(sample)
    assert set(exported.chain_id) == {"A", "B"}
    target = exported[exported.chain_id == "B"]
    starts = get_residue_starts(target)
    assert get_residue_count(target) == 3
    np.testing.assert_array_equal(target.res_id[starts], [11, 11, 12])
    np.testing.assert_array_equal(target.ins_code[starts], ["", "A", ""])
    identities = list(zip(target.res_id.tolist(), target.ins_code.tolist(), target.atom_name.tolist(), strict=True))
    assert len(set(identities)) == len(identities)

    cif = pdbx.CIFFile.read(StringIO(to_cif(sample)))
    restored = pdbx.get_structure(cif, model=1)
    target = restored[restored.chain_id == "B"]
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


def test_motif_positions_remain_part_of_the_design_sequence():
    motif = Motif(protein(), (Span("T", 11, 13),))
    condition = MotifScaffolding((motif,), (Gap(Range(2, 2)), Place(0), Gap(Range(1, 1))))
    f = features_from_condition(condition)
    np.testing.assert_array_equal(f["design_rows"], np.arange(6))
    np.testing.assert_array_equal(f[C_SEQ] != 0, [False, False, True, True, True, False])
    np.testing.assert_array_equal(f[C_CRDGRP][2, :5], 1)


def test_fixed_sequences_survive_decoding_and_cif_round_trip(tiny_model, on_cpu, tmp_path):
    run = trajectory(
        tiny_model,
        BinderDesign(protein(), Range(4, 4)),
        key=jax.random.key(0),
        cfg=SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=0),
        pad_to=9,
    )
    sample = eqx.filter_jit(lambda r: r.output(r.init(key=jax.random.key(1))))(run)
    np.testing.assert_array_equal(sample.residue_type[4:7], RESIDUE_INDEX["ALA"])
    sample = eqx.tree_at(lambda s: s.atom_mask, sample, sample.atom_mask.at[4:7, 36].set(True))
    atoms = to_atom_array(sample, run)
    assert "OXT" not in atoms.atom_name
    assert set(atoms.chain_id) == {"A", "B"}
    assert set(atoms.res_id[atoms.chain_id == "B"]) == {11, 12, 13}
    path = tmp_path / "sample.cif"
    text = to_cif(sample, path, run=run)
    assert "_atom_site." in text
    assert path.read_text() == text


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


def test_builder_does_not_mutate_the_condition():
    target = protein()
    before = target.copy()
    condition = BinderDesign(target, Range(4, 4))
    features_from_condition(condition)
    features_from_condition(replace(condition, binder_length=Range(5, 5)))
    np.testing.assert_array_equal(target.coord, before.coord)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["unconditional", "binder"])
def test_input_pipeline_matches_reference_except_independent_rigid_rotations_and_id_labels(name):
    path = Path(__file__).parent / f"fixtures/pipeline_{name}.npz"
    if not path.exists():
        pytest.skip("capture with scripts/rfd4/capture_pipeline.py")
    with np.load(path) as ref:
        condition = 6
        if name == "binder":
            target = AtomArray(len(ref["target_coordinates"]))
            target.coord = ref["target_coordinates"]
            for field in ("atom_name", "res_name", "res_id", "chain_id", "element"):
                setattr(target, field, ref[f"target_{field}"])
            condition = BinderDesign(target, Range(4, 4), interface=(Span("A", 18, 18),))
        f = features_from_condition(condition, rng=np.random.default_rng(0))
        for key in ref.files:
            if key not in f:
                continue
            expected, actual = ref[key], f[key]
            if key in ("chain_iid", "molecule_iid", "molecule_entity_id", C_IDXGRP):
                np.testing.assert_array_equal(
                    actual[:, None] == actual[None, :], expected[:, None] == expected[None, :]
                )
            elif key == C_INTCRD:
                mask = f[C_CRDGRP] > 0
                np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
                a, b = actual[mask], expected[mask]
                if len(a):
                    covariance = a.T @ b
                    u, _, vh = np.linalg.svd(covariance)
                    rotation = u @ vh
                    assert np.linalg.det(rotation) > 0.999
                    np.testing.assert_allclose(a @ rotation, b, atol=2e-5, rtol=2e-5)
            else:
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5, equal_nan=True, err_msg=key)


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
