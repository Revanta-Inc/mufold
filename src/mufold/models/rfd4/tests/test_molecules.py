import os
from io import StringIO
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import AtomArray, BondList, BondType, concatenate, get_residue_starts
from biotite.structure.info import residue
from biotite.structure.io import pdbx

from mufold.design import BatchLoss, beam_search
from mufold.design.conditions import BinderDesign, Range, Span
from mufold.models.rfd4 import (
    RFD4Sample,
    SamplerConfig,
    features_from_structure,
    generate,
    to_atom_array,
    to_cif,
    trajectory,
)
from mufold.models.rfd4.constants import (
    C_CRD,
    C_CRDGRP,
    C_HOT,
    C_IDXGRP,
    C_INTCRD,
    C_SEQ,
    PROBABILITY_KEYS,
    RESIDUE_INDEX,
)
from mufold.models.rfd4.data import features_from_condition, prepare_features
from mufold.models.rfd4.model import load_model
from mufold.models.rfd4.molecules import SOURCE_KEYS, decode_names

CFG = SamplerConfig(num_steps=2, tail_steps=0, recycling_steps=0)


def component(name, chain="T", number=10):
    atoms = residue(name)
    atoms = atoms[~np.isin(atoms.element, ("H", "D"))]
    atoms.chain_id[:] = chain
    atoms.res_id[:] = number
    return atoms


def custom_ligand():
    atoms = AtomArray(5)
    atoms.res_name[:] = "TESTX"
    atoms.chain_id[:] = "lig"
    atoms.res_id[:] = -7
    atoms.ins_code[:] = "B"
    atoms.hetero[:] = True
    atoms.atom_name = np.array(["C1", "C2", "CL1", "BR1", "O1"])
    atoms.element = np.array(["C", "C", "CL", "BR", "O"])
    atoms.coord = np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float32)
    atoms.bonds = BondList(5, np.array([[0, i, BondType.SINGLE] for i in range(1, 5)]))
    atoms.set_annotation("charge", np.zeros(5, np.int32))
    return atoms


def mixed_structure():
    parts = [
        component(name, chain, number)
        for name, chain, number in (
            ("ALA", "P", 11),
            ("SEP", "P", 12),
            ("A", "R", 20),
            ("U", "R", 21),
            ("DA", "D", 30),
            ("DT", "D", 31),
            ("NAG", "G", 40),
            ("BMA", "G", 41),
            ("MSE", "M", 50),
            ("CL", "P", 60),
            ("ZN", "P", 61),
        )
    ]
    parts.append(custom_ligand())
    for i, atoms in enumerate(parts):
        atoms.coord += [i * 4, i % 3 * 3, 0]
    atoms = concatenate(parts)
    oxygen = np.flatnonzero((atoms.res_name == "TESTX") & (atoms.atom_name == "O1"))[0]
    zinc = np.flatnonzero(atoms.res_name == "ZN")[0]
    atoms.bonds.add_bond(oxygen, zinc, BondType.COORDINATION)
    first = np.flatnonzero((atoms.res_name == "NAG") & (atoms.atom_name == "C1"))[0]
    second = np.flatnonzero((atoms.res_name == "BMA") & (atoms.atom_name == "O4"))[0]
    atoms.bonds.add_bond(first, second, BondType.SINGLE)
    return atoms


def source_sample(f):
    metadata = {
        name: jnp.asarray(f[name])
        for name in (*SOURCE_KEYS, "token_type", "residue_type", "atom37_mask", "ground_truth_element", "charge")
    }
    return RFD4Sample(
        jnp.zeros((0, 20)),
        jnp.asarray(f["reference_coordinates"]),
        jnp.asarray(f["atom37_mask"]),
        jnp.asarray(np.where(f["token_type"] == 3, -1, f["residue_type"])),
        jnp.zeros(0),
        jnp.asarray(f["chain_iid"]),
        jnp.asarray(f["residue_index"]),
        jnp.asarray(f["insertion_code"]),
        metadata,
    )


def identity(atoms, i):
    return (
        str(atoms.chain_id[i]),
        int(atoms.res_id[i]),
        str(atoms.ins_code[i]),
        str(atoms.res_name[i]),
        str(atoms.atom_name[i]),
    )


def edges(atoms):
    return {(*sorted((identity(atoms, a), identity(atoms, b))), int(kind)) for a, b, kind in atoms.bonds.as_array()}


@pytest.mark.parametrize(
    ("name", "kind", "reference"),
    [("ALA", 0, "CA"), ("A", 1, "C1'"), ("DA", 2, "C1'"), ("SEP", 6, "CA"), ("NAG", 5, "C1"), ("SIA", 5, "C2")],
)
def test_native_slots_elements_and_probability_channels(name, kind, reference):
    atoms = component(name)
    f = features_from_structure(atoms, pad_to=3)
    assert f["token_type"][0] == kind
    assert f[C_SEQ][0] == RESIDUE_INDEX[name]
    assert f["atom37_mask"][0].sum() == len(atoms)
    np.testing.assert_array_equal(f["reference_coordinates"][0, 1], atoms.coord[atoms.atom_name == reference][0])
    assert not f["padding_mask"][1:].any()
    assert not f["supports_local_latent"][1:].any()
    for key in PROBABILITY_KEYS:
        assert f[key][0] == float(key == f"condition_sequence-probability-{name}_1_residue")
    np.testing.assert_array_equal(prepare_features(f, pad_to=4)["source_bonds"], f["source_bonds"])


def test_atomization_retains_custom_names_charges_stereo_and_connected_components():
    atoms = custom_ligand()
    zinc = component("ZN", "Z", 3)
    atoms = atoms + zinc
    atoms.bonds.add_bond(4, 5, BondType.COORDINATION)
    before = atoms.copy()
    f = features_from_structure(atoms, coordinate_groups=-1, sequence_mask=False)
    np.testing.assert_array_equal(f["token_type"], 3)
    np.testing.assert_array_equal(f["supports_local_latent"], False)
    np.testing.assert_array_equal(f["atom37_mask"].sum(-1), 1)
    np.testing.assert_array_equal(f["ground_truth_element"][:, 1], [6, 6, 17, 35, 8, 30])
    np.testing.assert_array_equal(decode_names(f["source_atom_name"]), atoms.atom_name)
    np.testing.assert_array_equal(f["source_residue_iid"], [0, 0, 0, 0, 0, 1])
    assert f["bond_order"][4, 5] == 0
    assert f["incident_bond_type_counts"][4, 1, BondType.COORDINATION] == 1
    assert f["molecule_iid"][0] != f["molecule_iid"][5]
    assert f[C_IDXGRP][0] != f[C_IDXGRP][5]
    assert np.linalg.norm(f["chirality"]) > 0
    assert (f["chiral_slot_owner"] >= 0).any()
    assert f["design_rows"].shape == (0,)
    np.testing.assert_array_equal(atoms.coord, before.coord)
    np.testing.assert_array_equal(atoms.bonds.as_array(), before.bonds.as_array())
    common = features_from_structure(atoms, index_groups=0)
    assert common["bond_order"][4, 5] == 4
    assert common["token_bond_path_length"][0, 5] == 2


def test_polymer_bonds_and_terminal_atoms_are_molecule_specific():
    atoms = concatenate(
        [
            component("ALA", "P", 1),
            component("SEP", "P", 2),
            component("A", "R", 1),
            component("U", "R", 2),
            component("NAG", "G", 1),
        ]
    )
    f = features_from_structure(atoms)
    np.testing.assert_array_equal(f["canonical_polymer_ordering"][:2, :2], [[0, -1], [1, 0]])
    np.testing.assert_array_equal(f["canonical_polymer_ordering"][2:4, 2:4], [[0, -1], [1, 0]])
    assert not f["bond_mask"][:4, :4].any()
    assert f["token_bond_path_length"][0, 1] == 1
    assert f["token_bond_path_length"][2, 3] == 1
    assert f["token_bond_path_length"][1, 4] == 0
    exported = to_atom_array(source_sample(f))
    assert "OXT" not in exported.atom_name
    assert "OP3" not in exported.atom_name
    free = to_atom_array(source_sample(features_from_structure(component("A"))))
    assert "OP3" in free.atom_name


def test_sequence_masks_obey_upstream_restricted_chemistry_and_sidechain_rules():
    atoms = concatenate(
        [component("ALA", "P"), component("A", "R"), component("DA", "D"), component("SEP", "S"), component("NAG", "G")]
    )
    f = features_from_structure(atoms, sequence_mask=False, coordinate_groups=-1)
    np.testing.assert_array_equal(f[C_SEQ], [0, 0, RESIDUE_INDEX["DA"], RESIDUE_INDEX["SEP"], RESIDUE_INDEX["NAG"]])
    assert np.isnan(f[PROBABILITY_KEYS[0]][:2]).all()
    f = features_from_structure(component("ALA"), sequence_mask=False, coordinate_groups=1)
    assert f[C_SEQ][0] == RESIDUE_INDEX["ALA"]
    groups = np.where(np.isin(atoms.atom_name, ["N", "CA", "C", "O"]), 1, -1)
    f = features_from_structure(atoms, sequence_mask=False, coordinate_groups=groups)
    assert f[C_SEQ][0] == 0
    assert np.isnan(f[C_CRD]).all()


def test_masked_chains_have_private_entities_within_a_covalent_complex():
    protein = component("CYS", "P")
    ligand = component("EDO", "L")
    atoms = protein + ligand
    sg = np.flatnonzero(atoms.atom_name == "SG")[0]
    oxygen = np.flatnonzero((atoms.res_name == "EDO") & (atoms.atom_name == "O1"))[0]
    atoms.bonds.add_bond(sg, oxygen, BondType.SINGLE)
    f = features_from_structure(atoms, sequence_mask=False, coordinate_groups=-1)
    assert f["molecule_iid"][0] == f["molecule_iid"][1]
    assert f["molecule_entity_id"][0] != f["molecule_entity_id"][1]


def test_export_restores_atomized_residues_source_bonds_and_cif_labels(tmp_path):
    source = mixed_structure()
    f = features_from_structure(source, pad_to=40)
    sample = source_sample(f)
    atoms = to_atom_array(sample)
    assert {"TESTX", "MSE", "NAG", "SEP", "A", "U", "DA", "DT", "CL", "ZN"} <= set(atoms.res_name)
    assert {"CL", "BR", "SE", "ZN"} <= set(atoms.element)
    assert np.unique(atoms.res_id[atoms.res_name == "TESTX"]).tolist() == [-7]
    assert np.unique(atoms.ins_code[atoms.res_name == "TESTX"]).tolist() == ["B"]
    assert atoms.charge[atoms.res_name == "ZN"].tolist() == [2]
    assert atoms.charge[atoms.res_name == "CL"].tolist() == [-1]
    assert len(get_residue_starts(atoms[atoms.res_name == "TESTX"])) == 1
    retained = {identity(atoms, i) for i in range(len(atoms))}
    source_edges = {e for e in edges(source) if e[0] in retained and e[1] in retained}
    assert source_edges <= edges(atoms)
    path = tmp_path / "mixed.cif"
    cif = pdbx.CIFFile.read(StringIO(to_cif(sample, path)))
    assert path.read_text() == to_cif(sample)
    block = cif["rfd4"]
    read = pdbx.get_structure(cif, model=1, include_bonds=True, extra_fields=["charge"])
    np.testing.assert_array_equal(read.atom_name, atoms.atom_name)
    np.testing.assert_array_equal(read.res_name, atoms.res_name)
    np.testing.assert_array_equal(read.charge, atoms.charge)
    assert edges(read) == edges(atoms)
    assert set(block["entity_poly"]["type"].as_array()) == {
        "polypeptide(L)",
        "polyribonucleotide",
        "polydeoxyribonucleotide",
    }
    asym = block["struct_asym"]
    assert len(asym["id"].as_array()) == len(set(asym["id"].as_array()))
    site = block["atom_site"]
    nonpolymer = np.isin(site["label_comp_id"].as_array(), ["TESTX", "CL", "ZN", "NAG", "BMA"])
    label_mask = site["label_seq_id"].mask
    assert label_mask is not None
    assert (label_mask.array[nonpolymer] == pdbx.MaskValue.INAPPLICABLE).all()
    assert {"metalc", "covale"} <= set(block["struct_conn"]["conn_type_id"].as_array())


@pytest.mark.parametrize("name", ["A", "DA", "NAG", "SEP", "EDO"])
def test_nonprotein_generation_keeps_chemistry_and_exports_without_a_run(tiny_model, on_cpu, name):
    atoms = component(name)
    sample = generate(tiny_model, atoms, key=jax.random.key(31), cfg=CFG, pad_to=6, precision="fp32")
    assert sample.sequence.shape == (0, 20)
    assert np.isfinite(sample.coordinates).all()
    exported = to_atom_array(sample)
    assert set(exported.res_name) == {name}
    assert len(exported) == len(atoms)
    if name == "EDO":
        assert (sample.residue_type[: len(atoms)] == -1).all()
        assert len(get_residue_starts(exported)) == 1
    else:
        assert sample.residue_type[0] == RESIDUE_INDEX[name]


@pytest.mark.parametrize("name", ["A", "EDO"])
def test_explicit_empty_design_rows_support_nonprotein_trajectories(tiny_model, on_cpu, name):
    features: dict[str, Any] = features_from_structure(component(name))
    features["design_rows"] = []
    run = trajectory(tiny_model, features, key=jax.random.key(8), cfg=CFG, pad_to=6)
    assert run.design_rows.shape == (0,)
    assert np.issubdtype(run.design_rows.dtype, np.integer)
    sample = eqx.filter_jit(lambda r: r.output(r.init(key=jax.random.key(9))))(run)
    assert sample.sequence.shape == (0, 20)
    assert set(to_atom_array(sample).res_name) == {name}


def test_context_is_exact_in_the_source_frame_without_coordinate_groups(tiny_model, on_cpu):
    atoms = component("MSE")
    atoms.coord += [100, -13, 27]
    f = features_from_structure(atoms, coordinate_groups=-1, context_mask=True, pad_to=12)
    assert not f["supports_local_latent"].any()
    sample = generate(tiny_model, f, key=jax.random.key(9), cfg=CFG, precision="fp32")
    exported = to_atom_array(sample)
    lookup = {str(name): xyz for name, xyz in zip(atoms.atom_name, atoms.coord, strict=True)}
    expected = np.array([lookup[str(name)] for name in exported.atom_name])
    np.testing.assert_array_equal(exported.coord, expected)


def test_mixed_binder_preparation_hotspots_and_batched_output(tiny_model, on_cpu):
    target = component("ALA", "P", 4) + component("EDO", "L", 11)
    condition = BinderDesign(target, Range(3, 3), interface=(Span("L", 11, 11),))
    f = features_from_condition(condition, rng=np.random.default_rng(0), pad_to=10)
    np.testing.assert_array_equal(f["design_rows"], [0, 1, 2])
    assert f[C_HOT][4:8, 1].all()
    assert (f[C_CRDGRP][4:8, 1] == 1).all()
    run = trajectory(tiny_model, f, key=jax.random.key(12), cfg=CFG)
    samples = eqx.filter_jit(lambda r, keys: jax.vmap(lambda key: r.output(r.init(key=key)))(keys))(
        run, jax.random.split(jax.random.key(13), 2)
    )
    sample = jax.tree.map(lambda a: a[0], samples)
    atoms = to_atom_array(sample)
    assert set(atoms.res_name[atoms.chain_id == "C"]) == {"EDO"}
    assert sample.sequence.shape == (3, 20)
    assert sample.molecular_metadata["source_bonds"].shape == f["source_bonds"].shape


class StructureObjective(BatchLoss):
    def __call__(self, x, *, key):
        return jnp.square(x.coordinates).sum(axis=(-3, -2, -1)), {}


def test_structure_only_beam_search_retains_molecular_metadata(tiny_model, on_cpu):
    run = trajectory(tiny_model, component("EDO"), key=jax.random.key(0), cfg=CFG)
    result = beam_search(
        run,
        StructureObjective(),
        key=jax.random.key(1),
        start_key=jax.random.key(2),
        checkpoints=(1, 2),
        beam_width=2,
        n_branch=2,
        batch_size=2,
        lookahead_steps=1,
    )
    best = result.best(1)
    sample = jax.tree.map(lambda a: a[0], best.samples)
    assert sample.sequence.shape == (0, 20)
    assert set(to_atom_array(sample).res_name) == {"EDO"}


@pytest.mark.parametrize(
    "failure",
    [
        "reference",
        "extra_atom",
        "duplicate",
        "sequence_mask",
        "context_mask",
        "coordinate_groups",
        "nan",
        "bonds",
        "rows",
        "element",
    ],
)
def test_bad_structures_fail_before_jit(failure):
    atoms = component("ALA")
    options: dict[str, Any] = {}
    if failure == "reference":
        atoms = atoms[atoms.atom_name != "CA"]
    elif failure == "extra_atom":
        atoms.atom_name[0] = "EXTRA"
    elif failure == "duplicate":
        atoms.atom_name[0] = "CA"
    elif failure in ("sequence_mask", "context_mask"):
        options[failure] = np.arange(len(atoms)) == 0
    elif failure == "coordinate_groups":
        options[failure] = -2
    elif failure == "nan":
        atoms.coord[0] = np.nan
    elif failure == "bonds":
        atoms = custom_ligand()
        atoms.bonds = None
    elif failure == "rows":
        options["design_rows"] = [0.5]
    elif failure == "element":
        atoms.element[0] = "XX"
    with pytest.raises(
        ValueError,
        match=r"reference|native slot|duplicate|uniform|coordinate_groups|finite|explicit bonds|design_rows|element",
    ):
        features_from_structure(atoms, **options)


@pytest.mark.parity
def test_multimolecular_preparation_matches_the_actual_upstream_pipeline():
    path = Path(__file__).parent / "fixtures/pipeline_molecules.npz"
    if not path.exists():
        pytest.skip("capture with scripts/rfd4/capture_molecules.py")
    with np.load(path) as ref:
        atoms = AtomArray(len(ref["source_coordinates"]))
        atoms.coord = ref["source_coordinates"]
        for field in ("atom_name", "res_name", "res_id", "ins_code", "chain_id", "element", "charge", "hetero"):
            atoms.set_annotation(field, ref[f"source_{field}"])
        atoms.bonds = BondList(len(atoms), ref["source_bonds"])
        f = features_from_structure(atoms, rng=np.random.default_rng(0))
        mask = f[C_CRDGRP] > 0
        u, _, vh = np.linalg.svd(f[C_INTCRD][mask].T @ ref[f"feature_{C_INTCRD}"][mask])
        rotation = u @ vh
        for name, actual in f.items():
            key = f"feature_{name}"
            if key not in ref:
                continue
            expected = ref[key]
            if name in ("chain_iid", "molecule_iid", "molecule_entity_id", C_IDXGRP):
                np.testing.assert_array_equal(
                    actual[:, None] == actual[None, :], expected[:, None] == expected[None, :], err_msg=name
                )
            elif name == C_INTCRD:
                np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
                mask = f[C_CRDGRP] > 0
                a, b = actual[mask], expected[mask]
                assert np.linalg.det(rotation) > 0.999
                np.testing.assert_allclose(a @ rotation, b, atol=3e-5, rtol=3e-5)
            elif name == "chirality":
                actual = actual.reshape(-1, 3) @ rotation
                np.testing.assert_allclose(actual, expected.reshape(-1, 3), atol=3e-5, rtol=3e-5)
            else:
                np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-5, equal_nan=True, err_msg=name)


@pytest.mark.slow
def test_released_weights_mixed_generation(on_cpu):
    checkpoint = os.environ.get("RFD4_TEST_CHECKPOINT")
    if checkpoint is None:
        pytest.skip("set RFD4_TEST_CHECKPOINT to run released-weight sampling")
    atoms = concatenate(
        [
            component("ALA", "P"),
            component("SEP", "S"),
            component("A", "R"),
            component("DA", "D"),
            component("NAG", "G"),
            component("EDO", "L"),
            component("ZN", "Z"),
        ]
    )
    sample = generate(load_model(checkpoint), atoms, key=jax.random.key(36), cfg=CFG, precision="fp32")
    assert np.isfinite(sample.coordinates).all()
    assert set(to_atom_array(sample).res_name) == set(atoms.res_name)
