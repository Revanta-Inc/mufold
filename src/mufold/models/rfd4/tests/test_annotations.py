from io import StringIO

import jax
import numpy as np
import pytest

from mufold import cif as pdbx
from mufold.atom_array import ccd_residue as residue
from mufold.atom_array import concatenate
from mufold.design.conditions import BinderDesign, Gap, Motif, MotifScaffolding, Place, Range, Span
from mufold.models.rfd4 import HBondEnum, RasaEnum, SaltBridgeEnum, annotate_atoms, features_from_structure
from mufold.models.rfd4.annotations import ATOM_CONDITION_KEYS, ATOM_CONDITION_LIMITS
from mufold.models.rfd4.config import rfd4_release
from mufold.models.rfd4.constants import ATOM_NAMES, C_HB, C_HOT, C_RAS, C_SALT, RESIDUE_INDEX
from mufold.models.rfd4.data import (
    features_from_backbone,
    features_from_condition,
    features_from_partial_structure,
    prepare_features,
)
from mufold.models.rfd4.features import Feature
from mufold.models.rfd4.molecules import decode_names
from mufold.models.rfd4.tests.test_data import protein
from mufold.models.rfd4.tests.test_molecules import component, custom_ligand


def test_selection_helper_preserves_other_atoms_and_does_not_modify_the_source():
    source = component("ASP")
    selected = np.isin(source.atom_name, ("OD1", "OD2"))
    target = annotate_atoms(
        source, selected, hbond=HBondEnum.ACCEPTOR, rasa=RasaEnum.BURIED, saltbridge=SaltBridgeEnum.NEGATIVE
    )
    assert C_HB not in source.get_annotation_categories()
    np.testing.assert_array_equal(target.get_annotation(C_HB), np.where(selected, 2, 0))
    np.testing.assert_array_equal(target.get_annotation(C_SALT), np.where(selected, 2, 0))
    np.testing.assert_array_equal(target.get_annotation(C_RAS), np.where(selected, 1, 0))
    cleared = annotate_atoms(target, source.atom_name == "OD1", hbond=HBondEnum.NONE)
    assert cleared.get_annotation(C_HB)[source.atom_name == "OD2"].item() == 2
    assert cleared.get_annotation(C_HB)[source.atom_name == "OD1"].item() == 0
    np.testing.assert_array_equal(target.get_annotation(C_HB), np.where(selected, 2, 0))
    np.testing.assert_array_equal(cleared.coord, source.coord)
    assert cleared.bonds is not None
    assert source.bonds is not None
    np.testing.assert_array_equal(cleared.bonds.as_array(), source.bonds.as_array())


def test_atom_annotations_follow_filtering_native_slots_atomization_and_padding():
    first = residue("ASP")
    first.chain_id[:] = "P"
    first.res_id[:] = 10
    atoms = concatenate([first[::-1], component("ALA", "P", 11), custom_ligand()])
    for name, maximum in ATOM_CONDITION_LIMITS.items():
        atoms.set_annotation(name, np.arange(len(atoms)) % (maximum + 1))
    before = atoms.copy()
    f = features_from_structure(atoms, pad_to=12)
    source_residues = f["source_residue_iid"]
    names = decode_names(f["source_atom_name"])
    for i, atom in enumerate(atoms):
        if str(atom.element) in ("H", "D", "T") or (atom.chain_id == "P" and atom.atom_name == "OXT"):
            continue
        if atom.res_name == "TESTX":
            row = np.flatnonzero((source_residues == 2) & (names == atom.atom_name)).item()
            slot = 1
        else:
            row = 0 if atom.res_name == "ASP" else 1
            slot = ATOM_NAMES[RESIDUE_INDEX[str(atom.res_name)]].tolist().index(str(atom.atom_name))
        for name in ATOM_CONDITION_KEYS:
            assert f[name][row, slot] == atoms.get_annotation(name)[i], (name, atom.atom_name)
    for name in ATOM_CONDITION_KEYS:
        assert not f[name][~f["padding_mask"]].any()
        assert not f[name][~f["atom37_mask"]].any()
        np.testing.assert_array_equal(atoms.get_annotation(name), before.get_annotation(name))
    np.testing.assert_array_equal(atoms.coord, before.coord)


@pytest.mark.parametrize("mode", ["binder", "motif", "inverse", "partial"])
def test_protein_entry_points_preserve_atom_conditions_and_combine_interface_hotspots(mode):
    atoms = protein()
    selected = (atoms.res_id == 12) & (atoms.atom_name == "CB")
    atoms = annotate_atoms(
        atoms,
        selected,
        hotspot=True,
        rasa=3,
        hbond=3,
        pistack=True,
        pication=3,
        saltbridge=2,
        hydrophobic=True,
        metal_coord=2,
    )
    if mode == "binder":
        f = features_from_condition(BinderDesign(atoms, Range(2, 2), interface=(Span("T", 11, 11),)))
        row = 3
        assert f[C_HOT][2].sum() == 5
    elif mode == "motif":
        motif = Motif(atoms, (Span("T", 11, 13),))
        f = features_from_condition(MotifScaffolding((motif,), (Gap(Range(2, 2)), Place(0))))
        row = 3
    elif mode == "inverse":
        f = features_from_backbone(atoms)
        row = 1
    else:
        f = features_from_partial_structure(atoms)
        row = 1
    for name, maximum in ATOM_CONDITION_LIMITS.items():
        assert f[name][row, 3] == maximum
        if name != C_HOT:
            assert np.count_nonzero(f[name]) == 1


def test_mixed_binder_preserves_ligand_and_protein_annotations():
    atoms = protein() + custom_ligand()
    atoms = annotate_atoms(atoms, atoms.atom_name == "O1", hbond=2, rasa=1)
    atoms = annotate_atoms(atoms, (atoms.res_id == 12) & (atoms.atom_name == "CB"), hydrophobic=True)
    f = features_from_condition(BinderDesign(atoms, Range(2, 2)))
    oxygen = np.flatnonzero(decode_names(f["source_atom_name"]) == "O1").item()
    assert f[C_HB][oxygen, 1] == 2
    assert f[C_RAS][oxygen, 1] == 1
    assert f["condition_hydrophobic_1_atom"][3, 3] == 1


def test_cif_extra_fields_preserve_numeric_roles_and_boolean_conditions():
    atoms = component("ASP")
    for name, maximum in ATOM_CONDITION_LIMITS.items():
        values = np.arange(len(atoms)) % (maximum + 1)
        atoms.set_annotation(name, values.astype(bool) if maximum == 1 else values)
    cif = pdbx.CIFFile()
    pdbx.set_structure(cif, atoms, data_block="conditions", extra_fields=ATOM_CONDITION_KEYS)
    file = StringIO()
    cif.write(file)
    parsed = pdbx.CIFFile.read(StringIO(file.getvalue()))
    restored = pdbx.get_structure(parsed, model=1, extra_fields=ATOM_CONDITION_KEYS)
    actual = features_from_structure(restored)
    expected = features_from_structure(atoms)
    for name in ATOM_CONDITION_KEYS:
        np.testing.assert_array_equal(actual[name], expected[name])


@pytest.mark.parametrize("name", ATOM_CONDITION_KEYS)
@pytest.mark.parametrize("bad", [-1, 0.5, np.nan, np.inf, "invalid"])
def test_invalid_atom_codes_fail_before_feature_conversion(name, bad):
    atoms = component("ASP")
    values = np.full(len(atoms), bad)
    atoms.set_annotation(name, values)
    with pytest.raises(ValueError, match=name):
        features_from_structure(atoms)


@pytest.mark.parametrize("name", ATOM_CONDITION_KEYS)
def test_out_of_range_atom_codes_are_rejected(name):
    atoms = component("ASP")
    atoms.set_annotation(name, np.full(len(atoms), ATOM_CONDITION_LIMITS[name] + 1))
    with pytest.raises(ValueError, match=name):
        features_from_condition(BinderDesign(atoms, Range(2, 2)))


@pytest.mark.parametrize(("name", "value"), [(C_HB, 1.5), (C_HOT, 2), (C_SALT, 3)])
def test_raw_feature_dictionaries_validate_codes_before_integer_or_boolean_casts(name, value):
    f = features_from_condition(2)
    f[name] = np.full((2, 37), value)
    with pytest.raises(ValueError, match=name):
        prepare_features(f)


def test_cif_missing_values_and_false_strings_are_not_truthy_hotspots():
    atoms = component("ALA")
    atoms.set_annotation(C_HOT, np.full(len(atoms), "False"))
    atoms.set_annotation(C_HB, np.full(len(atoms), "?"))
    atoms.get_annotation(C_HB)[atoms.atom_name == "O"] = "."
    f = features_from_structure(atoms)
    assert not f[C_HOT].any()
    assert not f[C_HB].any()


def test_selection_helper_rejects_invalid_selectors_keywords_and_role_values():
    atoms = component("ASP")
    with pytest.raises(ValueError, match="selection"):
        annotate_atoms(atoms, np.arange(len(atoms)), hbond=1)
    with pytest.raises(ValueError, match="unknown atom conditions"):
        annotate_atoms(atoms, np.ones(len(atoms), bool), hydrogen_bond=1)
    with pytest.raises(ValueError, match=C_SALT):
        annotate_atoms(atoms, np.ones(len(atoms), bool), saltbridge=3)


def test_imported_roles_reach_donor_acceptor_and_interaction_feature_channels(on_cpu):
    atoms = component("ASP")
    atoms = annotate_atoms(atoms, atoms.atom_name == "N", hbond=HBondEnum.DONOR, pication=1)
    atoms = annotate_atoms(atoms, atoms.atom_name == "O", hbond=HBondEnum.ACCEPTOR, pication=2)
    atoms = annotate_atoms(atoms, atoms.atom_name == "CA", hbond=HBondEnum.BOTH, pication=3)
    atoms = annotate_atoms(atoms, atoms.atom_name == "OD1", rasa=1, saltbridge=2)
    f = features_from_structure(atoms)

    def feature(name):
        return np.asarray(Feature(name, rfd4_release().nn, key=jax.random.key(0))(f))

    for name in ("hbond_modernized", "pication"):
        channels = feature(name)
        np.testing.assert_array_equal(channels[0, [0, 37]], [True, False])
        np.testing.assert_array_equal(channels[0, [4, 41]], [False, True])
        np.testing.assert_array_equal(channels[0, [1, 38]], [True, True])
    oxygen = ATOM_NAMES[RESIDUE_INDEX["ASP"]].tolist().index("OD1")
    assert feature("rasa_binned")[0, oxygen] == 1
    assert feature("saltbridge")[0, oxygen]
