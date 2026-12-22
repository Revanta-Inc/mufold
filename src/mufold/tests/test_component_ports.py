import numpy as np
import pytest

from mufold import Assembly, Bond, Component, Ligand, Modification, Protein
from mufold.models.boltz2.data import Affinity as Boltz2Affinity
from mufold.models.boltz2.data.features import features_for_job as boltz2_features
from mufold.models.boltz2.data.structure import build_target as boltz2_build_target
from mufold.models.esmfold2.data import chains_for_job as esmfold2_chains
from mufold.models.esmfold2.data import features_for_job as esmfold2_features
from mufold.models.promera.data import features_for_job as promera_features
from mufold.models.protenix2.data import features_for_job as protenix_features
from mufold.models.protenix2.tests._tiny import needs_store as needs_protenix2_store
from mufold.tests._helpers import ALL_ATOM_FEATURIZERS, CUSTOM_AA_CIF, featurize_all_atom_ports

IBUPROFEN = "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"

CUSTOM_CIF = """data_X01
_chem_comp.id X01
_chem_comp.type non-polymer
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N 0.0 0.0 0.0
C2 C 0 N 1.5 0.0 0.0
O1 O 0 Y 2.0 1.2 0.0
H1 H 0 N -0.4 0.9 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 C2 SING
C2 O1 SING
C1 H1 SING
"""


def test_shared_component_featurizes_consistently_across_all_six_ports():
    comp = Component.from_smiles(IBUPROFEN, code="IBU", seed=11)
    expected_heavy = comp.without_hydrogens()
    n_heavy = len(expected_heavy)
    assert n_heavy == 15

    job = Assembly([Ligand(comp, ids="L")])
    prepared_by_port = featurize_all_atom_ports(job)
    for name, prepared in prepared_by_port.items():
        assert prepared.n_token == n_heavy, name
        assert prepared.n_atom == n_heavy, name
        assert prepared.atom_array.res_name.tolist() == ["IBU"] * n_heavy, name
        assert prepared.atom_array.atom_name.tolist() == expected_heavy.atom_name.tolist(), name
        assert prepared.atom_array.element.tolist() == expected_heavy.element.tolist(), name

    assert prepared_by_port["boltz2"].features["chiral_atom_index"].shape[1] > 0
    assert prepared_by_port["boltz2"].features["rdkit_bounds_index"].shape[1] > 0

    assert int(prepared_by_port["promera"].features["ref_hydrogens"].sum()) == 18


def test_smiles_ligands_work_across_all_six_ports_and_are_seeded():
    job5 = Assembly([Ligand(smiles=IBUPROFEN, ids="L", seed=5)])
    first = featurize_all_atom_ports(job5)
    again = featurize_all_atom_ports(job5)
    for name in first:
        assert first[name].n_atom == 15, name
        np.testing.assert_allclose(first[name].features["ref_pos"], again[name].features["ref_pos"], err_msg=name)


@pytest.mark.parametrize(
    ("prepare", "name"),
    [
        (ALL_ATOM_FEATURIZERS["boltz2"], "C12"),
        (lambda job: boltz2_features(job, seed=0, augment=False, affinity="L"), "C12"),
        pytest.param(ALL_ATOM_FEATURIZERS["protenix2"], "C9", marks=needs_protenix2_store),
        *((ALL_ATOM_FEATURIZERS[p], "C9") for p in ("mol1", "opendde", "promera", "esmfold2")),
    ],
    ids=["boltz2", "boltz2-affinity", "protenix2", "mol1", "opendde", "promera", "esmfold2"],
)
def test_atom_map_bond_prepares_like_a_bond_to_the_atom_the_port_names(prepare, name):
    def acrylamide_on_cysteine(smiles, atom):
        return Assembly(
            [Protein("GCG", ids="A"), Ligand(smiles=smiles, ids="L")],
            bonds=[Bond(("A", 2, "SG"), ("L", 1, atom))],
        )

    marked = prepare(acrylamide_on_cysteine("O=C(Nc1ccccc1)C=[CH2:1]", 1)).features
    named = prepare(acrylamide_on_cysteine("O=C(Nc1ccccc1)C=C", name)).features
    assert marked.keys() == named.keys()
    for key in named:
        np.testing.assert_array_equal(marked[key], named[key], err_msg=key)


def test_boltz2_affinity_follows_atom_maps_past_dropped_fragments():
    def features(smiles, atom):
        job = Assembly(
            [Protein("GCG", ids="A"), Ligand(smiles=smiles, ids="L")],
            bonds=[Bond(("A", 2, "SG"), ("L", 1, atom))],
        )
        return boltz2_features(job, seed=0, augment=False, affinity="L").features

    marked = features("Cl.O=C(Nc1ccccc1)C=[CH2:1]", 1)
    named = features("Cl.O=C(Nc1ccccc1)C=C", "C12")
    for key in named:
        np.testing.assert_array_equal(marked[key], named[key], err_msg=key)
    with pytest.raises(ValueError, match="drops the atom"):
        features("[ClH:1].O=C(Nc1ccccc1)C=C", 1)


def test_custom_cif_component_displaces_leaving_atoms_on_covalent_bond():
    a = Component.from_cif(CUSTOM_CIF)
    b = Component.from_smiles("CC", code="ETH", seed=0)
    job = Assembly([Ligand(a, ids="A"), Ligand(b, ids="B")], bonds=[Bond(("A", 1, "C2"), ("B", 1, "C1"))])

    for name, feats in featurize_all_atom_ports(job, ports=("protenix2", "opendde", "esmfold2")).items():
        assert "O1" not in feats.atom_array.atom_name.tolist(), name
        assert feats.n_atom == 4, name


def test_single_atom_ion_and_multi_component_ligands_work_across_ports():
    ion = Component.from_smiles("[Zn+2]", code="XZN", seed=0)
    eth = Component.from_smiles("CCO", code="XET", seed=0)
    job = Assembly([Ligand((ion, eth), ids="L")])

    for name, prepared in featurize_all_atom_ports(job).items():
        assert prepared.n_atom == 4, name
        assert prepared.atom_array.res_name.tolist() == ["XZN", "XET", "XET", "XET"], name


def test_ports_reject_conflicting_component_codes_and_oversized_boltz_codes():
    c1 = Component.from_smiles("CCO", code="LIG", seed=0)
    c2 = Component.from_smiles("CCC", code="LIG", seed=0)
    with pytest.raises(ValueError, match="conflicting custom components"):
        Assembly([Ligand(c1, ids="A"), Ligand(c2, ids="B")])

    long_code = Component.from_smiles("CCO", code="TOOLONG", seed=0)
    with pytest.raises(ValueError, match="5-char limit"):
        boltz2_build_target(Assembly([Ligand(long_code, ids="A")]))


def test_custom_cif_component_works_as_polymer_modification_across_all_six_ports():
    aa = Component.from_cif(CUSTOM_AA_CIF)
    assert aa.mol_type() == "protein"
    job = Assembly([Protein("X", ids="A", modifications=[Modification(1, aa)])])

    prepared_by_port = featurize_all_atom_ports(job)
    for name, prepared in prepared_by_port.items():
        assert set(prepared.atom_array.res_name.tolist()) == {"XAA"}, name
        assert {"N", "CA", "C", "O", "CB"} <= set(prepared.atom_array.atom_name.tolist()), name
    for name in ("boltz2", "promera"):
        assert "OXT" not in prepared_by_port[name].atom_array.atom_name.tolist(), name
    for name in ("protenix2", "opendde", "esmfold2"):
        assert "OXT" in prepared_by_port[name].atom_array.atom_name.tolist(), name


def test_boltz2_affinity_mw_includes_hydrogens_salt_parent_and_validation():
    comp = Component.from_smiles(IBUPROFEN, code="IBU", seed=0)
    salt = Ligand(smiles="CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)[O-].[Na+]", ids="L")
    for lig in (Ligand(comp, ids="L"), Ligand(smiles=IBUPROFEN, ids="L"), salt):
        target = boltz2_build_target(Assembly([lig]), affinity=Boltz2Affinity("L"))
        assert target.affinity is not None
        assert target.affinity.mw == pytest.approx(206.285, abs=0.05)

    long_mod = Component.from_smiles("CCO", code="TOOLONG", seed=0)
    with pytest.raises(ValueError, match="5-char limit"):
        boltz2_build_target(Assembly([Protein("X", ids="A", modifications=[Modification(1, long_mod)])]))

    long_atom = Component(
        code="LA",
        atom_name=np.array(["CARBON"]),
        element=np.array(["C"]),
        charge=np.array([0]),
        coord=np.array([[0.0, 0.0, 0.0]], np.float32),
        mask=np.array([True]),
        leaving=np.array([False]),
        bonds=np.zeros((0, 2), np.int32),
    )
    with pytest.raises(ValueError, match="4 chars"):
        boltz2_build_target(Assembly([Ligand(long_atom, ids="L")]))
    with pytest.raises(ValueError, match="non-empty"):
        Ligand(smiles="   ", ids="L")
    with pytest.raises(ValueError, match="invalid ligand CCD"):
        Ligand([], ids="L")

    no_coords_cif = """data_NC1
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 N ? ? ?
C2 C 0 N ? ? ?
"""
    no_coords = Component.from_cif(no_coords_cif, generate_conformer=False)
    with pytest.raises(ValueError, match="without coordinates"):
        boltz2_build_target(Assembly([Ligand(no_coords, ids="L")]))


def test_custom_and_smiles_only_jobs_never_load_disk_stores(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("disk store should not be loaded")

    monkeypatch.setattr("mufold.models.boltz2.data.structure.mol_store", fail)
    monkeypatch.setattr("mufold.models.boltz2.data.features.mol_store", fail)
    monkeypatch.setattr("mufold.models.protenix2.data.ccd.conformer_store", fail)

    comp = Component.from_smiles("CCO", code="ETH", seed=0)
    aa = Component.from_cif(CUSTOM_AA_CIF)
    assert boltz2_features(Assembly([Ligand(comp, ids="L")]), augment=False).n_atom == 3
    assert boltz2_features(Assembly([Ligand(smiles="CCO", ids="L")]), augment=False).n_atom == 3
    assert (
        boltz2_features(Assembly([Protein("X", ids="A", modifications=[Modification(1, aa)])]), augment=False).n_atom
        == 5
    )
    assert protenix_features(Assembly([Ligand(smiles="CCO")]), ref_pos_augment=False).n_atom == 3


def test_deuterated_water_and_all_hydrogen_components_behave_consistently():
    d2o = Component.from_smiles("[2H]O[2H]", code="D2O", seed=0)
    b = boltz2_features(Assembly([Ligand(d2o, ids="L")]), augment=False)
    assert b.atom_array.atom_name.tolist() == ["O1"]
    assert b.atom_array.element.tolist() == ["O"]

    h2 = Component.from_smiles("[H][H]", code="H2", seed=0)
    job = Assembly([Ligand(h2, ids="L")])
    for run in ALL_ATOM_FEATURIZERS.values():
        with pytest.raises(ValueError, match="no heavy atoms"):
            run(job)


def test_entity_grouping_smiles_collision_avoidance_branched_and_chain_breaks():
    comp = Component.from_smiles("CCO", code="LIG1", seed=0)
    job = Assembly([Ligand(comp, ids="A"), Ligand("LIG1", ids="B"), Ligand(smiles="CCC", ids="C")])

    b_target = boltz2_build_target(job)
    by_name = {c.name: c.entity_id for c in b_target.chains}
    assert by_name["A"] == by_name["B"]
    assert "LIG2" in b_target.extra_mols

    e_chains = esmfold2_chains(job)
    assert e_chains[0].entity_id == e_chains[1].entity_id
    assert e_chains[2].residues == ("LIG2",)

    l01 = Component.from_smiles("CCO", code="l01", seed=0)
    p_feats = protenix_features(Assembly([Ligand(l01), Ligand(smiles="CCC")]), ref_pos_augment=False)
    assert set(p_feats.atom_array.res_name.tolist()) == {"l01", "l02"}

    gly = Component.from_smiles("CCO", code="GLY1", seed=0)
    pm = promera_features(Assembly([Ligand((gly, gly), ids="G", branched=True)]), rng=np.random.RandomState(0))
    assert pm.n_atom == 6
    with pytest.raises(ValueError, match="branched ligands require CCD codes or Components"):
        Ligand(smiles="CCO", ids="G", branched=True)

    aa = Component.from_cif(CUSTOM_AA_CIF)
    cb = esmfold2_features(
        Assembly([Protein("X:X", ids="P", modifications=[Modification(1, aa), Modification(3, aa)])])
    )
    assert sorted(set(cb.atom_array.chain_id.tolist())) == ["P_0", "P_1"]
    assert set(cb.atom_array.res_name.tolist()) == {"XAA"}


def test_non_terminal_custom_polymer_modification_links_backbone_and_drops_internal_oxt():
    aa = Component.from_cif(CUSTOM_AA_CIF)
    job = Assembly([Protein("XX", modifications=[Modification(1, aa), Modification(2, aa)])])
    for name, prepared in featurize_all_atom_ports(job, ports=("protenix2", "opendde")).items():
        res1 = prepared.atom_array[prepared.atom_array.res_id == 1]
        res2 = prepared.atom_array[prepared.atom_array.res_id == 2]
        assert "OXT" not in res1.atom_name.tolist(), name
        assert "OXT" in res2.atom_name.tolist(), name
