import numpy as np
import pytest

from mufold import Assembly, Bond, Component, Ligand, Modification, Protein
from mufold.models.boltz2.data import Affinity as Boltz2Affinity
from mufold.models.boltz2.data.features import features_for_job as boltz2_features
from mufold.models.boltz2.data.structure import build_target as boltz2_build_target
from mufold.models.esmfold2.data import chains_for_job as esmfold2_chains
from mufold.models.esmfold2.data import features_for_job as esmfold2_features
from mufold.models.mol1.data import features_for_job as mol1_features
from mufold.models.opendde.data import features_for_job as opendde_features
from mufold.models.promera.data import features_for_job as promera_features
from mufold.models.protenix2.data import features_for_job as protenix_features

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

    job = Assembly([Ligand(comp, ids="L")], name="ibu")
    prepared_by_port = {
        "boltz2": boltz2_features(job, seed=0, augment=False),
        "protenix2": protenix_features(job, ref_pos_augment=False),
        "mol1": mol1_features(job, ref_pos_augment=False),
        "opendde": opendde_features(job, rng=np.random.default_rng(0)),
        "promera": promera_features(job, rng=np.random.RandomState(0)),
        "esmfold2": esmfold2_features(job),
    }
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
    job5 = Assembly([Ligand(smiles=IBUPROFEN, ids="L", seed=5)], name="s")
    first = {
        "boltz2": boltz2_features(job5, augment=False),
        "protenix2": protenix_features(job5, ref_pos_augment=False),
        "mol1": mol1_features(job5, ref_pos_augment=False),
        "opendde": opendde_features(job5, rng=np.random.default_rng(0)),
        "promera": promera_features(job5, rng=np.random.RandomState(0)),
        "esmfold2": esmfold2_features(job5),
    }
    again = {
        "boltz2": boltz2_features(job5, augment=False),
        "protenix2": protenix_features(job5, ref_pos_augment=False),
        "mol1": mol1_features(job5, ref_pos_augment=False),
        "opendde": opendde_features(job5, rng=np.random.default_rng(0)),
        "promera": promera_features(job5, rng=np.random.RandomState(0)),
        "esmfold2": esmfold2_features(job5),
    }
    for name in first:
        assert first[name].n_atom == 15, name
        np.testing.assert_allclose(first[name].features["ref_pos"], again[name].features["ref_pos"], err_msg=name)


@pytest.mark.parametrize(
    ("prepare", "name"),
    [
        (lambda job: boltz2_features(job, seed=0, augment=False), "C12"),
        (lambda job: boltz2_features(job, seed=0, augment=False, affinity="L"), "C12"),
        (lambda job: protenix_features(job, ref_pos_augment=False), "C9"),
        (lambda job: mol1_features(job, ref_pos_augment=False), "C9"),
        (lambda job: opendde_features(job, rng=np.random.default_rng(0)), "C9"),
        (lambda job: promera_features(job, rng=np.random.RandomState(0)), "C9"),
        (esmfold2_features, "C9"),
    ],
    ids=["boltz2", "boltz2-affinity", "protenix2", "mol1", "opendde", "promera", "esmfold2"],
)
def test_atom_map_bond_prepares_like_a_bond_to_the_atom_the_port_names(prepare, name):
    def acrylamide_on_cysteine(smiles, atom):
        return Assembly(
            [Protein("GCG", ids="A"), Ligand(smiles=smiles, ids="L")],
            name="cov",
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
            name="cov",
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
    job = Assembly([Ligand(a, ids="A"), Ligand(b, ids="B")], name="cov", bonds=[Bond(("A", 1, "C2"), ("B", 1, "C1"))])

    for name, feats in (
        ("protenix2", protenix_features(job, ref_pos_augment=False)),
        ("opendde", opendde_features(job, rng=np.random.default_rng(0))),
        ("esmfold2", esmfold2_features(job)),
    ):
        assert "O1" not in feats.atom_array.atom_name.tolist(), name
        assert feats.n_atom == 4, name


def test_single_atom_ion_and_multi_component_ligands_work_across_ports():
    ion = Component.from_smiles("[Zn+2]", code="XZN", seed=0)
    eth = Component.from_smiles("CCO", code="XET", seed=0)
    job = Assembly([Ligand((ion, eth), ids="L")], name="m")

    for name, prepared in (
        ("boltz2", boltz2_features(job, seed=0, augment=False)),
        ("protenix2", protenix_features(job, ref_pos_augment=False)),
        ("mol1", mol1_features(job, ref_pos_augment=False)),
        ("opendde", opendde_features(job, rng=np.random.default_rng(0))),
        ("promera", promera_features(job, rng=np.random.RandomState(0))),
        ("esmfold2", esmfold2_features(job)),
    ):
        assert prepared.n_atom == 4, name
        assert prepared.atom_array.res_name.tolist() == ["XZN", "XET", "XET", "XET"], name


def test_ports_reject_conflicting_component_codes_and_oversized_boltz_codes():
    c1 = Component.from_smiles("CCO", code="LIG", seed=0)
    c2 = Component.from_smiles("CCC", code="LIG", seed=0)
    with pytest.raises(ValueError, match="conflicting custom components"):
        Assembly([Ligand(c1, ids="A"), Ligand(c2, ids="B")], name="x")

    long_code = Component.from_smiles("CCO", code="TOOLONG", seed=0)
    with pytest.raises(ValueError, match="5-char limit"):
        boltz2_build_target(Assembly([Ligand(long_code, ids="A")], name="x"))


CUSTOM_AA_CIF = """data_XAA
_chem_comp.id XAA
_chem_comp.type 'L-peptide linking'
_chem_comp.one_letter_code A
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
N N 0 N -1.4 0.0 0.0
CA C 0 N 0.0 0.0 0.0
C C 0 N 0.5 1.4 0.0
O O 0 N 0.0 2.5 0.0
CB C 0 N 0.5 -0.7 1.2
OXT O 0 Y 1.8 1.5 0.0
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
N CA SING
CA C SING
CA CB SING
C O DOUB
C OXT SING
"""


def test_custom_cif_component_works_as_polymer_modification_across_all_six_ports():
    aa = Component.from_cif(CUSTOM_AA_CIF)
    assert aa.mol_type() == "protein"
    job = Assembly([Protein("X", ids="A", modifications=[Modification(1, aa)])], name="m")

    boltz = boltz2_features(job, seed=0, augment=False)
    protenix = protenix_features(job, ref_pos_augment=False)
    mol1 = mol1_features(job, ref_pos_augment=False)
    opendde = opendde_features(job, rng=np.random.default_rng(0))
    promera = promera_features(job, rng=np.random.RandomState(0))
    esmfold2 = esmfold2_features(job)

    for name, prepared in (
        ("boltz2", boltz),
        ("protenix2", protenix),
        ("mol1", mol1),
        ("opendde", opendde),
        ("promera", promera),
        ("esmfold2", esmfold2),
    ):
        assert set(prepared.atom_array.res_name.tolist()) == {"XAA"}, name
        assert {"N", "CA", "C", "O", "CB"} <= set(prepared.atom_array.atom_name.tolist()), name
    assert "OXT" not in boltz.atom_array.atom_name.tolist()
    assert "OXT" not in promera.atom_array.atom_name.tolist()
    assert "OXT" in protenix.atom_array.atom_name.tolist()
    assert "OXT" in opendde.atom_array.atom_name.tolist()
    assert "OXT" in esmfold2.atom_array.atom_name.tolist()


def test_boltz2_affinity_scores_a_salt_as_its_parent():
    salt = Ligand(smiles="CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)[O-].[Na+]", ids="L")
    target = boltz2_build_target(Assembly([salt], name="a"), affinity=Boltz2Affinity("L"))
    assert target.affinity is not None
    assert target.affinity.mw == pytest.approx(206.285, abs=0.05)


def test_boltz2_affinity_mw_includes_hydrogens_and_validates_modifications_and_coords():
    comp = Component.from_smiles(IBUPROFEN, code="IBU", seed=0)
    t_comp = boltz2_build_target(Assembly([Ligand(comp, ids="L")], name="a"), affinity=Boltz2Affinity("L"))
    t_smi = boltz2_build_target(Assembly([Ligand(smiles=IBUPROFEN, ids="L")], name="a"), affinity=Boltz2Affinity("L"))
    assert t_comp.affinity is not None
    assert t_smi.affinity is not None
    assert t_comp.affinity.mw == pytest.approx(206.285, abs=0.05)
    assert t_smi.affinity.mw == pytest.approx(206.285, abs=0.05)

    long_mod = Component.from_smiles("CCO", code="TOOLONG", seed=0)
    with pytest.raises(ValueError, match="5-char limit"):
        boltz2_build_target(Assembly([Protein("X", ids="A", modifications=[Modification(1, long_mod)])], name="x"))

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
        boltz2_build_target(Assembly([Ligand(long_atom, ids="L")], name="x"))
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
        boltz2_build_target(Assembly([Ligand(no_coords, ids="L")], name="nc"))


def test_custom_and_smiles_only_jobs_never_load_disk_stores(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("disk store should not be loaded")

    monkeypatch.setattr("mufold.models.boltz2.data.structure.mol_store", fail)
    monkeypatch.setattr("mufold.models.boltz2.data.features.mol_store", fail)
    monkeypatch.setattr("mufold.models.protenix2.data.ccd.conformer_store", fail)

    comp = Component.from_smiles("CCO", code="ETH", seed=0)
    aa = Component.from_cif(CUSTOM_AA_CIF)
    assert boltz2_features(Assembly([Ligand(comp, ids="L")], name="c"), augment=False).n_atom == 3
    assert boltz2_features(Assembly([Ligand(smiles="CCO", ids="L")], name="s"), augment=False).n_atom == 3
    assert (
        boltz2_features(
            Assembly([Protein("X", ids="A", modifications=[Modification(1, aa)])], name="m"), augment=False
        ).n_atom
        == 5
    )
    assert protenix_features(Assembly([Ligand(smiles="CCO")], name="s"), ref_pos_augment=False).n_atom == 3


def test_deuterated_water_and_all_hydrogen_components_behave_consistently():
    d2o = Component.from_smiles("[2H]O[2H]", code="D2O", seed=0)
    b = boltz2_features(Assembly([Ligand(d2o, ids="L")], name="d"), augment=False)
    assert b.atom_array.atom_name.tolist() == ["O1"]
    assert b.atom_array.element.tolist() == ["O"]

    h2 = Component.from_smiles("[H][H]", code="H2", seed=0)
    job = Assembly([Ligand(h2, ids="L")], name="h")
    for run in (
        lambda: boltz2_features(job, augment=False),
        lambda: protenix_features(job, ref_pos_augment=False),
        lambda: mol1_features(job, ref_pos_augment=False),
        lambda: opendde_features(job, rng=np.random.default_rng(0)),
        lambda: promera_features(job, rng=np.random.RandomState(0)),
        lambda: esmfold2_features(job),
    ):
        with pytest.raises(ValueError, match="no heavy atoms"):
            run()


def test_entity_grouping_smiles_collision_avoidance_branched_and_chain_breaks():
    comp = Component.from_smiles("CCO", code="LIG1", seed=0)
    job = Assembly([Ligand(comp, ids="A"), Ligand("LIG1", ids="B"), Ligand(smiles="CCC", ids="C")], name="g")

    b_target = boltz2_build_target(job)
    by_name = {c.name: c.entity_id for c in b_target.chains}
    assert by_name["A"] == by_name["B"]
    assert "LIG2" in b_target.extra_mols

    e_chains = esmfold2_chains(job)
    assert e_chains[0].entity_id == e_chains[1].entity_id
    assert e_chains[2].residues == ("LIG2",)

    l01 = Component.from_smiles("CCO", code="l01", seed=0)
    p_feats = protenix_features(Assembly([Ligand(l01), Ligand(smiles="CCC")], name="c"), ref_pos_augment=False)
    assert set(p_feats.atom_array.res_name.tolist()) == {"l01", "l02"}

    gly = Component.from_smiles("CCO", code="GLY1", seed=0)
    pm = promera_features(
        Assembly([Ligand((gly, gly), ids="G", branched=True)], name="b"), rng=np.random.RandomState(0)
    )
    assert pm.n_atom == 6
    with pytest.raises(ValueError, match="branched ligands require CCD codes or Components"):
        Ligand(smiles="CCO", ids="G", branched=True)

    aa = Component.from_cif(CUSTOM_AA_CIF)
    cb = esmfold2_features(
        Assembly([Protein("X:X", ids="P", modifications=[Modification(1, aa), Modification(3, aa)])], name="cb")
    )
    assert sorted(set(cb.atom_array.chain_id.tolist())) == ["P_0", "P_1"]
    assert set(cb.atom_array.res_name.tolist()) == {"XAA"}


def test_non_terminal_custom_polymer_modification_links_backbone_and_drops_internal_oxt():
    aa = Component.from_cif(CUSTOM_AA_CIF)
    job = Assembly([Protein("XX", modifications=[Modification(1, aa), Modification(2, aa)])], name="p")
    p = protenix_features(job, ref_pos_augment=False)
    o = opendde_features(job, rng=np.random.default_rng(0))
    for name, prepared in (("protenix2", p), ("opendde", o)):
        res1 = prepared.atom_array[prepared.atom_array.res_id == 1]
        res2 = prepared.atom_array[prepared.atom_array.res_id == 2]
        assert "OXT" not in res1.atom_name.tolist(), name
        assert "OXT" in res2.atom_name.tolist(), name
