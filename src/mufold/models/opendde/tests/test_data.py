import numpy as np
import pytest

from mufold import DNA, RNA, Assembly, Bond, Ligand, Modification, Protein
from mufold.models.opendde.data import chains_for_job, features_for_job
from mufold.models.opendde.data.ccd import Component, get_component, leaving_groups
from mufold.models.opendde.data.constants import N_ELEMENTS, N_RESTYPES, STD_RESIDUES
from mufold.models.opendde.data.encoding import encode_elements, encode_restypes
from mufold.models.opendde.data.structure import Chain, build_atom_array, residues_for_sequence
from mufold.models.opendde.data.tokens import tokenize_structural
from mufold.models.opendde.data.windows import window_pair_features
from mufold.models.opendde.tests._tiny import needs_ccd, needs_store


def test_copies_become_separate_chains():
    job = Assembly((Protein("AG", copies=3),))
    chains = chains_for_job(job)
    assert [c.chain_id for c in chains] == ["A", "B", "C"]
    assert [c.copy_index for c in chains] == [0, 1, 2]
    assert {c.entity_id for c in chains} == {0}


def test_modification_is_one_based_and_replaces_a_residue():
    job = Assembly((Protein("AG", modifications=(Modification(2, "CCD_SEP"),)),))
    assert chains_for_job(job)[0].residues == ("ALA", "SEP")


@pytest.mark.parametrize(
    ("sequence", "mol_type", "expected"),
    [
        ("AG", "protein", ("ALA", "GLY")),
        ("ACGTXIU", "dna", ("DA", "DC", "DG", "DT", "DN", "DI", "DU")),
        ("ACGUXI", "rna", ("A", "C", "G", "U", "N", "I")),
        ("AX", "protein", ("ALA", "UNK")),
        ("AZ", "protein", None),
        ("AT", "rna", None),
    ],
)
def test_sequence_to_ccd_codes(sequence, mol_type, expected):
    if expected is None:
        with pytest.raises(ValueError, match=f"{mol_type} sequence .* '{sequence[-1]}'"):
            residues_for_sequence(sequence, mol_type)
    else:
        assert residues_for_sequence(sequence, mol_type) == expected


def test_restype_encoding_folds_ligands_onto_unknown():
    encoded = encode_restypes(np.array(["ALA", "ATP", "DA"]))
    assert encoded.shape == (3, N_RESTYPES)
    assert int(encoded[0].argmax()) == STD_RESIDUES["ALA"]
    assert int(encoded[1].argmax()) == STD_RESIDUES["UNK"]
    assert int(encoded[2].argmax()) == STD_RESIDUES["DA"]


def test_element_encoding():
    encoded = encode_elements(np.array(["C", "N", "ZZ"]))
    assert encoded.shape == (3, N_ELEMENTS)
    assert int(encoded[2].argmax()) == 0


@needs_store
def test_conformer_lookup_drops_hydrogens():
    with_h = get_component("ALA", keep_hydrogens=True)
    without = get_component("ALA")
    assert without is not None
    assert with_h is not None
    assert len(without) < len(with_h)
    assert not np.isin(without.element, ("H", "D")).any()
    assert get_component("NOT_A_CODE") is None


@needs_store
def test_an_unknown_component_is_rejected_by_name():
    with pytest.raises(ValueError, match="'NOPE1' is not in the conformer store"):
        features_for_job(Assembly((Ligand("NOPE1"),)))


def test_leaving_groups_follow_ccd_bond_order():
    component = Component(
        "X",
        atom_name=np.array(["C", "O1", "O2"]),
        bonds=np.array([[0, 2], [0, 1]]),
        leaving=np.array([False, True, True]),
    )
    assert leaving_groups(component)["C"] == [["O2"], ["O1"]]


@needs_store
def test_leaving_groups_of_an_amino_acid():
    component = get_component("ALA", keep_hydrogens=True)
    assert component is not None
    groups = leaving_groups(component)
    assert set(groups["C"][0]) == {"OXT", "HXT"}


@needs_store
def test_twin_indices_point_at_the_other_half():
    atoms = build_atom_array([Chain("A", 0, "protein", ("ALA", "TRP"))])
    structural = tokenize_structural(atoms)
    assert structural[0].twin_token_idx == 1
    assert structural[1].twin_token_idx == 0
    assert structural[2].twin_token_idx == 3


def test_window_offsets_are_antisymmetric():
    ref_pos = np.arange(12, dtype=np.float32).reshape(4, 3)
    uid = np.zeros(4, int)
    d_lm, _ = window_pair_features(ref_pos, uid, n_queries=4, n_keys=4)
    np.testing.assert_allclose(d_lm[0], -np.swapaxes(d_lm[0], 0, 1), atol=1e-6)


def _per_residue(prepared):
    rows = np.unique(prepared.token_res_id, return_index=True)[1]
    left, right = prepared.token_res_id[np.array(np.nonzero(prepared.features["token_bonds"]))]
    names = [list(STD_RESIDUES)[i] for i in prepared.features["restype"][rows].argmax(-1)]
    return names, sorted({(int(a), int(b)) for a, b in zip(left, right, strict=True) if a < b})


@needs_store
@needs_ccd
@pytest.mark.parametrize(
    ("polymer", "codes", "restypes", "linked"),
    [
        (Protein, ("SEP", "HYP", "MSE", "NLE"), ["SER", "PRO", "MET", "LEU"], []),
        (Protein, ("ACE", "GLY", "GLY", "NME"), ["UNK", "GLY", "GLY", "UNK"], [(1, 2), (3, 4)]),
        (RNA, ("5MC", "PSU", "I"), ["C", "U", "N"], []),
        (DNA, ("6MA", "DU", "DI"), ["DA", "DN", "DN"], []),
    ],
)
def test_modified_residues_read_as_their_parent_and_caps_as_bonded_ligands(polymer, codes, restypes, linked):
    chain = polymer("G" * len(codes), modifications=tuple(Modification(i, c) for i, c in enumerate(codes, 1)))
    prepared = features_for_job(Assembly((chain,)))
    assert _per_residue(prepared) == (restypes, linked)
    assert set(prepared.token_mol_type) == {chain.mol_type}


@needs_store
def test_selenomethionine_becomes_methionine_after_its_bonds_are_made():
    protein = Protein("M", modifications=(Modification(1, "MSE"),))
    f = features_for_job(Assembly((protein, Ligand("ZN")), bonds=(Bond(("A", 1, "SE"), ("B", 1, "ZN")),)))
    residue = f.atom_array.res_id[f.atom_array.chain_id == "A"].size
    assert residue == len(get_component("MET"))
    assert f.n_token == 2
    assert f.features["token_bonds"].sum() == 2
    assert f.atom_array.element[f.atom_array.atom_name == "SD"].tolist() == ["S"]


@needs_store
def test_disulfide_reaches_token_bonds_and_a_peptide_bond_does_not():
    bare = features_for_job(Assembly((Protein("C"), Protein("C"))))
    assert bare.features["token_bonds"].sum() == 0
    assert features_for_job(Assembly((Protein("CC"),))).features["token_bonds"].sum() == 0
    linked = features_for_job(
        Assembly((Protein("C"), Protein("C")), bonds=(Bond(("A", 1, "SG"), ("B", 1, "SG")),)),
    )
    np.testing.assert_array_equal(linked.features["token_bonds"], [[0, 1], [1, 0]])


@needs_store
def test_covalent_bond_drops_the_carboxyl_leaving_group():
    plain = features_for_job(Assembly((Protein("A"), Ligand("ZN"))))
    assert "OXT" in set(plain.atom_array.atom_name)
    bonded = features_for_job(
        Assembly((Protein("A"), Ligand("ZN")), bonds=(Bond(("A", 1, "C"), ("B", 1, "ZN")),)),
    )
    assert "OXT" not in set(bonded.atom_array.atom_name)


@needs_store
def test_one_covalent_bond_drops_the_first_ccd_leaving_group():
    # 9NE's CCD lists OXT before O.
    bonded = features_for_job(
        Assembly(
            (Ligand("9NE"), Ligand("ZN")),
            bonds=(Bond(("A", 1, "C"), ("B", 1, "ZN")),),
        ),
    )
    names = set(bonded.atom_array.atom_name)
    assert "OXT" not in names
    assert "O" in names


@needs_store
def test_explicit_copy_bond_links_only_named_chains():
    one = features_for_job(
        Assembly(
            (Protein("C", copies=2), Ligand("ZN", copies=2)),
            bonds=(Bond(("B", 1, "SG"), ("C", 1, "ZN")),),
        ),
    )
    assert one.features["token_bonds"][1, 2] == 1
    assert one.features["token_bonds"].sum() == 2


@needs_store
def test_reference_conformers_are_centered_and_augmentation_is_rigid():
    job = Assembly((Protein("ACD"),))
    f = features_for_job(job).features
    plain, uid = f["ref_pos"], f["ref_space_uid"]
    moved = features_for_job(job, rng=np.random.default_rng(0)).features["ref_pos"]

    assert not np.allclose(plain, moved)
    for conformer in np.unique(uid):
        a, b = plain[uid == conformer], moved[uid == conformer]
        np.testing.assert_allclose(a.mean(axis=0), 0.0, atol=1e-5)
        distances = lambda x: np.linalg.norm(x[:, None] - x[None], axis=-1)  # noqa: E731
        np.testing.assert_allclose(distances(a), distances(b), atol=1e-4)


@needs_store
def test_a_chain_without_alignments_reads_its_query():
    f = features_for_job(Assembly((Protein("MKTAYIAKQ"), Ligand("ZN")))).features
    query = f["restype"][:9].argmax(-1)
    assert (f["msa"][:, :9].argmax(-1) == query).all()
    np.testing.assert_array_equal(f["profile"][:9].argmax(-1), query)
    assert not f["has_deletion"].any()


def test_ligand_token_frames_reject_colinear_and_masked_atoms():
    from mufold.atom_array import Atom, array
    from mufold.models.opendde.data.features import _token_frames, center_reference_conformers
    from mufold.models.opendde.data.tokens import Token

    # 3 conformers: bent (valid), colinear (invalid), bent with masked atom (invalid).
    coords = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32
    )
    atoms = array(
        [
            Atom(c, chain_id="L", res_id=i // 3 + 1, res_name="LIG", atom_name=f"C{i}", element="C")
            for i, c in enumerate(coords)
        ]
    )
    atoms.set_annotation("mol_type", np.full(9, "ligand"))
    atoms.set_annotation("ref_space_uid", np.repeat([0, 1, 2], 3))
    atoms.set_annotation("ref_mask", np.array([1, 1, 1, 1, 1, 1, 1, 0, 1], np.int64))
    has_frame, _ = _token_frames(atoms, [Token(0, (i,), (f"C{i}",), center_atom_index=i) for i in range(9)], coords)
    assert has_frame.tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0]
    moved = center_reference_conformers(np.zeros((300, 3), np.float32), np.arange(300), rng=np.random.default_rng(0))
    assert np.all((moved >= -1.0) & (moved <= 1.0))
