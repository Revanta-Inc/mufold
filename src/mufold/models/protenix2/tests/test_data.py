import numpy as np
import pytest
from biotite.structure import AtomArray

from mufold import DNA, RNA, Assembly, Ligand, Modification, Protein, Template
from mufold.models.protenix2.data import (
    EncodedTemplate,
    encode_template,
    features_for_job,
    pad_features,
    unpad_features,
)
from mufold.models.protenix2.data.constants import (
    ATOM37,
    ATOM37_ORDER,
    GAP,
    RES_ATOMS,
    STD_RESIDUES_WITH_GAP,
    UNKNOWN_PROTEIN,
)
from mufold.models.protenix2.data.structure import polymer_residues
from mufold.models.protenix2.tests._jobs import COMPLEX, needs_store, store_available
from mufold.models.protenix2.tests._pipeline_jobs import (
    TEMPLATE_QUERY,
    nanobody_templates,
    nanobody_templates_from_atoms,
)


@pytest.fixture(scope="module")
def complex_features():
    if not store_available():
        pytest.skip(needs_store.kwargs["reason"])
    return features_for_job(COMPLEX, ref_pos_augment=False).features


def test_pad_round_trip(complex_features):
    n, a, m = len(complex_features["token_index"]), len(complex_features["ref_pos"]), len(complex_features["msa"])
    padded = pad_features(complex_features, tokens=n + 7, atoms=a + 13, msa_rows=m + 3)
    assert padded["msa"].shape == (m + 3, n + 7)
    assert padded["template_distogram"].shape == (4, n + 7, n + 7, 39)
    restored = unpad_features(padded)
    assert restored.keys() == complex_features.keys()
    for key, value in complex_features.items():
        assert restored[key].dtype == value.dtype, key
        np.testing.assert_array_equal(restored[key], value, key)


def test_pad_masks_and_values(complex_features):
    f = complex_features
    n, a, m = len(f["token_index"]), len(f["ref_pos"]), len(f["msa"])
    p = pad_features(f, tokens=n + 3, atoms=a + 4, msa_rows=m + 2)
    assert p["token_mask"].tolist() == [True] * n + [False] * 3
    assert p["atom_mask"].tolist() == [True] * a + [False] * 4
    assert p["msa_row_mask"].tolist() == [True] * m + [False] * 2
    assert p["asym_id"][n:].tolist() == [f["asym_id"].max() + 1 + i for i in range(3)]
    assert p["entity_id"][n:].tolist() == [f["entity_id"].max() + 1 + i for i in range(3)]
    assert (p["sym_id"][n:] == 0).all()
    assert (p["residue_index"][n:] == 1).all()
    assert not p["restype"][n:].any()
    assert not p["token_bonds"][n:].any()
    assert not p["token_bonds"][:, n:].any()
    assert p["ref_space_uid"][a:].tolist() == [-1, -2, -3, -4]
    assert (p["atom_to_token_idx"][a:] == n + 2).all()
    assert not p["ref_mask"][a:].any()
    assert not p["ref_pos"][a:].any()
    assert (p["msa"][m:] == GAP).all()
    assert (p["msa"][:, n:] == GAP).all()
    assert not p["has_deletion"][m:].any()
    assert not p["deletion_value"][:, n:].any()
    assert not p["template_aatype"][:, n:].any()
    assert not p["template_distogram"][:, n:].any()


def test_pad_atoms_only_points_at_the_last_real_token(complex_features):
    n, a = len(complex_features["token_index"]), len(complex_features["ref_pos"])
    p = pad_features(complex_features, tokens=n, atoms=a + 2)
    assert (p["atom_to_token_idx"][a:] == n - 1).all()
    assert p["msa"].shape == complex_features["msa"].shape


def test_pad_adds_masks_when_absent(complex_features):
    bare = {k: v for k, v in complex_features.items() if k not in ("token_mask", "atom_mask", "msa_row_mask")}
    n = len(bare["token_index"])
    p = pad_features(bare, tokens=n + 1, atoms=len(bare["ref_pos"]))
    assert p["token_mask"].sum() == n
    assert p["msa_row_mask"].all()


def test_pad_rejects_shrinking_and_unknown_features(complex_features):
    n, a, m = len(complex_features["token_index"]), len(complex_features["ref_pos"]), len(complex_features["msa"])
    with pytest.raises(ValueError, match="cannot pad"):
        pad_features(complex_features, tokens=n - 1, atoms=a)
    with pytest.raises(ValueError, match="cannot pad"):
        pad_features(complex_features, tokens=n, atoms=a - 1)
    with pytest.raises(ValueError, match="cannot pad"):
        pad_features(complex_features, tokens=n, atoms=a, msa_rows=m - 1)
    with pytest.raises(ValueError, match="classify"):
        pad_features({**complex_features, "d_lm": np.zeros(3)}, tokens=n, atoms=a)


def test_sequences_are_checked():
    with pytest.raises(ValueError, match="outside"):
        polymer_residues(Protein(sequence="MKUB"))
    with pytest.raises(ValueError, match="outside"):
        polymer_residues(DNA(sequence="GATZ"))
    assert polymer_residues(DNA(sequence="GATUIX")) == ("DG", "DA", "DT", "DU", "DI", "DN")
    with pytest.raises(ValueError, match="outside the sequence"):
        Protein(sequence="MK", modifications=[Modification(3, "SEP")])
    assert polymer_residues(Protein(sequence="MKA", modifications=[Modification(2, "CCD_MLY")])) == (
        "MET",
        "MLY",
        "ALA",
    )
    assert polymer_residues(RNA(sequence="GAN")) == ("G", "A", "N")


@needs_store
def test_polymer_leaving_atoms():
    array = features_for_job(COMPLEX, ref_pos_augment=False).atom_array
    for chain in np.unique(array.chain_id):
        atoms = array[array.chain_id == chain]
        if atoms.res_name[0] == "MET":
            assert set(atoms.res_id[atoms.atom_name == "OXT"].tolist()) == {atoms.res_id.max()}
        if atoms.mol_type[0] in ("dna", "rna"):
            assert atoms.res_id[atoms.atom_name == "OP3"].tolist() == [1]
        if atoms.res_name[0] == "NAG":
            assert "O1" in atoms.atom_name[atoms.res_id == 1]
            assert "O1" not in atoms.atom_name[atoms.res_id == 2]


@needs_store
def test_smiles_conformers_are_seeded():
    def ref_pos(seed):
        job = Assembly([Ligand(smiles="CC(=O)Nc1ccc(O)cc1", seed=seed)], name="j")
        return features_for_job(job, ref_pos_augment=False).features["ref_pos"]

    np.testing.assert_array_equal(ref_pos(3), ref_pos(3))
    assert not np.allclose(ref_pos(3), ref_pos(4))


@needs_store
def test_templates_reach_the_features_unless_switched_off():
    job = Assembly([Protein(sequence=TEMPLATE_QUERY, templates=nanobody_templates_from_atoms())], name="j")
    on = features_for_job(job, ref_pos_augment=False).features
    off = features_for_job(job, ref_pos_augment=False, use_templates=False).features
    assert on["template_pseudo_beta_mask"][:2].any()
    assert not on["template_pseudo_beta_mask"][2:].any()
    assert not off["template_pseudo_beta_mask"].any()
    assert (off["template_aatype"][0] == GAP).all()
    assert not off["template_aatype"][1:].any()


_ATOM_NAMES = {
    "SEP": ("N", "CA", "C", "O", "CB", "OG", "P", "O1P", "O2P", "O3P", "H"),
    "MSE": ("N", "CA", "C", "O", "CB", "CG", "SE", "CE"),
}


def _structure(residues: list[tuple[int, str]]) -> AtomArray:
    rows = [
        (number, name, atom)
        for number, name in residues
        for atom in _ATOM_NAMES.get(name) or tuple(a for a in RES_ATOMS[name] if a != "OXT")
    ]
    rows.append((900, "HOH", "O"))
    atoms = AtomArray(len(rows))
    atoms.chain_id = np.full(len(rows), "A")
    atoms.res_id, atoms.res_name, atoms.atom_name = (np.array(column) for column in zip(*rows, strict=True))
    atoms.coord = np.arange(3 * len(rows), dtype=np.float32).reshape(-1, 3)
    return atoms


def _coord(atoms: AtomArray, number: int, name: str) -> np.ndarray:
    return atoms.coord[(atoms.res_id == number) & (atoms.atom_name == name)][0]


def _types(*names: str) -> list[int]:
    return [STD_RESIDUES_WITH_GAP[name] for name in names]


def _resolved(template: EncodedTemplate, position: int) -> list[str]:
    return [ATOM37[slot] for slot in np.flatnonzero(template.atom_mask[position])]


def test_from_atoms_places_residues_by_number():
    atoms = _structure([(1, "MET"), (2, "LYS"), (4, "GLY"), (5, "ALA")])
    template = encode_template(Template(atoms, "A"), "MKTGAV")
    assert template.aatype.tolist() == _types("MET", "LYS", "-", "GLY", "ALA", "-")
    assert template.atom_mask.sum(axis=1).tolist() == [8, 9, 0, 4, 5, 0]
    for position, number in ((0, 1), (1, 2), (3, 4), (4, 5)):
        for name in _resolved(template, position):
            np.testing.assert_array_equal(
                template.atom_positions[position, ATOM37_ORDER[name]], _coord(atoms, number, name)
            )
    assert not template.atom_positions[[2, 5]].any()


def test_from_atoms_follows_a_residue_map():
    atoms = _structure([(10, "GLY"), (11, "ALA"), (12, "SER"), (13, "VAL")])
    template = encode_template(Template(atoms, "A", residue_map={11: 0, 13: 4, 99: 2}), "AKGSVL")
    assert template.aatype.tolist() == _types("ALA", "-", "-", "-", "VAL", "-")
    assert _resolved(template, 0) == ["N", "CA", "C", "CB", "O"]
    np.testing.assert_array_equal(template.atom_positions[4, ATOM37_ORDER["CB"]], _coord(atoms, 13, "CB"))
    assert not template.atom_mask[[1, 2, 3, 5]].any()


def test_from_atoms_keeps_the_template_residue_types():
    template = encode_template(Template(_structure([(1, "MET"), (2, "ARG"), (3, "SEP")]), "A"), "MKS")
    assert template.aatype.tolist() == _types("MET", "ARG", "UNK")
    assert _resolved(template, 2) == ["N", "CA", "C", "CB", "O", "OG"]


def test_from_atoms_puts_the_arginine_nh1_nearer_cd():
    atoms = _structure([(1, "ARG"), (2, "GLY")])
    nh1, nh2 = (np.flatnonzero(atoms.atom_name == name)[0] for name in ("NH1", "NH2"))
    atoms.coord[[nh1, nh2]] = atoms.coord[[nh2, nh1]]
    template = encode_template(Template(atoms, "A"), "RG")
    np.testing.assert_array_equal(template.atom_positions[0, ATOM37_ORDER["NH1"]], atoms.coord[nh2])
    np.testing.assert_array_equal(template.atom_positions[0, ATOM37_ORDER["NH2"]], atoms.coord[nh1])


def test_from_atoms_reads_mse_as_met():
    mse = encode_template(Template(_structure([(1, "MSE"), (2, "LYS")]), "A"), "MK")
    met = encode_template(Template(_structure([(1, "MET"), (2, "LYS")]), "A"), "MK")
    assert mse.aatype.tolist() == _types("MET", "LYS")
    assert "SD" in _resolved(mse, 0)
    for key in ("aatype", "atom_positions", "atom_mask"):
        np.testing.assert_array_equal(getattr(mse, key), getattr(met, key), key)


@needs_store
def test_from_atoms_templates_land_on_their_chains_tokens():
    template = Template(_structure([(1, "MET"), (2, "LYS"), (4, "GLY"), (5, "ALA")]), "A")
    job = Assembly([Protein(sequence="GSWTEH"), Protein(sequence="MKTGAV", templates=[template])], name="j")
    features = features_for_job(job, ref_pos_augment=False).features
    assert features["template_aatype"][0].tolist() == [GAP] * 6 + _types("MET", "LYS", "-", "GLY", "ALA", "-")
    assert not features["template_aatype"][1:].any()
    resolved = np.isin(np.arange(12), [6, 7, 9, 10]).astype(np.float32)
    for key in ("template_pseudo_beta_mask", "template_backbone_frame_mask"):
        np.testing.assert_array_equal(features[key][0], resolved[:, None] * resolved[None, :], key)
        assert not features[key][1:].any(), key


def test_from_atoms_reproduces_the_reference_template_arrays():
    first, second = (encode_template(t, TEMPLATE_QUERY) for t in nanobody_templates_from_atoms())
    ref_first, ref_second = nanobody_templates()
    mse, water = 31, 39
    assert (first.aatype[mse], ref_first.aatype[mse]) == (STD_RESIDUES_WITH_GAP["MET"], UNKNOWN_PROTEIN)
    assert (second.aatype[water], ref_second.aatype[water]) == (GAP, UNKNOWN_PROTEIN)
    assert (_resolved(second, water), _resolved(ref_second, water)) == ([], ["O"])
    np.testing.assert_array_equal(np.delete(first.aatype, mse), np.delete(ref_first.aatype, mse))
    np.testing.assert_array_equal(first.atom_mask, ref_first.atom_mask)
    np.testing.assert_array_equal(np.delete(second.aatype, water), np.delete(ref_second.aatype, water))
    np.testing.assert_array_equal(np.delete(second.atom_mask, water, 0), np.delete(ref_second.atom_mask, water, 0))
    for ours, theirs in ((first, ref_first), (second, ref_second)):
        resolved = ours.atom_mask.astype(bool)
        shift = ours.atom_positions[resolved].astype(np.float64) - theirs.atom_positions[resolved]
        np.testing.assert_allclose(shift, np.broadcast_to(shift.mean(axis=0), shift.shape), rtol=0, atol=1e-5)
