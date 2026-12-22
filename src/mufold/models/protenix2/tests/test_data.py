import numpy as np
import pytest

from mufold import DNA, RNA, Assembly, AtomArray, Modification, Protein, Template
from mufold.models.protenix2.data import EncodedTemplate, encode_template, features_for_job, pad_features
from mufold.models.protenix2.data.constants import ATOM37, ATOM37_ORDER, GAP, RES_ATOMS, STD_RESIDUES_WITH_GAP
from mufold.models.protenix2.data.structure import polymer_residues
from mufold.models.protenix2.tests._jobs import COMPLEX
from mufold.models.protenix2.tests._tiny import needs_store


@needs_store
def test_padding_masks_and_values():
    f = features_for_job(COMPLEX, ref_pos_augment=False).features
    n, a, m = len(f["token_index"]), len(f["ref_pos"]), len(f["msa"])
    bare = {k: v for k, v in f.items() if k not in ("token_mask", "atom_mask", "msa_row_mask")}
    p = pad_features(bare, tokens=n + 3, atoms=a + 4, msa_rows=m + 2)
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
    with pytest.raises(ValueError, match="cannot pad"):
        pad_features(f, tokens=n, atoms=a, msa_rows=m - 1)


def test_polymer_letters():
    for polymer, unsupported in ((Protein("MKUB"), "BU"), (Protein("mk"), "km"), (DNA("GATZ"), "Z"), (RNA("GAT"), "T")):
        with pytest.raises(ValueError, match=f"letters outside .*: {unsupported}$"):
            polymer_residues(polymer)
    assert polymer_residues(DNA("GATUIX")) == ("DG", "DA", "DT", "DU", "DI", "DN")
    assert polymer_residues(RNA("GANIX")) == ("G", "A", "N", "I", "N")
    assert polymer_residues(Protein("MKA", modifications=[Modification(2, "MLY")])) == ("MET", "MLY", "ALA")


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
@pytest.mark.parametrize("cap", ["NME", "NH2"])
def test_terminal_caps_are_bonded_to_the_chain(cap):
    job = features_for_job(Assembly([Protein("GMKAG", modifications=[Modification(1, "ACE"), Modification(5, cap)])]))
    atoms = job.atom_array
    token = {
        (int(r), str(a)): int(t)
        for r, a, t in zip(atoms.res_id, atoms.atom_name, job.features["atom_to_token_idx"], strict=True)
    }
    assert job.features["token_bonds"][token[1, "C"], token[2, "N"]] == 1
    assert job.features["token_bonds"][token[4, "C"], token[5, "N"]] == 1
    assert "OXT" not in atoms.atom_name


@needs_store
def test_augmentation_is_a_rigid_motion_per_conformer():
    still = features_for_job(COMPLEX, ref_pos_augment=False).features
    moved = features_for_job(COMPLEX, rng=np.random.default_rng(1)).features["ref_pos"]
    for uid in np.unique(still["ref_space_uid"]):
        a, b = still["ref_pos"][still["ref_space_uid"] == uid], moved[still["ref_space_uid"] == uid]
        assert not np.allclose(a, b)
        da, db = (np.linalg.norm(x[:, None] - x[None], axis=-1) for x in (a, b))
        np.testing.assert_allclose(da, db, atol=1e-5)
        assert np.linalg.norm(b.mean(axis=0)) <= np.sqrt(3) + 1e-5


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
    template = encode_template(Template(atoms, "A", residue_map={11: 1, 13: 5, 99: 3}), "AKGSVL")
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
    job = Assembly([Protein(sequence="GSWTEH"), Protein(sequence="MKTGAV", templates=[template])])
    features = features_for_job(job, ref_pos_augment=False).features
    assert features["template_aatype"][0].tolist() == [GAP] * 6 + _types("MET", "LYS", "-", "GLY", "ALA", "-")
    assert not features["template_aatype"][1:].any()
    resolved = np.isin(np.arange(12), [6, 7, 9, 10]).astype(np.float32)
    for key in ("template_pseudo_beta_mask", "template_backbone_frame_mask"):
        np.testing.assert_array_equal(features[key][0], resolved[:, None] * resolved[None, :], key)
        assert not features[key][1:].any(), key
    without = features_for_job(job, ref_pos_augment=False, use_templates=False).features
    assert (without["template_aatype"][0] == GAP).all()
    assert not without["template_pseudo_beta_mask"].any()
