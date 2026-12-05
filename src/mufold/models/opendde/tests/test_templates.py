import numpy as np
import pytest
from biotite.structure import Atom, AtomArray, array

from mufold import Job, Ligand, Protein, Template
from mufold.models.opendde.data import EncodedTemplate, encode_template, features_for_job
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.data.constants import (
    GAP_RESTYPE,
    RES_ATOM_ORDER,
    RESTYPE_BACKBONE_INDEX,
    RESTYPE_INDEX,
    RESTYPE_PSEUDOBETA_INDEX,
    UNKNOWN_RESTYPE,
)
from mufold.models.opendde.data.template import MAX_TEMPLATES, template_features, template_pair_features

AMINO_ACIDS = [name for name, restype in RESTYPE_INDEX.items() if restype < UNKNOWN_RESTYPE]
BACKBONE = {"N": (-1.2, 0.8, 0.0), "CA": (0.0, 0.0, 0.0), "C": (1.3, 0.4, 0.0), "O": (1.9, 1.4, 0.0)}
CB = (0.0, -1.0, 1.0)


def structure(
    numbers: list[int], names: list[str], *, chain_id: str = "A", extra: dict[int, dict[str, tuple]] | None = None
) -> AtomArray:
    atoms = []
    for k, (number, name) in enumerate(zip(numbers, names, strict=True)):
        anchor = np.array([3.8 * k, k % 2, 0.0])
        offsets = BACKBONE | ({} if name == "GLY" else {"CB": CB}) | (extra or {}).get(number, {})
        for atom, offset in offsets.items():
            atoms.append(
                Atom(anchor + offset, chain_id=chain_id, res_id=number, res_name=name, atom_name=atom, element=atom[0])
            )
    atoms.append(Atom([0.0, 0.0, 9.0], chain_id=chain_id, res_id=900, res_name="HOH", atom_name="O", element="O"))
    return array(atoms)


def atom(atoms: AtomArray, number: int, name: str) -> np.ndarray:
    return atoms.coord[(atoms.res_id == number) & (atoms.atom_name == name)][0]


def slot(residue: str, name: str) -> int:
    return RES_ATOM_ORDER[residue][name]


def test_residues_are_placed_by_number_and_an_unresolved_one_is_a_gap():
    atoms = structure(
        [1, 2, 4, 5], ["ALA", "GLY", "TRP", "LYS"], extra={1: {"OXT": (2.0, -0.5, 0.0), "HA": (0.0, 1.0, 0.0)}}
    )
    template = encode_template(Template(atoms, "A"), "AGSWKV")
    gap = GAP_RESTYPE
    expected = [RESTYPE_INDEX["ALA"], RESTYPE_INDEX["GLY"], gap, RESTYPE_INDEX["TRP"], RESTYPE_INDEX["LYS"], gap]
    assert template.aatype.tolist() == expected
    assert template.atom_positions.shape == (6, 24, 3)
    assert np.flatnonzero(template.atom_mask[0]).tolist() == [0, 1, 2, 3, 4]
    assert np.flatnonzero(template.atom_mask[1]).tolist() == [0, 1, 2, 3]
    assert not template.atom_mask[[2, 5]].any()
    np.testing.assert_array_equal(template.atom_positions[3, slot("TRP", "CB")], atom(atoms, 4, "CB"))
    np.testing.assert_array_equal(template.atom_positions[0, slot("ALA", "N")], atom(atoms, 1, "N"))


def test_a_map_places_residues_and_a_homolog_keeps_its_own_types():
    atoms = structure([10, 11, 12], ["TRP", "LYS", "GLY"])
    template = encode_template(Template(atoms, "A", residue_map={11: 0, 12: 3, 99: 1}), "AAAA")
    assert template.aatype.tolist() == [RESTYPE_INDEX["LYS"], GAP_RESTYPE, GAP_RESTYPE, RESTYPE_INDEX["GLY"]]
    np.testing.assert_array_equal(template.atom_positions[0, slot("LYS", "CA")], atom(atoms, 11, "CA"))
    np.testing.assert_array_equal(template.atom_positions[3, slot("GLY", "CA")], atom(atoms, 12, "CA"))
    with pytest.raises(ValueError, match="outside the query"):
        encode_template(Template(atoms, "A"), "AAAA")


def test_every_amino_acid_fills_the_slots_the_geometry_tables_read():
    for k, name in enumerate(AMINO_ACIDS):
        names = [a for a in RES_ATOM_ORDER[name] if a not in BACKBONE and a != "CB"]
        extra = {k + 1: {a: (0.1 * i, 0.2 * i, 0.3) for i, a in enumerate(names)}}
        atoms = structure([k + 1, k + 2], [name, "GLY"], extra=extra)
        template = encode_template(Template(atoms, "A", residue_map={k + 1: 0}), "A")
        restype = RESTYPE_INDEX[name]
        assert template.aatype[0] == restype
        assert int(template.atom_mask[0].sum()) == len(RES_ATOM_ORDER[name]) - ("OXT" in RES_ATOM_ORDER[name])
        beta = "CA" if name == "GLY" else "CB"
        np.testing.assert_array_equal(
            template.atom_positions[0, RESTYPE_PSEUDOBETA_INDEX[restype]], atom(atoms, k + 1, beta)
        )
        for index, backbone in zip(RESTYPE_BACKBONE_INDEX[restype], ("C", "CA", "N"), strict=True):
            np.testing.assert_array_equal(template.atom_positions[0, index], atom(atoms, k + 1, backbone), err_msg=name)


def test_mse_is_methionine_and_another_modified_residue_is_unknown_keeping_its_n_alone():
    extras = {
        2: {"CG": (0.5, -1.8, 1.6), "SE": (0.4, -3.6, 1.2), "CE": (1.9, -4.2, 2.0)},
        3: {"OG": (0.5, -1.8, 1.6), "P": (0.4, -3.0, 1.2)},
    }
    atoms = structure([1, 2, 3], ["ALA", "MSE", "SEP"], extra=extras)
    template = encode_template(Template(atoms, "A"), "AMS")
    assert template.aatype.tolist() == [RESTYPE_INDEX["ALA"], RESTYPE_INDEX["MET"], UNKNOWN_RESTYPE]
    np.testing.assert_array_equal(template.atom_positions[1, slot("MET", "SD")], atom(atoms, 2, "SE"))
    np.testing.assert_array_equal(template.atom_positions[1, slot("MET", "CB")], atom(atoms, 2, "CB"))
    assert np.flatnonzero(template.atom_mask[2]).tolist() == [0]
    np.testing.assert_array_equal(template.atom_positions[2, 0], atom(atoms, 3, "N"))
    features = template_pair_features(template)
    distance = np.linalg.norm(atom(atoms, 1, "CB") - atom(atoms, 3, "N"))
    assert features["template_distogram"][0, 2].argmax() == max(
        np.searchsorted(np.linspace(3.25, 50.75, 39), distance) - 1, 0
    )
    assert features["template_pseudo_beta_mask"][0, 2] == 1
    assert not features["template_unit_vector"][2].any()
    assert features["template_backbone_frame_mask"][2].all()


def test_arginine_nitrogens_are_named_by_their_distance_to_cd():
    near, far = (1.0, -3.0, 2.5), (2.5, -4.0, 2.0)
    side_chain = {"CG": (0.5, -1.8, 1.6), "CD": (0.4, -2.6, 2.6), "NE": (1.4, -3.4, 2.4), "CZ": (2.0, -3.9, 2.2)}
    atoms = structure([1, 2], ["ARG", "GLY"], extra={1: side_chain | {"NH1": far, "NH2": near}})
    template = encode_template(Template(atoms, "A"), "RG")
    np.testing.assert_allclose(template.atom_positions[0, slot("ARG", "NH1")], atom(atoms, 1, "NH2"))
    np.testing.assert_allclose(template.atom_positions[0, slot("ARG", "NH2")], atom(atoms, 1, "NH1"))


def test_a_template_needs_the_dense_layout():
    with pytest.raises(ValueError, match="24 atoms per residue"):
        EncodedTemplate(np.zeros(3), np.zeros((3, 14, 3)), np.zeros((3, 14)))


def _store_available() -> bool:
    try:
        return get_component("ALA") is not None
    except FileNotFoundError:
        return False


needs_store = pytest.mark.skipif(not _store_available(), reason="no converted conformer store")


def template_of(names: list[str], *, shift: float = 0.0) -> Template:
    atoms = structure(list(range(1, len(names) + 1)), names)
    atoms.coord[:, 2] += shift
    return Template(atoms, "A")


def side_by_side(*templates: EncodedTemplate) -> EncodedTemplate:
    fields = [(t.aatype, t.atom_positions, t.atom_mask) for t in templates]
    return EncodedTemplate(*(np.concatenate(columns) for columns in zip(*fields, strict=True)))


@needs_store
def test_each_protein_chain_reads_its_own_entitys_templates():
    first = template_of(["SER", "GLY", "TRP", "ALA", "LEU", "ILE"])
    second = [template_of(["ALA"] * 7, shift=shift) for shift in (2.0, 30.0)]
    job = Job("x", (Protein("MKTAYI", templates=[first]), Protein("GSHMKLV", templates=second)))
    f = features_for_job(job, msa_depth=0).features
    a, b = np.arange(6), np.arange(6, 13)

    first_enc = encode_template(first, "MKTAYI")
    second_enc = [encode_template(t, "GSHMKLV") for t in second]
    aatype = f["template_aatype"]
    np.testing.assert_array_equal(aatype[0, a], first_enc.aatype)
    np.testing.assert_array_equal(aatype[0, b], second_enc[0].aatype)
    np.testing.assert_array_equal(aatype[1, a], 0)
    np.testing.assert_array_equal(aatype[1, b], second_enc[1].aatype)
    assert not aatype[2:].any()
    own = template_pair_features(second_enc[1])
    for key in ("template_distogram", "template_unit_vector", "template_backbone_frame_mask"):
        np.testing.assert_array_equal(f[key][1][np.ix_(b, b)], own[key], err_msg=key)
    assert f["template_pseudo_beta_mask"][0][np.ix_(a, b)].all()
    assert not f["template_pseudo_beta_mask"][1][np.ix_(a, b)].any()
    together = template_pair_features(side_by_side(first_enc, second_enc[0]))
    for key, value in together.items():
        np.testing.assert_array_equal(f[key][0], value, err_msg=key)


@needs_store
def test_short_chains_proteins_without_templates_and_ligands_read_the_empty_template():
    short = template_of(["ALA"] * 4)
    job = Job(
        "x",
        (
            Protein("MKTAYI", templates=[template_of(["ALA"] * 6)]),
            Protein("GSHM", templates=[short]),
            Protein("WWWWWW"),
            Ligand("ATP"),
            Ligand("ZN", copies=2),
        ),
    )
    f = features_for_job(job, msa_depth=0).features
    for chain in range(1, 6):
        tokens = f["asym_id"] == chain
        assert (f["template_aatype"][0, tokens] == GAP_RESTYPE).all(), chain
        assert not f["template_aatype"][1:, tokens].any(), chain
        assert not f["template_pseudo_beta_mask"][:, tokens].any(), chain
        assert not f["template_backbone_frame_mask"][:, :, tokens].any(), chain
    assert f["template_pseudo_beta_mask"][0, f["asym_id"] == 0].any()


@needs_store
def test_copies_share_their_entitys_first_four_templates():
    sequence = "MKTAYIAK"
    templates = [template_of(["ALA", "GLY"] * 4, shift=float(k)) for k in range(MAX_TEMPLATES + 1)]
    f = features_for_job(Job("x", (Protein(sequence, copies=2, templates=templates),)), msa_depth=0).features
    encoded = [encode_template(t, sequence) for t in templates[:MAX_TEMPLATES]]
    tiled = [side_by_side(t, t) for t in encoded]
    for key, value in template_features(tiled).items():
        np.testing.assert_array_equal(f[key], value, err_msg=key)
