import numpy as np
import pytest
from biotite.structure import Atom, array

from mufold import Assembly, Ligand, Modification, Protein
from mufold.models.promera.data.ccd import STD_AA, ResidueTemplate
from mufold.models.promera.data.conditioning import DistanceConditioning


def test_pair_selection_preserves_shapes_without_imposing_a_pose():
    xyz = np.array([[0, 0, 0], [4, 0, 0], [0, 8, 0], [5, 8, 0], [np.nan] * 3])
    valid = np.array([True] * 4 + [False])
    binder = np.arange(5) < 2
    pairs = binder[:, None] == binder[None, :]
    shape = DistanceConditioning(xyz, valid, pair_mask=pairs).features(5)
    pose = DistanceConditioning(xyz, valid).features(5)
    assert shape["distogram_emb"][0, 1] == pose["distogram_emb"][0, 1] == 3
    assert shape["distogram_emb"][2, 3] == pose["distogram_emb"][2, 3] == 4
    assert not shape["distogram_mask"][:2, 2:].any()
    assert not shape["distogram_emb"][:2, 2:].any()
    assert pose["distogram_mask"][0, 2]
    assert pose["distogram_emb"][0, 2] == 7
    for f in (shape, pose):
        assert not f["distogram_mask"][4].any()
        assert not f["distogram_emb"][4].any()

    moved = xyz.copy()
    moved[:2] += [12, 0, 0]
    shifted_shape = DistanceConditioning(moved, valid, pair_mask=pairs).features(5)
    shifted_pose = DistanceConditioning(moved, valid).features(5)
    for name in shape:
        np.testing.assert_array_equal(shape[name], shifted_shape[name])
    assert shifted_pose["distogram_emb"][0, 2] != pose["distogram_emb"][0, 2]


@pytest.mark.parametrize("pairs", [np.ones((2, 2), bool), np.ones((3, 3), int), np.tri(3, dtype=bool)])
def test_invalid_pair_masks_are_rejected(pairs):
    with pytest.raises(ValueError, match="pair_mask"):
        DistanceConditioning(np.zeros((3, 3)), np.ones(3, bool), pair_mask=pairs).features(3)


@pytest.fixture(autouse=False)
def small_templates(monkeypatch):
    def template(code, keep_leaving):
        return ResidueTemplate(
            code=code,
            atom_name=np.array(["N", "CA", "C", "CB"]),
            symbol=np.array(["N", "C", "C", "C"]),
            atomic_number=np.array([7, 6, 6, 6]),
            charge=np.zeros(4, dtype=int),
            n_hydrogens=np.zeros(4, dtype=int),
            coord=np.zeros((4, 3)),
            bonds=np.zeros((0, 2), dtype=int),
        )

    monkeypatch.setattr("mufold.models.promera.data.structure.residue_template", template)


THREE = {v: k for k, v in STD_AA.items() if k != "MSE"}


def template(chain, residues):
    atoms = []
    for number, letter, x in residues:
        for name in ("N", "C") if x is None else ("N", "CA", "C"):
            coord = [x if name == "CA" else 0.0, 0.0, 0.0]
            atoms.append(Atom(coord, res_id=number, res_name=THREE[letter], atom_name=name, chain_id=chain))
    return array(atoms)


def test_unresolved_residues_leave_gaps_instead_of_shifting_later_tokens(small_templates):
    sequence = "ACDEFGHIKL"
    resolved = [(100 + i, letter, float(i)) for i, letter in enumerate(sequence) if i not in (3, 4)]
    job = Assembly((Protein("XXX", ids="B"), Protein(sequence, ids="T")), name="j")
    condition = DistanceConditioning.from_atoms(job, template("T", resolved))
    assert condition.coordinates.shape == (13, 3)
    expected = [False] * 3 + [i not in (3, 4) for i in range(10)]
    assert condition.mask.tolist() == expected
    np.testing.assert_array_equal(condition.coordinates[expected, 0], [i for i in range(10) if i not in (3, 4)])


def test_numbering_places_gaps_inside_repeats(small_templates):
    job = Assembly((Protein("AAAAAA", ids="T"),), name="j")
    atoms = template("T", [(10, "A", 0.0), (11, "A", 1.0), (14, "A", 4.0), (15, "A", 5.0)])
    condition = DistanceConditioning.from_atoms(job, atoms)
    assert condition.mask.tolist() == [True, True, False, False, True, True]
    np.testing.assert_array_equal(condition.coordinates[condition.mask, 0], [0, 1, 4, 5])


def test_ligand_tokens_and_copies_are_counted_by_the_jobs_own_layout(small_templates):
    sequence = "ACDE"
    job = Assembly((Ligand("ATP", ids="L"), Protein(sequence, ids=("A", "B")), Protein(sequence, ids="C")), name="j")
    atoms = array([*template("X", [(1, "A", 0.0), (3, "D", 2.0), (4, "E", 3.0)]), *template("Y", [(1, "A", 9.0)])])
    condition = DistanceConditioning.from_atoms(job, atoms, chains={"A": "X", "B": "Y"})
    assert condition.coordinates.shape == (16, 3)
    assert np.flatnonzero(condition.mask).tolist() == [4, 6, 7, 8]
    np.testing.assert_array_equal(condition.coordinates[[4, 6, 7, 8], 0], [0, 2, 3, 9])


def test_unmapped_chains_stay_unconditioned_by_default(small_templates):
    job = Assembly((Protein("ACD", ids="A"), Protein("ACD", ids="B")), name="j")
    condition = DistanceConditioning.from_atoms(job, template("B", [(1, "A", 1.0), (2, "C", 2.0), (3, "D", 3.0)]))
    assert condition.mask.tolist() == [False] * 3 + [True] * 3


def test_a_residue_without_a_ca_keeps_its_place_but_is_not_conditioned(small_templates):
    job = Assembly((Protein("ACDE", ids="T"),), name="j")
    condition = DistanceConditioning.from_atoms(job, template("T", [(1, "A", 0.0), (2, "C", None), (3, "D", 2.0)]))
    assert condition.mask.tolist() == [True, False, True, False]
    assert condition.features(4)["distogram_mask"].sum() == 4


def test_a_template_that_does_not_match_or_cannot_be_placed_is_refused(small_templates):
    job = Assembly((Protein("ACDE", ids="T"), Ligand("ZN", ids="L")), name="j")
    wrong = template("T", [(1, "W", 0.0), (2, "W", 1.0), (3, "W", 2.0)])
    with pytest.raises(ValueError, match="matches the sequence"):
        DistanceConditioning.from_atoms(job, wrong)
    DistanceConditioning.from_atoms(job, wrong, min_identity=0.0)
    with pytest.raises(ValueError, match="more than the sequence's"):
        DistanceConditioning.from_atoms(job, template("T", [(i, "A", 0.0) for i in range(1, 6)]))
    right = template("T", [(1, "A", 0.0)])
    with pytest.raises(ValueError, match="no chain 'Q'"):
        DistanceConditioning.from_atoms(job, right, chains={"T": "Q"})
    with pytest.raises(ValueError, match="not a protein"):
        DistanceConditioning.from_atoms(job, right, chains={"L": "T"})
    with pytest.raises(ValueError, match="unknown job chains"):
        DistanceConditioning.from_atoms(job, right, chains={"Z": "T"})


def test_a_residue_map_places_a_repeat_on_the_copy_the_alignment_does_not_choose(small_templates):
    job = Assembly((Protein("ACDACD", ids="T"), Protein("ACDE", ids="U")), name="j")
    atoms = array(
        [
            *template("T", [(101, "A", 1.0), (102, "C", 2.0), (103, "D", 3.0)]),
            *template("U", [(1, "A", 5.0), (2, "C", 6.0)]),
        ]
    )
    aligned = DistanceConditioning.from_atoms(job, atoms)
    assert aligned.mask.tolist() == [True] * 3 + [False] * 3 + [True, True, False, False]
    mapped = DistanceConditioning.from_atoms(job, atoms, residue_maps={"T": {101: 3, 102: 4, 103: 5}})
    assert mapped.mask.tolist() == [False] * 3 + [True] * 3 + [True, True, False, False]
    np.testing.assert_array_equal(mapped.coordinates[mapped.mask, 0], [1, 2, 3, 5, 6])


def test_a_mapped_residue_the_structure_lacks_stays_unconditioned(small_templates):
    job = Assembly((Protein("ACDEF", ids="T"),), name="j")
    atoms = template("T", [(1, "A", 0.0), (2, "C", 1.0), (4, "E", 3.0), (5, "F", 4.0)])
    condition = DistanceConditioning.from_atoms(job, atoms, residue_maps={"T": {1: 0, 2: 1, 3: 2, 4: 3}})
    assert condition.mask.tolist() == [True, True, False, True, False]
    np.testing.assert_array_equal(condition.coordinates[condition.mask, 0], [0, 1, 3])
    with pytest.raises(ValueError, match="places no template residue"):
        DistanceConditioning.from_atoms(job, atoms, residue_maps={"T": {3: 2}})


def test_a_residue_map_counts_tokens_by_the_jobs_own_layout(small_templates):
    job = Assembly((Ligand("ATP", ids="L"), Protein("AXDE", ids="T", modifications=[Modification(2, "SEP")])), name="j")
    atoms = template("T", [(11, "A", 0.0), (12, "S", 1.0), (13, "D", 2.0), (14, "E", 3.0)])
    condition = DistanceConditioning.from_atoms(job, atoms, residue_maps={"T": {11: 0, 12: 1, 13: 2, 14: 3}})
    assert condition.coordinates.shape == (11, 3)
    assert np.flatnonzero(condition.mask).tolist() == [4, 9, 10]
    np.testing.assert_array_equal(condition.coordinates[[4, 9, 10], 0], [0, 2, 3])


@pytest.mark.parametrize(
    ("residue_maps", "chains", "message"),
    [
        ({"T": {1: 4}}, None, "outside the query's 4 positions"),
        ({"T": {1: -1}}, None, "outside the query"),
        ({"T": {9: 4}}, None, "outside the query"),
        ({"T": {1: 0, 2: 0}}, None, "two template residues at one query position"),
        ({"T": {1: 1, 2: 2, 3: 3}}, None, "matches the sequence"),
        ({"Z": {1: 0}}, None, "unknown job chains"),
        ({"L": {1: 0}}, None, "residue map but no template chain"),
        ({"T": {1: 0}}, {}, "residue map but no template chain"),
    ],
)
def test_a_residue_map_that_cannot_hold_is_refused(small_templates, residue_maps, chains, message):
    job = Assembly((Protein("ACDE", ids="T"), Ligand("ZN", ids="L")), name="j")
    atoms = template("T", [(1, "A", 0.0), (2, "C", 1.0), (3, "D", 2.0)])
    with pytest.raises(ValueError, match=message):
        DistanceConditioning.from_atoms(job, atoms, chains=chains, residue_maps=residue_maps)


def test_a_homologs_map_needs_a_lower_identity_and_insertion_codes_are_refused(small_templates):
    job = Assembly((Protein("ACDE", ids="T"),), name="j")
    atoms = template("T", [(1, "A", 0.0), (2, "C", 1.0), (3, "D", 2.0)])
    shifted = DistanceConditioning.from_atoms(job, atoms, residue_maps={"T": {1: 1, 2: 2, 3: 3}}, min_identity=0.0)
    assert shifted.mask.tolist() == [False, True, True, True]
    atoms.ins_code[atoms.res_id == 3] = "A"
    with pytest.raises(ValueError, match="insertion codes"):
        DistanceConditioning.from_atoms(job, atoms, residue_maps={"T": {1: 0}})
