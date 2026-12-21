import numpy as np
import pytest

from mufold import AtomArray
from mufold.templates import place_residues, query_positions, template_chain


def chain(numbers: list[int], names: list[str], chain_id: str = "A") -> AtomArray:
    n = len(numbers)
    array = AtomArray(2 * n + 1)
    array.chain_id = np.array([chain_id] * (2 * n + 1))
    array.res_id = np.array([r for r in numbers for _ in range(2)] + [900])
    array.res_name = np.array([r for r in names for _ in range(2)] + ["HOH"])
    array.atom_name = np.array(["N", "CA"] * n + ["O"])
    array.element = np.array(["N", "C"] * n + ["O"])
    array.hetero = np.array([False] * (2 * n) + [True])
    array.coord = np.arange(3 * len(array), dtype=np.float32).reshape(-1, 3)
    return array


def test_residues_are_placed_by_number_and_unresolved_ones_stay_gaps():
    placed = place_residues(chain([1, 2, 5, 6], ["MET", "LYS", "MSE", "GLY"]), "A", 6)
    assert [(position, str(residue.res_name[0])) for position, residue in placed] == [
        (0, "MET"),
        (1, "LYS"),
        (4, "MSE"),
        (5, "GLY"),
    ]
    assert all(len(residue) == 2 for _, residue in placed)


def test_an_amino_acid_numbered_apart_from_the_chain_is_not_part_of_it():
    structure = chain([1, 2, 3, 6, 401], ["MET", "LYS", "ALA", "SER", "GLU"])
    assert np.unique(template_chain(structure, "A").res_id).tolist() == [1, 2, 3]
    assert [position for position, _ in place_residues(structure, "A", 6)] == [0, 1, 2]


def test_a_map_places_residues_and_leaves_the_others_out():
    structure = chain([10, 11, 12], ["GLY", "ALA", "SER"])
    placed = place_residues(structure, "A", 4, residue_map={11: 1, 12: 4, 99: 2})
    assert [(position, str(residue.res_name[0])) for position, residue in placed] == [(0, "ALA"), (3, "SER")]
    assert query_positions([10, 11, 12], 4, residue_map={11: 1, 12: 4}).tolist() == [-1, 0, 3]


@pytest.mark.parametrize(
    ("numbers", "length", "residue_map", "message"),
    [
        ([1, 2, 7], 6, None, "outside the query's 6 residues"),
        ([0, 1], 6, None, "outside the query"),
        ([1, 2], 6, {1: 0}, "outside the query's 6 positions"),
        ([1, 2], 6, {1: 7}, "outside the query's 6 positions"),
        ([1, 2], 6, {1: 1, 2: 1}, "two template residues at one query position"),
        ([1, 1], 6, None, "repeat"),
        ([1, 2], 6, {}, "places no template residue"),
        ([1, 2], 6, {101: 1, 102: 2}, "places no template residue"),
    ],
)
def test_placements_that_cannot_hold_are_refused(numbers, length, residue_map, message):
    with pytest.raises(ValueError, match=message):
        query_positions(numbers, length, residue_map=residue_map)


def test_insertion_codes_alternate_locations_and_missing_chains_are_refused():
    structure = chain([1, 2], ["GLY", "ALA"])
    structure.set_annotation("ins_code", np.array(["", "", "A", "A", ""]))
    with pytest.raises(ValueError, match="insertion codes"):
        place_residues(structure, "A", 4)
    doubled = chain([1, 2], ["GLY", "ALA"])
    doubled.atom_name = np.array(["N", "CA", "CA", "CA", "O"])
    with pytest.raises(ValueError, match="one alternate location"):
        place_residues(doubled, "A", 4)
    with pytest.raises(ValueError, match="no amino-acid chain 'B'"):
        place_residues(chain([1, 2], ["GLY", "ALA"]), "B", 4)


def test_residue_map_rejects_non_integer_and_non_positive_entries():
    from mufold.templates import Template

    atoms = chain([1, 2], ["GLY", "ALA"])
    for bad in ({True: 1}, {1: True}, {1: 1.5}, {"1": 1}, {1: "1"}):
        with pytest.raises(TypeError, match="integer pairs"):
            Template(atoms, "A", residue_map=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="integer pairs"):
            query_positions([1, 2], 4, residue_map=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1-based"):
        Template(atoms, "A", residue_map={1: 0})
