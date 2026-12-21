import numpy as np
import pytest

from mufold import atom_array as struc
from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.data.templates import TemplateError, alignment_residue_map, template_features

CA = residue_constants.atom_order["CA"]


def _atoms(res_name: str, number: int, names: tuple[str, ...], *, hetero: bool = False) -> list[struc.Atom]:
    return [
        struc.Atom(
            [3.8 * number, float(k), 0.0],
            chain_id="A",
            res_id=number,
            res_name=res_name,
            atom_name=name,
            element=name[0],
            hetero=hetero,
        )
        for k, name in enumerate(names)
    ]


def _chain(sequence: str, numbers: list[int]) -> struc.AtomArray:
    return struc.array(
        [
            atom
            for letter, number in zip(sequence, numbers, strict=True)
            for atom in _atoms(
                residue_constants.restype_1to3[letter],
                number,
                ("N", "CA", "C", "O") if letter == "G" else ("N", "CA", "C", "O", "CB"),
            )
        ]
    )


def _placed_numbers(features: dict) -> list[int]:
    return np.rint(features["template_all_atom_positions"][0, :, CA, 0] / 3.8).astype(int).tolist()


def test_residues_are_placed_by_number_and_a_gap_stays_a_gap():
    structure = _chain("GAGAGAGA", [1, 2, 3, 4, 7, 8, 9, 10])
    features = template_features("GAGAGAGAGA", structure, "A")
    assert features["template_sequence"][0] == b"GAGA--GAGA"
    assert _placed_numbers(features) == [1, 2, 3, 4, 0, 0, 7, 8, 9, 10]
    assert not features["template_all_atom_masks"][0, 4:6].any()
    shapes = {k: (v.shape, v.dtype) for k, v in features.items()}
    assert shapes == {
        "template_aatype": ((1, 10, 22), np.float32),
        "template_all_atom_masks": ((1, 10, 37), np.float32),
        "template_all_atom_positions": ((1, 10, 37, 3), np.float32),
        "template_domain_names": ((1,), object),
        "template_sequence": ((1,), object),
        "template_sum_probs": ((1, 1), np.float32),
    }
    shifted = template_features(
        "GAGAGAGAGA", structure, "A", residue_map=alignment_residue_map("GAGAGAGAGA", structure, "A")
    )
    assert shifted["template_sequence"][0] == b"--GAGAGAGA"


def test_a_residue_map_places_residues_and_leaves_the_others_out():
    structure = _chain("ACDEF", [11, 12, 13, 14, 15])
    features = template_features("XXXXXX", structure, "A", residue_map={11: 6, 13: 1, 14: 3, 99: 4})
    assert features["template_sequence"][0] == b"D-E--A"
    assert _placed_numbers(features) == [13, 0, 14, 0, 0, 11]
    with pytest.raises(ValueError, match="outside the query"):
        template_features("XXXXXX", structure, "A", residue_map={11: 7})


@pytest.mark.parametrize(
    ("query", "sequence", "numbers", "expected_sequence", "expected_map"),
    [
        ("MKTAYIAKQR", "MKTAYIAKQR", list(range(11, 21)), "MKTAYIAKQR", {11 + i: i + 1 for i in range(10)}),
        (
            "MKTAYIAKQRQISFVKSHFSRQ",
            "HHHHHHMKTAFIAKQQISFVKSHFSRQ",
            list(range(95, 122)),
            "MKTAFIAKQ-QISFVKSHFSRQ",
            {101 + i: i + 1 for i in range(9)} | {110 + i: 11 + i for i in range(12)},
        ),
        (
            "GAGAGAGAGA",
            "GAGAGAGA",
            [1, 2, 3, 4, 7, 8, 9, 10],
            "--GAGAGAGA",
            {n: n + 2 for n in (1, 2, 3, 4)} | {n: n for n in (7, 8, 9, 10)},
        ),
    ],
)
def test_the_alignment_map_reproduces_the_old_default(query, sequence, numbers, expected_sequence, expected_map):
    structure = _chain(sequence, numbers)
    residue_map = alignment_residue_map(query, structure, "A")
    assert residue_map == expected_map
    features = template_features(query, structure, "A", residue_map=residue_map)
    assert features["template_sequence"][0] == expected_sequence.encode()
    assert _placed_numbers(features) == [
        {q - 1: t for t, q in expected_map.items()}.get(q, 0) for q in range(len(query))
    ]


def test_selenomethionine_arginine_and_modified_residues_are_read_as_the_reference_does():
    structure = struc.array(
        [
            *_atoms("GLY", 1, ("N", "CA", "C", "O")),
            *_atoms("MSE", 2, ("N", "CA", "C", "O", "CB", "CG", "SE", "CE"), hetero=True),
            *_atoms("ARG", 3, ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2")),
            *_atoms("SEP", 4, ("N", "CA", "C", "O", "CB", "OG", "P"), hetero=True),
            *_atoms("HOH", 100, ("O",), hetero=True),
        ]
    )

    def atom(number: int, name: str) -> np.ndarray:
        return (structure.res_id == number) & (structure.atom_name == name)

    cd = structure.coord[atom(3, "CD")][0]
    structure.coord[atom(3, "NH1")] = cd + np.array([0, 0, 3])
    structure.coord[atom(3, "NH2")] = cd + np.array([0, 0, 2])
    features = template_features("GMRS", structure, "A")
    assert features["template_sequence"][0] == b"GMRX"
    positions, masks = features["template_all_atom_positions"][0], features["template_all_atom_masks"][0]
    order = residue_constants.atom_order
    assert masks[1, order["SD"]] == 1
    np.testing.assert_array_equal(positions[1, order["SD"]], structure.coord[atom(2, "SE")][0])
    np.testing.assert_array_equal(positions[2, order["NH1"]], structure.coord[atom(3, "NH2")][0])
    np.testing.assert_array_equal(positions[2, order["NH2"]], structure.coord[atom(3, "NH1")][0])
    assert masks[3].sum() == 6


def _with_insertion_code() -> struc.AtomArray:
    structure = _chain("ACDEF", [1, 2, 2, 3, 4])
    structure.ins_code[structure.res_name == "CYS"] = "A"
    return structure


def _far_apart() -> struc.AtomArray:
    structure = _chain("AC", [1, 2])
    structure.coord[structure.res_id == 2] += [200.0, 0.0, 0.0]
    return structure


@pytest.mark.parametrize(
    ("structure", "chain_id", "query", "residue_map", "error", "message"),
    [
        (_with_insertion_code(), "A", "ACDEF", None, ValueError, "insertion codes"),
        (_far_apart(), "A", "AC", None, TemplateError, "C-alpha distance"),
        (_chain("GA", [1, 2]), "A", "GA", {1: 1}, TemplateError, "fewer than 5 aligned atoms"),
        (_chain("ACDEF", [1, 2, 3, 4, 5]), "A", "ACD", None, ValueError, "outside the query"),
        (_chain("AC", [1, 2]), "B", "AC", None, ValueError, "no amino-acid chain 'B'"),
    ],
)
def test_templates_that_cannot_serve_are_refused(structure, chain_id, query, residue_map, error, message):
    with pytest.raises(error, match=message):
        template_features(query, structure, chain_id, residue_map=residue_map)
