import numpy as np
import pytest
from biotite.structure import Atom, array
from biotite.structure.io import pdbx

from mufold.models.boltz2.data.templates import (
    Template,
    read_template_chains,
    template_features,
    template_records,
)

THREE = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "K": "LYS",
    "L": "LEU",
}
QUERY = "ACDEFGHIKL"


def residue_atoms(letter: str, number: int, chain: str = "A", ins: str = "") -> list[Atom]:
    x = 3.8 * number
    spec = [("N", (x - 1.4, 0.5, 0.0)), ("CA", (x, 0.0, 0.0)), ("C", (x + 1.4, 0.5, 0.0))]
    if letter != "G":
        spec.append(("CB", (x, -1.5, 0.5)))
    return [
        Atom(coord, chain_id=chain, res_id=number, ins_code=ins, res_name=THREE[letter], atom_name=name,
             element=name[0], hetero=False)
        for name, coord in spec
    ]  # fmt: skip


def partial(numbers: list[int], *, shift: int = 0, chain: str = "A"):
    return array([a for n in numbers for a in residue_atoms(QUERY[n - 1], n + shift, chain)])


def features(atoms, **template):
    n = len(QUERY)
    return template_features(
        np.zeros(n), np.arange(n), {"A": 0}, {"A": QUERY}, [Template(atoms, chain_id="A", template_id="A", **template)]
    )


def ca_x(f) -> np.ndarray:
    return f["template_ca"][0, :, 0]


GAPPED = [1, 2, 3, 4, 7, 8, 9, 10]


@pytest.mark.parametrize("shift", [0, 100, -3])
def test_an_internal_gap_stays_masked_and_does_not_shift_later_residues(shift):
    f = features(partial(GAPPED, shift=shift))
    ca = ca_x(f)
    for token in (0, 1, 2, 3, 6, 7, 8, 9):
        assert ca[token] == pytest.approx(3.8 * (token + 1 + shift)), token
    for token in (4, 5):
        assert ca[token] == 0
        assert f["template_mask"][0, token] == 0
        assert f["template_mask_cb"][0, token] == 0
        assert f["template_mask_frame"][0, token] == 0
        assert f["template_restype"][0, token].argmax() == 0
    np.testing.assert_array_equal(f["template_mask"][0], [1, 1, 1, 1, 0, 0, 1, 1, 1, 1])


def test_a_gapless_array_is_unchanged_by_reading_residue_numbers():
    f = features(partial(list(range(1, 11))))
    np.testing.assert_allclose(ca_x(f), 3.8 * np.arange(1, 11))
    chain = read_template_chains(partial(list(range(1, 11))))["A"]
    assert chain.gap is not None
    assert not chain.gap.any()
    np.testing.assert_array_equal(chain.res_id, np.arange(1, 11))
    assert chain.sequence == QUERY


def test_a_gap_is_one_placeholder_per_skipped_number_and_the_sequence_names_it_x():
    chain = read_template_chains(partial(GAPPED))["A"]
    assert chain.sequence == "ACDEXXHIKL"
    np.testing.assert_array_equal(chain.res_id, np.arange(1, 11))
    np.testing.assert_array_equal(chain.gap, [0, 0, 0, 0, 1, 1, 0, 0, 0, 0])
    assert not chain.frame_mask[4:6].any()
    assert not chain.cb_mask[4:6].any()


def test_a_long_gap_and_a_terminal_gap():
    f = features(partial([1, 2, 9, 10]))
    ca = ca_x(f)
    np.testing.assert_allclose(ca[[0, 1, 8, 9]], 3.8 * np.array([1, 2, 9, 10]))
    assert not f["template_mask"][0, 2:8].any()
    f = features(partial([3, 4, 5, 6, 7, 8]))
    np.testing.assert_allclose(ca_x(f)[2:8], 3.8 * np.arange(3, 9))
    assert not f["template_mask"][0, [0, 1, 8, 9]].any()


def test_insertion_codes_add_no_placeholder_and_a_decreasing_number_is_refused():
    atoms = array(
        [
            *residue_atoms("A", 1),
            *residue_atoms("C", 2),
            *residue_atoms("D", 2, ins="A"),
            *residue_atoms("E", 3),
        ]
    )
    chain = read_template_chains(atoms)["A"]
    np.testing.assert_array_equal(chain.res_id, [1, 2, 2, 3])
    assert chain.gap is not None
    assert not chain.gap.any()
    backwards = array([*residue_atoms("A", 5), *residue_atoms("C", 3)])
    with pytest.raises(ValueError, match="not in increasing residue-number order"):
        read_template_chains(backwards)


def test_an_explicit_map_replaces_the_alignment():
    observed = "".join(QUERY[n - 1] for n in GAPPED)
    atoms = partial(GAPPED)
    mapping = {n: i for i, n in enumerate(GAPPED)}
    f = template_features(
        np.zeros(8),
        np.arange(8),
        {"A": 0},
        {"A": observed},
        [Template(atoms, chain_id="A", template_id="A", residue_map=mapping)],
    )
    np.testing.assert_allclose(f["template_ca"][0, :, 0], 3.8 * np.array(GAPPED))
    np.testing.assert_array_equal(f["template_mask"][0], 1)


def test_an_explicit_map_templates_only_what_it_names():
    f = features(partial(list(range(1, 11))), residue_map={2: 5, 3: 6})
    ca = ca_x(f)
    assert ca[5] == pytest.approx(3.8 * 2)
    assert ca[6] == pytest.approx(3.8 * 3)
    np.testing.assert_array_equal(f["template_mask"][0], [0, 0, 0, 0, 0, 1, 1, 0, 0, 0])
    records = template_records(
        "t",
        {"A": QUERY},
        read_template_chains(partial(GAPPED)),
        residue_map={1: 0, 2: 1},
        chain_id="A",
        template_id="A",
    )
    assert [(r.query_st, r.query_en, r.template_st, r.template_en, r.mapping) for r in records] == [
        (0, 2, 0, 2, ((0, 0), (1, 1)))
    ]


@pytest.mark.parametrize(
    ("residue_map", "match"),
    [
        ({1: 10}, "outside the query's 10 positions"),
        ({1: -1}, "outside the query"),
        ({99: 10}, "outside the query"),
        ({1: 0, 2: 0}, "two template residues at one query position"),
        ({1: 0, 5: 0}, "two template residues at one query position"),
    ],
)
def test_an_explicit_map_is_checked(residue_map, match):
    chains = read_template_chains(partial(GAPPED))
    with pytest.raises(ValueError, match=match):
        template_records("t", {"A": QUERY}, chains, residue_map=residue_map)


def test_an_explicit_map_needs_one_query_chain_and_one_template_chain():
    atoms = array(
        [
            *[a for n in range(1, 4) for a in residue_atoms(QUERY[n - 1], n)],
            *[a for n in range(1, 4) for a in residue_atoms(QUERY[n - 1], n, chain="B")],
        ]
    )
    chains = read_template_chains(atoms)
    with pytest.raises(ValueError, match="exactly one query chain and one template chain"):
        template_records("t", {"A": QUERY}, chains, residue_map={1: 0})
    with pytest.raises(ValueError, match="exactly one query chain and one template chain"):
        template_records("t", {"A": QUERY, "B": QUERY}, {"A": chains["A"]}, residue_map={1: 0})
    assert template_records("t", {"A": QUERY}, chains, residue_map={1: 0}, template_id="B")[0].template_chain == "B"


def test_a_mapped_residue_the_structure_lacks_stays_a_gap():
    f = features(partial(GAPPED), residue_map={4: 3, 5: 4, 99: 5, 7: 6})
    np.testing.assert_array_equal(f["template_mask"][0], [0, 0, 0, 1, 0, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(ca_x(f)[[3, 6]], 3.8 * np.array([4, 7]))
    assert f["template_restype"][0, [4, 5]].argmax(-1).tolist() == [0, 0]
    with pytest.raises(ValueError, match="places no template residue"):
        features(partial(GAPPED), residue_map={99: 0})


def test_a_mapped_residue_a_file_leaves_unresolved_stays_a_gap(tmp_path):
    file = pdbx.CIFFile()
    pdbx.set_structure(file, partial([1, 2, 4]))
    file.block["entity_poly"] = pdbx.CIFCategory({"entity_id": ["1"], "type": ["polypeptide(L)"]})
    file.block["entity_poly_seq"] = pdbx.CIFCategory(
        {"entity_id": ["1"] * 4, "num": ["1", "2", "3", "4"], "mon_id": [THREE[letter] for letter in QUERY[:4]]}
    )
    path = tmp_path / "unresolved.cif"
    file.write(path)
    np.testing.assert_array_equal(features(path)["template_mask"][0, :4], [1, 1, 1, 1])
    f = features(path, residue_map={1: 0, 2: 1, 3: 2, 4: 3})
    np.testing.assert_array_equal(f["template_mask"][0], [1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    assert f["template_restype"][0, 2].argmax() == 0


def test_a_map_places_residues_in_any_order_and_refuses_two_of_one_number():
    backwards = array([*residue_atoms("A", 5), *residue_atoms("C", 3)])
    f = features(backwards, residue_map={5: 0, 3: 1})
    np.testing.assert_allclose(ca_x(f)[:2], 3.8 * np.array([5, 3]))
    inserted = array([*residue_atoms("A", 1), *residue_atoms("C", 2), *residue_atoms("D", 2, ins="A")])
    with pytest.raises(ValueError, match=r"numbers \[2\] repeat"):
        features(inserted, residue_map={1: 0})
