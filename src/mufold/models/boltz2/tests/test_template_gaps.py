import numpy as np
import pytest

from mufold import AtomArray
from mufold import cif as pdbx
from mufold.atom_array import Atom, array
from mufold.models.boltz2.data.templates import (
    Template,
    read_template_chains,
    template_features,
    template_records,
)
from mufold.tests._helpers import synthetic_backbone_atoms

QUERY = "ACDEFGHIKL"
ATOMS = synthetic_backbone_atoms(QUERY, chain_id="A")
GAPPED = [1, 2, 3, 4, 7, 8, 9, 10]


def partial(numbers: list[int], shift: int = 0) -> AtomArray:
    atoms = ATOMS[np.isin(ATOMS.res_id, numbers)]
    atoms.res_id = atoms.res_id + shift
    return atoms


def features(atoms, query: str = QUERY, **template):
    n = len(query)
    return template_features(
        np.zeros(n), np.arange(n), {"A": 0}, {"A": query}, [Template(atoms, chain_id="A", template_id="A", **template)]
    )


def assert_placed(f: dict[str, np.ndarray], placed: dict[int, int]) -> None:
    """``placed``: query residue -> the residue of ``ATOMS`` whose coordinates it takes."""
    n = f["template_mask"].shape[1]
    source = np.array([placed.get(i + 1, 0) for i in range(n)])
    np.testing.assert_allclose(f["template_ca"][0, :, 0], 3.8 * source, atol=1e-5)
    np.testing.assert_array_equal(f["template_mask"][0], source > 0)
    np.testing.assert_array_equal(f["template_mask_frame"][0], source > 0)
    assert not f["template_mask_cb"][0, source == 0].any()
    assert not f["template_restype"][0, source == 0].argmax(-1).any()


@pytest.mark.parametrize(
    ("numbers", "shift"),
    [(GAPPED, 0), (GAPPED, 100), (GAPPED, -3), ([1, 2, 9, 10], 0), ([3, 4, 5, 6, 7, 8], 0), (range(1, 11), 0)],
)
def test_missing_residues_stay_masked_and_do_not_shift_the_others(numbers, shift):
    assert_placed(features(partial(numbers, shift)), {n: n for n in numbers})
    chain = read_template_chains(partial(numbers, shift))["A"]
    span = np.arange(numbers[0], numbers[-1] + 1)
    np.testing.assert_array_equal(chain.res_id, span + shift)
    np.testing.assert_array_equal(chain.gap, ~np.isin(span, numbers))
    assert chain.sequence == "".join(QUERY[n - 1] if n in numbers else "X" for n in span)


def test_a_chain_with_water_keeps_its_protein_and_a_template_without_protein_is_refused():
    water = Atom([0, 0, 50], chain_id="A", res_id=201, res_name="HOH", atom_name="O", element="O", hetero=True)
    f = features(array([*ATOMS, water]), force=True, threshold=2.0)
    assert_placed(f, {n: n for n in range(1, 11)})
    np.testing.assert_array_equal(f["template_force"], [True])
    with pytest.raises(ValueError, match="template xtal: none of its protein chains align"):
        template_features(np.zeros(10), np.arange(10), {"A": 0}, {"A": QUERY}, [Template(array([water]), name="xtal")])


def test_insertion_codes_add_no_placeholder_and_a_decreasing_number_is_refused():
    atoms = partial([1, 2, 3])
    inserted = atoms.res_id == 3
    atoms.res_id = np.where(inserted, 2, atoms.res_id)
    atoms.set_annotation("ins_code", np.where(inserted, "A", ""))
    chain = read_template_chains(atoms)["A"]
    np.testing.assert_array_equal(chain.res_id, [1, 2, 2])
    assert chain.gap is not None
    assert not chain.gap.any()
    with pytest.raises(ValueError, match=r"numbers \[2\] repeat"):
        features(atoms, residue_map={1: 1})

    backwards = partial([1, 2])
    backwards.res_id = 6 - backwards.res_id
    with pytest.raises(ValueError, match="not in increasing residue-number order"):
        read_template_chains(backwards)
    assert_placed(features(backwards, residue_map={5: 2, 4: 1}), {2: 1, 1: 2})


def test_an_explicit_map_replaces_the_alignment():
    observed = "".join(QUERY[n - 1] for n in GAPPED)
    placed = dict(enumerate(GAPPED, start=1))
    assert_placed(features(partial(GAPPED), observed, residue_map={n: i for i, n in placed.items()}), placed)
    assert_placed(features(ATOMS, residue_map={2: 6, 3: 7}), {6: 2, 7: 3})
    assert_placed(features(partial(GAPPED), residue_map={4: 4, 5: 5, 99: 6, 7: 7}), {4: 4, 7: 7})


def test_an_explicit_map_needs_one_query_chain_and_one_template_chain():
    chains = read_template_chains(array([*ATOMS, *synthetic_backbone_atoms(QUERY, chain_id="B")]))
    with pytest.raises(ValueError, match="exactly one query chain and one template chain"):
        template_records("t", {"A": QUERY}, chains, residue_map={1: 1})
    with pytest.raises(ValueError, match="exactly one query chain and one template chain"):
        template_records("t", {"A": QUERY, "B": QUERY}, {"A": chains["A"]}, residue_map={1: 1})
    (record,) = template_records("t", {"A": QUERY}, chains, residue_map={1: 1, 2: 2}, template_id="B")
    assert record.template_chain == "B"
    assert (record.query_st, record.query_en, record.template_st, record.template_en) == (0, 2, 0, 2)
    assert record.mapping == ((0, 0), (1, 1))


def test_a_mapped_residue_a_file_leaves_unresolved_stays_a_gap(tmp_path):
    file = pdbx.CIFFile()
    pdbx.set_structure(file, partial([1, 2, 4]))
    file.block["entity_poly"] = pdbx.CIFCategory({"entity_id": ["1"], "type": ["polypeptide(L)"]})
    file.block["entity_poly_seq"] = pdbx.CIFCategory(
        {"entity_id": ["1"] * 4, "num": ["1", "2", "3", "4"], "mon_id": ["ALA", "CYS", "ASP", "GLU"]}
    )
    path = tmp_path / "unresolved.cif"
    file.write(path)
    np.testing.assert_array_equal(features(path)["template_mask"][0, :4], [1, 1, 1, 1])
    assert_placed(features(path, residue_map={1: 1, 2: 2, 3: 3, 4: 4}), {1: 1, 2: 2, 4: 4})
