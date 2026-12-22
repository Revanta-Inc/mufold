from dataclasses import replace

import numpy as np
import pytest

from mufold import AtomArray
from mufold.atom_array import Atom, array
from mufold.design.conditions import BinderDesign, Condition, Gap, Motif, MotifScaffolding, Place, Range, Span
from mufold.models.genie3.conditional import features_from_condition, sample_layout
from mufold.models.genie3.features import ATOM_SYMBOLS, ATOM_TYPES
from mufold.models.genie3.residues import PROTEIN_RESTYPES
from mufold.models.genie3.tests._fixtures import load_fixture, names
from mufold.models.genie3.tests.test_generate import _binder_condition

AREA = "genie3_conditions"
FIRST = 11
BINDER = _binder_condition(Range(6, 6))


def _structure(fixture: dict[str, np.ndarray], rows: np.ndarray, chain: str) -> AtomArray:
    def decode(key: str, alphabet: tuple[str, ...]) -> np.ndarray:
        return np.array(alphabet)[fixture[key][rows].argmax(-1)]

    atoms = AtomArray(len(rows))
    atoms.chain_id[:] = chain
    atoms.res_id = fixture["residue_index"][rows] + FIRST - 1
    atoms.res_name = decode("gt_restype", PROTEIN_RESTYPES)
    atoms.atom_name = decode("atom_type", ATOM_TYPES)
    atoms.element = decode("atom_symbol", ATOM_SYMBOLS)
    atoms.coord = fixture["gt_atom_positions"][rows]
    return atoms


def _condition(fixture: dict[str, np.ndarray]) -> Condition:
    group = fixture["cond_group"].astype(int)
    if "binder_length" in fixture:
        target = _structure(fixture, np.flatnonzero(group), "B")
        # The reference recenters the binder's zeros too, so they hold minus the target's center.
        target.coord = target.coord - fixture["gt_atom_positions"][0]
        numbers = [int(tag[1:]) + FIRST - 1 for tag in fixture["interface"].tolist()]
        length = int(fixture["binder_length"])
        return BinderDesign(target, Range(length, length), tuple(Span("B", n, n) for n in numbers))
    motifs = []
    for g in range(1, group.max() + 1):
        atoms = _structure(fixture, np.flatnonzero(group == g), "A")
        motifs.append(Motif(atoms, (Span("A", int(atoms.res_id.min()), int(atoms.res_id.max())),)))
    layout = [
        Gap(Range(int(item), int(item))) if item.isdigit() else Place(ord(item[0]) - ord("A"), int(item[1:]) - 1)
        for item in str(fixture["layout"]).split(",")
    ]
    return MotifScaffolding(tuple(motifs), tuple(layout))


@pytest.mark.parametrize("name", names(AREA))
def test_features_match_the_reference(name):
    fixture = load_fixture(AREA, name)
    representation = "calpha" if fixture["representation"] == "calpha" else "atom14"
    built = features_from_condition(_condition(fixture), representation=representation)
    assert set(fixture) - set(built) <= {"binder_length", "interface", "layout", "problem", "representation"}
    for key, got in built.items():
        # float32 structure coordinates; the worst difference is 7.6e-6 near 215 A.
        atol = 1e-5 if key == "gt_atom_positions" else 0
        np.testing.assert_allclose(got, fixture[key], rtol=0, atol=atol, err_msg=key)


def test_sampled_layouts_respect_the_constraints():
    motif = Motif(BINDER.target, (Span("T", 1, 3),))
    condition = MotifScaffolding((motif,), (Gap(Range(0, 100)), Place(0), Gap(Range(0, 100))), Range(125, 125))
    rng = np.random.default_rng(0)
    for _ in range(50):
        gaps = [item for item in sample_layout(condition, rng) if isinstance(item, int)]
        assert sum(gaps) + condition.fixed_length == 125
        assert all(0 <= gap <= 100 for gap in gaps)


def _with_water(chain: str) -> AtomArray:
    water = Atom([0, 0, 9], chain_id=chain, res_id=4, res_name="HOH", atom_name="O", element="O", hetero=True)
    return array([*BINDER.target, water])


@pytest.mark.parametrize("chain", ["T", "W"])
def test_water_is_not_a_target_residue(chain):
    expected = features_from_condition(BINDER, representation="atom14")
    actual = features_from_condition(replace(BINDER, target=_with_water(chain)), representation="atom14")
    for key, value in expected.items():
        np.testing.assert_array_equal(actual[key], value, err_msg=key)


def _second_residue(name: str, atom: str, element: str) -> AtomArray:
    atoms = BINDER.target.copy()
    atoms.res_name[2:4], atoms.atom_name[3], atoms.element[3] = name, atom, element
    return atoms


@pytest.mark.parametrize("condition", [lambda atoms: replace(BINDER, target=atoms), lambda atoms: _scaffold(atoms, 3)])
def test_selenomethionine_conditions_like_methionine(condition):
    met, mse = (
        features_from_condition(
            condition(_second_residue(*residue)), representation="atom14", rng=np.random.default_rng(0)
        )
        for residue in (("MET", "SD", "S"), ("MSE", "SE", "SE"))
    )
    for key, value in met.items():
        np.testing.assert_array_equal(mse[key], value, err_msg=key)


def _scaffold(structure: AtomArray, end: int) -> MotifScaffolding:
    motif = Motif(structure, (Span("T", 1, end),))
    return MotifScaffolding((motif,), (Gap(Range(0, 10)), Place(0)))


def _with_insertion() -> AtomArray:
    atoms = BINDER.target.copy()
    atoms.res_id[4:] = 2
    atoms.ins_code[4:] = "A"
    return atoms


@pytest.mark.parametrize(
    ("condition", "match"),
    [
        (_scaffold(_with_water("T"), 4), "no protein residue T4"),
        (_scaffold(_with_insertion(), 2), "T2 differ only by insertion code"),
        (replace(BINDER, target=_with_insertion(), interface=()), "T2 differ only by insertion code"),
        (replace(BINDER, interface=(Span("A", 1, 1),)), "absent from the target: A1$"),
        (replace(BINDER, interface=(Span("T", 3, 5),)), "absent from the target: T4, T5$"),
        (replace(BINDER, target=_with_water("W"), interface=(Span("W", 4, 4),)), "absent from the target: W4$"),
        (replace(BINDER, target_chain="A", interface=()), "no protein chain 'A'"),
    ],
)
def test_conditions_that_cannot_be_met_are_refused(condition, match):
    with pytest.raises(ValueError, match=match):
        features_from_condition(condition, representation="atom14")
