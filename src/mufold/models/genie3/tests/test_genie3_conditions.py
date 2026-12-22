import numpy as np
import pytest

from mufold import AtomArray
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


def _scaffold(span: Span, total_length: Range | None = None) -> MotifScaffolding:
    return MotifScaffolding((Motif(BINDER.target, (span,)),), (Gap(Range(0, 10)), Place(0)), total_length)


@pytest.mark.parametrize(
    ("condition", "match"), [(_scaffold(Span("T", 1, 3), Range(2, 2)), "total_length is shorter than the motifs")]
)
def test_conditions_that_cannot_be_met_are_refused(condition, match):
    with pytest.raises(ValueError, match=match):
        features_from_condition(condition, representation="atom14")
