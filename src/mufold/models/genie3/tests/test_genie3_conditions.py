import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mufold.design.conditions import (
    BinderDesign,
    Gap,
    Motif,
    MotifScaffolding,
    Place,
    Range,
    Span,
)
from mufold.models.genie3.conditional import Representation, features_from_condition, sample_layout
from mufold.models.genie3.tests._fixtures import load_fixture, names

AREA = "genie3_conditions"
ROOT = Path(__file__).resolve().parents[5]
DATA = ROOT / "benchmarks"
VENDOR = ROOT / "vendor" / "genie3"
CASES = names(AREA)


needs_problems = pytest.mark.skipif(not (VENDOR / "data" / "design").exists(), reason="vendor/genie3 not present")
needs_structures = pytest.mark.skipif(
    not any(DATA.rglob("*.cif")),
    reason="no benchmark structures: build benchmarks with scripts/benchmarks/build_{binderbench,motifbench,rsvf}.py",
)


def _structure(path: Path):
    from biotite.structure.io.pdbx import CIFFile, get_structure

    return get_structure(CIFFile.read(path), model=1)


def _converted(vendor_relative: str) -> Path:
    parts = Path(vendor_relative).relative_to("data/design").parts
    parts = parts[1:] if parts[0] in ("binder_design", "motif_scaffolding") else parts
    if len(parts) >= 2 and parts[-2] == "pdb":
        parts = parts[:-2] + parts[-1:]
    return DATA / Path(*parts).with_suffix(".cif")


def _motif_spans(structure) -> tuple[Span, ...]:
    pairs = list(zip(structure.chain_id, structure.res_id, strict=True))
    spans = []
    for chain in dict.fromkeys(str(c) for c in structure.chain_id):
        numbers = [int(r) for c, r in pairs if str(c) == chain]
        spans.append(Span(chain, min(numbers), max(numbers)))
    return tuple(spans)


def _to_deposited(structure, tag: str) -> Span:
    match = re.match(r"([A-Za-z])(\d+)", str(tag))
    chains = list(dict.fromkeys(str(c) for c in structure.chain_id))
    assert match is not None
    chain = chains[ord(match[1]) - ord("B")]
    pairs = zip(structure.chain_id, structure.res_id, strict=True)
    first = min(int(r) for c, r in pairs if str(c) == chain)
    number = int(match[2]) + first - 1
    return Span(chain, number, number)


def _condition(fixture: dict) -> tuple[Any, Representation]:
    problem = Path(str(fixture["problem"]))
    spec = json.loads((VENDOR / problem).read_text())
    representation = str(fixture["representation"])
    assert representation in ("calpha", "atom14"), representation

    if "binder_length" in fixture:
        target = _structure(_converted(str(problem.parent.parent / "targets" / "pdb" / f"{problem.stem}.pdb")))
        interface = tuple(_to_deposited(target, residue) for residue in fixture["interface"])
        length = int(fixture["binder_length"])
        return BinderDesign(target, Range(length, length), interface), representation

    motifs = []
    for motif_path in spec["motif_filepaths"]:
        cif = _converted(motif_path)
        structure = _structure(cif)
        motifs.append(Motif(structure, _motif_spans(structure)))

    layout: list[Gap | Place] = []
    for token in str(fixture["layout"]).split(","):
        if token.isdigit():
            layout.append(Gap(Range(int(token), int(token))))
        else:
            layout.append(Place(motif=ord(token[0]) - ord("A"), span=int(token[1]) - 1))
    return MotifScaffolding(tuple(motifs), tuple(layout)), representation


@needs_problems
@needs_structures
@pytest.mark.parametrize("name", CASES)
def test_features_match_the_reference(name):
    fixture = load_fixture(AREA, name)
    condition, representation = _condition(fixture)
    built = features_from_condition(condition, representation=representation, rng=np.random.default_rng(0))
    expected = {
        k: v
        for k, v in fixture.items()
        if k not in ("layout", "problem", "representation", "binder_length", "interface", "plddt")
    }
    assert set(built) >= set(expected), sorted(set(expected) - set(built))
    for key, want in expected.items():
        got = np.asarray(built[key]).astype(float)
        assert got.shape == want.shape, f"{key}: {got.shape} != {want.shape}"
        # Recentering rounded motif coordinates introduces small differences.
        atol = 1e-3 if key == "gt_atom_positions" else 1e-5
        np.testing.assert_allclose(got, want.astype(float), atol=atol, err_msg=key)


@needs_structures
def test_sampled_layouts_respect_the_constraints():
    structure = _structure(DATA / "motifbench/motifs/01_1LDB.cif")
    condition = MotifScaffolding(
        motifs=(Motif(structure, (Span("A", 1, 21),)),),
        layout=(Gap(Range(0, 100)), Place(0), Gap(Range(0, 100))),
        total_length=Range(125, 125),
    )
    rng = np.random.default_rng(0)
    for _ in range(50):
        resolved = sample_layout(condition, rng)
        gaps = [item for item in resolved if isinstance(item, int)]
        assert sum(gaps) + condition.fixed_length == 125
        assert all(0 <= gap <= 100 for gap in gaps)


@needs_structures
def test_total_length_shorter_than_the_motifs_is_rejected():
    structure = _structure(DATA / "motifbench/motifs/01_1LDB.cif")
    condition = MotifScaffolding(
        motifs=(Motif(structure, (Span("A", 1, 21),)),),
        layout=(Gap(Range(0, 10)), Place(0)),
        total_length=Range(5, 5),
    )
    with pytest.raises(ValueError, match="shorter than the motifs"):
        sample_layout(condition, np.random.default_rng(0))
