from pathlib import Path

import pytest

from mufold.tests._fixtures import FixtureSet

FIXTURES = Path(__file__).resolve().parent / "fixtures"

CAPTURE = {
    "reference": "scripts/opendde/capture_reference.py",
    "pipeline": "scripts/opendde/capture_pipeline_reference.py (needs the opendde.pt checkpoint)",
    "msa_pairing": "scripts/msa/capture_msa_pairing_reference.py --write",
}


_fixtures = FixtureSet(FIXTURES, lambda area: f"{CAPTURE[area]} in .venv-reference")
missing = _fixtures.missing
available = _fixtures.available
needs = _fixtures.needs
fixture_path = _fixtures.fixture_path
load_fixture = _fixtures.load_fixture


def pairing_input(name: str) -> Path:
    path = FIXTURES / "msa_pairing" / name
    if not path.exists():
        pytest.skip(
            f"no fixtures/msa_pairing/{name}: the MSA-pairing inputs are tracked in git "
            "and no script regenerates them; restore them from git"
        )
    return path
