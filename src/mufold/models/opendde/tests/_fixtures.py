from pathlib import Path

from mufold.tests._fixtures import FixtureSet

FIXTURES = Path(__file__).resolve().parent / "fixtures"

CAPTURE = {
    "reference": "scripts/opendde/capture_reference.py",
    "reference_v2": "scripts/opendde/capture_v2_reference.py",
    "pipeline": "scripts/opendde/capture_pipeline_reference.py (needs the opendde.pt checkpoint)",
    "msa_pairing": "scripts/msa/capture_msa_pairing_reference.py --write",
}


_fixtures = FixtureSet(FIXTURES, lambda area: f"{CAPTURE[area]} in .venv-reference")
missing = _fixtures.missing
available = _fixtures.available
needs = _fixtures.needs
fixture_path = _fixtures.fixture_path
load_fixture = _fixtures.load_fixture
