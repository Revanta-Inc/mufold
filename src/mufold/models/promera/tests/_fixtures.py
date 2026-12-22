from pathlib import Path

from mufold.tests._fixtures import FixtureSet

FIXTURES = Path(__file__).resolve().parent / "fixtures"

CAPTURE = {
    "promera": "capture_reference.py",
    "promera/pipeline": "capture_pipeline.py",
}


_fixtures = FixtureSet(FIXTURES, lambda area: f"scripts/promera/{CAPTURE[area]} in .venv-promera-reference")
needs = _fixtures.needs
fixture_path = _fixtures.fixture_path
load_fixture = _fixtures.load_fixture
