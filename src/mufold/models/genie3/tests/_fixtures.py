from pathlib import Path

from mufold.tests._fixtures import FixtureSet

FIXTURES = Path(__file__).resolve().parent / "fixtures"

CAPTURE = {
    "genie3": "capture_reference.py (unconditional_*) and capture_conditional.py (the rest)",
    "genie3_conditions": "capture_conditions.py",
    "genie3_modules": "capture_modules.py",
}


_fixtures = FixtureSet(FIXTURES, lambda area: f"scripts/genie3/{CAPTURE[area]} in .venv-genie3-reference")
missing = _fixtures.missing
available = _fixtures.available
needs = _fixtures.needs
fixture_path = _fixtures.fixture_path
names = _fixtures.names
load_fixture = _fixtures.load_fixture
