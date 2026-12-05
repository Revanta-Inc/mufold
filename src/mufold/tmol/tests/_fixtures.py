from pathlib import Path

from mufold.tests._fixtures import FixtureSet

FIXTURES = Path(__file__).parent / "fixtures"


def capture(area: str) -> str:
    name = f"{area}_" if area else ""
    return f"scripts/tmol/capture_{name}reference.py in .venv-tmol-reference"


_fixtures = FixtureSet(FIXTURES, capture)
fixture_path = _fixtures.fixture_path
load_fixture = _fixtures.load_fixture
