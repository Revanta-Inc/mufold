from pathlib import Path

from mufold.tests._fixtures import FixtureSet

FIXTURES = FixtureSet(
    Path(__file__).resolve().parent / "fixtures",
    lambda _: "scripts/esm2/capture_reference.py in .venv-nesso-reference",
)
needs = FIXTURES.needs
load_fixture = FIXTURES.load_fixture
