from pathlib import Path

from mufold.tests._fixtures import FixtureSet

load_fixture = FixtureSet(
    Path(__file__).resolve().parent / "fixtures", lambda _: "scripts/mpnn/capture_*.py in .venv-mpnn-reference"
).load_fixture
