from pathlib import Path

from mufold.tests._fixtures import FixtureSet

__all__ = ["FIXTURES"]

FIXTURES = FixtureSet(Path(__file__).parent / "fixtures", lambda area: f"scripts/protenix2/capture_{area}.py")
