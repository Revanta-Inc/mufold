from pathlib import Path

from mufold.tests._fixtures import FixtureSet, compare, expected, inputs, load, weights

FIXTURES = Path(__file__).resolve().parent / "fixtures"

CAPTURE = {
    "modules": "capture_reference.py",
    "tokenizer": "capture_reference.py",
    "gradients": "capture_reference.py",
    "released": "capture_reference.py --only released [--released esm2_t33_650M_UR50D]",
}

_fixtures = FixtureSet(FIXTURES, lambda area: f"scripts/esm2/{CAPTURE[area]} in .venv-nesso-reference")
missing = _fixtures.missing
available = _fixtures.available
needs = _fixtures.needs
names = _fixtures.names
load_fixture = _fixtures.load_fixture
fixture_path = _fixtures.fixture_path

__all__ = [
    "CAPTURE",
    "FIXTURES",
    "available",
    "compare",
    "expected",
    "fixture_path",
    "inputs",
    "load",
    "load_fixture",
    "missing",
    "names",
    "needs",
    "weights",
]
