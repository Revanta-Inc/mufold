from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from mufold.tests._fixtures import FixtureSet
from mufold.tests._fixtures import Runner as Runner
from mufold.tests._fixtures import compare as compare
from mufold.tests._fixtures import expected as expected
from mufold.tests._fixtures import inputs as inputs
from mufold.tests._fixtures import load as load
from mufold.tests._fixtures import weights as weights

FIXTURES = Path(__file__).resolve().parent / "fixtures"

CAPTURE = {
    "trunk": "capture_trunk.py",
    "end_to_end": "capture_end_to_end.py",
}


_fixtures = FixtureSet(FIXTURES, lambda area: f"scripts/nesso/{script(area)} in .venv-nesso-reference")
missing = _fixtures.missing
available = _fixtures.available
needs = _fixtures.needs
fixture_path = _fixtures.fixture_path
names = _fixtures.names
load_fixture = _fixtures.load_fixture
assert_not_vacuous = _fixtures.assert_not_vacuous


def script(area: str) -> str:
    return CAPTURE.get(area, f"capture_{area}.py")


def feats(fx: Mapping[str, np.ndarray]) -> dict[str, Any]:
    return {k.removeprefix("in.feats."): jnp.asarray(v) for k, v in fx.items() if k.startswith("in.feats.")}
