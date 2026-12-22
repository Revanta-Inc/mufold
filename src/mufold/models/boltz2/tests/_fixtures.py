from collections.abc import Mapping
from pathlib import Path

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
    "affinity": "capture_confidence.py and capture_affinity.py",
    "confidence": "capture_confidence.py",
    "diffusion": "capture_diffusion.py",
    "msa": "capture_msa.py",
    "pipeline": "capture_pipeline.py (after capture_templates.py)",
    "potentials": "capture_potentials.py",
    "reference": "capture_reference.py",
    "templates": "capture_templates.py",
    "trunk": "capture_trunk.py",
}


_fixtures = FixtureSet(FIXTURES, lambda area: f"scripts/boltz2/{CAPTURE[area]} in .venv-boltz2-reference")
available = _fixtures.available
needs = _fixtures.needs
fixture_path = _fixtures.fixture_path
load_fixture = _fixtures.load_fixture


def features(fixture: Mapping[str, np.ndarray], prefix: str = "feat.") -> dict[str, np.ndarray]:
    return {k.removeprefix(prefix): v for k, v in fixture.items() if k.startswith(prefix)}
