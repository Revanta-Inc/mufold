from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mufold.tests._fixtures import FixtureSet
from mufold.tests._fixtures import expected as expected
from mufold.tests._fixtures import inputs as inputs
from mufold.tests._fixtures import load as load
from mufold.tests._fixtures import weights as weights

ROOT = Path(__file__).resolve().parents[5]
FIXTURES = Path(__file__).resolve().parent / "fixtures"

CAPTURE = {
    "modules": "capture_modules.py",
    "model": "capture_model.py",
    "real": "capture_real.py (needs the released checkpoint)",
    "pipeline": "capture_pipeline.py",
    "summary": "capture_summary.py",
}


_fixtures = FixtureSet(FIXTURES, lambda area: f"scripts/protenix2/{CAPTURE[area]} in .venv-protenix2-reference")
missing = _fixtures.missing
available = _fixtures.available
needs = _fixtures.needs
names = _fixtures.names
load_fixture = _fixtures.load_fixture


def compare(got: Any, fx: Mapping[str, np.ndarray], *, atol: float, rtol: float) -> float:
    want = expected(fx)
    got = {"": got} if "" in want else got
    worst = 0.0
    for key, ref in want.items():
        value = np.asarray(got[key])
        if value.shape != ref.shape:
            value = np.broadcast_to(value, ref.shape) if value.size < ref.size else value.reshape(ref.shape)
        if np.issubdtype(ref.dtype, np.floating):
            scale = max(float(np.max(np.abs(ref), initial=0.0)), 1e-30)
            worst = max(worst, float(np.max(np.abs(value - ref), initial=0.0)) / scale)
            np.testing.assert_allclose(value, ref, atol=atol, rtol=rtol, err_msg=key)
        else:
            np.testing.assert_array_equal(value, ref, err_msg=key)
    return worst
