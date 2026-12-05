from pathlib import Path
from typing import Any

import numpy as np
import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures"

CAPTURE = {
    "models": "capture_models.py",
    "models/packer.npz": "capture_packer.py",
    "models/packer_reconstruction.npz": "capture_packer_reconstruction.py",
    "modules": "capture_modules.py",
}


def fixture_path(area: str, name: str) -> Path:
    path = FIXTURES / area / name
    if not path.exists():
        script = CAPTURE.get(f"{area}/{name}", CAPTURE[area])
        pytest.skip(f"no {area}/{name} fixture: run scripts/mpnn/{script} in .venv-mpnn-reference")
    return path


def load_fixture(area: str, name: str) -> dict[str, Any]:
    with np.load(fixture_path(area, f"{name}.npz")) as file:
        return dict(file)
