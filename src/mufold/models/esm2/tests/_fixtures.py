from collections.abc import Mapping
from pathlib import Path
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

CAPTURE = {
    "modules": "capture_reference.py",
    "tokenizer": "capture_reference.py",
    "gradients": "capture_reference.py",
    "released": "capture_reference.py --only released [--released esm2_t33_650M_UR50D]",
}


def missing(area: str) -> str:
    return f"no {area} fixtures: run scripts/esm2/{CAPTURE[area]} in .venv-nesso-reference"


def available(area: str) -> bool:
    return any((FIXTURES / area).glob("*.npz"))


def needs(area: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(not available(area), reason=missing(area))


def fixture_path(area: str, name: str) -> Path:
    path = FIXTURES / area / f"{name}.npz"
    if not path.exists():
        pytest.skip(missing(area))
    return path


def names(area: str) -> list[str]:
    return sorted(p.stem for p in (FIXTURES / area).glob("*.npz"))


def load_fixture(area: str, name: str) -> dict[str, np.ndarray]:
    with np.load(fixture_path(area, name), allow_pickle=False) as archive:
        return dict(archive)


def weights(fx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k.removeprefix("w."): v for k, v in fx.items() if k.startswith("w.")}


def load[M: eqx.Module](module: M, fx: Mapping[str, np.ndarray]) -> M:
    return load_weights(module, weights(fx))


def inputs(fx: Mapping[str, np.ndarray]) -> dict[str, Any]:
    return {k.removeprefix("in."): jnp.asarray(v) for k, v in fx.items() if k.startswith("in.")}


def expected(fx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    if "out" in fx:
        return {"": fx["out"]}
    return {k.removeprefix("out."): v for k, v in fx.items() if k.startswith("out.")}


def compare(out: Any, fx: Mapping[str, np.ndarray], *, atol: float, rtol: float) -> float:
    want = expected(fx)
    got = {"": out} if "" in want else out
    worst = 0.0
    for key, reference in want.items():
        value = np.asarray(got[key])
        assert value.shape == reference.shape, f"{key}: {value.shape} != {reference.shape}"
        worst = max(worst, float(np.max(np.abs(value - reference), initial=0.0)))
        np.testing.assert_allclose(value, reference, atol=atol, rtol=rtol, err_msg=key)
    return worst
