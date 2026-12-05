import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.alphafold2.config import Config, model_config
from mufold.models.alphafold2.nn import load_params
from mufold.models.alphafold2.tests.fixture_params import checksum, noise

FIXTURES = Path(__file__).parent / "fixtures" / "modules"

RUNNERS: dict[str, Callable[..., Any]] = {}


@dataclass(frozen=True)
class Fixture:
    name: str
    params: dict[str, np.ndarray]
    inputs: dict[str, jax.Array]
    outputs: dict[str, np.ndarray]
    scope: str
    preset: str | None
    extra: dict[str, Any]
    rng_seed: int | None

    @property
    def config(self) -> Config:
        assert self.preset is not None, f"{self.name} was captured without a preset"
        return model_config(self.preset)

    @property
    def output(self) -> np.ndarray:
        return self.outputs[""]


def load_fixture(name: str) -> Fixture:
    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        params, inputs, outputs = {}, {}, {}
        for key in data.files:
            kind, _, rest = key.partition(":")
            if kind == "param":
                params[rest] = data[key]
            elif kind == "input":
                inputs[rest] = jnp.asarray(data[key])
            elif kind == "output":
                outputs[rest] = data[key]
        meta = json.loads(str(data["meta"]))
        if "param_spec" in data.files:
            params.update(_regenerate(json.loads(str(data["param_spec"])), name))
    return Fixture(
        name,
        params,
        inputs,
        outputs,
        meta["scope"],
        meta["preset"],
        meta["extra"],
        meta["rng_seed"],
    )


def _regenerate(spec: dict[str, Any], fixture: str) -> dict[str, np.ndarray]:
    out = {}
    for key, entry in spec["params"].items():
        value = noise(key, tuple(entry["shape"]), seed=spec["seed"], stacked=entry["stacked"])
        if checksum(value) != entry["checksum"]:
            raise AssertionError(
                f"{fixture}: regenerated {key} does not match the captured parameter "
                "(numpy's random stream differs between the environments?)"
            )
        out[key] = value
    return out


def build[M: eqx.Module](make: Callable[[jax.Array], M], fixture: Fixture) -> M:
    shaped = eqx.filter_eval_shape(make, jax.random.key(0))
    return load_params(shaped, fixture.params, scope=fixture.scope)


def parity(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def register(fn: Callable[..., Any]) -> Callable[..., Any]:
        if name in RUNNERS:
            raise ValueError(f"two runners for fixture {name!r}")
        RUNNERS[name] = fn
        return fn

    return register


def assert_close(actual: Any, expected: Any, *, atol: float, rtol: float, what: str = "") -> None:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape, f"{what}: shape {actual.shape} != {expected.shape}"
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=what)
