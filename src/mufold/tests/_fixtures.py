from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.convert import load_weights

type Runner = Callable[[dict[str, np.ndarray], dict[str, Any]], Any]


@pytest.fixture(autouse=True, scope="module")
def highest_precision() -> Iterator[None]:
    """Pins the CPU under MLX, where weights load as MLX arrays that plain JAX cannot run."""
    device = jax.devices("cpu")[0] if hpf_jax.active_backend() == "mlx" else None
    with jax.default_device(device), jax.default_matmul_precision("highest"):
        yield


@dataclass(frozen=True)
class FixtureSet:
    root: Path
    capture: Callable[[str], str]

    def missing(self, area: str) -> str:
        return f"no {area} fixtures: run {self.capture(area)}"

    def names(self, area: str, pattern: str = "*") -> list[str]:
        return sorted(path.stem for path in (self.root / area).glob(f"{pattern}.npz"))

    def available(self, area: str) -> bool:
        return any((self.root / area).glob("*.npz"))

    def needs(self, area: str) -> pytest.MarkDecorator:
        return pytest.mark.skipif(not self.available(area), reason=self.missing(area))

    def fixture_path(self, area: str, name: str) -> Path:
        path = self.root / area / name
        if not path.exists():
            pytest.skip(self.missing(area))
        return path

    def load_fixture(self, area: str, name: str) -> dict[str, np.ndarray]:
        with np.load(self.fixture_path(area, f"{name}.npz")) as fixture:
            return dict(fixture)

    def assert_not_vacuous(self, area: str, pattern: str = "*", *, without_weights: tuple[str, ...] = ()) -> None:
        for name in self.names(area, pattern):
            fixture = self.load_fixture(area, name)
            outputs = [v for k, v in fixture.items() if k.startswith("out") and v.dtype.kind == "f"]
            assert outputs, name
            assert max(float(np.abs(out).max()) for out in outputs) > 1e-2, name
            if name not in without_weights:
                assert any(k.startswith("w.") for k in fixture), name


def weights(fixture: Mapping[str, np.ndarray], prefix: str = "") -> dict[str, np.ndarray]:
    head = f"w.{prefix}." if prefix else "w."
    return {key.removeprefix(head): value for key, value in fixture.items() if key.startswith(head)}


def load[M: eqx.Module](module: M, fixture: Mapping[str, np.ndarray], prefix: str = "") -> M:
    return load_weights(module, weights(fixture, prefix))


def inputs(fixture: Mapping[str, np.ndarray]) -> dict[str, Any]:
    return {key.removeprefix("in."): jnp.asarray(value) for key, value in fixture.items() if key.startswith("in.")}


def expected(fixture: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    if "out" in fixture:
        return {"": fixture["out"]}
    return {key.removeprefix("out."): value for key, value in fixture.items() if key.startswith("out.")}


def compare(out: Any, fixture: Mapping[str, np.ndarray], *, atol: float, rtol: float) -> float:
    want = expected(fixture)
    got = {"": out} if "" in want else out
    worst = 0.0
    for key, ref in want.items():
        value = np.asarray(got[key])
        assert value.shape == ref.shape, f"{key}: {value.shape} != {ref.shape}"
        if np.issubdtype(ref.dtype, np.floating):
            worst = max(worst, float(np.max(np.abs(value - ref), initial=0.0)))
            np.testing.assert_allclose(value, ref, atol=atol, rtol=rtol, err_msg=key)
        else:
            np.testing.assert_array_equal(value, ref, err_msg=key)
    return worst
