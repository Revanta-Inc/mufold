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

from mufold.models.alphafold2.model import r3
from mufold.models.alphafold2.model.geometry import Rigid3Array, Vec3Array
from mufold.models.alphafold2.nn import load_params
from mufold.models.alphafold2.tests.fixture_params import checksum, noise

FIXTURES = Path(__file__).parent / "fixtures"


@dataclass(frozen=True)
class Fixture:
    name: str
    params: dict[str, np.ndarray]
    inputs: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]
    meta: dict[str, Any]

    @property
    def jnp_inputs(self) -> dict[str, jax.Array]:
        return {k: jnp.asarray(v) for k, v in self.inputs.items()}


def fixture_path(area: str, name: str) -> Path:
    path = FIXTURES / area / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    return path


def read_npz(area: str, name: str) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """The arrays grouped by the part of their key before the colon, and the JSON metadata."""
    groups: dict[str, dict[str, np.ndarray]] = {}
    with np.load(fixture_path(area, name)) as data:
        for key in data.files:
            kind, _, rest = key.partition(":")
            groups.setdefault(kind, {})[rest] = data[key]
    meta = groups.pop("meta", None)
    return groups, {} if meta is None else json.loads(str(meta[""]))


def load_fixture(area: str, name: str) -> Fixture:
    groups, meta = read_npz(area, name)
    params = groups.get("param", {})
    if "param_spec" in groups:
        params.update(_regenerate(json.loads(str(groups["param_spec"][""])), name))
    return Fixture(name, params, groups.get("input", {}), groups.get("output", {}), meta)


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
    return load_params(shaped, fixture.params, scope=fixture.meta["scope"])


def flatten(tree: Any, prefix: str = "") -> dict[str, np.ndarray]:
    if isinstance(tree, r3.Vecs):
        tree = (tree.x, tree.y, tree.z)
    elif isinstance(tree, r3.Rots):
        tree = (tree.xx, tree.xy, tree.xz, tree.yx, tree.yy, tree.yz, tree.zx, tree.zy, tree.zz)
    elif isinstance(tree, r3.Rigids):
        tree = (tree.rot, tree.trans)
    elif isinstance(tree, Vec3Array | Rigid3Array):
        tree = tree.to_array()
    if isinstance(tree, list | tuple):
        tree = dict(enumerate(tree))
    if not isinstance(tree, dict):
        return {prefix: np.asarray(tree)}
    out: dict[str, np.ndarray] = {}
    for k, v in tree.items():
        out.update(flatten(v, f"{prefix}/{k}" if prefix else str(k)))
    return out


def compare(actual: Any, expected: dict[str, np.ndarray], *, atol: float, rtol: float) -> None:
    flat = flatten(actual)
    assert set(flat) == set(expected)
    for key, want in expected.items():
        got = flat[key]
        assert got.shape == want.shape, key
        assert got.dtype.kind == want.dtype.kind, key
        if want.dtype.kind == "f":
            np.testing.assert_allclose(got.astype(np.float64), want, atol=atol, rtol=rtol, err_msg=key)
        else:
            np.testing.assert_array_equal(got, want, err_msg=key)
