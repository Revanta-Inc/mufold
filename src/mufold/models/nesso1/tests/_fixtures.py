import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.nesso1.config import InferenceConfig, nesso1
from mufold.models.nesso1.model.nesso1 import Nesso1
from mufold.tests._fixtures import FixtureSet
from mufold.weights import repo_path

FIXTURES = FixtureSet(
    Path(__file__).resolve().parent / "fixtures",
    lambda area: f"scripts/nesso/capture_{area}.py in .venv-nesso-reference",
)
WEIGHTS = repo_path("nesso", "nesso1.safetensors")

needs = FIXTURES.needs
load_fixture = FIXTURES.load_fixture


def load_case(case: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Features, reference outputs without their batch axis, and predict options of a whole-model fixture."""
    fixture = load_fixture("end_to_end", case)
    feats = {k.removeprefix("feat:"): v for k, v in fixture.items() if k.startswith("feat:")}
    out = {k.removeprefix("out:"): v for k, v in fixture.items() if k.startswith("out:")}
    out["pdistogram"] = out["pdistogram"].reshape(out["pdistogram"].shape[-3:])
    if "inter:refine_keep" in fixture:
        out["affinity_keep_indices"] = np.sort(fixture["inter:refine_keep"])[out["affinity_keep_indices"]]
    return feats, out, json.loads(str(fixture["meta"]))["predict_args"]


def load_network(options: Mapping[str, Any]) -> Nesso1:
    fields = {f.name for f in dataclasses.fields(InferenceConfig)}
    config = nesso1().replace(inference=InferenceConfig(**{k: v for k, v in options.items() if k in fields}))
    try:
        return load_weights(eqx.filter_eval_shape(lambda k: Nesso1(config, key=k), jax.random.key(0)), WEIGHTS)
    except FileNotFoundError:
        pytest.skip(f"{WEIGHTS} not fetched (python -m mufold.models.nesso1.weights)")


def feats(fixture: Mapping[str, np.ndarray]) -> dict[str, Any]:
    return {k.removeprefix("in.feats."): jnp.asarray(v) for k, v in fixture.items() if k.startswith("in.feats.")}
