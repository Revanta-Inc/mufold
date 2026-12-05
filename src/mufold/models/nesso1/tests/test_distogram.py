from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.nesso1.distogram import (
    compute_distogram_entropy,
    compute_expected_distance,
    distogram_bin_centers,
)
from mufold.models.nesso1.tests import _fixtures as fx_
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "affinity"
NAME = "affinity_distogram"
TOL: dict[str, Any] = {"atol": 2e-5, "rtol": 1e-5}

pytestmark = fx_.needs(AREA)


@pytest.fixture(scope="module")
def fx() -> dict[str, np.ndarray]:
    return fx_.load_fixture(AREA, NAME)


@pytest.mark.parametrize(
    ("key", "args"),
    [
        ("centers_64", (64, 2.0, 22.0)),
        ("centers_8", (8, 2.0, 22.0)),
        ("centers_16_wide", (16, 1.0, 30.0)),
    ],
)
def test_bin_centers(fx: dict[str, np.ndarray], key: str, args: tuple) -> None:
    got = np.asarray(distogram_bin_centers(*args))
    np.testing.assert_array_equal(got, fx[f"out.{key}"])


def test_expected_distance(fx: dict[str, np.ndarray]) -> None:
    logits = fx["in.pdistogram"]
    got = np.asarray(compute_expected_distance(fx_.inputs(fx)["pdistogram"]))
    np.testing.assert_allclose(got, fx["out.expected"], **TOL)
    wide = np.asarray(compute_expected_distance(fx_.inputs(fx)["pdistogram"], max_dist=30.0))
    np.testing.assert_allclose(wide, fx["out.expected_wide"], **TOL)
    assert np.ptp(fx["out.expected"]) > 1.0
    assert logits.shape[-1] == 64


@pytest.mark.parametrize("variant", ["entropy", "custom"])
def test_entropy(fx: dict[str, np.ndarray], variant: str) -> None:
    inp = fx_.inputs(fx)
    feats = {"token_disto_mask": inp["token_disto_mask"], "mol_type": inp["mol_type"]}
    custom = inp["custom_mask"] if variant == "custom" else None
    got = compute_distogram_entropy(inp["pdistogram"], feats, custom_mask=custom)
    worst = 0.0
    for key in ("entropy_pair", "entropy_pp", "entropy_pl", "entropy_ll"):
        ref = fx[f"out.{variant}.{key}"]
        value = np.asarray(got[key])
        assert value.shape == ref.shape, key
        worst = max(worst, float(np.max(np.abs(value - ref), initial=0.0)))
        np.testing.assert_allclose(value, ref, **TOL, err_msg=key)
    assert worst < TOL["atol"], f"{variant}: {worst:.2e}"


def test_entropy_is_normalized_and_diagonal_free(fx: dict[str, np.ndarray]) -> None:
    n, bins = 5, 16
    feats = {
        "token_disto_mask": jnp.ones(n),
        "mol_type": jnp.asarray([0, 0, 3, 3, 0]),
    }
    uniform = compute_distogram_entropy(jnp.zeros((n, n, bins)), feats)
    np.testing.assert_allclose(np.asarray(uniform["entropy_pair"]), 1.0, atol=1e-6)
    np.testing.assert_allclose(float(uniform["entropy_pp"]), 1.0, atol=1e-6)

    peaked = jnp.zeros((n, n, bins)).at[..., 0].set(1e6)
    sharp = compute_distogram_entropy(peaked, feats)
    np.testing.assert_allclose(np.asarray(sharp["entropy_pair"]), 0.0, atol=1e-6)

    empty = compute_distogram_entropy(jnp.zeros((n, n, bins)), feats | {"mol_type": jnp.zeros(n, int)})
    assert float(empty["entropy_ll"]) == 0.0
