import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.nesso1.distogram import (
    compute_distogram_entropy,
    compute_expected_distance,
    distogram_bin_centers,
)
from mufold.models.nesso1.tests._fixtures import load_fixture, needs
from mufold.tests._fixtures import highest_precision as highest_precision

pytestmark = needs("affinity")

TOL = {"atol": 2e-5, "rtol": 1e-5}


@pytest.fixture(scope="module")
def fx() -> dict[str, np.ndarray]:
    return load_fixture("affinity", "affinity_distogram")


@pytest.mark.parametrize(
    ("key", "args"),
    [
        ("centers_64", (64, 2.0, 22.0)),
        ("centers_8", (8, 2.0, 22.0)),
        ("centers_16_wide", (16, 1.0, 30.0)),
    ],
)
def test_bin_centers(fx: dict[str, np.ndarray], key: str, args: tuple) -> None:
    np.testing.assert_array_equal(distogram_bin_centers(*args), fx[f"out.{key}"])


@pytest.mark.parametrize(("key", "max_dist"), [("expected", 22.0), ("expected_wide", 30.0)])
def test_expected_distance(fx: dict[str, np.ndarray], key: str, max_dist: float) -> None:
    got = compute_expected_distance(jnp.asarray(fx["in.pdistogram"]), max_dist=max_dist)
    np.testing.assert_allclose(got, fx[f"out.{key}"], **TOL)


@pytest.mark.parametrize("variant", ["entropy", "custom"])
def test_entropy(fx: dict[str, np.ndarray], variant: str) -> None:
    feats = {k: jnp.asarray(fx[f"in.{k}"]) for k in ("token_disto_mask", "mol_type")}
    custom = jnp.asarray(fx["in.custom_mask"]) if variant == "custom" else None
    got = compute_distogram_entropy(jnp.asarray(fx["in.pdistogram"]), feats, custom_mask=custom)
    for key in ("entropy_pair", "entropy_pp", "entropy_pl", "entropy_ll"):
        np.testing.assert_allclose(got[key], fx[f"out.{variant}.{key}"], **TOL, err_msg=key)
