import functools
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.boltz2.config import boltz2_affinity
from mufold.models.boltz2.data.features import pad_features
from mufold.models.boltz2.model.affinity import (
    AffinityModule,
    affinity_modules,
    affinity_pair_mask,
    predict_affinity,
)
from mufold.models.boltz2.tests._fixtures import FIXTURES, compare, features, inputs, load, load_fixture
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

AREA = "affinity"
KEY = jax.random.key(0)
C_S, C_Z = 32, 16
ATOL, RTOL = 1e-5, 1e-5
AFFINITY_WEIGHTS = repo_path("boltz2", "boltz2_affinity.safetensors")
COMPLEX = FIXTURES / "reference" / "complex.npz"

type Fixture = dict[str, np.ndarray]


def feats_of(fx: Fixture, prefix: str = "in.feat.") -> dict[str, jax.Array]:
    return {k: jnp.asarray(v) for k, v in features(fx, prefix).items()}


def load_module(fx: Fixture, prefix: str = "", blocks: int = 2) -> AffinityModule:
    return load(AffinityModule(C_S, C_Z, blocks, 8, 2, key=KEY), fx, prefix)


def load_pair(fx: Fixture) -> tuple[AffinityModule, AffinityModule]:
    return load_module(fx, "affinity_module1"), load_module(fx, "affinity_module2", blocks=1)


def run_module(fx: Fixture) -> dict[str, Any]:
    inp = inputs(fx)
    return eqx.filter_jit(load_module(fx))(inp["s_inputs"], inp["z"], inp["x_pred"], feats_of(fx), kernel="xla")


def run_branch(fx: Fixture, *, mw_correction: bool) -> dict[str, Any]:
    args = (inputs(fx)[k] for k in ("s_inputs", "z", "x_pred", "iptm"))
    return eqx.filter_jit(predict_affinity)(
        load_pair(fx), *args, feats_of(fx), mw_correction=mw_correction, kernel="xla"
    )


RUNNERS: dict[str, Callable[[Fixture], Any]] = {
    "affinity_module": run_module,
    "affinity_branch": lambda fx: run_branch(fx, mw_correction=False),
    "affinity_branch_mw": lambda fx: run_branch(fx, mw_correction=True),
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_module_parity(name: str) -> None:
    fx = load_fixture(AREA, name)
    compare(RUNNERS[name](fx), fx, atol=ATOL, rtol=RTOL)


def test_fully_masked_rows_do_not_leak() -> None:
    fx = load_fixture(AREA, "affinity_module")
    feats, inp = feats_of(fx), inputs(fx)
    other = (np.asarray(feats["mol_type"]) != 0) & (np.asarray(feats["affinity_token_mask"]) == 0)
    s_inputs, z, x = inp["s_inputs"], inp["z"], inp["x_pred"]
    k1, k2, k3 = jax.random.split(jax.random.key(7), 3)
    rows = jnp.asarray(other)
    pair = rows[:, None] | rows[None, :]
    atoms = jnp.asarray(np.asarray(feats["atom_to_token"])[:, other].any(axis=1))
    z2 = jnp.where(pair[..., None], 5 * jax.random.normal(k1, z.shape), z)
    s2 = jnp.where(rows[:, None], 5 * jax.random.normal(k2, s_inputs.shape), s_inputs)
    x2 = jnp.where(atoms[:, None], 10 * jax.random.normal(k3, x.shape), x)
    run = eqx.filter_jit(load_module(fx))
    want = run(s_inputs, z, x, feats, kernel="xla")
    got = run(s2, z2, x2, feats, kernel="xla")
    for key in want:
        np.testing.assert_array_equal(np.asarray(got[key]), np.asarray(want[key]), err_msg=key)


def test_padding_does_not_change_affinity() -> None:
    fx = load_fixture(AREA, "affinity_branch_mw")
    s_inputs, z, x, iptm = (inputs(fx)[k] for k in ("s_inputs", "z", "x_pred", "iptm"))
    pt, pa = 3, 24
    padded = pad_features(features(fx, "in.feat."), max_tokens=z.shape[0] + pt, max_atoms=x.shape[1] + pa)
    pair = load_pair(fx)
    run = eqx.filter_jit(predict_affinity)
    want = run(pair, s_inputs, z, x, iptm, feats_of(fx), mw_correction=True, kernel="xla")
    got = run(
        pair,
        jnp.pad(s_inputs, ((0, pt), (0, 0))),
        jnp.pad(z, ((0, pt), (0, pt), (0, 0)), constant_values=3.0),
        jnp.pad(x, ((0, 0), (0, pa), (0, 0))),
        iptm,
        {k: jnp.asarray(v) for k, v in padded.items()},
        mw_correction=True,
        kernel="xla",
    )
    for key in want:
        np.testing.assert_allclose(got[key], want[key], atol=1e-6, rtol=1e-6, err_msg=key)


def test_pair_mask_is_the_references_union() -> None:
    feats = feats_of(load_fixture(AREA, "affinity_branch"))
    mask = np.asarray(affinity_pair_mask(feats))
    rec = np.asarray(feats["mol_type"]) == 0
    lig = np.asarray(feats["affinity_token_mask"]) > 0
    want = (lig[:, None] & rec[None]) | (rec[:, None] & lig[None]) | (lig[:, None] & lig[None])
    np.testing.assert_array_equal(mask, want.astype(np.float32))
    assert not mask[np.ix_(rec, rec)].any()


@functools.cache
def released_modules() -> tuple[AffinityModule, AffinityModule]:
    shapes = eqx.filter_eval_shape(affinity_modules, boltz2_affinity(), key=KEY)
    return (
        load_weights(shapes[0], AFFINITY_WEIGHTS, prefix="affinity_module1"),
        load_weights(shapes[1], AFFINITY_WEIGHTS, prefix="affinity_module2"),
    )


@pytest.mark.skipif(
    not (exists(AFFINITY_WEIGHTS) and COMPLEX.exists() and (FIXTURES / AREA / "released_complex.npz").exists()),
    reason="released affinity weights or captures absent",
)
@pytest.mark.parametrize("mw_correction", [False, True])
def test_released_affinity_matches_reference(mw_correction: bool) -> None:
    want = load_fixture(AREA, "released_complex")
    ref = load_fixture("reference", "complex")
    feats = feats_of(ref, "feat.")
    feats["affinity_token_mask"] = jnp.asarray(want["in.affinity_token_mask"])
    feats["affinity_mw"] = jnp.asarray(want["in.affinity_mw"])
    out = eqx.filter_jit(predict_affinity)(
        released_modules(),
        jnp.asarray(ref["s_inputs"]),
        jnp.asarray(ref["z"]),
        jnp.asarray(ref["rollout.coords"]),
        jnp.asarray(ref["conf.iptm"]),
        feats,
        mw_correction=mw_correction,
        kernel="xla",
    )
    tag = "mw." if mw_correction else ""
    for key, value in out.items():
        np.testing.assert_allclose(value, want[f"out.{tag}{key}"], atol=ATOL, rtol=RTOL, err_msg=key)
