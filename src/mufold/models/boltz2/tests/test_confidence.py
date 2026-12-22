from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.boltz2.data.features import pad_features
from mufold.models.boltz2.metrics import compute_ptms, confidence_features, frame_mask, predicted_frames
from mufold.models.boltz2.model.confidence import (
    ConfidenceHeads,
    ConfidenceModule,
    distogram_bins,
    representative_coords,
    torch_cdist,
)
from mufold.models.boltz2.tests._fixtures import compare, features, inputs, load, load_fixture
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "confidence"
KEY = jax.random.key(0)
C_S, C_Z = 32, 16
TOL = {"confidence_module": (1e-4, 1e-4)}
DEFAULT_TOL = (1e-5, 1e-5)

type Fixture = dict[str, np.ndarray]


def with_tables(raw: Fixture) -> dict[str, jax.Array]:
    return {k: jnp.asarray(v) for k, v in (raw | confidence_features(raw)).items()}


def feats_of(fx: Fixture) -> dict[str, jax.Array]:
    return with_tables(features(fx, "in.feat."))


def run_heads(fx: Fixture, *, separate: bool) -> dict[str, Any]:
    heads = load(ConfidenceHeads(C_S, C_Z, use_separate_heads=separate, key=KEY), fx)
    feats, inp = feats_of(fx), inputs(fx)

    def one(s: jax.Array, z: jax.Array, x: jax.Array, d: jax.Array) -> dict[str, jax.Array]:
        return heads(s, z, x, d, feats, inp["pred_distogram_logits"])

    out = jax.vmap(one)(*(inp[k] for k in ("s", "z", "x_pred", "d")))
    return out | {"chain_ids": feats["conf_chain_ids"]}


def run_ptms(fx: Fixture) -> dict[str, Any]:
    feats, inp = feats_of(fx), inputs(fx)

    def one(logits: jax.Array, x: jax.Array) -> dict[str, jax.Array]:
        out = compute_ptms(logits, x, feats)
        return out | {"frames": predicted_frames(x, feats), "frame_mask": frame_mask(x, feats)}

    out = jax.vmap(one)(inp["pae_logits"], inp["x_pred"])
    return out | {"chain_ids": feats["conf_chain_ids"]}


def small_module() -> ConfidenceModule:
    return ConfidenceModule(C_S, C_Z, 2, 4, 8, 2, key=KEY)


def run_module(fx: Fixture) -> dict[str, Any]:
    module = load(small_module(), fx)
    feats, inp = feats_of(fx), inputs(fx)
    s_inputs, s, z, x, distogram = (inp[k] for k in ("s_inputs", "s", "z", "x_pred", "pred_distogram_logits"))
    out = eqx.filter_jit(module)(s_inputs, s, z, x, feats, distogram, kernel="xla")
    return out | {"chain_ids": feats["conf_chain_ids"]}


RUNNERS: dict[str, Callable[[Fixture], Any]] = {
    "confidence_heads": lambda fx: run_heads(fx, separate=True),
    "confidence_heads_joint": lambda fx: run_heads(fx, separate=False),
    "ptms": run_ptms,
    "confidence_module": run_module,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_module_parity(name: str) -> None:
    fx = load_fixture(AREA, name)
    atol, rtol = TOL.get(name, DEFAULT_TOL)
    compare(RUNNERS[name](fx), fx, atol=atol, rtol=rtol)


def test_cdist_switches_to_matmul_form_like_torch() -> None:
    fx = load_fixture(AREA, "confidence_module")
    rep = representative_coords(jnp.asarray(fx["in.x_pred"][0]), feats_of(fx))
    assert rep.shape[0] > 25
    assert float(torch_cdist(rep)[0, 0]) == pytest.approx(1e-15, rel=1e-3)
    assert float(torch_cdist(rep[:25])[0, 0]) == 0.0


def test_bin_edges_are_torch_linspace() -> None:
    fx = load_fixture(AREA, "confidence_module")
    np.testing.assert_array_equal(np.asarray(small_module().boundaries), fx["w.boundaries"])
    d = torch_cdist(representative_coords(jnp.asarray(fx["in.x_pred"][0]), feats_of(fx)))
    assert int(distogram_bins(d, small_module().boundaries).max()) > 10


def test_padding_does_not_change_confidence() -> None:
    fx = load_fixture(AREA, "confidence_module")
    inp, raw = inputs(fx), features(fx, "in.feat.")
    s_inputs, s, z, x, dist = (inp[k] for k in ("s_inputs", "s", "z", "x_pred", "pred_distogram_logits"))
    run = eqx.filter_jit(load(small_module(), fx))
    want = run(s_inputs, s, z, x, with_tables(raw), dist, kernel="xla")
    n, pt, pa = s.shape[0], 5, 16
    single, pair = ((0, pt), (0, 0)), ((0, pt), (0, pt), (0, 0))
    got = run(
        jnp.pad(s_inputs, single),
        jnp.pad(s, single),
        jnp.pad(z, pair),
        jnp.pad(x, ((0, 0), (0, pa), (0, 0))),
        with_tables(pad_features(raw, max_tokens=n + pt, max_atoms=x.shape[1] + pa)),
        jnp.pad(dist, pair),
        kernel="xla",
    )
    for k, v in want.items():
        g = np.asarray(got[k])
        if v.ndim >= 2 and v.shape[1] == n:
            g = g[:, :n]
        if v.ndim >= 3 and v.shape[2] == n:
            g = g[:, :, :n]
        np.testing.assert_allclose(g, np.asarray(v), atol=1e-5, rtol=1e-5, err_msg=k)
