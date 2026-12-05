from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.boltz2.metrics import compute_ptms, confidence_features, frame_mask, predicted_frames
from mufold.models.boltz2.model.confidence import (
    ConfidenceHeads,
    ConfidenceModule,
    distogram_bins,
    representative_coords,
    torch_cdist,
)
from mufold.models.boltz2.tests._fixtures import compare, load_fixture, weights
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "confidence"
KEY = jax.random.key(0)
C_S, C_Z = 32, 16
TOL = {"confidence_module": (1e-4, 1e-4)}
DEFAULT_TOL = (1e-5, 1e-5)

type Fixture = dict[str, np.ndarray]


def feats_of(fx: Fixture, **kwargs: Any) -> dict[str, jax.Array]:
    raw = {k.removeprefix("in.feat."): v for k, v in fx.items() if k.startswith("in.feat.")}
    return {k: jnp.asarray(v) for k, v in (raw | confidence_features(raw, **kwargs)).items()}


def inp(fx: Fixture, name: str) -> jax.Array:
    return jnp.asarray(fx[f"in.{name}"])


def load[M](module: M, fx: Fixture) -> M:
    return load_weights(module, weights(fx))


def run_heads(fx: Fixture, *, separate: bool) -> dict[str, Any]:
    heads = load(ConfidenceHeads(C_S, C_Z, use_separate_heads=separate, key=KEY), fx)
    feats = feats_of(fx)
    distogram = inp(fx, "pred_distogram_logits")

    def one(s: jax.Array, z: jax.Array, x: jax.Array, d: jax.Array) -> dict[str, jax.Array]:
        return heads(s, z, x, d, feats, distogram)

    out = jax.vmap(one)(inp(fx, "s"), inp(fx, "z"), inp(fx, "x_pred"), inp(fx, "d"))
    return out | {"chain_ids": feats["conf_chain_ids"]}


def run_ptms(fx: Fixture) -> dict[str, Any]:
    feats = feats_of(fx)

    def one(logits: jax.Array, x: jax.Array) -> dict[str, jax.Array]:
        out = compute_ptms(logits, x, feats)
        return out | {"frames": predicted_frames(x, feats), "frame_mask": frame_mask(x, feats)}

    out = jax.vmap(one)(inp(fx, "pae_logits"), inp(fx, "x_pred"))
    return out | {"chain_ids": feats["conf_chain_ids"]}


def small_module() -> ConfidenceModule:
    return ConfidenceModule(C_S, C_Z, 2, 4, 8, 2, key=KEY)


def run_module(fx: Fixture) -> dict[str, Any]:
    module = load(small_module(), fx)
    feats = feats_of(fx)
    out = eqx.filter_jit(module)(
        inp(fx, "s_inputs"),
        inp(fx, "s"),
        inp(fx, "z"),
        inp(fx, "x_pred"),
        feats,
        inp(fx, "pred_distogram_logits"),
        kernel="xla",
    )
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
    worst = compare(RUNNERS[name](fx), fx, atol=atol, rtol=rtol)
    print(f"{name}: worst |d| = {worst:.2e}")


def test_cdist_switches_to_matmul_form_like_torch() -> None:
    fx = load_fixture(AREA, "confidence_module")
    rep = representative_coords(inp(fx, "x_pred")[0], feats_of(fx))
    assert rep.shape[0] > 25
    assert float(torch_cdist(rep)[0, 0]) == pytest.approx(1e-15, rel=1e-3)
    assert float(torch_cdist(rep[:25])[0, 0]) == 0.0


def test_bin_edges_are_torch_linspace() -> None:
    fx = load_fixture(AREA, "confidence_module")
    np.testing.assert_array_equal(np.asarray(small_module().boundaries), fx["w.boundaries"])
    d = torch_cdist(representative_coords(inp(fx, "x_pred")[0], feats_of(fx)))
    assert int(distogram_bins(d, small_module().boundaries).max()) > 10


def test_padding_does_not_change_confidence() -> None:
    fx = load_fixture(AREA, "confidence_module")
    module = load(small_module(), fx)
    feats = feats_of(fx)
    s_inputs, s, z, x, dist = (inp(fx, k) for k in ("s_inputs", "s", "z", "x_pred", "pred_distogram_logits"))
    want = eqx.filter_jit(module)(s_inputs, s, z, x, feats, dist, kernel="xla")

    n, pt, pa = feats["asym_id"].shape[0], 5, 16
    raw = {k.removeprefix("in.feat."): v for k, v in fx.items() if k.startswith("in.feat.")}
    padded = {}
    for k, v in raw.items():
        v = np.asarray(v)
        if k in ("atom_to_token",):
            padded[k] = np.pad(v, ((0, pa), (0, pt)))
        elif k in ("token_to_rep_atom",):
            padded[k] = np.pad(v, ((0, pt), (0, pa)))
        elif k == "frames_idx":
            padded[k] = np.pad(v, ((0, 0), (0, pt), (0, 0)))
        elif k == "atom_pad_mask":
            padded[k] = np.pad(v, (0, pa))
        elif v.ndim >= 1 and v.shape[0] == n:
            widths = [(0, pt) if d == n else (0, 0) for d in v.shape]
            padded[k] = np.pad(v, widths)
        else:
            padded[k] = v
    pfeats = {k: jnp.asarray(v) for k, v in (padded | confidence_features(padded)).items()}
    got = eqx.filter_jit(module)(
        jnp.pad(s_inputs, ((0, pt), (0, 0))),
        jnp.pad(s, ((0, pt), (0, 0))),
        jnp.pad(z, ((0, pt), (0, pt), (0, 0))),
        jnp.pad(x, ((0, 0), (0, pa), (0, 0))),
        pfeats,
        jnp.pad(dist, ((0, pt), (0, pt), (0, 0))),
        kernel="xla",
    )
    for k, v in want.items():
        g = np.asarray(got[k])
        if v.ndim >= 2 and v.shape[1] == n:
            g = g[:, :n]
        if v.ndim >= 3 and v.shape[2] == n:
            g = g[:, :, :n]
        np.testing.assert_allclose(g, np.asarray(v), atol=1e-5, rtol=1e-5, err_msg=k)
