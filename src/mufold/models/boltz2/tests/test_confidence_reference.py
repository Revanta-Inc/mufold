import functools
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.boltz2.config import boltz2_conf
from mufold.models.boltz2.metrics import compute_ptms, confidence_features, predicted_frames
from mufold.models.boltz2.model.confidence import ConfidenceModule, confidence_module
from mufold.models.boltz2.tests._fixtures import FIXTURES
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

WEIGHTS = repo_path("boltz2", "boltz2_conf.safetensors.index.json")
CASES = ("protein", "complex")
# (atol, rtol)
LOOSE = (5e-4, 1e-5)
TIGHT = (2e-5, 1e-5)
PAIR_KEYS = ("pde_logits", "pae_logits", "pde", "pae")


def _path(case: str) -> Path:
    return FIXTURES / "reference" / f"{case}.npz"


pytestmark = pytest.mark.skipif(
    not exists(WEIGHTS) or not all(_path(c).exists() for c in CASES),
    reason="released weights or reference captures absent",
)


@functools.cache
def model() -> ConfidenceModule:
    shape = eqx.filter_eval_shape(confidence_module, boltz2_conf(), key=jax.random.key(0))
    return load_weights(shape, WEIGHTS, prefix="confidence_module")


@functools.cache
def reference(case: str) -> dict[str, np.ndarray]:
    with np.load(_path(case)) as f:
        return dict(f)


def features(case: str) -> dict[str, jax.Array]:
    ref = reference(case)
    raw = {k.removeprefix("feat."): v for k, v in ref.items() if k.startswith("feat.")}
    return {k: jnp.asarray(v) for k, v in (raw | confidence_features(raw)).items()}


@functools.cache
def outputs(case: str) -> dict[str, np.ndarray]:
    ref = reference(case)
    out = eqx.filter_jit(model())(
        jnp.asarray(ref["s_inputs"]),
        jnp.asarray(ref["s"]),
        jnp.asarray(ref["z"]),
        jnp.asarray(ref["rollout.coords"]),
        features(case),
        jnp.asarray(ref["pdistogram"][:, :, 0]),
        kernel="xla",
    )
    return {k: np.asarray(v) for k, v in out.items()}


@pytest.mark.parametrize("case", CASES)
def test_released_confidence_matches_reference(case: str) -> None:
    ref, out = reference(case), outputs(case)
    keys = sorted(k.removeprefix("conf.") for k in ref if k.startswith("conf."))
    assert len(keys) == 15, keys
    for key in keys:
        want, got = ref[f"conf.{key}"], out[key]
        assert got.shape == want.shape, key
        atol, rtol = LOOSE if key in PAIR_KEYS else TIGHT
        worst = float(np.abs(got - want).max())
        print(f"{case} {key}: worst |d| = {worst:.2e} (|ref| <= {np.abs(want).max():.1f})")
        np.testing.assert_allclose(got, want, atol=atol, rtol=rtol, err_msg=f"{case} {key}")


@pytest.mark.parametrize("case", CASES)
def test_released_chain_pair_iptm_and_frames(case: str) -> None:
    path = FIXTURES / "confidence" / f"released_{case}_chains.npz"
    if not path.exists():
        pytest.skip("run scripts/boltz2/capture_confidence.py")
    with np.load(path) as f:
        want = dict(f)
    feats = features(case)
    np.testing.assert_array_equal(np.asarray(feats["conf_chain_ids"]), want["out.chain_ids"])
    ref = reference(case)
    coords = jnp.asarray(ref["rollout.coords"])
    frames = jax.vmap(predicted_frames, in_axes=(0, None))(coords, feats)
    np.testing.assert_array_equal(np.asarray(frames), want["out.frames"])
    ptms = jax.vmap(compute_ptms, in_axes=(0, 0, None))(jnp.asarray(ref["conf.pae_logits"]), coords, feats)
    for key in ("ptm", "iptm", "pair_chains_iptm"):
        np.testing.assert_allclose(ptms[key], want[f"out.{key}"], atol=1e-6, rtol=1e-6)
    atol, rtol = TIGHT
    np.testing.assert_allclose(outputs(case)["pair_chains_iptm"], want["out.pair_chains_iptm"], atol=atol, rtol=rtol)
