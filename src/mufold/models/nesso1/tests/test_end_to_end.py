import dataclasses
import json
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.nesso1.config import InferenceConfig, nesso1
from mufold.models.nesso1.distogram import compute_expected_distance
from mufold.models.nesso1.inference import Model, crop_size, predict
from mufold.models.nesso1.model.nesso1 import Nesso1
from mufold.models.nesso1.tests._fixtures import fixture_path, needs
from mufold.weights import repo_path

pytestmark = needs("end_to_end")

WEIGHTS = repo_path("nesso", "nesso1.safetensors")
AFFINITY_TOL = 1e-4

FULL_CASES = ["smiles", "ccd", "multi_ligand", "smiles_no_refine"]
RUN_FULL = bool(os.environ.get("NESSO_TEST_FULL"))


def _load(case: str):
    path = fixture_path("end_to_end", f"{case}.npz")
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        feats = {k[5:]: jnp.asarray(data[k]) for k in data.files if k.startswith("feat:")}
        out = {k[4:]: data[k] for k in data.files if k.startswith("out:")}
        inter = {k[6:]: data[k] for k in data.files if k.startswith("inter:")}
    return meta, feats, out, inter


def _model(meta: dict) -> Nesso1:
    config = nesso1()
    fields = {f.name for f in dataclasses.fields(InferenceConfig)}
    overrides = {k: v for k, v in meta["predict_args"].items() if k in fields}
    config = config.replace(inference=dataclasses.replace(config.inference, **overrides))
    shaped = eqx.filter_eval_shape(lambda k: Nesso1(config, key=k), jax.random.key(0))
    try:
        return load_weights(shaped, WEIGHTS)
    except FileNotFoundError:
        pytest.skip(f"{WEIGHTS} not fetched (python -m mufold.models.nesso1.weights)")


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    ["small", "small_refine"]
    + [
        pytest.param(
            name,
            marks=pytest.mark.skipif(not RUN_FULL, reason="~6.5 min on CPU; set NESSO_TEST_FULL=1"),
        )
        for name in FULL_CASES
    ],
)
def test_matches_the_reference(case: str):
    meta, feats, out, inter = _load(case)
    result = jax.device_get(_model(meta)(feats, kernel="xla"))
    for name in (
        "affinity_pred_value",
        "affinity_pred_value1",
        "affinity_pred_value2",
        "affinity_probability_binary",
        "affinity_logits_binary",
    ):
        expected = float(np.asarray(out[name]).ravel()[0])
        actual = float(np.asarray(result[name]).ravel()[0])
        assert actual == pytest.approx(expected, abs=AFFINITY_TOL), name
    reference = out["pdistogram"]
    reference = reference[0] if reference.ndim == 4 else reference
    _assert_distogram_agrees(np.asarray(result["pdistogram"]), reference)

    if "affinity_keep_indices" in out and "affinity_pocket_mask" in result:
        expected = np.sort(np.asarray(out["affinity_keep_indices"]).ravel())
        if inter.get("refine_keep") is not None:
            expected = np.sort(np.asarray(inter["refine_keep"]))[expected]
        np.testing.assert_array_equal(np.flatnonzero(np.asarray(result["affinity_pocket_mask"])), expected)


@pytest.mark.slow
@pytest.mark.parametrize(
    "case",
    [
        "small_refine",
        pytest.param("smiles", marks=pytest.mark.skipif(not RUN_FULL, reason="~6.5 min on CPU; set NESSO_TEST_FULL=1")),
    ],
)
def test_gathered_refine_crop_matches_the_masked_one(case: str):
    meta, feats, out, _ = _load(case)
    network = _model(meta)
    size = crop_size(network.config, feats)
    assert size < feats["token_pad_mask"].shape[0]
    masked = jax.device_get(network(feats, kernel="xla"))
    gathered = jax.device_get(network(feats, crop_size=size, kernel="xla"))
    assert gathered["z"].shape[0] == size
    for name in ("refine_mask", "token_mask", "affinity_pocket_mask"):
        np.testing.assert_array_equal(gathered[name], masked[name], err_msg=name)
    for name in ("affinity_pred_value", "affinity_probability_binary", "affinity_logits_binary"):
        expected = float(np.asarray(out[name]).ravel()[0])
        assert float(np.asarray(gathered[name]).ravel()[0]) == pytest.approx(expected, abs=AFFINITY_TOL), name
    reference = out["pdistogram"]
    _assert_distogram_agrees(np.asarray(gathered["pdistogram"]), reference[0] if reference.ndim == 4 else reference)
    _assert_distogram_agrees(np.asarray(gathered["pdistogram"]), np.asarray(masked["pdistogram"]))


@pytest.mark.slow
def test_staged_prediction_matches_reference(fp32_reference):
    meta, feats, reference, _ = _load("small")
    network = _model(meta)
    model = Model(network, None, network.config)
    result = predict(model, None, feats=feats, kernel="xla", precision="fp32")
    assert result.affinity_pred_value == pytest.approx(
        float(np.asarray(reference["affinity_pred_value"]).ravel()[0]), abs=AFFINITY_TOL
    )
    expected = reference["pdistogram"]
    _assert_distogram_agrees(result.pdistogram, expected[0] if expected.ndim == 4 else expected)


@pytest.mark.eager
@pytest.mark.slow
def test_scanned_recycling_preserves_esm_input_gradient():
    meta, feats, _, _ = _load("small")
    network = _model(meta)

    def distogram_sum(s_esm):
        with_esm = {**feats, "s_esm": s_esm}
        _, _, out = network.trunk_forward(with_esm, recycling_steps=1, refine=False, kernel="xla")
        return out["pdistogram"].sum()

    gradient = np.asarray(jax.grad(distogram_sum)(feats["s_esm"]))
    assert np.isfinite(gradient).all()
    assert np.any(gradient != 0)


@pytest.mark.eager
@pytest.mark.slow
def test_gathered_crop_gradient_matches_the_masked_one():
    meta, feats, _, _ = _load("small_refine")
    network = _model(meta)
    size = crop_size(network.config, feats)

    def gradient(k: int | None) -> np.ndarray:
        def affinity(s_esm):
            out = network({**feats, "s_esm": s_esm}, recycling_steps=1, crop_size=k, kernel="xla")
            return out["affinity_pred_value"].reshape(())

        return np.asarray(jax.grad(affinity)(feats["s_esm"]))

    gathered, masked = gradient(size), gradient(None)
    assert np.any(gathered != 0)
    np.testing.assert_allclose(gathered, masked, rtol=1e-3, atol=1e-5 * float(np.abs(masked).max()))


def _assert_distogram_agrees(actual: np.ndarray, reference: np.ndarray) -> None:
    probabilities = [_softmax(x) for x in (actual, reference)]
    assert float(np.abs(probabilities[0] - probabilities[1]).mean()) < 1e-4

    distances = [np.asarray(compute_expected_distance(jnp.asarray(x))) for x in (actual, reference)]
    np.testing.assert_allclose(distances[0], distances[1], atol=0.1, rtol=0)


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=-1, keepdims=True)


@pytest.mark.slow
def test_reference_gradients_changes_no_prediction():
    meta, feats, _, _ = _load("small")
    model = _model(meta)
    attached = jax.device_get(model(feats, kernel="xla"))
    blocked = jax.device_get(model(feats, kernel="xla", reference_gradients=True))
    for name in ("affinity_pred_value", "affinity_probability_binary"):
        np.testing.assert_array_equal(attached[name], blocked[name])
