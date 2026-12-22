import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.models.nesso1.distogram import compute_expected_distance
from mufold.models.nesso1.inference import Model, crop_size, predict
from mufold.models.nesso1.tests._fixtures import load_case, load_network, needs

pytestmark = [needs("end_to_end"), pytest.mark.slow, pytest.mark.usefixtures("fp32_reference")]

full = pytest.mark.skipif(not os.environ.get("NESSO_TEST_FULL"), reason="~6.5 min on CPU; set NESSO_TEST_FULL=1")


@pytest.mark.parametrize(
    ("case", "gathered"),
    [
        ("small", False),
        ("small_refine", False),
        ("small_refine", True),
        *(pytest.param(case, True, marks=full) for case in ("smiles", "ccd", "multi_ligand", "smiles_no_refine")),
    ],
)
def test_prediction_matches_the_reference(case: str, gathered: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    feats, reference, options = load_case(case)
    network = load_network(options)
    if not gathered:
        monkeypatch.setattr("mufold.models.nesso1.inference.crop_size", lambda *_: None)
    result = predict(Model(network, None, network.config), None, feats=feats, kernel="xla", precision="fp32")
    for name in (
        "affinity_pred_value",
        "affinity_pred_value1",
        "affinity_pred_value2",
        "affinity_probability_binary",
        "affinity_logits_binary",
    ):
        assert getattr(result, name) == pytest.approx(reference[name].item(), abs=1e-4), name
    np.testing.assert_array_equal(np.flatnonzero(result.affinity_pocket_mask), reference["affinity_keep_indices"])

    logits = [jnp.asarray(x) for x in (result.pdistogram, reference["pdistogram"])]
    probabilities = [jax.nn.softmax(x) for x in logits]
    assert jnp.abs(probabilities[0] - probabilities[1]).mean() < 1e-4
    np.testing.assert_allclose(*map(compute_expected_distance, logits), atol=0.1, rtol=0)


def test_gathered_crop_gradient_matches_the_masked_one() -> None:
    feats, _, options = load_case("small_refine")
    network = load_network(options)
    size = crop_size(network.config, feats)
    assert size is not None
    assert size < len(feats["s_esm"])

    @hpf_jax.filter_jit
    def gradient(network, feats, size):
        def affinity(s_esm: jax.Array) -> jax.Array:
            out = network(feats | {"s_esm": s_esm}, recycling_steps=1, crop_size=size, kernel="xla", remat=True)
            return out["affinity_pred_value"]

        return jax.grad(affinity)(feats["s_esm"])

    gathered, masked = (np.asarray(gradient(network, feats, k)) for k in (size, None))
    assert np.any(gathered)
    np.testing.assert_allclose(gathered, masked, rtol=1e-3, atol=1e-5 * float(np.abs(masked).max()))
