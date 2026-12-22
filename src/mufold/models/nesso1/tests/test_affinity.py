from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.nesso1.model.affinity import AffinityModule, ensemble_affinity
from mufold.models.nesso1.model.crop import PROTEIN, apply_token_mask
from mufold.models.nesso1.tests._fixtures import load_fixture, needs
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._fixtures import inputs, load

FEATS = ("token_pad_mask", "mol_type", "affinity_token_mask", "s_esm")
TRUNK = ("s_inputs", "z", "pdistogram")


@pytest.fixture(scope="module")
def masked() -> tuple[AffinityModule, tuple[Any, ...], dict[str, Any], dict[str, np.ndarray]]:
    fixture = load_fixture("affinity", "affinity_masked_crop")
    inp = inputs(fixture)
    module = AffinityModule(
        16, 32, 8, pairwise_head_width=8, pairwise_num_heads=2, num_dist_bins=8, esm_embed_dim=12, key=jax.random.key(0)
    )
    feats = apply_token_mask({k: inp[k] for k in FEATS}, inp["keep"])
    return load(module, fixture), tuple(inp[k] for k in TRUNK), feats, fixture


@needs("affinity")
@pytest.mark.parametrize("noise", [0.0, 50.0])
def test_masked_module_matches_the_reference_hard_crop(masked: Any, noise: float) -> None:
    module, trunk, feats, fixture = masked
    rng = np.random.default_rng(0)
    reachable = (feats["mol_type"] == PROTEIN) | (feats["affinity_token_mask"] != 0)
    dead = np.flatnonzero(~np.asarray(feats["token_pad_mask"] & reachable))
    arrays = [np.array(x) for x in (*trunk, feats["s_esm"])]
    for x in arrays:
        x[dead] += noise * rng.standard_normal(x[dead].shape)
        if x.ndim == 3:
            x[:, dead] += noise * rng.standard_normal(x[:, dead].shape)
    *trunk, s_esm = map(jnp.asarray, arrays)
    out = module(*trunk, feats | {"s_esm": s_esm})
    for key in ("affinity_pred_value", "affinity_logits_binary", "affinity_repr"):
        want = fixture[f"out.crop.{key}"]
        np.testing.assert_allclose(np.reshape(out[key], want.shape), want, atol=2e-5, rtol=1e-5, err_msg=key)


@needs("affinity")
def test_reference_gradients_block_the_trunk_inputs_without_moving_the_value(masked: Any) -> None:
    module, trunk, feats, _ = masked

    def value(args: tuple[Any, ...], blocked: bool) -> Any:
        return module(*args, feats, reference_gradients=blocked)["affinity_pred_value"]

    attached, grads = jax.value_and_grad(value)(trunk, False)
    blocked, zeros = jax.value_and_grad(value)(trunk, True)
    np.testing.assert_allclose(attached, blocked, rtol=1e-6)
    dropped = ~np.asarray(feats["token_pad_mask"])
    for name, grad, zero in zip(TRUNK, grads, zeros, strict=True):
        assert np.isfinite(grad).all(), name
        assert np.any(grad), name
        assert not np.any(np.asarray(grad)[dropped]), name
        assert not np.any(zero), name


@pytest.mark.parametrize(
    ("logits", "expected"),
    [
        ((3.0, -1.0), 0.4504986),
        ((60.0, 60.0), 13.80231761932373),
        ((-60.0, -60.0), -13.815509796142578),
    ],
)
def test_ensemble_logit_is_that_of_the_clamped_mean_probability(logits: tuple[float, float], expected: float) -> None:
    heads = [{"affinity_pred_value": jnp.float32(0.0), "affinity_logits_binary": jnp.float32(x)} for x in logits]
    assert float(ensemble_affinity(*heads)["affinity_logits_binary"]) == pytest.approx(expected, abs=1e-5)
