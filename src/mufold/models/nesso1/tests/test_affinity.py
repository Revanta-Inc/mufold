from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights, tree_keys
from mufold.models.nesso1.config import nesso1
from mufold.models.nesso1.model.affinity import (
    AffinityHeadsTransformer,
    AffinityModule,
    affinity_modules,
    affinity_pair_mask,
    ensemble_affinity,
)
from mufold.models.nesso1.tests import _fixtures as fx_
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

AREA = "affinity"
TOL = {"atol": 2e-5, "rtol": 1e-5}
KEY = jax.random.key(0)

WEIGHTS = repo_path("nesso", "nesso1.safetensors")
NUM_AFFINITY_TENSORS = 339

HEADS_Z, HEADS_HIDDEN = 32, 24
MOD = {
    "token_s": 16,
    "token_z": 32,
    "num_blocks": 2,
    "pairwise_head_width": 8,
    "pairwise_num_heads": 2,
    "num_dist_bins": 8,
    "esm_embed_dim": 12,
}
FEAT_KEYS = ("token_pad_mask", "mol_type", "affinity_token_mask", "s_esm")


def feats_of(inp: dict[str, Any]) -> dict[str, Any]:
    return {k: inp[k] for k in FEAT_KEYS}


def as_reference(out: dict[str, Any]) -> dict[str, Any]:
    return out | {
        "affinity_pred_value": jnp.reshape(out["affinity_pred_value"], (1,)),
        "affinity_logits_binary": jnp.reshape(out["affinity_logits_binary"], (1,)),
    }


def run_heads(fx: dict[str, np.ndarray], inp: dict[str, Any]) -> Any:
    module = fx_.load(AffinityHeadsTransformer(HEADS_Z, HEADS_HIDDEN, key=KEY), fx)
    return as_reference(module(inp["z"], feats_of(inp)))


def run_module(fx: dict[str, np.ndarray], inp: dict[str, Any]) -> Any:
    module = fx_.load(AffinityModule(**MOD, key=KEY), fx)
    out = module(inp["s_inputs"], inp["z"], inp["pdistogram"], feats_of(inp))
    return as_reference(out)


RUNNERS: dict[str, fx_.Runner] = {
    "affinity_heads": run_heads,
    "affinity_module": run_module,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_parity(name: str) -> None:
    fx = fx_.load_fixture(AREA, name)
    worst = fx_.compare(RUNNERS[name](fx, fx_.inputs(fx)), fx, **TOL)
    assert worst < TOL["atol"], f"{name}: {worst:.2e}"


@pytest.mark.skipif(not exists(WEIGHTS), reason=f"no {WEIGHTS}: run mufold.models.nesso1.weights.fetch()")
@pytest.mark.parametrize("prefix", ["affinity_module", "affinity_module2"])
def test_released_weights_load_strictly(prefix: str) -> None:
    shapes = eqx.filter_eval_shape(affinity_modules, nesso1(), key=KEY)
    module = shapes[0] if prefix == "affinity_module" else shapes[1]
    loaded = load_weights(module, WEIGHTS, prefix=prefix)
    keys = dict(tree_keys(loaded))
    assert len(keys) == NUM_AFFINITY_TENSORS
    assert "esm_proj.3.weight" in keys
    assert "esm_proj.2.weight" not in keys
    assert keys["distogram_proj.weight"].shape == (128, 64)
    assert keys["affinity_heads.to_affinity_pred_value.4.weight"].shape == (1, 384)


def test_pair_mask_is_a_sum_of_products_not_an_outer_product() -> None:
    feats = {
        "token_pad_mask": jnp.asarray([1.0, 1.0, 1.0, 1.0, 0.0]),
        "mol_type": jnp.asarray([0, 0, 3, 1, 0]),
        "affinity_token_mask": jnp.asarray([0, 0, 1, 0, 0]),
    }
    mask = np.asarray(affinity_pair_mask(feats))
    assert mask[0, 1] == 0.0
    assert mask[0, 2] == 1.0
    assert mask[2, 0] == 1.0
    assert mask[2, 2] == 1.0
    assert not mask[3].any()
    assert not mask[:, 3].any()
    assert not mask[4].any()
    assert not mask[:, 4].any()
    np.testing.assert_array_equal(mask, mask.T)


def test_ensemble_relogits_the_mean_probability() -> None:
    out1 = {"affinity_pred_value": jnp.float32(1.0), "affinity_logits_binary": jnp.float32(3.0)}
    out2 = {"affinity_pred_value": jnp.float32(-1.0), "affinity_logits_binary": jnp.float32(-1.0)}
    ens = ensemble_affinity(out1, out2)
    p = (float(jax.nn.sigmoid(jnp.float32(3.0))) + float(jax.nn.sigmoid(jnp.float32(-1.0)))) / 2
    assert float(ens["affinity_pred_value"]) == pytest.approx(0.0, abs=1e-6)
    assert float(ens["affinity_probability_binary"]) == pytest.approx(p, abs=1e-6)
    assert float(ens["affinity_logits_binary"]) == pytest.approx(np.log(p / (1 - p)), abs=1e-5)
    assert float(ens["affinity_logits_binary"]) != pytest.approx(1.0)


def test_ensemble_clamp_saturates_asymmetrically() -> None:
    high, low = jnp.float32(60.0), jnp.float32(-60.0)
    zero = jnp.float32(0.0)
    up = ensemble_affinity(
        {"affinity_pred_value": zero, "affinity_logits_binary": high},
        {"affinity_pred_value": zero, "affinity_logits_binary": high},
    )
    down = ensemble_affinity(
        {"affinity_pred_value": zero, "affinity_logits_binary": low},
        {"affinity_pred_value": zero, "affinity_logits_binary": low},
    )
    assert float(up["affinity_logits_binary"]) == pytest.approx(13.80231761932373, abs=1e-5)
    assert float(down["affinity_logits_binary"]) == pytest.approx(-13.815509796142578, abs=1e-5)
