from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.boltz2.model.pairformer import PairformerNoSeqModule
from mufold.models.nesso1.distogram import compute_expected_distance
from mufold.models.nesso1.model.affinity import AffinityModule
from mufold.models.nesso1.model.crop import (
    affinity_pocket_mask,
    apply_token_mask,
    crop_feats,
    crop_index,
    crop_pairs,
    crop_tokens,
    merge_distogram,
    refine_crop_size,
    refine_pocket_mask,
    uncrop_pairs,
    uncrop_tokens,
)
from mufold.models.nesso1.tests import _fixtures as fx_
from mufold.nn.triangle import layer_norm
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "affinity"
TOL: dict[str, Any] = {"atol": 2e-5, "rtol": 1e-5}
KEY = jax.random.key(0)
FEAT_KEYS = ("token_pad_mask", "mol_type", "affinity_token_mask", "s_esm")
SCALARS = ("affinity_pred_value", "affinity_logits_binary")

MOD: dict[str, Any] = {
    "token_s": 16,
    "token_z": 32,
    "num_blocks": 8,
    "pairwise_head_width": 8,
    "pairwise_num_heads": 2,
    "num_dist_bins": 8,
    "esm_embed_dim": 12,
}
RECYCLE_Z, RECYCLE_BLOCKS, RECYCLE_HEAD_W, RECYCLE_HEADS = 16, 2, 8, 2

pytestmark = fx_.needs(AREA)


@pytest.fixture(scope="module")
def crop_fx() -> dict[str, np.ndarray]:
    return fx_.load_fixture(AREA, "affinity_masked_crop")


def _split(fx: dict[str, np.ndarray]) -> tuple[dict[str, Any], np.ndarray]:
    inp = fx_.inputs(fx)
    return inp, np.asarray(fx["in.keep"])


def _masked_feats(inp: dict[str, Any], keep: np.ndarray) -> dict[str, Any]:
    feats = {k: inp[k] for k in FEAT_KEYS}
    return apply_token_mask(feats, jnp.asarray(keep))


def _cropped(inp: dict[str, Any], keep: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    idx = np.nonzero(keep)[0]
    feats = {k: inp[k][idx] for k in FEAT_KEYS}
    return {
        "s_inputs": inp["s_inputs"][idx],
        "z": inp["z"][np.ix_(idx, idx)],
        "pdistogram": inp["pdistogram"][np.ix_(idx, idx)],
    }, feats


def _module(fx: dict[str, np.ndarray]) -> AffinityModule:
    return fx_.load(AffinityModule(**MOD, key=KEY), fx)


def _worst(got: dict[str, Any], fx: dict[str, np.ndarray], head: str) -> float:
    worst = 0.0
    for key in (*SCALARS, "affinity_repr"):
        ref = np.reshape(fx[f"out.{head}.{key}"], -1)
        value = np.reshape(np.asarray(got[key]), -1)
        assert value.shape == ref.shape, key
        np.testing.assert_allclose(value, ref, **TOL, err_msg=key)
        worst = max(worst, float(np.max(np.abs(value - ref))))
    return worst


def test_port_masked_path_matches_reference_hard_crop(crop_fx: dict[str, np.ndarray]) -> None:
    inp, keep = _split(crop_fx)
    out = _module(crop_fx)(inp["s_inputs"], inp["z"], inp["pdistogram"], _masked_feats(inp, keep))
    worst = _worst(out, crop_fx, "crop")
    assert worst < TOL["atol"], f"{worst:.2e}"


def test_port_masked_equals_port_cropped(crop_fx: dict[str, np.ndarray]) -> None:
    inp, keep = _split(crop_fx)
    module = _module(crop_fx)
    masked = module(inp["s_inputs"], inp["z"], inp["pdistogram"], _masked_feats(inp, keep))
    args, feats = _cropped(inp, keep)
    cropped = module(args["s_inputs"], args["z"], args["pdistogram"], feats)
    for key in (*SCALARS, "affinity_repr"):
        np.testing.assert_allclose(np.asarray(masked[key]), np.asarray(cropped[key]), atol=5e-6, rtol=1e-5, err_msg=key)


def test_masked_crop_ignores_unreachable_rows(crop_fx: dict[str, np.ndarray]) -> None:
    inp, keep = _split(crop_fx)
    feats = _masked_feats(inp, keep)
    module = _module(crop_fx)
    base = module(inp["s_inputs"], inp["z"], inp["pdistogram"], feats)

    pad = np.asarray(feats["token_pad_mask"], bool)
    mol, binder = np.asarray(inp["mol_type"]), np.asarray(inp["affinity_token_mask"])
    live = pad & ((mol == 0) | (binder != 0))
    assert (~live).sum() >= 4, "the fixture must contain unreachable tokens"

    rng = np.random.default_rng(0)

    def noise(shape: tuple[int, ...]) -> Any:
        return jnp.asarray(rng.standard_normal(shape).astype(np.float32) * 50.0)

    dead = jnp.asarray(~live)
    z = jnp.where((dead[:, None] | dead[None, :])[..., None], noise(inp["z"].shape), inp["z"])
    s = jnp.where(dead[:, None], noise(inp["s_inputs"].shape), inp["s_inputs"])
    p = jnp.where(
        (dead[:, None] | dead[None, :])[..., None],
        jax.nn.softmax(noise(inp["pdistogram"].shape)),
        inp["pdistogram"],
    )
    esm = jnp.where(dead[:, None], noise(inp["s_esm"].shape), inp["s_esm"])
    perturbed = module(s, z, p, feats | {"s_esm": esm})
    for key in (*SCALARS, "affinity_repr"):
        np.testing.assert_array_equal(np.asarray(perturbed[key]), np.asarray(base[key]), err_msg=key)


def test_gradients_reach_the_trunk_inputs(crop_fx: dict[str, np.ndarray]) -> None:
    inp, keep = _split(crop_fx)
    feats = _masked_feats(inp, keep)
    module = _module(crop_fx)

    def value(s: Any, z: Any, p: Any) -> Any:
        return module(s, z, p, feats)["affinity_pred_value"]

    grads = jax.grad(value, argnums=(0, 1, 2))(inp["s_inputs"], inp["z"], inp["pdistogram"])
    for name, g in zip(("s_inputs", "z", "pdistogram"), grads, strict=True):
        g = np.asarray(g)
        assert np.all(np.isfinite(g)), name
        assert np.abs(g).max() > 0.0, name
    dropped = ~np.asarray(feats["token_pad_mask"], bool)
    np.testing.assert_array_equal(np.asarray(grads[0])[dropped], 0.0)


def test_reference_gradients_blocks_them_without_moving_the_value(
    crop_fx: dict[str, np.ndarray],
) -> None:
    inp, keep = _split(crop_fx)
    feats = _masked_feats(inp, keep)
    module = _module(crop_fx)
    args = (inp["s_inputs"], inp["z"], inp["pdistogram"])

    def value(s: Any, z: Any, p: Any, *, blocked: bool) -> Any:
        return module(s, z, p, feats, reference_gradients=blocked)["affinity_pred_value"]

    attached = jax.value_and_grad(value, argnums=(0, 1, 2))(*args, blocked=False)
    blocked = jax.value_and_grad(value, argnums=(0, 1, 2))(*args, blocked=True)
    np.testing.assert_allclose(float(attached[0]), float(blocked[0]), rtol=1e-6)
    for g in blocked[1]:
        np.testing.assert_array_equal(np.asarray(g), 0.0)
    assert max(float(np.abs(np.asarray(g)).max()) for g in attached[1]) > 0.0


def test_module_is_jittable(crop_fx: dict[str, np.ndarray]) -> None:
    inp, keep = _split(crop_fx)
    feats = _masked_feats(inp, keep)
    module = _module(crop_fx)
    run = eqx.filter_jit(lambda m, s, z, p, f: m(s, z, p, f))
    out = run(module, inp["s_inputs"], inp["z"], inp["pdistogram"], feats)
    eager = module(inp["s_inputs"], inp["z"], inp["pdistogram"], feats)
    np.testing.assert_allclose(float(out["affinity_pred_value"]), float(eager["affinity_pred_value"]), atol=1e-5)


@pytest.mark.parametrize("case", ["with_ligand", "no_ligand"])
def test_affinity_pocket_mask(case: str) -> None:
    fx = fx_.load_fixture(AREA, "affinity_pocket")
    feats = {
        "mol_type": jnp.asarray(fx[f"in.{case}.mol_type"]),
        "token_pad_mask": jnp.asarray(fx[f"in.{case}.token_pad_mask"]),
    }
    got = affinity_pocket_mask(jnp.asarray(fx[f"in.{case}.z_exp"]), feats, cutoff=15.0)
    np.testing.assert_array_equal(np.asarray(got), fx[f"out.{case}.pocket"].astype(bool))


SELECT_CASES = (
    "fits",
    "budget",
    "expand",
    "expand_full",
    "cluster_gap",
    "two_chains",
    "multi_token_residue",
    "multi_token_overshoot",
    "tie",
    "ligand_over_budget",
    "nothing_near",
)


@pytest.mark.parametrize("case", SELECT_CASES)
def test_refine_selection_matches_the_reference(case: str) -> None:
    fx = fx_.load_fixture(AREA, "affinity_refine_select")
    feats = {k: jnp.asarray(fx[f"in.{case}.{k}"]) for k in ("mol_type", "asym_id", "residue_index", "token_pad_mask")}
    got = refine_pocket_mask(
        jnp.asarray(fx[f"in.{case}.d_exp"]),
        feats,
        cutoff=float(fx[f"in.{case}.cutoff"]),
        max_tokens=int(fx[f"in.{case}.max_tokens"]),
    )
    np.testing.assert_array_equal(np.asarray(got), fx[f"out.{case}.keep"])


@pytest.mark.parametrize("case", SELECT_CASES)
def test_refine_crop_size_holds_every_selection(case: str) -> None:
    fx = fx_.load_fixture(AREA, "affinity_refine_select")
    feats = {k: fx[f"in.{case}.{k}"] for k in ("mol_type", "asym_id", "residue_index", "token_pad_mask")}
    size = refine_crop_size(feats, max_tokens=int(fx[f"in.{case}.max_tokens"]))
    assert fx[f"out.{case}.keep"].sum() <= size <= feats["mol_type"].shape[0]


@pytest.mark.parametrize("case", ["wide", "tight", "budget"])
def test_refine_selection_end_to_end(case: str) -> None:
    fx = fx_.load_fixture(AREA, "affinity_refine")
    feats = {k: jnp.asarray(fx[f"in.{k}"]) for k in ("mol_type", "asym_id", "residue_index", "token_pad_mask")}
    d_exp = compute_expected_distance(jnp.asarray(fx["in.pdistogram"]))
    got = refine_pocket_mask(
        d_exp,
        feats,
        cutoff=float(fx[f"in.{case}.cutoff"]),
        max_tokens=int(fx[f"in.{case}.max_tokens"]),
    )
    np.testing.assert_array_equal(np.asarray(got), fx[f"out.{case}.keep"])


def test_refine_selection_is_jittable_on_a_traced_distogram() -> None:
    fx = fx_.load_fixture(AREA, "affinity_refine")
    feats = {k: jnp.asarray(fx[f"in.{k}"]) for k in ("mol_type", "asym_id", "residue_index", "token_pad_mask")}
    select = jax.jit(
        lambda logits, f: refine_pocket_mask(compute_expected_distance(logits), f, cutoff=22.0, max_tokens=24)
    )
    got = select(jnp.asarray(fx["in.pdistogram"]), feats)
    np.testing.assert_array_equal(np.asarray(got), fx["out.wide.keep"])


def _recycle_body(
    fx: dict[str, np.ndarray],
    z_init: Any,
    s_inputs: Any,
    s_esm: Any,
    pad: Any,
    recycles: int,
) -> tuple[Any, Any]:
    w = fx_.weights(fx)

    def get(key: str) -> Any:
        return jnp.asarray(w[key])

    def dense(x: Any, key: str) -> Any:
        out = x @ get(f"{key}.weight").T
        return out + get(f"{key}.bias") if f"{key}.bias" in w else out

    pair_mask = pad[:, None] * pad[None, :]
    stack = fx_.load(
        PairformerNoSeqModule(RECYCLE_Z, RECYCLE_BLOCKS, RECYCLE_HEAD_W, RECYCLE_HEADS, key=KEY),
        fx,
        "pairformer_module",
    )
    z = jnp.zeros_like(z_init)
    for _ in range(recycles):
        z = z_init + dense(layer_norm(z, get("z_norm.weight"), get("z_norm.bias")), "z_recycle")
        h = layer_norm(s_esm, get("esm_module.esm_mlp.0.weight"), get("esm_module.esm_mlp.0.bias"))
        h = dense(jax.nn.relu(dense(h, "esm_module.esm_mlp.1")), "esm_module.esm_mlp.4")
        s = dense(s_inputs, "esm_module.s_inputs_proj") + h
        delta = dense(s, "esm_module.esm_z_1")[:, None, :] + dense(s, "esm_module.esm_z_2")[None]
        z = z + delta * pair_mask[..., None]
        z = stack(z, pair_mask)
    return z, dense(z + jnp.swapaxes(z, 0, 1), "distogram_head")


@pytest.fixture(scope="module")
def recycle_fx() -> dict[str, np.ndarray]:
    return fx_.load_fixture(AREA, "affinity_refine_recycle")


def test_port_refine_recycles_match_the_reference_hard_crop(
    recycle_fx: dict[str, np.ndarray],
) -> None:
    inp = fx_.inputs(recycle_fx)
    keep = np.asarray(recycle_fx["in.keep"])
    idx = np.nonzero(keep)[0]
    recycles = int(recycle_fx["in.recycles"])
    pad = (inp["token_pad_mask"] != 0) & jnp.asarray(keep)
    z, disto = _recycle_body(
        recycle_fx,
        inp["z_init"],
        inp["s_inputs"],
        inp["s_esm"],
        pad.astype(jnp.float32),
        recycles,
    )
    worst = 0.0
    for got, key in ((z, "z"), (disto, "pdistogram")):
        ref = recycle_fx[f"out.crop.{key}"]
        value = np.asarray(got)[np.ix_(idx, idx)]
        np.testing.assert_allclose(value, ref, **TOL, err_msg=key)
        worst = max(worst, float(np.max(np.abs(value - ref))))
    assert worst < TOL["atol"], f"{worst:.2e}"


def test_port_gathered_recycles_match_the_reference_hard_crop(
    recycle_fx: dict[str, np.ndarray],
) -> None:
    inp = fx_.inputs(recycle_fx)
    keep = jnp.asarray(recycle_fx["in.keep"])
    kept = int(keep.sum())
    index = crop_index(keep, kept + 3)
    feats = crop_feats({"token_pad_mask": inp["token_pad_mask"], "s_esm": inp["s_esm"]}, index)
    assert int(feats["token_pad_mask"].sum()) == kept
    z, disto = _recycle_body(
        recycle_fx,
        crop_pairs(inp["z_init"], index),
        crop_tokens(inp["s_inputs"], index),
        feats["s_esm"],
        feats["token_pad_mask"].astype(jnp.float32),
        int(recycle_fx["in.recycles"]),
    )
    for got, key in ((z, "z"), (disto, "pdistogram")):
        np.testing.assert_allclose(np.asarray(got)[:kept, :kept], recycle_fx[f"out.crop.{key}"], **TOL, err_msg=key)


def test_refine_recycles_ignore_the_dropped_tokens(recycle_fx: dict[str, np.ndarray]) -> None:
    inp = fx_.inputs(recycle_fx)
    keep = np.asarray(recycle_fx["in.keep"])
    idx = np.nonzero(keep)[0]
    recycles = int(recycle_fx["in.recycles"])
    pad = ((inp["token_pad_mask"] != 0) & jnp.asarray(keep)).astype(jnp.float32)
    base, base_d = _recycle_body(recycle_fx, inp["z_init"], inp["s_inputs"], inp["s_esm"], pad, recycles)

    rng = np.random.default_rng(1)
    dead = jnp.asarray(~keep)

    def noise(shape: tuple[int, ...]) -> Any:
        return jnp.asarray(rng.standard_normal(shape).astype(np.float32) * 50.0)

    z_init = jnp.where((dead[:, None] | dead[None, :])[..., None], noise(inp["z_init"].shape), inp["z_init"])
    s = jnp.where(dead[:, None], noise(inp["s_inputs"].shape), inp["s_inputs"])
    esm = jnp.where(dead[:, None], noise(inp["s_esm"].shape), inp["s_esm"])
    got, got_d = _recycle_body(recycle_fx, z_init, s, esm, pad, recycles)
    np.testing.assert_array_equal(np.asarray(got)[np.ix_(idx, idx)], np.asarray(base)[np.ix_(idx, idx)])
    np.testing.assert_array_equal(np.asarray(got_d)[np.ix_(idx, idx)], np.asarray(base_d)[np.ix_(idx, idx)])


def test_apply_token_mask_only_touches_the_pad_mask() -> None:
    feats = {
        "token_pad_mask": jnp.asarray([1.0, 1.0, 1.0, 0.0]),
        "mol_type": jnp.asarray([0, 0, 3, 0]),
        "asym_id": jnp.asarray([0, 0, 1, 0]),
        "residue_index": jnp.asarray([0, 1, 0, 2]),
        "affinity_token_mask": jnp.asarray([0, 0, 1, 0]),
        "s_esm": jnp.ones((4, 3)),
    }
    keep = jnp.asarray([True, False, True, True])
    out = apply_token_mask(feats, keep)
    np.testing.assert_array_equal(np.asarray(out["token_pad_mask"]), [True, False, True, False])
    for key in ("mol_type", "asym_id", "residue_index", "affinity_token_mask", "s_esm"):
        np.testing.assert_array_equal(np.asarray(out[key]), np.asarray(feats[key]))


def test_merge_distogram_writes_only_kept_pairs() -> None:
    n, bins = 5, 3
    full = jnp.zeros((n, n, bins))
    refined = jnp.ones((n, n, bins))
    keep = jnp.asarray([True, False, True, True, False])
    out = np.asarray(merge_distogram(full, refined, keep))
    idx = np.nonzero(np.asarray(keep))[0]
    assert out[np.ix_(idx, idx)].all()
    assert out.sum() == len(idx) ** 2 * bins


def test_gathered_crop_round_trips() -> None:
    n, bins = 5, 3
    keep = jnp.asarray([True, False, True, True, False])
    index = crop_index(keep, 4)
    np.testing.assert_array_equal(np.asarray(index), [0, 2, 3, n])

    x = jnp.arange(n, dtype=jnp.float32) + 1.0
    np.testing.assert_array_equal(np.asarray(crop_tokens(x, index)), [1.0, 3.0, 4.0, 0.0])
    np.testing.assert_array_equal(np.asarray(uncrop_tokens(crop_tokens(x, index), index, n)), [1, 0, 3, 4, 0])

    full = jnp.zeros((n, n, bins))
    refined = jnp.ones((n, n, bins))
    expected = merge_distogram(full, refined, keep)
    got = uncrop_pairs(full, crop_pairs(refined, index), index)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
