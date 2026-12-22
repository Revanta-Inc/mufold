import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.proton_potts.alphabet import TOKENS
from mufold.models.proton_potts.design import PHDesignCriteria, block_descent
from mufold.models.proton_potts.potts import PlacementPin
from mufold.models.proton_potts.tests.test_parity import DATA, engine_fixture, fixture_input, fixture_model


def assert_compiled_matches_host(*args):
    host, compiled = block_descent(*args, compiled=False), block_descent(*args)
    np.testing.assert_array_equal(compiled["sequence"], host["sequence"])
    for name in ("potts_energy", "selective_energy", "objective", "stability_scale", "selectivity_scale"):
        np.testing.assert_allclose(compiled[name], host[name], atol=2e-5, rtol=2e-5)
    assert (compiled["rounds"], compiled["converged"]) == (host["rounds"], host["converged"])
    for actual, expected in zip(compiled["energy_trajectory"], host["energy_trajectory"], strict=True):
        assert actual["sequence"] == expected["sequence"]
        for name in ("potts_energy", "selective_energy", "objective"):
            np.testing.assert_allclose(actual[name], expected[name], atol=2e-5, rtol=2e-5)
    return compiled


@pytest.mark.parametrize("mode", ["block", "single_mutation"])
@pytest.mark.parametrize(("size", "temperature"), [(1, 0.1), (2, 0.1), (3, 0.1), (4, 0.1), (4, 0.0)])
def test_compiled_descent_matches_moves_scales_and_trajectory(mode, size, temperature):
    f, context, pins = engine_fixture()
    if size == 4:
        rng = np.random.default_rng(91)
        idx = (np.arange(7)[:, None] + np.arange(7)) % 7
        etab = rng.normal(0, 0.2, (7, 7, 30, 30)).astype(np.float32)
        etab[:, 0] *= np.eye(30)
        context = context._replace(etab=jnp.asarray(etab), E_idx=jnp.asarray(idx), E_mask=jnp.ones(idx.shape, bool))
    pins = (pins[0], dataclasses.replace(pins[1], dep_idxs=(25, 26)))
    criteria = PHDesignCriteria(
        block_size=size,
        zscale_mode=mode,
        temperature=temperature,
        self_weight=0.7,
        block_max_rounds=3,
        record_trajectory=True,
    )
    assert_compiled_matches_host(context, f["sequence"], pins, [1, 2, 3, 4], criteria, jax.random.key(73))


@pytest.mark.parametrize("neighbors", [[], [1]])
@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_compiled_descent_short_blocks_and_zero_selectivity(neighbors, lam):
    f, context, _ = engine_fixture()
    etab = context.etab.at[6].set(0)
    context = context._replace(etab=jnp.where((context.E_idx == 6)[..., None, None], 0, etab))
    pins = (PlacementPin(6, "GLU-P", 27, (28,), 7),)
    criteria = PHDesignCriteria(block_size=4, combined_lambda=lam, temperature=0)
    out = assert_compiled_matches_host(context, f["sequence"], pins, neighbors, criteria, jax.random.key(4))
    assert out["energy_trajectory"] == ()


def test_compiled_descent_with_one_allowed_token():
    f, context, pins = engine_fixture()
    criteria = PHDesignCriteria(temperature=0.1, forbidden_tokens=TOKENS[1:], record_trajectory=True)
    out = assert_compiled_matches_host(context, f["sequence"], pins, [1, 2, 3, 4], criteria, jax.random.key(19))
    assert out["stability_scale"] == out["selectivity_scale"] == 1.0


@pytest.mark.parametrize("name", ["randomized", "released"])
@pytest.mark.parametrize("replay", [False, True])
def test_batched_sampling_matches_serial_sampling(name, replay, fp32_reference):
    f = np.load(DATA / f"{name}.npz")
    model, inp = fixture_model(name), fixture_input(f)
    kwargs = {"decoding_order": f["order"], "replay_sequence": f["sampled"]} if replay else {}
    serial, batched = (
        model.sample(inp, jax.random.key(3), num_sequences=3, temperature=0.4, batched=b, **kwargs)
        for b in (False, True)
    )
    np.testing.assert_array_equal(batched.sequence, serial.sequence)
    np.testing.assert_array_equal(batched.decoding_order, serial.decoding_order)
    for field in ("logits", "log_probs", "probs"):
        np.testing.assert_allclose(getattr(batched, field), getattr(serial, field), atol=2e-5, rtol=2e-5)
