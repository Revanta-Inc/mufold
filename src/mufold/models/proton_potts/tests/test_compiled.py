import dataclasses

import jax
import numpy as np
import pytest

from mufold.models.proton_potts.design import PHDesignCriteria, block_descent
from mufold.models.proton_potts.potts import PlacementPin
from mufold.models.proton_potts.tests.test_parity import DATA, engine_fixture, fixture_input, fixture_model


@pytest.mark.parametrize("mode", ["block", "single_mutation"])
@pytest.mark.parametrize("size", [1, 2, 3, 4])
@pytest.mark.parametrize("temperature", [0.0, 0.1])
def test_compiled_descent_matches_moves_scales_and_trajectory(mode, size, temperature):
    f, context, pins = engine_fixture()
    if size == 4:
        rng = np.random.default_rng(91)
        idx = (np.arange(7)[:, None] + np.arange(7)) % 7
        etab = rng.normal(0, 0.2, (7, 7, 30, 30)).astype(np.float32)
        etab[:, 0] *= np.eye(30)
        context = context._replace(
            etab=jax.numpy.asarray(etab), E_idx=jax.numpy.asarray(idx), E_mask=jax.numpy.ones(idx.shape, bool)
        )
    pins = (pins[0], dataclasses.replace(pins[1], dep_idxs=(25, 26)))
    criteria = PHDesignCriteria(
        block_size=size,
        zscale_mode=mode,
        temperature=temperature,
        self_weight=0.7,
        block_max_rounds=3,
        record_trajectory=True,
    )
    args = (context, f["sequence"], pins, [1, 2, 3, 4], criteria, jax.random.key(73))
    host = block_descent(*args, compiled=False)
    compiled = block_descent(*args)
    np.testing.assert_array_equal(compiled["sequence"], host["sequence"])
    for name in ("potts_energy", "selective_energy", "objective", "stability_scale", "selectivity_scale"):
        np.testing.assert_allclose(compiled[name], host[name], atol=2e-5, rtol=2e-5)
    assert compiled["rounds"] == host["rounds"]
    assert compiled["converged"] == host["converged"]
    assert len(compiled["energy_trajectory"]) == len(host["energy_trajectory"])
    for actual, expected in zip(compiled["energy_trajectory"], host["energy_trajectory"], strict=True):
        assert actual["sequence"] == expected["sequence"]
        for name in ("potts_energy", "selective_energy", "objective"):
            np.testing.assert_allclose(actual[name], expected[name], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("neighbors", [[], [1]])
@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_compiled_descent_short_blocks_and_zero_selectivity(neighbors, lam):
    f, context, _ = engine_fixture()
    pins = (PlacementPin(6, "GLU-P", 27, (28,), 7),)
    etab = context.etab.at[6].set(0)
    etab = jax.numpy.where((context.E_idx == 6)[..., None, None], 0, etab)
    context = context._replace(etab=etab)
    criteria = PHDesignCriteria(block_size=4, combined_lambda=lam, temperature=0, record_trajectory=False)
    args = (context, f["sequence"], pins, neighbors, criteria, jax.random.key(4))
    host = block_descent(*args, compiled=False)
    compiled = block_descent(*args)
    np.testing.assert_array_equal(compiled["sequence"], host["sequence"])
    assert compiled["rounds"] == host["rounds"]
    assert compiled["converged"] == host["converged"]
    assert compiled["energy_trajectory"] == ()
    np.testing.assert_allclose(compiled["objective"], host["objective"], atol=1e-5, rtol=2e-5)


def test_compiled_descent_with_one_allowed_token():
    from mufold.models.proton_potts.alphabet import TOKENS

    f, context, pins = engine_fixture()
    criteria = PHDesignCriteria(
        temperature=0.1,
        block_size=3,
        forbidden_tokens=TOKENS[1:],
        record_trajectory=True,
    )
    args = (context, f["sequence"], pins, [1, 2, 3, 4], criteria, jax.random.key(19))
    host = block_descent(*args, compiled=False)
    compiled = block_descent(*args)
    np.testing.assert_array_equal(compiled["sequence"], host["sequence"])
    assert compiled["stability_scale"] == host["stability_scale"] == 1.0
    assert compiled["selectivity_scale"] == host["selectivity_scale"] == 1.0
    assert compiled["rounds"] == host["rounds"]


@pytest.mark.parametrize("name", ["randomized", "released"])
@pytest.mark.parametrize("replay", [False, True])
def test_batched_sampling_preserves_keys_fixed_rows_and_logits(name, replay):
    f = np.load(DATA / f"{name}.npz")
    model = fixture_model(name)
    inp = fixture_input(f)
    kwargs = {"decoding_order": f["order"], "replay_sequence": f["sampled"]} if replay else {}
    host = model.sample(inp, jax.random.key(3), num_sequences=3, temperature=0.4, batched=False, **kwargs)
    compiled = model.sample(inp, jax.random.key(3), num_sequences=3, temperature=0.4, **kwargs)
    np.testing.assert_array_equal(compiled.sequence, host.sequence)
    np.testing.assert_array_equal(compiled.decoding_order, host.decoding_order)
    for field in ("logits", "log_probs", "probs"):
        np.testing.assert_allclose(getattr(compiled, field), getattr(host, field), atol=2e-5, rtol=2e-5)
