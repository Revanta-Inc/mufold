import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.mpnn.graph import backbone_graph
from mufold.models.mpnn.model import MPNNInput
from mufold.models.proton_potts import ProtonPottsMPNN, candidate_energies, energy, mutation_deltas
from mufold.models.proton_potts.design import PHDesignCriteria, _scales, block_descent, block_partners
from mufold.models.proton_potts.model import PottsContext
from mufold.models.proton_potts.potts import PlacementPin, selective_energy, selective_unary
from mufold.models.proton_potts.tests.fixture_params import parameter
from mufold.models.proton_potts.weights import expected_shapes, validate_weights

DATA = Path(__file__).parent / "reference_data"
CHECKPOINT = Path(__file__).resolve().parents[5] / "weights/proton_potts/proton_potts_v6.safetensors"


def fixture_input(f):
    return MPNNInput(
        *(f[k] for k in ("xyz", "atom_mask", "sequence", "residue_idx", "chain", "residue_mask", "designed"))
    )


def fixture_model(name):
    if name == "released":
        if not CHECKPOINT.exists():
            pytest.skip("Convert the pinned released checkpoint to run this additional parity check")
        return ProtonPottsMPNN.from_checkpoint(CHECKPOINT)
    params = {k: parameter(k, shape) for k, shape in expected_shapes().items()}
    return ProtonPottsMPNN({k: jnp.asarray(v) for k, v in params.items()})


@pytest.mark.parity
@pytest.mark.parametrize("name", ["randomized", "released"])
def test_full_network_and_forced_autoregressive_replay(name, fp32_reference):
    f = np.load(DATA / f"{name}.npz")
    model = fixture_model(name)
    digest = hashlib.sha256(b"".join(np.asarray(v).tobytes() for _, v in sorted(model.params.items()))).hexdigest()
    assert digest == str(f["weight_sha256"])
    assert len(model.params) == 120
    validate_weights(model.params)
    inp = fixture_input(f)
    xyz, mask, residue_mask, residue_idx, chain = (
        jnp.asarray(f[k])[None] for k in ("xyz", "atom_mask", "residue_mask", "residue_idx", "chain")
    )
    graph, idx = backbone_graph(xyz, mask, residue_mask, residue_idx, chain, model.params)
    np.testing.assert_array_equal(idx[0], f["E_idx"])
    np.testing.assert_allclose(graph[0], f["E"], atol=2e-5, rtol=2e-5)
    context = model.encode(inp)
    for k in ("h_V", "h_E", "etab"):
        np.testing.assert_allclose(getattr(context, k), f[k], atol=3e-5, rtol=2e-5)
        assert np.max(np.abs(f[k])) > 0.1
    np.testing.assert_array_equal(context.E_mask, f["E_mask"])
    np.testing.assert_allclose(energy(context, f["sequence"]), f["energy"][0], atol=5e-5, rtol=2e-5)
    np.testing.assert_allclose(candidate_energies(context, f["sequence"]), f["candidates"], atol=5e-5, rtol=2e-5)
    np.testing.assert_allclose(model.logits(context, f["sequence"]), f["conditional_logits"], atol=2e-5, rtol=2e-5)
    sampled = model.sample(
        inp, jax.random.key(0), temperature=0.4, decoding_order=f["order"], replay_sequence=f["sampled"]
    )
    np.testing.assert_array_equal(sampled.sequence[0], f["sampled"])
    np.testing.assert_allclose(sampled.logits[0], f["logits"], atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(sampled.log_probs[0], f["log_probs"], atol=5e-5, rtol=2e-5)


def engine_fixture():
    f = np.load(DATA / "engine.npz")
    idx = jnp.asarray(f["E_idx"])
    context = PottsContext(
        jnp.asarray(f["etab"]), idx, jnp.ones_like(idx, bool), jnp.zeros((7, 128)), jnp.zeros((7, 3, 128))
    )
    pins = (PlacementPin(0, "HIS-P", 21, (22,), 1), PlacementPin(5, "ASP-P", 24, (25,), 6))
    return f, context, pins


@pytest.mark.parity
@pytest.mark.parametrize("mode", ["block", "single_mutation"])
@pytest.mark.parametrize("size", [1, 2, 3])
def test_upstream_block_descent_on_nonreciprocal_graph(mode, size):
    f, ctx, pins = engine_fixture()
    s = jnp.asarray(f["sequence"])
    np.testing.assert_allclose(candidate_energies(ctx, s), f["candidates"], atol=1e-6)
    np.testing.assert_allclose(energy(ctx, s), f["energy"], atol=1e-6)
    np.testing.assert_allclose(mutation_deltas(ctx, s), f["deltas"], atol=1e-6)
    np.testing.assert_allclose(selective_energy(ctx, s, pins), f["selective"], atol=1e-6)
    if mode == "block":
        blocks = [block_partners(f["E_idx"], p, {1, 2, 3, 4}, size) for p in (1, 2, 3, 4)]
        scales = _scales(ctx, s, blocks, selective_unary(ctx, pins), f["valid"], mode)
        np.testing.assert_allclose(scales, f[f"scales_{size}"], atol=1e-6)
    else:
        blocks = [(p,) for p in (1, 2, 3, 4)]
        scales = _scales(ctx, s, blocks, selective_unary(ctx, pins), f["valid"], mode)
        np.testing.assert_allclose(scales, f["single_scales"], atol=1e-6)
    result = block_descent(
        ctx,
        s,
        pins,
        [1, 2, 3, 4],
        PHDesignCriteria(
            block_size=size,
            zscale_mode=mode,
            temperature=0,
            record_trajectory=True,
        ),
        jax.random.key(7),
    )
    np.testing.assert_array_equal(result["sequence"], f[f"result_{mode}_{size}"])
    assert result["converged"]
    values = [x["objective"] for x in result["energy_trajectory"]]
    assert np.all(np.diff(values) <= 2e-5)
