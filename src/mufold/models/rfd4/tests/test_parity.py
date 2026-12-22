import hashlib
import json
import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights, tree_keys
from mufold.models.rfd4.config import NetworkConfig
from mufold.models.rfd4.model import DecoderTransformer, EncoderTransformer, LocalLatentsTransformer, load_model

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name):
    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"no {name} fixture: capture it with scripts/rfd4")
    with np.load(path) as f:
        return dict(f)


def inputs(data):
    batch: dict[str, object] = {}
    for name, value in data.items():
        if name.startswith("input."):
            parts = name.removeprefix("input.").split(".")
            if len(parts) == 2:
                if parts[0] not in batch:
                    batch[parts[0]] = {}
                child = batch[parts[0]]
                assert isinstance(child, dict)
                child[parts[1]] = jnp.asarray(value)
            else:
                batch[parts[0]] = jnp.asarray(value)
    return batch


def model_from_fixture(name, cls):
    data = fixture(name)
    cfg = NetworkConfig.from_dict(json.loads(str(data["config"])))
    shape = eqx.filter_eval_shape(cls, cfg, key=jax.random.key(0))
    weights = {}
    digest = hashlib.sha256()
    for name, slot in sorted(tree_keys(shape)):
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        value = np.random.default_rng(seed).normal(0, 0.09, slot.shape).astype(np.float32)
        if value.ndim == 1 and name.endswith("weight"):
            value += 1
        weights[name] = value
        digest.update(name.encode())
        digest.update(value.tobytes())
    assert digest.hexdigest() == str(data["weights_sha256"])
    return load_weights(shape, weights), inputs(data), data


def compare_outputs(actual, data):
    for key, expected in data.items():
        if not key.startswith("output."):
            continue
        path = key.removeprefix("output.").split(".")
        value = actual
        for name in path:
            value = value[name]
        if expected.dtype == np.bool_ or np.issubdtype(expected.dtype, np.integer):
            np.testing.assert_array_equal(value, expected, err_msg=key)
        else:
            np.testing.assert_allclose(value, expected, atol=2e-5, rtol=2e-5, err_msg=key)


@pytest.mark.parity
@pytest.mark.parametrize("name", ["flow_rmsnorm_torch_fused", "flow_layer_norm"])
def test_flow_network_with_recycling_matches_reference(name, on_cpu):
    model, batch, data = model_from_fixture(name, LocalLatentsTransformer)
    actual = eqx.filter_jit(lambda m, b: m(b, recycling_steps=2))(model, batch)
    compare_outputs(actual, data)


@pytest.mark.parity
def test_decoder_sequence_coordinates_presence_and_masks_match_reference(on_cpu):
    model, batch, data = model_from_fixture("decoder", DecoderTransformer)
    compare_outputs(eqx.filter_jit(lambda m, b: m(b))(model, batch), data)


@pytest.mark.parity
def test_encoder_distribution_matches_reference(on_cpu):
    model, batch, data = model_from_fixture("encoder", EncoderTransformer)
    out = eqx.filter_jit(lambda m, b: m(b, key=jax.random.key(0)))(model, batch)
    compare_outputs(
        {k: out[k] for k in ("mean", "log_scale", "emit_mask")},
        {k: v for k, v in data.items() if k in ("output.mean", "output.log_scale", "output.emit_mask")},
    )


@pytest.mark.slow
@pytest.mark.parity
def test_released_weights_match_reference(on_cpu):
    source = os.environ.get("RFD4_TEST_CHECKPOINT")
    if source is None:
        pytest.skip("set RFD4_TEST_CHECKPOINT to the published safetensors bundle")
    model = load_model(source).result()
    flow = fixture("flow_released")
    batch = inputs(flow)
    compare_outputs(eqx.filter_jit(lambda m, b: m(b, recycling_steps=2))(model.nn, batch), flow)
    decoder = fixture("decoder_released")
    compare_outputs(eqx.filter_jit(lambda m, b: m(b))(model.autoencoder.decoder, inputs(decoder)), decoder)
