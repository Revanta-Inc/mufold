import json

import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.mpnn.layers import dec_layer, dense, enc_layer, positional_encoding
from mufold.models.mpnn.tests._fixtures import load_fixture
from mufold.models.mpnn.tests.fixture_params import checksum, noise


@pytest.mark.parametrize(
    "name",
    [
        "position_wise_feed_forward",
        "positional_encoding",
        "enc_layer",
        "dec_layer_4h",
        "dec_layer_3h",
        "dec_layer_2h",
    ],
)
def test_foundry_module(name):
    f = load_fixture("modules", name)
    spec = json.loads(str(f["param_spec"]))
    values = {k: v for k, v in f.items() if k.startswith(("input:", "output:"))}
    params = {}
    for key, entry in spec.items():
        arr = noise(key, tuple(entry["shape"]), seed=7)
        assert checksum(arr) == entry["checksum"]
        params[key] = jnp.asarray(arr)

    def get(key: str) -> jnp.ndarray:
        return jnp.asarray(values[f"input:{key}"])

    if name == "position_wise_feed_forward":
        result = dense(get("h_V"), params, "")
        expected = values["output:"]
    elif name == "positional_encoding":
        result = positional_encoding(
            get("positional_offset"),
            get("same_chain_mask"),
            {
                f"graph_featurization_module.positional_embedding.{k}": v
                for k, v in params.items()
                if k in ("embed_positional_features.weight", "embed_positional_features.bias")
            },
        )
        expected = values["output:"]
    elif name == "enc_layer":
        result = enc_layer(
            get("h_V")[None],
            get("h_E")[None],
            get("E_idx")[None],
            params,
            "",
            get("mask_V")[None],
            get("mask_E")[None],
        )
        for arr, key in zip(result, ("output:h_V", "output:h_E"), strict=True):
            np.testing.assert_allclose(np.asarray(arr[0]), values[key], atol=2e-5, rtol=2e-5)
        return
    else:
        result = dec_layer(get("h_V")[None], get("h_E")[None], params, "", get("mask_V")[None], get("mask_E")[None])[0]
        expected = values["output:"]
    np.testing.assert_allclose(np.asarray(result), expected, atol=2e-5, rtol=2e-5)
