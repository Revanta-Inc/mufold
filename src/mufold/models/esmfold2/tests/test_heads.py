import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.esmfold2.model.heads import (
    ConfidenceHead,
    ExperimentalConfidenceHead,
    intra_token_index,
)
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "heads"
TOL: dict[str, Any] = {"atol": 1e-3, "rtol": 1e-5}
KEY = jax.random.key(0)
D_INPUTS, D_SINGLE, D_PAIR = 20, 24, 32


# Unused single-track layers are omitted from converted weights.
UNREAD = re.compile(r"^(confidence_head\.)?(s_norm|s_inputs_to_single|s_input_to_s)\.")


def load(module, fx):
    return load_weights(module, fx_.weights(fx), ignore=lambda key: bool(UNREAD.match(key)))


def small_release() -> ConfidenceHead:
    return ConfidenceHead(
        D_INPUTS, D_SINGLE, D_PAIR, n_layers=2, distogram_bins=39, min_dist=3.25, max_dist=50.75, key=KEY
    )


def small_experimental() -> ExperimentalConfidenceHead:
    return ExperimentalConfidenceHead(D_INPUTS, D_SINGLE, D_PAIR, n_layers=2, distogram_bins=128, key=KEY)


def head_call(head, inp, **kwargs):
    slots = intra_token_index(np.asarray(inp["atom_to_token"]))

    def one(x_pred):
        return head(
            inp["s_inputs"],
            inp["z"],
            x_pred,
            inp["distogram_atom_idx"],
            inp["token_attention_mask"],
            inp["atom_to_token"],
            slots,
            inp["relative_position_encoding"],
            inp["token_bonds_encoding"],
            kernel="xla",
            **kwargs,
        )

    return jax.vmap(one)(inp["x_pred"]) if inp["x_pred"].ndim == 3 else one(inp["x_pred"])


def run_intra_token_index(fx, inp):
    return intra_token_index(np.asarray(inp["atom_to_token"]))


def run_confidence_head_release(fx, inp):
    return head_call(load(small_release(), fx), inp)


run_confidence_head_release_samples = run_confidence_head_release


def run_confidence_head_experimental(fx, inp):
    return head_call(load(small_experimental(), fx), inp)


RUNNERS = {name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")}

pytestmark = fx_.needs(AREA)


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_matches_torch_reference(name):
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx))
    worst = fx_.compare(out, fx, **TOL)
    print(f"{name}: worst abs deviation {worst:.2e}")


def test_pair_carries_the_trunk_input_twice():
    fx = fx_.load_fixture(AREA, "confidence_head_release")
    inp = fx_.inputs(fx)
    head = load(small_release(), fx)
    out = head_call(head, inp)

    pair = head.initial_pair(inp["s_inputs"], inp["z"], inp["relative_position_encoding"], inp["token_bonds_encoding"])
    pair = pair + head.distance_embedding(inp["x_pred"], inp["distogram_atom_idx"])
    mask = inp["token_attention_mask"].astype(jnp.float32)
    trunk_out = head.folding_trunk(pair, mask[:, None] * mask[None, :], kernel="xla")

    def pae(p):
        return head.pae_head(head.pae_ln(p))

    np.testing.assert_allclose(np.asarray(out["pae_logits"]), np.asarray(pae(pair + trunk_out)), **TOL)
    assert float(jnp.abs(out["pae_logits"] - pae(trunk_out)).max()) > 0.1


def test_bfloat16_trunk_follows_the_float32_result_closely():
    fx = fx_.load_fixture(AREA, "confidence_head_release")
    inp = fx_.inputs(fx)
    head = load(small_release(), fx)
    full = head_call(head, inp)
    half = head_call(head, inp, trunk_dtype=jnp.bfloat16)
    assert half["pae_logits"].dtype == jnp.float32
    deviation = float(jnp.abs(half["pae"] - full["pae"]).max())
    print(f"bf16 trunk: worst PAE deviation {deviation:.3f} A")
    assert 0 < deviation < 0.5


def test_chunked_initial_pair_and_distance_embedding_match_unchunked():
    fx = fx_.load_fixture(AREA, "confidence_head_release")
    inp = fx_.inputs(fx)
    head = load(small_release(), fx)
    full = head.initial_pair(
        inp["s_inputs"], inp["z"], inp["relative_position_encoding"], inp["token_bonds_encoding"], row_chunk=64
    )
    chunked = head.initial_pair(
        inp["s_inputs"], inp["z"], inp["relative_position_encoding"], inp["token_bonds_encoding"], row_chunk=3
    )
    np.testing.assert_allclose(np.asarray(chunked), np.asarray(full), rtol=1e-6, atol=1e-6)
    full_d = head._add_distance_embedding(full, inp["x_pred"], inp["distogram_atom_idx"], row_chunk=64)
    chunked_d = head._add_distance_embedding(full, inp["x_pred"], inp["distogram_atom_idx"], row_chunk=3)
    np.testing.assert_allclose(np.asarray(chunked_d), np.asarray(full_d), rtol=1e-6, atol=1e-6)
