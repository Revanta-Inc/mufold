from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.boltz2.config import Dims, EmbedderConfig
from mufold.models.boltz2.model.encoders import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
    AtomEncoder,
    InputEmbedder,
    atom_index,
)
from mufold.models.boltz2.model.transformers import AtomTransformer, diffusion_transformer
from mufold.models.boltz2.tests import _fixtures as fx_
from mufold.nn.atoms import indexing_matrix, single_to_keys
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "diffusion"
TOL: dict[str, Any] = {"atol": 2e-5, "rtol": 1e-5}
KEY = jax.random.key(0)

ATOM_S, ATOM_Z, TOKEN_S, TOKEN_Z = 16, 4, 16, 8
W, H = 8, 32
ENC_DEPTH, ENC_HEADS, TOK_DEPTH, TOK_HEADS, DEC_DEPTH, DEC_HEADS = 2, 2, 2, 4, 2, 2
FEATURE_DIM = 388
DIMS = Dims(
    atom_s=ATOM_S,
    atom_z=ATOM_Z,
    token_s=TOKEN_S,
    token_z=TOKEN_Z,
    atom_feature_dim=FEATURE_DIM,
    atoms_per_window_queries=W,
    atoms_per_window_keys=H,
)


load = fx_.load


def feats_of(fx: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    return {k.removeprefix("in.feats."): jnp.asarray(v) for k, v in fx.items() if "feats." in k}


def run_atom_encoder(fx, inp):
    module = AtomEncoder(ATOM_S, ATOM_Z, TOKEN_S, TOKEN_Z, W, H, FEATURE_DIM, False, key=KEY)
    return eqx.filter_jit(load(module, fx))(feats_of(fx))._asdict()


def run_atom_encoder_structure(fx, inp):
    module = AtomEncoder(ATOM_S, ATOM_Z, TOKEN_S, TOKEN_Z, W, H, FEATURE_DIM, True, key=KEY)
    return eqx.filter_jit(load(module, fx))(feats_of(fx), inp["s_trunk"], inp["z"])._asdict()


def run_atom_transformer(fx, inp):
    module = AtomTransformer(W, H, dim=ATOM_S, dim_single_cond=ATOM_S, depth=ENC_DEPTH, heads=ENC_HEADS, key=KEY)
    module = load(module, fx)
    return eqx.filter_jit(module)(inp["q"], inp["c"], module.pair_biases(inp["bias"]), inp["mask"])


def run_diffusion_transformer(fx, inp):
    module = diffusion_transformer(TOK_DEPTH, TOK_HEADS, 2 * TOKEN_S, 2 * TOKEN_S, key=KEY)
    module = load(module, fx)
    return eqx.filter_jit(module)(inp["a"], inp["s"], module.pair_biases(inp["bias"]), inp["mask"])


def run_atom_attention_encoder(fx, inp):
    module = AtomAttentionEncoder(ATOM_S, TOKEN_S, W, H, ENC_DEPTH, ENC_HEADS, False, key=KEY)
    module = load(module, fx)
    biases = module.atom_encoder.pair_biases(inp["atom_enc_bias"])
    a, q = eqx.filter_jit(module)(atom_index(feats_of(fx)), inp["q"], inp["c"], biases)
    return {"a": a, "q": q}


def run_atom_attention_encoder_structure(fx, inp):
    module = AtomAttentionEncoder(ATOM_S, TOKEN_S, W, H, ENC_DEPTH, ENC_HEADS, True, key=KEY)
    module = load(module, fx)
    biases = module.atom_encoder.pair_biases(inp["atom_enc_bias"])
    a, q = eqx.filter_jit(module)(atom_index(feats_of(fx)), inp["q"], inp["c"], biases, inp["r"])
    return {"a": a, "q": q}


def run_atom_attention_decoder(fx, inp):
    module = AtomAttentionDecoder(ATOM_S, TOKEN_S, W, H, DEC_DEPTH, DEC_HEADS, key=KEY)
    module = load(module, fx)
    biases = module.atom_decoder.pair_biases(inp["atom_dec_bias"])
    return eqx.filter_jit(module)(atom_index(feats_of(fx)), inp["a"], inp["q"], inp["c"], biases)


def run_input_embedder(fx, inp):
    cfg = EmbedderConfig(atom_encoder_depth=ENC_DEPTH, atom_encoder_heads=ENC_HEADS)
    module = load(InputEmbedder(DIMS, cfg, key=KEY), fx)
    feats = feats_of(fx)
    forward = eqx.filter_jit(module)
    return {"s": forward(feats), "s_affinity": forward(feats, affinity=True)}


RUNNERS = {
    "atom_encoder": run_atom_encoder,
    "atom_encoder_structure": run_atom_encoder_structure,
    "atom_transformer": run_atom_transformer,
    "diffusion_transformer": run_diffusion_transformer,
    "atom_attention_encoder": run_atom_attention_encoder,
    "atom_attention_encoder_structure": run_atom_attention_encoder_structure,
    "atom_attention_decoder": run_atom_attention_decoder,
    "input_embedder": run_input_embedder,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_module_parity(name: str) -> None:
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx))
    worst = fx_.compare(out, fx, **TOL)
    print(f"{name}: worst |d| = {worst:.2e}")


def test_atom_bias_is_shared_across_samples() -> None:
    fx = fx_.load_fixture(AREA, "atom_transformer")
    inp = fx_.inputs(fx)
    module = AtomTransformer(W, H, dim=ATOM_S, dim_single_cond=ATOM_S, depth=ENC_DEPTH, heads=ENC_HEADS, key=KEY)
    module = load(module, fx)
    biases = module.pair_biases(inp["bias"])
    both = module(inp["q"], inp["c"], biases, inp["mask"])
    for i in range(inp["q"].shape[0]):
        one = module(inp["q"][i : i + 1], inp["c"], biases, inp["mask"])
        np.testing.assert_allclose(np.asarray(one[0]), np.asarray(both[i]), atol=2e-5, rtol=1e-5)


def test_atom_transformer_hoisted_conditions_match() -> None:
    fx = fx_.load_fixture(AREA, "atom_transformer")
    inp = fx_.inputs(fx)
    module = AtomTransformer(W, H, dim=ATOM_S, dim_single_cond=ATOM_S, depth=ENC_DEPTH, heads=ENC_HEADS, key=KEY)
    module = load(module, fx)
    biases = module.pair_biases(inp["bias"])
    plain = module(inp["q"], inp["c"], biases, inp["mask"])
    hoisted = module(inp["q"], None, biases, inp["mask"], module.conditions(inp["c"]))
    np.testing.assert_allclose(np.asarray(hoisted), np.asarray(plain), atol=1e-6, rtol=1e-6)


def test_single_to_keys_gather_matches_indexing_matrix() -> None:
    x = jax.random.normal(KEY, (2, 48, 5))
    k = 48 // W
    m = jnp.asarray(indexing_matrix(k, W, H))
    ref = jnp.einsum("bjid,jk->bkid", x.reshape(2, 2 * k, W // 2, 5), m).reshape(2, k, H, 5)
    np.testing.assert_array_equal(np.asarray(single_to_keys(x, None, W, H)), np.asarray(ref))


def test_atom_index_accepts_token_indices() -> None:
    feats = feats_of(fx_.load_fixture(AREA, "atom_encoder"))
    one_hot = atom_index(feats)
    idx = atom_index(feats | {"atom_to_token": jnp.argmax(feats["atom_to_token"], -1)})
    np.testing.assert_array_equal(np.asarray(one_hot.atom_to_token), np.asarray(idx.atom_to_token))
    np.testing.assert_array_equal(np.asarray(one_hot.atom_in_token), np.asarray(idx.atom_in_token))
