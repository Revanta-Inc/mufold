import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmfold2.model.msa import (
    ExperimentalMSAEncoder,
    MSAEncoder,
    MSAEncoderBlock,
    MSAPairWeightedAveraging,
    OuterProductMean,
    draw_msa_row_indices,
    prepare_msa_inputs,
)
from mufold.nn.scan import Stacked
from mufold.tests._fixtures import highest_precision as highest_precision

KEY = jax.random.key(0)
L, M = 10, 7
C_MSA, D_HIDDEN, C_PAIR, HEADS, HEAD_WIDTH, D_INPUTS, N_LAYERS = 16, 8, 32, 4, 8, 24, 4


def _randomize(module, seed: int):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.25, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        module,
    )


def opm(before_proj: bool) -> OuterProductMean:
    return OuterProductMean(C_MSA, D_HIDDEN, C_PAIR, divide_outer_before_proj=before_proj, key=KEY)


def averaging() -> MSAPairWeightedAveraging:
    return MSAPairWeightedAveraging(C_MSA, C_PAIR, HEADS, HEAD_WIDTH, key=KEY)


def release_encoder() -> MSAEncoder:
    return MSAEncoder(C_MSA, C_PAIR, D_INPUTS, D_HIDDEN, N_LAYERS, HEADS, HEAD_WIDTH, key=KEY)


def experimental_encoder() -> ExperimentalMSAEncoder:
    return ExperimentalMSAEncoder(C_MSA, C_PAIR, D_INPUTS, D_HIDDEN, N_LAYERS, HEADS, HEAD_WIDTH, key=KEY)


ENCODERS = {"msa_encoder": release_encoder, "experimental_msa_encoder": experimental_encoder}


def _opm_inputs(seed: int = 0) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    m = jnp.asarray(rng.normal(size=(L, M, C_MSA)), jnp.float32)
    mask = jnp.ones((L, M), jnp.float32).at[8:, :].set(0.0).at[:, -1].set(0.0)
    return m, mask


def _encoder_args(seed: int = 1):
    rng = np.random.default_rng(seed)
    x_pair = jnp.asarray(rng.normal(size=(L, L, C_PAIR)), jnp.float32)
    x_inputs = jnp.asarray(rng.normal(size=(L, D_INPUTS)), jnp.float32)
    msa = jnp.asarray(rng.integers(0, 33, size=(L, M)), jnp.int32)
    msa_mask = jnp.ones((L, M), jnp.float32).at[8:, :].set(0.0)
    msa_oh = jax.nn.one_hot(msa, 33) * msa_mask[..., None]
    has_del = jnp.asarray(rng.integers(0, 2, size=(L, M)), jnp.float32) * msa_mask
    del_val = jnp.asarray(rng.random(size=(L, M)), jnp.float32) * msa_mask
    return (x_pair, x_inputs, msa_oh, has_del, del_val, msa_mask)


def n_valid(mask):
    mask = np.asarray(mask)
    return np.maximum(mask @ mask.T, 1.0)[..., None]


def test_release_opm_divides_the_projection_bias_too():
    m, mask = _opm_inputs(seed=2)
    release = _randomize(opm(False), seed=3)
    experimental = _randomize(opm(True), seed=3)
    out_release = np.asarray(release(m, mask))
    out_experimental = np.asarray(experimental(m, mask))
    bias = np.asarray(release.Wout.bias)
    gap = out_release - out_experimental
    np.testing.assert_allclose(gap, bias * (1.0 / n_valid(mask) - 1.0), atol=1e-5)
    assert np.abs(gap).max() > 1e-2


def test_opm_clamps_n_valid_so_padded_pairs_receive_the_bias():
    m, mask = _opm_inputs(seed=4)
    for before_proj in (False, True):
        module = _randomize(opm(before_proj), seed=5)
        out = np.asarray(module(m, mask))
        bias = np.asarray(module.Wout.bias)
        np.testing.assert_allclose(out[8:, :], np.broadcast_to(bias, out[8:, :].shape), atol=1e-6)
        np.testing.assert_allclose(out[:, 9], np.broadcast_to(bias, out[:, 9].shape), atol=1e-6)
        assert np.abs(bias).max() > 1e-2


def test_pair_averaging_masks_with_minus_1e5_and_padded_queries_attend_uniformly():
    rng = np.random.default_rng(6)
    pair = jnp.asarray(rng.normal(size=(L, L, C_PAIR)), jnp.float32)
    mask = jnp.ones((L, L), jnp.float32).at[8:, :].set(0.0).at[:, 8:].set(0.0)
    attn = np.asarray(_randomize(averaging(), seed=7).attention_weights(pair, mask))
    np.testing.assert_allclose(attn.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(attn[8:], 1.0 / L, atol=1e-6)
    assert attn[:8, 8:].max() == 0.0
    assert attn[:8, :8].min() > 0.0


def zeroed(module):
    return jax.tree.map(lambda x: jnp.zeros_like(x) if eqx.is_inexact_array(x) else x, module)


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_encoders_return_the_pair_that_already_contains_their_input(name):
    args = _encoder_args(seed=8)
    out = zeroed(ENCODERS[name]())(*args, kernel="xla")
    np.testing.assert_array_equal(np.asarray(out), np.asarray(args[0]))


def test_experimental_encoder_output_is_zero_with_no_non_query_rows():
    args = _encoder_args(seed=9)
    encoder = _randomize(experimental_encoder(), seed=10)
    out = encoder(*args, kernel="xla")
    assert float(jnp.abs(out).max()) > 1e-2
    one_row = (*args[:2], *(a[:, :1] for a in args[2:]))
    assert float(jnp.abs(encoder(*one_row, kernel="xla")).max()) == 0.0
    query_only = args[5].at[:, 1:].set(0.0)
    masked_args = (*args[:2], args[2] * query_only[..., None], *args[3:5], query_only)
    assert float(jnp.abs(encoder(*masked_args, kernel="xla")).max()) == 0.0


def test_prestacked_encoders_match_the_list_forms():
    args = _encoder_args(seed=11)
    for i, build in enumerate(ENCODERS.values()):
        encoder = _randomize(build(), seed=12 + i)
        stacked = encoder.prestacked()
        assert stacked is not encoder
        want = encoder(*args, kernel="xla")
        got = stacked(*args, kernel="xla")
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=0, rtol=0)
        assert jnp.abs(got).max() > 0


def test_release_prestacking_keeps_the_final_block_apart():
    stacked = release_encoder().prestacked()
    assert len(stacked.blocks) == 2
    assert isinstance(stacked.blocks[0], Stacked)
    assert len(stacked.blocks[0]) == N_LAYERS - 1
    assert isinstance(stacked.blocks[1], MSAEncoderBlock)
    assert stacked.blocks[1].is_final_block
    assert stacked.prestacked() is stacked


@pytest.mark.parametrize("before_proj", [False, True])
def test_chunked_outer_product_mean_matches_unchunked(before_proj):
    m, mask = _opm_inputs(seed=14)
    module = _randomize(opm(before_proj), seed=15)
    want = module(m, mask)
    for chunk_size in (3, 4, 10, 64):
        got = module(m, mask, chunk_size=chunk_size)
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_encoders_pass_the_chunk_size_down_to_the_outer_product_mean(name):
    args = _encoder_args(seed=16)
    encoder = _randomize(ENCODERS[name](), seed=17)
    want = encoder(*args, kernel="xla")
    got = encoder(*args, kernel="xla", chunk_size=4)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=1e-5)

    def program(**kwargs):
        return str(jax.make_jaxpr(lambda: encoder(*args, kernel="xla", **kwargs))())

    assert program(chunk_size=4) != program()


def test_row_index_draw_semantics():
    depth, max_depth = 50, 10
    draw = jax.jit(draw_msa_row_indices, static_argnums=(1, 2))
    indices = np.asarray(draw(jax.random.key(0), depth, max_depth))
    assert indices.shape == (max_depth,)
    assert indices[0] == 0
    assert (np.diff(indices) > 0).all()
    assert indices.max() < depth
    assert not np.array_equal(indices, np.asarray(draw(jax.random.key(1), depth, max_depth)))
    keys = jax.random.split(jax.random.key(2), 4000)
    batch = np.asarray(jax.vmap(lambda k: draw_msa_row_indices(k, depth, max_depth))(keys))
    assert (batch[:, 0] == 0).all()
    assert (np.diff(batch, axis=1) > 0).all()
    counts = np.bincount(batch[:, 1:].ravel(), minlength=depth)[1:]
    p = (max_depth - 1) / (depth - 1)
    sd = np.sqrt(len(keys) * p * (1 - p))
    assert np.abs(counts - len(keys) * p).max() < 5 * sd


def test_row_index_draw_is_the_identity_when_there_is_nothing_to_drop():
    for depth, max_depth in ((7, None), (7, 7), (7, 100), (1, 1), (1, None)):
        np.testing.assert_array_equal(np.asarray(draw_msa_row_indices(KEY, depth, max_depth)), np.arange(depth))
    np.testing.assert_array_equal(np.asarray(draw_msa_row_indices(KEY, 30, 1)), [0])


def test_row_index_draw_with_valid_rows_never_samples_padding_ahead_of_real_rows():
    valid_many = jnp.arange(64) < 20
    keys = jax.random.split(jax.random.key(7), 200)
    batch = np.asarray(jax.vmap(lambda k: draw_msa_row_indices(k, 64, 8, valid_rows=valid_many))(keys))
    assert batch.shape == (200, 8)
    assert (batch[:, 0] == 0).all()
    assert (np.diff(batch, axis=1) > 0).all()
    assert batch.max() < 20

    valid_few = jnp.arange(64) < 5
    batch_few = np.asarray(jax.vmap(lambda k: draw_msa_row_indices(k, 64, 8, valid_rows=valid_few))(keys[:20]))
    for row in batch_few:
        assert set(range(5)).issubset(set(row.tolist()))


def test_prepare_msa_inputs_fallbacks_and_one_hot_input():
    rng = np.random.default_rng(18)
    msa = jnp.asarray(rng.integers(0, 33, size=(M, L)), jnp.int32)
    tok_mask = jnp.ones((L,), jnp.bool_).at[8:].set(False)
    msa_mask = jnp.ones((M, L), jnp.bool_).at[:, 8:].set(False)
    has_del = jnp.asarray(rng.integers(0, 2, size=(M, L)), jnp.float32)
    del_val = jnp.asarray(rng.random(size=(M, L)), jnp.float32)
    full = prepare_msa_inputs(msa, msa_mask, has_del, del_val, tok_mask)
    one_hot = jax.nn.one_hot(msa, 33)
    again = prepare_msa_inputs(one_hot, msa_mask, has_del, del_val, tok_mask)
    for a, b in zip(full, again, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    bare = prepare_msa_inputs(msa, None, None, None, tok_mask)
    np.testing.assert_array_equal(np.asarray(bare.msa_attention_mask), np.asarray(tok_mask)[:, None] * np.ones((1, M)))
    assert float(jnp.abs(bare.has_deletion).max()) == 0.0
    assert float(jnp.abs(bare.deletion_value).max()) == 0.0
    np.testing.assert_array_equal(np.asarray(bare.msa_oh.sum(-1)), np.asarray(bare.msa_attention_mask))
