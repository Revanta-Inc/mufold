import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.esmfold2.model.msa import (
    ExperimentalMSAEncoder,
    ExperimentalMSAEncoderBlock,
    MSAEncoder,
    MSAEncoderBlock,
    MSAPairWeightedAveraging,
    OuterProductMean,
    apply_msa_column_masking,
    draw_msa_row_indices,
    prepare_msa_inputs,
    subsample_msa,
)
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.nn.precision import autocast
from mufold.nn.scan import Stacked
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "msa"
TOL = {"atol": 3e-5, "rtol": 1e-5}
KEY = jax.random.key(0)
L, M = 10, 7
C_MSA, D_HIDDEN, C_PAIR, HEADS, HEAD_WIDTH, D_INPUTS, N_LAYERS = 16, 8, 32, 4, 8, 24, 4
pytestmark = fx_.needs(AREA)


def opm(before_proj: bool) -> OuterProductMean:
    return OuterProductMean(C_MSA, D_HIDDEN, C_PAIR, divide_outer_before_proj=before_proj, key=KEY)


def averaging() -> MSAPairWeightedAveraging:
    return MSAPairWeightedAveraging(C_MSA, C_PAIR, HEADS, HEAD_WIDTH, key=KEY)


def release_encoder() -> MSAEncoder:
    return MSAEncoder(C_MSA, C_PAIR, D_INPUTS, D_HIDDEN, N_LAYERS, HEADS, HEAD_WIDTH, key=KEY)


def experimental_encoder() -> ExperimentalMSAEncoder:
    return ExperimentalMSAEncoder(C_MSA, C_PAIR, D_INPUTS, D_HIDDEN, N_LAYERS, HEADS, HEAD_WIDTH, key=KEY)


ENCODERS = {"msa_encoder": release_encoder, "experimental_msa_encoder": experimental_encoder}


def encoder_args(inp):
    return (
        inp["x_pair"],
        inp["x_inputs"],
        inp["msa_oh"],
        inp["has_deletion"],
        inp["deletion_value"],
        inp["msa_attention_mask"],
    )


def run_outer_product_mean_release(fx, inp):
    return fx_.load(opm(False), fx)(inp["m"], inp["msa_attention_mask"])


def run_outer_product_mean_experimental(fx, inp):
    return fx_.load(opm(True), fx)(inp["m"], inp["msa_attention_mask"])


def run_msa_pair_weighted_averaging(fx, inp):
    return fx_.load(averaging(), fx)(inp["msa_repr"], inp["pair_repr"], inp["pair_attention_mask"])


def run_msa_encoder_block(fx, inp):
    block = MSAEncoderBlock(C_MSA, C_PAIR, D_HIDDEN, HEADS, HEAD_WIDTH, key=KEY)
    m, pair = fx_.load(block, fx)(
        inp["m"], inp["pair"], inp["msa_attention_mask"], inp["pair_attention_mask"], kernel="xla"
    )
    return {"m": m, "pair": pair}


def run_msa_encoder_block_final(fx, inp):
    block = MSAEncoderBlock(C_MSA, C_PAIR, D_HIDDEN, HEADS, HEAD_WIDTH, is_final_block=True, key=KEY)
    m, pair = fx_.load(block, fx)(
        inp["m"], inp["pair"], inp["msa_attention_mask"], inp["pair_attention_mask"], kernel="xla"
    )
    return {"m": m, "pair": pair}


def test_fp16_msa_block_preserves_large_updates_and_projects_before_averaging():
    block = MSAEncoderBlock(C_MSA, C_PAIR, D_HIDDEN, HEADS, HEAD_WIDTH, key=KEY)
    block = eqx.tree_at(lambda b: b.msa_transition.ffn.w3.weight, block, replace_fn=lambda w: w * 1e6)
    m = jnp.broadcast_to(jax.random.normal(KEY, (3, 1, C_MSA)), (3, 32, C_MSA))
    pair = jnp.zeros((3, 3, C_PAIR))
    masks = jnp.ones(m.shape[:2]), jnp.ones((3, 3))
    # The mean fits in FP16, but projecting the sum over 32 rows exceeds its range.
    scale = 4096 / jnp.max(jnp.abs(block.outer_product_mean(m, masks[0])))
    block = eqx.tree_at(lambda b: b.outer_product_mean.Wout.weight, block, replace_fn=lambda w: w * scale)
    expected_m, expected_pair = block(m, pair, *masks)
    with autocast(jnp.float16):
        actual_m, actual_pair = block(m, pair, *masks)
    assert np.abs(expected_m).max() > np.finfo(np.float16).max
    for actual, expected in ((actual_m, expected_m), (actual_pair, expected_pair)):
        assert np.linalg.norm(actual - expected) < 0.01 * np.linalg.norm(expected)


def _run_experimental_block(fx, inp):
    block = ExperimentalMSAEncoderBlock(C_MSA, C_PAIR, D_HIDDEN, HEADS, HEAD_WIDTH, key=KEY)
    m, pair = fx_.load(block, fx)(
        inp["msa_repr"],
        inp["pair_repr"],
        inp["msa_attention_mask"],
        inp["pair_attention_mask"],
        inp["msa_track_mask"],
        kernel="xla",
    )
    return {"m": m, "pair": pair}


run_experimental_msa_encoder_block = run_experimental_msa_encoder_block_track_off = _run_experimental_block


def run_msa_encoder(fx, inp):
    return fx_.load(release_encoder(), fx)(*encoder_args(inp), kernel="xla")


def run_experimental_msa_encoder(fx, inp):
    encoder = fx_.load(experimental_encoder(), fx)
    query_only = inp["msa_attention_mask"].at[:, 1:].set(0.0)
    args = (*encoder_args(inp)[:2], inp["msa_oh"] * query_only[..., None], *encoder_args(inp)[3:5], query_only)
    return {"pair": encoder(*encoder_args(inp), kernel="xla"), "query_only": encoder(*args, kernel="xla")}


def run_column_masking(fx, inp):
    return apply_msa_column_masking(inp["msa_attention_mask"], inp["column_keep"]).astype(jnp.float32)


def run_row_subsampling(fx, inp):
    msa, mask, has_deletion, deletion_value = subsample_msa(
        inp["indices"], inp["msa"], inp["msa_attention_mask"], inp["has_deletion"], inp["deletion_value"]
    )
    return {"msa": msa, "mask": mask, "has_deletion": has_deletion, "deletion_value": deletion_value}


def run_prepare_msa_inputs(fx, inp):
    features = prepare_msa_inputs(
        inp["msa"], inp["msa_attention_mask"], inp["has_deletion"], inp["deletion_value"], inp["tok_mask"]
    )
    return features._asdict()


RUNNERS = {name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_matches_torch_reference(name):
    fx = fx_.load_fixture(AREA, name)
    out = RUNNERS[name](fx, fx_.inputs(fx))
    worst = fx_.compare(out, fx, **TOL)
    print(f"{name}: worst abs deviation {worst:.2e}")


def n_valid(mask):
    mask = np.asarray(mask)
    return np.maximum(mask @ mask.T, 1.0)[..., None]


def test_release_opm_divides_the_projection_bias_too():
    fx = fx_.load_fixture(AREA, "outer_product_mean_release")
    inp = fx_.inputs(fx)
    release = fx_.load(opm(False), fx)
    experimental = fx_.load(opm(True), fx)
    out_release = np.asarray(release(inp["m"], inp["msa_attention_mask"]))
    out_experimental = np.asarray(experimental(inp["m"], inp["msa_attention_mask"]))
    bias = np.asarray(release.Wout.bias)
    gap = out_release - out_experimental
    np.testing.assert_allclose(gap, bias * (1.0 / n_valid(inp["msa_attention_mask"]) - 1.0), atol=1e-5)
    assert np.abs(gap).max() > 1e-2


def test_opm_clamps_n_valid_so_padded_pairs_receive_the_bias():
    fx = fx_.load_fixture(AREA, "outer_product_mean_release")
    inp = fx_.inputs(fx)
    for before_proj in (False, True):
        module = fx_.load(opm(before_proj), fx)
        out = np.asarray(module(inp["m"], inp["msa_attention_mask"]))
        bias = np.asarray(module.Wout.bias)
        np.testing.assert_allclose(out[8:, :], np.broadcast_to(bias, out[8:, :].shape), atol=1e-6)
        np.testing.assert_allclose(out[:, 9], np.broadcast_to(bias, out[:, 9].shape), atol=1e-6)
        assert np.abs(bias).max() > 1e-2


def test_pair_averaging_masks_with_minus_1e5_and_padded_queries_attend_uniformly():
    fx = fx_.load_fixture(AREA, "msa_pair_weighted_averaging")
    inp = fx_.inputs(fx)
    attn = np.asarray(fx_.load(averaging(), fx).attention_weights(inp["pair_repr"], inp["pair_attention_mask"]))
    np.testing.assert_allclose(attn.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(attn[8:], 1.0 / L, atol=1e-6)
    assert attn[:8, 8:].max() == 0.0
    assert attn[:8, :8].min() > 0.0


def zeroed(module):
    return jax.tree.map(lambda x: jnp.zeros_like(x) if eqx.is_inexact_array(x) else x, module)


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_encoders_return_the_pair_that_already_contains_their_input(name):
    fx = fx_.load_fixture(AREA, name)
    inp = fx_.inputs(fx)
    encoder = zeroed(ENCODERS[name]())
    out = encoder(*encoder_args(inp), kernel="xla")
    np.testing.assert_array_equal(np.asarray(out), np.asarray(inp["x_pair"]))


def test_experimental_encoder_output_is_zero_with_no_non_query_rows():
    fx = fx_.load_fixture(AREA, "experimental_msa_encoder")
    inp = fx_.inputs(fx)
    encoder = fx_.load(experimental_encoder(), fx)
    out = encoder(*encoder_args(inp), kernel="xla")
    assert float(jnp.abs(out).max()) > 1e-2
    one_row = (*encoder_args(inp)[:2], *(a[:, :1] for a in encoder_args(inp)[2:]))
    assert float(jnp.abs(encoder(*one_row, kernel="xla")).max()) == 0.0
    np.testing.assert_array_equal(fx["out.query_only"], 0.0)


def test_prestacked_encoders_match_the_list_forms():
    for name, build in ENCODERS.items():
        fx = fx_.load_fixture(AREA, name)
        inp = fx_.inputs(fx)
        encoder = fx_.load(build(), fx)
        stacked = encoder.prestacked()
        assert stacked is not encoder
        want = encoder(*encoder_args(inp), kernel="xla")
        got = stacked(*encoder_args(inp), kernel="xla")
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
    fx = fx_.load_fixture(AREA, "outer_product_mean_release")
    inp = fx_.inputs(fx)
    module = fx_.load(opm(before_proj), fx)
    want = module(inp["m"], inp["msa_attention_mask"])
    for chunk_size in (3, 4, 10, 64):
        got = module(inp["m"], inp["msa_attention_mask"], chunk_size=chunk_size)
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", sorted(ENCODERS))
def test_encoders_pass_the_chunk_size_down_to_the_outer_product_mean(name):
    fx = fx_.load_fixture(AREA, name)
    inp = fx_.inputs(fx)
    encoder = fx_.load(ENCODERS[name](), fx)
    want = encoder(*encoder_args(inp), kernel="xla")
    got = encoder(*encoder_args(inp), kernel="xla", chunk_size=4)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-5, rtol=1e-5)

    def program(**kwargs):
        return str(jax.make_jaxpr(lambda: encoder(*encoder_args(inp), kernel="xla", **kwargs))())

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
    fx = fx_.load_fixture(AREA, "prepare_msa_inputs")
    inp = fx_.inputs(fx)
    full = prepare_msa_inputs(
        **{k: inp[k] for k in ("msa", "msa_attention_mask", "has_deletion", "deletion_value")}, tok_mask=inp["tok_mask"]
    )
    one_hot = jax.nn.one_hot(inp["msa"], 33)
    again = prepare_msa_inputs(
        one_hot, inp["msa_attention_mask"], inp["has_deletion"], inp["deletion_value"], inp["tok_mask"]
    )
    for a, b in zip(full, again, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    bare = prepare_msa_inputs(inp["msa"], None, None, None, inp["tok_mask"])
    np.testing.assert_array_equal(
        np.asarray(bare.msa_attention_mask), np.asarray(inp["tok_mask"])[:, None] * np.ones((1, M))
    )
    assert float(jnp.abs(bare.has_deletion).max()) == 0.0
    assert float(jnp.abs(bare.deletion_value).max()) == 0.0
    np.testing.assert_array_equal(np.asarray(bare.msa_oh.sum(-1)), np.asarray(bare.msa_attention_mask))
