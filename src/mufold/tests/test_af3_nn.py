from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file

from mufold.convert import load_weights
from mufold.convert.load import tree_keys
from mufold.nn.alphafold3 import transition as transition_module
from mufold.nn.alphafold3.atom import AtomAttentionEncoder
from mufold.nn.alphafold3.diffusion import DiffusionModule, hoist_token_biases
from mufold.nn.alphafold3.heads import ConfidenceHead, DistogramHead, bin_one_hot
from mufold.nn.alphafold3.msa import MSAModule, MSAPairWeightedAveraging, OuterProductMean
from mufold.nn.alphafold3.pairformer import PairformerBlock, PairformerStack, _plan_pair_block
from mufold.nn.alphafold3.sampler import (
    SamplerConfig,
    center_random_augmentation,
    corrector_noise,
    sample_diffusion,
    uniform_random_rotation,
)
from mufold.nn.alphafold3.template import TemplateEmbedder, template_pair_features
from mufold.nn.alphafold3.transformer import AtomTransformer, AttentionPairBias, DiffusionTransformer, Prepared
from mufold.nn.alphafold3.transition import Transition
from mufold.nn.alphafold3.utils import aggregate_atom_to_token, block_qk, gather_pair_in_trunks
from mufold.nn.attention import Attention, trunk_indices
from mufold.nn.kernels import cuda_dt, cuda_infer
from mufold.nn.precision import autocast
from mufold.nn.scan import prestack
from mufold.nn.triangle import TriangleAttention
from mufold.nn.trimul import TriangleMultiplicativeUpdate

XLA: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}


def _randomize(module, key, scale: float = 0.2):
    leaves, treedef = jax.tree.flatten(module)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(
        treedef,
        [
            jax.random.normal(k, leaf.shape, leaf.dtype) * scale if eqx.is_inexact_array(leaf) else leaf
            for k, leaf in zip(keys, leaves, strict=True)
        ],
    )


def _randomize_shape(shape, dtype=jnp.float32):
    rng = np.random.default_rng(123)
    return jax.tree.map(
        lambda a: jnp.asarray(rng.normal(0, 0.1, a.shape), dtype) if isinstance(a, jax.ShapeDtypeStruct) else a,
        shape,
    )


def _assert_trees_close(actual, expected, dtype=jnp.float32):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    rtol, atol = (3e-2, 4e-3) if dtype == jnp.bfloat16 else (5e-5, 5e-6)
    for a, b in zip(
        jax.tree.leaves(eqx.filter(actual, eqx.is_array)),
        jax.tree.leaves(eqx.filter(expected, eqx.is_array)),
        strict=True,
    ):
        assert a.dtype == b.dtype
        np.testing.assert_allclose(np.asarray(a, np.float32), np.asarray(b, np.float32), rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# Weight conversion / tree_keys
# ---------------------------------------------------------------------------


def test_convert_tree_keys_round_trip_partial_and_dtype(tmp_path):
    stack = [Attention(4, 4, 4, 2, 2, key=jax.random.key(0)) for _ in range(2)]
    keys = {name for name, _ in tree_keys(stack)}
    assert {"1.linear_q.weight", "0.linear_o.weight"} <= keys

    trimul = TriangleMultiplicativeUpdate(4, 4, outgoing=True, key=jax.random.key(0))
    original = dict(tree_keys(trimul))
    source = {name: np.asarray(leaf) + 1.0 for name, leaf in original.items()}
    for name, leaf in tree_keys(load_weights(trimul, source)):
        np.testing.assert_array_equal(leaf, source[name])

    path = tmp_path / "w.safetensors"
    save_file(source, str(path))
    for name, leaf in tree_keys(load_weights(trimul, path)):
        np.testing.assert_array_equal(leaf, source[name])

    partial = {k: v + 2.0 for k, v in source.items() if k != "linear_a_p.weight"}
    loaded_partial = dict(tree_keys(load_weights(trimul, partial, strict=False)))
    np.testing.assert_array_equal(loaded_partial["linear_a_p.weight"], original["linear_a_p.weight"])
    np.testing.assert_array_equal(loaded_partial["linear_g.weight"], partial["linear_g.weight"])

    casted = load_weights(trimul, source, dtype=jnp.bfloat16)
    assert all(leaf.dtype == jnp.bfloat16 for _, leaf in tree_keys(casted))


# ---------------------------------------------------------------------------
# Triangle attention chunking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk", [1, 5, 8, 37])
def test_chunked_triangle_attention_is_bit_identical(chunk):
    n, c, heads = 37, 32, 4
    attention = TriangleAttention(c, 8, heads, starting=True, key=jax.random.key(0))
    x = jax.random.normal(jax.random.key(1), (n, n, c))
    expected = attention(x, kernel="xla")

    normed = attention.layer_norm(x)
    mask_bias = (attention.inf * (jnp.ones(x.shape[:-1], x.dtype) - 1))[..., :, None, None, :]
    triangle_bias = jnp.expand_dims(jnp.moveaxis(attention.linear(normed), -1, -3), axis=-4)
    np.testing.assert_array_equal(np.asarray(attention._chunked(normed, mask_bias, triangle_bias, chunk)), expected)


@pytest.mark.parametrize("chunk", [1, 4, 7])
def test_checkpointed_triangle_chunks_match_dense_gradients(chunk):
    n, c, heads = 7, 8, 2
    attention = _randomize(TriangleAttention(c, 4, heads, key=jax.random.key(0)), jax.random.key(1), scale=0.3)
    x = jax.random.normal(jax.random.key(2), (n, n, c))
    cotangent = jax.random.normal(jax.random.key(3), x.shape)
    mask = jnp.ones((n, n)).at[:, -1].set(0)

    def score(args, chunk_size):
        module, inputs = args
        if chunk_size is None:
            output = module(inputs, mask, kernel="xla")
        else:
            normed = module.layer_norm(inputs)
            mask_bias = (module.inf * (mask - 1))[:, None, None, :]
            triangle_bias = jnp.expand_dims(jnp.moveaxis(module.linear(normed), -1, -3), axis=-4)
            output = module._chunked(normed, mask_bias, triangle_bias, chunk_size)
        return jnp.sum(output * cotangent)

    evaluate = eqx.filter_jit(eqx.filter_value_and_grad(score))
    actual, expected = evaluate((attention, x), chunk), evaluate((attention, x), None)
    assert float(jnp.linalg.norm(actual[1][1])) > 0
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=3e-5)


# ---------------------------------------------------------------------------
# AF3 Transition
# ---------------------------------------------------------------------------


def _nonzero_transition(dtype=jnp.float32):
    module = Transition(8, 4, key=jax.random.key(0))
    module = eqx.tree_at(lambda m: m.linear_no_bias.weight, module, jax.random.normal(jax.random.key(1), (8, 32)) * 0.2)
    return jax.tree.map(lambda x: x.astype(dtype), module)


@pytest.mark.parametrize("shape", [(8,), (3, 8), (12, 8), (2, 7, 8), (0, 8)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_chunked_transition_matches_unchunked(shape, dtype):
    module = _nonzero_transition(dtype)
    x = jax.random.normal(jax.random.key(2), shape).astype(dtype)
    call = jax.jit(lambda m, a, chunk: m(a, chunk_size=chunk), static_argnums=2)
    got, expected = call(module, x, 4), call(module, x, 0)
    assert got.dtype == expected.dtype
    np.testing.assert_allclose(
        np.asarray(got, np.float32),
        np.asarray(expected, np.float32),
        rtol=2e-5 if dtype == jnp.float32 else 2e-2,
        atol=2e-6 if dtype == jnp.float32 else 2e-2,
    )


def test_chunked_transition_gradients_budget_and_validation(monkeypatch):
    module = _nonzero_transition()
    x = jax.random.normal(jax.random.key(2), (2, 7, 8))
    cotangent = jax.random.normal(jax.random.key(3), x.shape)
    grad = jax.jit(
        jax.grad(lambda m, inputs, chunk: jnp.sum(m(inputs, chunk_size=chunk) * cotangent), argnums=(0, 1)),
        static_argnums=2,
    )
    for actual, ref in zip(jax.tree.leaves(grad(module, x, 4)), jax.tree.leaves(grad(module, x, 0)), strict=True):
        np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-6)

    with pytest.raises(ValueError, match="chunk_size"):
        module(jnp.ones((5, 8)), chunk_size=-1)

    monkeypatch.setattr(transition_module, "INTERMEDIATE_BUDGET", 2 * 32 * 4 * 4)
    x_bf16 = jax.random.normal(jax.random.key(2), (7, 8)).astype(jnp.bfloat16)
    scans = [e for e in jax.make_jaxpr(lambda m, a: m(a))(module, x_bf16).jaxpr.eqns if e.primitive.name == "scan"]
    assert len(scans) == 1
    np.testing.assert_allclose(
        jax.jit(lambda m, a: m(a))(module, x_bf16),
        jax.jit(lambda m, a: m(a, chunk_size=0))(module, x_bf16),
        rtol=2e-5,
        atol=2e-6,
    )


def test_pairformer_with_chunked_transitions(monkeypatch):
    block = _randomize(
        PairformerBlock(
            key=jax.random.key(0), c_z=8, c_s=8, n_heads=2, c_hidden_mul=8, c_hidden_pair_att=4, no_heads_pair=2
        ),
        jax.random.key(1),
    )
    s = jax.random.normal(jax.random.key(2), (5, 8))
    z = jax.random.normal(jax.random.key(3), (5, 5, 8))
    mask = jnp.ones((5, 5)).at[-1].set(0)
    evaluate = lambda: jax.jit(lambda m, s_, z_, m_: m(s_, z_, m_, **XLA))(block, s, z, mask)  # noqa: E731
    expected = evaluate()
    monkeypatch.setattr(transition_module, "INTERMEDIATE_BUDGET", 2 * 32 * 4 * 4)
    for got, want in zip(evaluate(), expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-6)


# ---------------------------------------------------------------------------
# Atom utilities, pooling, and encoder
# ---------------------------------------------------------------------------


def test_atom_blocking_and_encoder_cache_and_mask():
    n_atom, n_token, n_q, n_k = 10, 4, 4, 8
    atom_to_token = jnp.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
    x = jnp.arange(n_atom * 2, dtype=jnp.float32).reshape(n_atom, 2)
    q, k = block_qk(x, n_q, n_k, axis=-2)
    q_idx, _, _, pad_left, _ = trunk_indices(n_atom, n_q, n_k)
    assert q.shape == (q_idx.shape[0], n_q, 2)
    assert k.shape == (q_idx.shape[0], n_k, 2)
    np.testing.assert_array_equal(q[0], x[:n_q])
    np.testing.assert_array_equal(k[0, :pad_left], 0.0)
    np.testing.assert_array_equal(k[0, pad_left:], x[: n_k - pad_left])

    z = jax.random.normal(jax.random.key(0), (n_token, n_token, 3))
    idx_q, idx_k = block_qk(atom_to_token, n_q, n_k, axis=-1)
    gathered = gather_pair_in_trunks(z, idx_q, idx_k)
    np.testing.assert_array_equal(gathered, z[idx_q[:, :, None], idx_k[:, None, :]])

    keys = jax.random.split(jax.random.key(0), 5)
    n_trunks = -(-n_atom // n_q)
    feats = {
        "ref_pos": jax.random.normal(keys[0], (n_atom, 3)),
        "ref_charge": jax.random.normal(keys[1], (n_atom,)),
        "ref_mask": jnp.ones((n_atom,)),
        "ref_element": jax.random.normal(keys[2], (n_atom, 128)),
        "ref_atom_name_chars": jax.random.normal(keys[3], (n_atom, 4, 64)),
        "d_lm": jax.random.normal(keys[4], (n_trunks, n_q, n_k, 3)),
        "v_lm": jnp.ones((n_trunks, n_q, n_k, 1)),
    }
    enc_kw = {
        "c_token": 12,
        "c_atom": 8,
        "c_atompair": 6,
        "c_s": 10,
        "c_z": 14,
        "n_blocks": 2,
        "n_heads": 2,
        "n_queries": n_q,
        "n_keys": n_k,
    }
    with pytest.raises(ValueError, match="needs r_l, s and z"):
        AtomAttentionEncoder(key=jax.random.key(1), has_coords=True, **enc_kw)(
            **feats, atom_to_token_idx=atom_to_token, n_token=n_token
        )

    encoder = AtomAttentionEncoder(key=jax.random.key(1), has_coords=False, **enc_kw)
    cache = encoder.prepare_cache(
        feats["ref_pos"],
        feats["ref_charge"],
        feats["ref_mask"],
        feats["ref_element"],
        feats["ref_atom_name_chars"],
        feats["d_lm"],
        feats["v_lm"],
        atom_to_token,
    )
    from_cache = encoder(**feats, atom_to_token_idx=atom_to_token, n_token=n_token, cache=cache)
    fresh = encoder(**feats, atom_to_token_idx=atom_to_token, n_token=n_token)
    for lhs, rhs in zip(from_cache, fresh, strict=True):
        np.testing.assert_allclose(lhs, rhs, atol=1e-6)

    _, _, c_l, _ = encoder(
        **{**feats, "ref_mask": jnp.zeros((n_atom,))}, atom_to_token_idx=atom_to_token, n_token=n_token
    )
    np.testing.assert_allclose(c_l, 0.0, atol=1e-6)


@pytest.mark.parametrize("reduce", ["mean", "sum"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_pooling_ragged_owners_batch_padding_and_gradient(reduce, dtype):
    owner = jnp.asarray([2, 0, 2, 3, 0])
    x = jnp.asarray(np.arange(2 * 5 * 4).reshape(2, 5, 4) / 7, dtype).at[:, 3].set(jnp.nan)
    fn = jax.jit(lambda a: aggregate_atom_to_token(a, owner, 3, reduce))
    value = fn(x)
    source = np.asarray(x, np.float64)
    expected = np.zeros((2, 3, 4))
    for token in (0, 2):
        selected = source[:, np.asarray(owner) == token]
        expected[:, token] = selected.mean(1) if reduce == "mean" else selected.sum(1)
    np.testing.assert_allclose(value, np.asarray(jnp.asarray(expected, dtype)), atol=2e-6)
    grad = jax.grad(lambda a: fn(a).astype(jnp.float32).sum())(x)
    expected_grad = np.ones((2, 5, 4)) * (0.5 if reduce == "mean" else 1)
    expected_grad[:, 3] = 0
    np.testing.assert_array_equal(grad, expected_grad)
    assert value.dtype == dtype


def test_bfloat16_pool_accumulation_and_unknown_reduction():
    x = jnp.asarray([1] + [0.001] * 20, jnp.bfloat16)[:, None]
    value = aggregate_atom_to_token(x, jnp.zeros(21, jnp.int32), 1)
    expected = jnp.asarray(np.asarray(x, np.float64).mean(0, keepdims=True), jnp.bfloat16)
    np.testing.assert_array_equal(value, expected)
    with pytest.raises(ValueError, match="unknown reduction"):
        aggregate_atom_to_token(jnp.ones((2, 1)), jnp.zeros(2, jnp.int32), 1, "unknown")  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# AF3 Transformer & Pairformer
# ---------------------------------------------------------------------------


def _looped_transformer(module, a, s, z, **kwargs):
    for block in module.blocks:
        a = block(a, s, z, **kwargs)
    return a


def _looped_stack(stack, s, z, pair_mask=None, **kwargs):
    if s is not None:
        s = s.astype(jnp.float32)
    for block in stack.blocks:
        s, z = block(s, z, pair_mask, **kwargs)
    return s, z


def _pairformer_stack(n_blocks=3, c_s=32, dtype=jnp.float32):
    shape = eqx.filter_eval_shape(
        PairformerStack, key=jax.random.key(0), n_blocks=n_blocks, c_s=c_s, c_z=32, n_heads=4, hidden_scale_up=True
    )
    return _randomize_shape(shape, dtype)


def test_transformer_validation_and_scanned_parity():
    atom = AtomTransformer(key=jax.random.key(0), c_atom=8, c_atompair=6, n_queries=4, n_keys=8)
    with pytest.raises(ValueError, match="blocked as"):
        atom(jnp.zeros((8, 8)), jnp.zeros((8, 8)), jnp.zeros((2, 4, 16, 6)))

    apb = AttentionPairBias(c_a=8, c_s=4, c_z=6, n_heads=2, key=jax.random.key(0))
    with pytest.raises(ValueError, match="extra_attn_bias"):
        apb(
            jnp.zeros((8, 8)),
            jnp.zeros((8, 4)),
            jnp.zeros((2, 4, 8, 6)),
            n_queries=4,
            n_keys=8,
            extra_attn_bias=jnp.zeros((8, 8)),
        )

    a = jax.random.normal(jax.random.key(1), (2, 6, 16))
    s = jax.random.normal(jax.random.key(2), (6, 12))
    z = jax.random.normal(jax.random.key(3), (6, 6, 8))
    bias = jax.random.normal(jax.random.key(4), (6, 6))
    for n_blocks in (1, 3):
        dt = _randomize_shape(
            eqx.filter_eval_shape(DiffusionTransformer, 16, 12, 8, n_blocks, 4, key=jax.random.key(0))
        )
        _assert_trees_close(
            jax.jit(lambda m: m(a, s, z, extra_attn_bias=bias))(dt),
            jax.jit(lambda m: _looped_transformer(m, a, s, z, extra_attn_bias=bias))(dt),
        )

    at = _randomize_shape(
        eqx.filter_eval_shape(
            AtomTransformer, key=jax.random.key(0), c_atom=8, c_atompair=4, n_blocks=3, n_heads=2, n_queries=4, n_keys=8
        )
    )
    q = jax.random.normal(jax.random.key(1), (12, 8))
    c = jax.random.normal(jax.random.key(2), (12, 8))
    p = jax.random.normal(jax.random.key(3), (3, 4, 8, 4))
    _assert_trees_close(
        jax.jit(lambda m: m(q, c, p))(at),
        jax.jit(
            lambda m: _looped_transformer(m.diffusion_transformer, q, c, p, n_queries=m.n_queries, n_keys=m.n_keys)
        )(at),
    )
    assert any(e.primitive.name == "scan" for e in jax.make_jaxpr(lambda m: m(q, c, p))(at).jaxpr.eqns)


def test_af3_diffusion_transformer_vmap_over_scan_with_multi_sample_bias():
    stack = _randomize(
        DiffusionTransformer(768, 384, 128, n_blocks=1, n_heads=16, key=jax.random.key(0)),
        jax.random.key(1),
        scale=0.05,
    )
    b_outer, s_samples, n_tok = 2, 3, 16
    k = jax.random.split(jax.random.key(11), 3)
    a = jax.random.normal(k[0], (b_outer, s_samples, n_tok, 768), jnp.bfloat16)
    s_cond = jax.random.normal(k[1], (b_outer, 1, n_tok, 384), jnp.bfloat16)
    z = jax.random.normal(k[2], (b_outer, n_tok, n_tok, 128), jnp.bfloat16)

    with jax.default_matmul_precision(None), autocast(jnp.bfloat16):
        if cuda_dt() is not None:
            assert stack.prepare(z=z[0]).dt_bundle is not None

        def run_one(a_i, s_i, z_i, *, drop_bundle: bool):
            prep = stack.prepare(z=z_i)
            if drop_bundle:
                prep = Prepared(prep.bias, prep.condition, None)
            return jax.lax.scan(lambda carry, _: (stack(carry, s_i, z_i, prepared=prep), None), a_i, None, length=2)[0]

        got = jax.jit(jax.vmap(lambda a_i, s_i, z_i: run_one(a_i, s_i, z_i, drop_bundle=False)))(a, s_cond, z)
        ref = jnp.stack(
            [
                jax.jit(lambda a_i, s_i, z_i: run_one(a_i, s_i, z_i, drop_bundle=True))(a[i], s_cond[i], z[i])
                for i in range(b_outer)
            ]
        )
    assert got.shape == (b_outer, s_samples, n_tok, 768)
    assert jnp.isfinite(got).all()
    rel = float(jnp.linalg.norm(got.astype(jnp.float32) - ref.astype(jnp.float32))) / max(
        float(jnp.linalg.norm(ref.astype(jnp.float32))), 1e-8
    )
    assert rel < 0.05


def test_pairformer_block_and_wide_hybrid_cuda():
    block = PairformerBlock(
        key=jax.random.key(0), n_heads=2, c_z=8, c_s=8, c_hidden_mul=8, c_hidden_pair_att=4, no_heads_pair=2
    )
    with pytest.raises(ValueError, match="c_s > 0"):
        block(None, jnp.zeros((4, 4, 8)), **XLA)

    if cuda_infer("auto") is None:
        return
    stack = _randomize(
        PairformerStack(key=jax.random.key(0), n_blocks=2, c_z=384, c_s=0, hidden_scale_up=True),
        jax.random.key(2),
        scale=0.05,
    )
    z = jax.random.normal(jax.random.key(1), (32, 32, 384), jnp.bfloat16)
    mask = jnp.ones((32, 32), jnp.bfloat16)
    with autocast(jnp.bfloat16):
        plan = _plan_pair_block(stack.blocks[0], z, "auto", "auto")
        assert plan is not None
        assert plan.use_trimul
        _, got = jax.jit(lambda m, z_, m_: m(None, z_, m_, trimul_kernel="auto", triattn_kernel="auto"))(stack, z, mask)
        _, want = jax.jit(lambda m, z_, m_: m(None, z_, m_, **XLA))(stack, z, mask)
    rel = float(jnp.linalg.norm(got.astype(jnp.float32) - want.astype(jnp.float32))) / max(
        float(jnp.linalg.norm(want.astype(jnp.float32))), 1e-8
    )
    assert jnp.isfinite(got).all()
    assert rel < 0.08


@pytest.mark.parametrize("c_s", [0, 32])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("stacked", [False, True])
def test_pairformer_stack_forward_masks_bias_and_checkpoint_layout(c_s, dtype, stacked):
    model = _pairformer_stack(c_s=c_s, dtype=dtype)
    keys_before = [(k, v.shape) for k, v in tree_keys(model)]
    z = jax.random.normal(jax.random.key(2), (3, 3, 32)).astype(dtype)
    s = None if not c_s else z[0]
    mask = jnp.ones((3, 3), dtype).at[0].set(0)
    bias = jnp.eye(3, dtype=dtype) * -4

    evaluate = lambda call: jax.jit(lambda m, s_, z_: call(m, s_, z_, mask, extra_attn_bias=bias, **XLA))(model, s, z)  # noqa: E731
    expected = evaluate(_looped_stack)
    if stacked:
        model = prestack(model, lambda m: (m.blocks,))
    _assert_trees_close(evaluate(lambda m, *args, **kw: m(*args, **kw)), expected, dtype)
    if not stacked:
        assert [(k, v.shape) for k, v in tree_keys(model)] == keys_before


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("remat", [False, True])
def test_pairformer_stack_reverse_mode_reaches_every_block_and_inputs(stacked, remat):
    model = _pairformer_stack()
    s = jnp.linspace(-1, 1, 2 * 32).reshape(2, 32)
    z = jnp.linspace(-2, 2, 2 * 2 * 32).reshape(2, 2, 32)

    def evaluate(call):
        return jax.jit(
            jax.value_and_grad(lambda m, s_, z_: sum(jnp.mean(a**2) for a in call(m, s_, z_, **XLA)), (0, 1, 2))
        )(model, s, z)

    expected = evaluate(_looped_stack)
    for block in expected[1][0].blocks:
        assert float(jnp.linalg.norm(block.pair_transition.linear_no_bias.weight)) > 0
    if stacked:
        model = prestack(model, lambda m: (m.blocks,))
        value, (grad_model, grad_s, grad_z) = expected
        expected = value, (prestack(grad_model, lambda m: (m.blocks,)), grad_s, grad_z)
    _assert_trees_close(evaluate(lambda m, *args, **kw: m(*args, remat=remat, **kw)), expected)


@pytest.mark.parametrize("n_blocks", [0, 1, 3])
@pytest.mark.parametrize("stacked", [False, True])
def test_pairformer_stack_scan_count_empty_and_dtype_mismatch(n_blocks, stacked):
    model = _pairformer_stack(n_blocks=n_blocks)
    if stacked:
        model = prestack(model, lambda m: (m.blocks,))
    s, z = jnp.ones((2, 32)), jnp.ones((2, 2, 32))
    jaxpr = jax.make_jaxpr(lambda m, s_, z_: m(s_, z_, **XLA))(model, s, z)
    assert sum(e.primitive.name == "scan" for e in jaxpr.jaxpr.eqns) == int(n_blocks > 0)
    if stacked:
        assert not any(e.primitive.name == "concatenate" and e.params["dimension"] == 0 for e in jaxpr.jaxpr.eqns)
    if not n_blocks:
        _assert_trees_close(jax.jit(lambda m, s_, z_: m(s_, z_, **XLA))(model, s, z), (s, z))
    if n_blocks == 3 and not stacked:
        mixed = eqx.tree_at(
            lambda m: m.blocks[1], model, jax.tree.map(lambda a: a.astype(jnp.bfloat16), model.blocks[1])
        )
        with pytest.raises(ValueError, match="matching parameter dtypes"):
            mixed(s, z, **XLA)


# ---------------------------------------------------------------------------
# MSA, Templates, and Heads
# ---------------------------------------------------------------------------


def test_msa_opm_embedding_and_chunking():
    n_seq, n_token, c_m, c_z = 7, 5, 8, 6
    opm = _randomize(OuterProductMean(c_m, c_z, c_hidden=4, key=jax.random.key(0)), jax.random.key(1))
    pwa = _randomize(
        MSAPairWeightedAveraging(key=jax.random.key(2), c_m=c_m, c=4, c_z=c_z, n_heads=2), jax.random.key(3)
    )
    m = jax.random.normal(jax.random.key(4), (n_seq, n_token, c_m))
    z = jax.random.normal(jax.random.key(5), (n_token, n_token, c_z))
    mask = (jax.random.uniform(jax.random.key(6), (n_seq, n_token)) > 0.2).astype(jnp.float32).at[-1].set(0.0)
    tok_mask = jnp.array([True, True, True, True, False])
    np.testing.assert_allclose(opm(m, mask), opm(m.at[-1].set(1e3), mask), atol=1e-4)

    with jax.default_matmul_precision("highest"):
        np.testing.assert_allclose(opm(m, mask, chunk_size=2), opm(m, mask, chunk_size=0), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            pwa(m, z, tok_mask, chunk_size=3), pwa(m, z, tok_mask, chunk_size=0), rtol=1e-5, atol=1e-5
        )
        g_ref = jax.grad(lambda a: (opm(a, mask, chunk_size=0) ** 2).sum())(m)
        g_got = jax.grad(lambda a: (opm(a, mask, chunk_size=2) ** 2).sum())(m)
    np.testing.assert_allclose(g_got, g_ref, rtol=1e-5, atol=1e-5)

    module = _randomize(
        MSAModule(key=jax.random.key(0), n_blocks=1, c_m=c_m, c_z=c_z, c_s_inputs=10), jax.random.key(1)
    )
    idx = jax.random.randint(jax.random.key(2), (3, 4), 0, 32)
    has_del = jax.random.bernoulli(jax.random.key(3), 0.3, (3, 4, 1)).astype(jnp.float32)
    del_val = jax.random.normal(jax.random.key(4), (3, 4, 1))
    s_in = jax.random.normal(jax.random.key(5), (4, 10))
    m_idx = module.embed_msa(idx, has_del, del_val, s_in)
    assert m_idx.shape == (3, 4, c_m)
    np.testing.assert_allclose(
        m_idx,
        module.embed_msa(jax.nn.one_hot(idx, 32, dtype=jnp.float32), has_del, del_val, s_in),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("remat", [False, True])
@pytest.mark.parametrize("opm_first", [False, True])
def test_msa_module_scans_all_blocks_before_last(opm_first, remat):
    module = _randomize(
        MSAModule(key=jax.random.key(0), n_blocks=4, c_m=8, c_z=6, c_s_inputs=10, opm_first=opm_first),
        jax.random.key(1),
    )
    m = jax.random.normal(jax.random.key(2), (3, 5, 8))
    z = jax.random.normal(jax.random.key(3), (5, 5, 6))
    msa_mask = (jax.random.uniform(jax.random.key(4), (3, 5)) > 0.3).astype(jnp.float32)

    def looped(z_):
        carry = m
        for block in module.blocks:
            carry, z_ = block(carry, z_, msa_mask=msa_mask, **XLA)
        return z_

    scanned = lambda z_: module(m, z_, msa_mask=msa_mask, remat=remat, **XLA)  # noqa: E731
    np.testing.assert_allclose(scanned(z), looped(z), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        jax.grad(lambda z_: (scanned(z_) ** 2).sum())(z),
        jax.grad(lambda z_: (looped(z_) ** 2).sum())(z),
        rtol=1e-4,
        atol=1e-4,
    )
    assert [e.params["length"] for e in jax.make_jaxpr(scanned)(z).jaxpr.eqns if e.primitive.name == "scan"] == [3]


def test_templates_and_heads():
    n = 4
    gated = template_pair_features(
        jnp.ones((n, n, 39)),
        jnp.ones((n, n)),
        jnp.zeros(n, int),
        jnp.ones((n, n, 3)),
        jnp.ones((n, n)),
        jnp.zeros((n, n)),
    )
    assert gated.shape == (n, n, 108)
    np.testing.assert_allclose(gated[..., :40], 0.0)
    np.testing.assert_allclose(gated[..., 104:], 0.0)

    aatype = jnp.array([1, 5, 9])
    feats = template_pair_features(
        jnp.zeros((3, 3, 39)), jnp.zeros((3, 3)), aatype, jnp.zeros((3, 3, 3)), jnp.zeros((3, 3)), jnp.ones((3, 3))
    )
    np.testing.assert_array_equal(feats[..., 40:72].argmax(-1), jnp.broadcast_to(aatype[None, :], (3, 3)))
    np.testing.assert_array_equal(feats[..., 72:104].argmax(-1), jnp.broadcast_to(aatype[:, None], (3, 3)))

    embedder = _randomize(TemplateEmbedder(key=jax.random.key(0), n_blocks=1, c=6, c_z=8), jax.random.key(1))
    z = jax.random.normal(jax.random.key(2), (n, n, 8))
    one = jax.random.normal(jax.random.key(3), (1, n, n, 108))
    np.testing.assert_allclose(embedder(one, z, **XLA), embedder(jnp.concatenate([one, one]), z, **XLA), atol=1e-4)

    binned = bin_one_hot(jnp.array([0.5, 1.5, 100.0]), jnp.array([0.0, 1.0, 2.0]), jnp.array([1.0, 2.0, 1e6]))
    np.testing.assert_array_equal(binned.argmax(-1), [0, 1, 2])
    np.testing.assert_array_equal(binned.sum(-1), [1.0, 1.0, 1.0])

    distogram = _randomize(DistogramHead(key=jax.random.key(0), c_z=8, no_bins=4), jax.random.key(1))(
        jax.random.normal(jax.random.key(2), (5, 5, 8))
    )
    np.testing.assert_allclose(distogram, jnp.swapaxes(distogram, 0, 1), atol=1e-6)

    head = _randomize(
        ConfidenceHead(
            key=jax.random.key(0),
            n_blocks=1,
            c_s=32,
            c_z=32,
            c_s_inputs=10,
            b_pde=5,
            max_atoms_per_token=4,
            distance_bin_end=10.0,
        ),
        jax.random.key(1),
    )
    k = jax.random.split(jax.random.key(2), 4)
    args = (
        jax.random.normal(k[0], (4, 10)),
        jax.random.normal(k[1], (4, 32)),
        jax.random.normal(k[2], (4, 4, 32)),
        jax.random.normal(k[3], (4, 3)),
        jnp.arange(4),
        jnp.zeros(4, int),
    )
    pae_only = head(*args, compute={"pae"}, **XLA)
    assert pae_only.pae is not None
    assert pae_only.plddt is None
    assert pae_only.pde is None
    assert pae_only.resolved is None
    pde_only = head(*args, compute={"pde"}, **XLA)
    np.testing.assert_allclose(pde_only.pde, jnp.swapaxes(pde_only.pde, 0, 1), atol=1e-5)


# ---------------------------------------------------------------------------
# AF3 Diffusion denoiser hoisting & bf16 autocast
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def denoiser_setup():
    n_atom, n_token, n_sample = 70, 12, 3
    module = _randomize(
        DiffusionModule(
            key=jax.random.key(0),
            c_atom=16,
            c_atompair=8,
            c_token=32,
            c_s=24,
            c_z=16,
            c_s_inputs=20,
            atom_encoder={"n_blocks": 2, "n_heads": 2},
            transformer={"n_blocks": 3, "n_heads": 4},
            atom_decoder={"n_blocks": 2, "n_heads": 2},
        ),
        jax.random.key(1),
    )
    keys = jax.random.split(jax.random.key(2), 12)
    n_trunks = trunk_indices(n_atom, 32, 128)[0].shape[0]
    batch = {
        "ref_pos": jax.random.normal(keys[0], (n_atom, 3)),
        "ref_charge": jax.random.normal(keys[1], (n_atom,)),
        "ref_mask": jnp.ones((n_atom,)),
        "ref_element": jax.random.normal(keys[2], (n_atom, 128)),
        "ref_atom_name_chars": jax.random.normal(keys[3], (n_atom, 4, 64)),
        "d_lm": jax.random.normal(keys[4], (n_trunks, 32, 128, 3)),
        "v_lm": (jax.random.uniform(keys[5], (n_trunks, 32, 128, 1)) > 0.3).astype(jnp.float32),
        "atom_to_token_idx": jnp.sort(jax.random.randint(keys[6], (n_atom,), 0, n_token)),
    }
    s_inputs = jax.random.normal(keys[7], (n_token, 20))
    s_trunk = jax.random.normal(keys[8], (n_token, 24))
    pair_z = jax.random.normal(keys[9], (n_token, n_token, 16))
    extra = jax.random.normal(keys[10], (n_token, n_token))
    x_noisy = 10.0 * jax.random.normal(keys[11], (n_sample, n_atom, 3))
    cache = module.atom_attention_encoder.prepare_cache(
        *(
            batch[k]
            for k in ("ref_pos", "ref_charge", "ref_mask", "ref_element", "ref_atom_name_chars", "d_lm", "v_lm")
        ),
        batch["atom_to_token_idx"],
        z=pair_z,
    )
    return module, batch, s_inputs, s_trunk, pair_z, extra, x_noisy, cache


def _run_denoiser(setup, levels, *, hoist: bool, token_biases: bool = True):
    module, batch, s_inputs, s_trunk, pair_z, extra, x_noisy, cache = setup
    ctx = (
        module.prepare(batch, s_trunk, pair_z, cache, extra_attn_bias=extra, hoist_token_biases=token_biases)
        if hoist
        else None
    )
    return jax.jit(
        lambda x, lv: module(x, lv, batch, s_inputs, s_trunk, pair_z, cache, extra_attn_bias=extra, context=ctx)
    )(x_noisy, levels)


@pytest.mark.parametrize("token_biases", [True, False])
def test_prepared_context_matches_uncached_denoiser(denoiser_setup, token_biases):
    levels = jnp.array([40.0, 3.0, 0.2])
    expected = _run_denoiser(denoiser_setup, levels, hoist=False)
    actual = _run_denoiser(denoiser_setup, levels, hoist=True, token_biases=token_biases)
    assert float(jnp.abs(expected).max()) > 1.0
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("hoist", [False, True])
def test_shared_noise_level_matches_per_sample_levels(denoiser_setup, hoist):
    t_hat = jnp.float32(7.5)
    per_sample = _run_denoiser(denoiser_setup, jnp.broadcast_to(t_hat, (3,)), hoist=hoist)
    shared = _run_denoiser(denoiser_setup, jnp.reshape(t_hat, (1,)), hoist=hoist)
    np.testing.assert_allclose(shared, per_sample, rtol=1e-5, atol=1e-5)


def test_diffusion_hoist_budget_and_bf16_autocast(denoiser_setup):
    assert hoist_token_biases(24, 16, 873)
    assert not hoist_token_biases(24, 16, 1700)
    assert hoist_token_biases(24, 16, 1700, itemsize=2)
    assert not hoist_token_biases(24, 16, 10, budget=0)

    module, batch, s_inputs, s_trunk, pair_z, extra, x_noisy, cache = denoiser_setup
    n_token, n_sample, n_atom = s_trunk.shape[0], x_noisy.shape[0], x_noisy.shape[1]
    levels = jnp.array([40.0, 3.0, 0.2])
    relp_ids = {
        k: jnp.zeros(n_token, jnp.int32) for k in ("asym_id", "residue_index", "entity_id", "token_index", "sym_id")
    }
    with autocast(jnp.bfloat16):
        assert "bf16[" not in str(jax.make_jaxpr(module.diffusion_conditioning.prepare_pair)(relp_ids, pair_z))
        assert "bf16[" not in str(jax.make_jaxpr(module.diffusion_conditioning)(levels, s_inputs, s_trunk, pair_z))
        ctx = module.prepare(batch, s_trunk, pair_z, cache, extra_attn_bias=extra, hoist_token_biases=True)
        assert ctx.atoms.encoder.bias is not None
        assert ctx.atoms.encoder.bias.dtype == jnp.float32
        assert ctx.token is not None
        assert ctx.token.bias is not None
        assert ctx.token.bias.dtype == jnp.bfloat16
        assert "bf16[" not in str(
            jax.make_jaxpr(
                lambda r: module.atom_attention_encoder.encode(ctx.atoms, r, batch["atom_to_token_idx"], n_token)
            )(x_noisy)
        )
        assert "bf16[" not in str(
            jax.make_jaxpr(
                lambda a, q: module.atom_attention_decoder(
                    a, q, None, None, batch["atom_to_token_idx"], prepared=ctx.atoms.decoder
                )
            )(jnp.zeros((n_sample, n_token, 32)), jnp.zeros((n_sample, n_atom, 16)))
        )
        assert "bf16[" in str(
            jax.make_jaxpr(
                lambda x, lv: module(x, lv, batch, s_inputs, s_trunk, pair_z, cache, extra_attn_bias=extra, context=ctx)
            )(x_noisy, levels)
        )


# ---------------------------------------------------------------------------
# AF3 Sampler
# ---------------------------------------------------------------------------


def test_sampler_rotations_and_augmentation():
    r = uniform_random_rotation(jax.random.key(1), (4096,))
    directions = r @ jnp.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(directions.mean(axis=0), 0.0, atol=0.05)
    np.testing.assert_allclose(jnp.einsum("ni,nj->ij", directions, directions) / 4096, jnp.eye(3) / 3, atol=0.05)

    coords = jnp.broadcast_to(jax.random.normal(jax.random.key(4), (8, 3)) + 100.0, (4, 8, 3))
    np.testing.assert_allclose(
        center_random_augmentation(jax.random.key(3), coords, center_only=True).mean(-2), 0.0, atol=1e-4
    )
    moved = center_random_augmentation(jax.random.key(5), coords)
    distances = lambda x: jnp.linalg.norm(x[..., :, None, :] - x[..., None, :, :], axis=-1)  # noqa: E731
    np.testing.assert_allclose(distances(moved), distances(coords), atol=1e-4)
    assert not jnp.allclose(moved[0], moved[1], atol=1e-3)

    masked = center_random_augmentation(
        jax.random.key(8),
        jnp.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [1e4, 0.0, 0.0]]),
        mask=jnp.array([1.0, 1.0, 0.0]),
        center_only=True,
    )
    np.testing.assert_allclose(masked[:2, 0], jnp.array([-5.0, 5.0]), atol=1e-4)
    np.testing.assert_allclose(masked[2], 0.0, atol=0)


def test_sampler_rollout_corrector_and_single_trace():
    def const_denoise(target):
        def fn(x_noisy, noise_level):
            assert noise_level.shape == (1,)
            return jnp.broadcast_to(target, x_noisy.shape)

        return fn

    target = jax.random.normal(jax.random.key(9), (2, 5, 3))
    out = sample_diffusion(
        const_denoise(target), jax.random.key(10), target.shape, config=SamplerConfig(num_steps=4, step_scale=1.0)
    )
    np.testing.assert_allclose(out, target, atol=1e-4)

    shape = (3, 7, 3)
    run = jax.jit(
        lambda key: sample_diffusion(const_denoise(jnp.zeros(shape)), key, shape, config=SamplerConfig(num_steps=3))
    )
    first, again, other = (run(jax.random.key(k)) for k in (11, 11, 12))
    assert first.shape == shape
    assert jnp.isfinite(first).all()
    np.testing.assert_array_equal(first, again)
    assert not jnp.allclose(first, other)

    for sigma_next, exp_level, exp_noise in ((5.0, 18.0, np.sqrt(224.0)), (0.5, 10.0, 0.0), (0.0, 10.0, 0.0)):
        level, noise = corrector_noise(jnp.float32(10.0), jnp.float32(sigma_next), gamma_0=0.8, gamma_min=1.0)
        np.testing.assert_allclose(level, exp_level, rtol=1e-6)
        np.testing.assert_allclose(noise, exp_noise, rtol=1e-5)

    traces = 0

    def counting_denoise(x_noisy, _noise_level):
        nonlocal traces
        traces += 1
        return jnp.zeros_like(x_noisy)

    jax.eval_shape(
        lambda: sample_diffusion(counting_denoise, jax.random.key(15), (1, 4, 3), config=SamplerConfig(num_steps=200))
    )
    assert traces == 1, f"denoiser traced {traces} times; the scan is unrolling"
