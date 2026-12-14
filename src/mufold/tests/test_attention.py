import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.nn.attention import (
    Attention,
    AttentionPairBias,
    dot_product_attention,
    local_attention,
)
from mufold.nn.kernels import highpairformer_available
from mufold.nn.precision import autocast

INF = 1e10


def dense_local_reference(q, k, v, n_queries, n_keys, bias=None):
    n = q.shape[-3]
    pad_left = (n_keys - n_queries) // 2
    rows = np.arange(n)
    trunk_start = (rows // n_queries) * n_queries - pad_left
    cols = np.arange(n)
    window = (cols[None, :] >= trunk_start[:, None]) & (cols[None, :] < trunk_start[:, None] + n_keys)
    mask = jnp.asarray(window)[None, :, :]
    full = jnp.zeros((1, n, n)) if bias is None else bias
    return dot_product_attention(q, k, v, jnp.where(mask, full, -INF))


@pytest.fixture
def qkv():
    def build(n, n_heads=2, head_dim=4, seed=0):
        keys = jax.random.split(jax.random.key(seed), 3)
        shape = (n, n_heads, head_dim)
        return tuple(jax.random.normal(k, shape) for k in keys)

    return build


@pytest.mark.parametrize(("n_queries", "n_keys"), [(2, 4), (4, 8), (32, 128)])
@pytest.mark.parametrize("n", [1, 7, 32, 64, 70])
def test_local_attention_matches_dense(qkv, n, n_queries, n_keys):
    with jax.default_matmul_precision("highest"):
        q, k, v = qkv(n)
        got = local_attention(q, k, v, n_queries, n_keys)
        want = dense_local_reference(q, k, v, n_queries, n_keys)
    np.testing.assert_allclose(got, want, atol=1e-5)


@pytest.mark.parametrize(("n", "n_queries", "n_keys"), [(9, 4, 8), (64, 32, 128)])
def test_local_attention_honors_bias(qkv, n, n_queries, n_keys):
    with jax.default_matmul_precision("highest"):
        q, k, v = qkv(n, seed=1)
        bias = jax.random.normal(jax.random.key(7), (1, n, n))
        got = local_attention(q, k, v, n_queries, n_keys, bias=bias)
        want = dense_local_reference(q, k, v, n_queries, n_keys, bias=bias)
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_attention_batch_axes_are_independent():
    key = jax.random.key(0)
    attn = Attention(c_q=8, c_k=8, c_v=8, c_hidden=4, num_heads=2, key=key)
    attn = jax.tree.map(lambda leaf: jax.random.normal(key, leaf.shape) if leaf.ndim else leaf, attn)
    x = jax.random.normal(jax.random.key(2), (3, 5, 8))
    stacked = attn(x, x)
    for i in range(3):
        np.testing.assert_allclose(stacked[i], attn(x[i], x[i]), atol=1e-6)


@pytest.mark.parametrize(("n_q", "n_kv"), [(5, 7), (6, 7), (5, 8), (151, 151)])
@pytest.mark.parametrize("shared_bias", [False, True])
def test_biased_half_attention_odd_lengths_and_gradients(monkeypatch, n_q, n_kv, shared_bias):
    import mufold.nn.attention as module

    original = jax.nn.dot_product_attention
    keys = jax.random.split(jax.random.key(82), 5)
    q = jax.random.normal(keys[0], (2, n_q, 2, 16)) / 4
    k = jax.random.normal(keys[1], (2, n_kv, 2, 16))
    v = jax.random.normal(keys[2], (2, n_kv, 2, 16))
    shape = (1, 2, 1, n_kv) if shared_bias else (2, 2, n_q, n_kv)
    bias = jax.random.normal(keys[3], shape) / 3
    cot = jax.random.normal(keys[4], q.shape)
    launches = []

    def checked(q, k, v, **kwargs):
        assert kwargs.get("implementation") == "cudnn"
        assert q.shape[1] % 2 == 0
        assert k.shape[1] % 2 == 0
        launches.append(q.shape)
        if jax.default_backend() != "gpu":
            kwargs["implementation"] = "xla"
        return original(q, k, v, **kwargs)

    def evaluate(fused):
        monkeypatch.setattr(module, "_cudnn_attention_enabled", lambda _: fused)
        monkeypatch.setattr(jax.nn, "dot_product_attention", checked if fused else original)

        def objective(q, k, v, bias):
            with autocast(jnp.bfloat16):
                y = dot_product_attention(q, k, v, bias).astype(jnp.float32)
            return (jnp.tanh(y) * cot).sum(), y

        return jax.jit(jax.value_and_grad(objective, (0, 1, 2, 3), has_aux=True))(q, k, v, bias)

    expected, actual = evaluate(False), evaluate(True)
    assert launches
    assert actual[0][1].shape == q.shape
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert jnp.isfinite(a).all()
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        assert np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-8) < 0.025


@pytest.mark.skipif(
    not highpairformer_available(),
    reason="no fused triangle-attention kernel on this device",
)
def test_fp32_core_on_a_fused_kernel_matches_xla():
    if jax.config.jax_default_matmul_precision is not None:
        pytest.skip("fused kernels do not run under an explicit matmul precision")
    keys = jax.random.split(jax.random.key(3), 4)
    c_s = 768 if hpf_jax.supports_triangle_attention(jnp.float32, 48) else 384
    attn = AttentionPairBias(c_s, 128, 16, initial_norm=False, fp32_core=True, key=keys[0])
    s = jax.random.normal(keys[1], (5, 96, c_s))
    bias = jax.random.normal(keys[2], (16, 96, 96))
    mask = jnp.ones(96).at[-3].set(0.0)
    want = attn(s, bias, mask, kernel="xla")
    got = attn(s, bias, mask, kernel="highpairformer")
    scale = float(jnp.abs(want).max())
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-4 * scale, rtol=0)


@pytest.mark.parametrize(("n_queries", "n_keys"), [(2, 4), (4, 8), (32, 128)])
@pytest.mark.parametrize("n", [1, 7, 32, 50, 70])
def test_trunk_pad_mask_matches_dense_grid(n, n_queries, n_keys):
    from mufold.nn.attention import trunk_indices, trunk_pad_mask

    q_idx, k_idx, q_pad, pad_left, pad_right = trunk_indices(n, n_queries, n_keys)
    key_pos = np.arange(n + pad_left + pad_right) - pad_left
    dense_grid = (np.arange(n + q_pad) < n)[:, None] & ((key_pos >= 0) & (key_pos < n))
    expected = dense_grid[q_idx[:, :, None], k_idx[:, None, :]]
    np.testing.assert_array_equal(np.asarray(trunk_pad_mask(n, n_queries, n_keys)), expected)


def test_attention_windowed_fp32_dispatch(monkeypatch):
    import mufold.nn.attention as mod

    attn = Attention(c_q=64, c_k=64, c_v=64, c_hidden=32, num_heads=2, key=jax.random.key(0))
    x = jax.random.normal(jax.random.key(1), (1, 10, 64), dtype=jnp.float32)
    bias = jax.random.normal(jax.random.key(2), (1, 2, 3, 4, 8), dtype=jnp.float32)
    calls = []

    def fake_wba(q, k, v, b, mask, **kwargs):
        calls.append(q.dtype)
        return jnp.zeros_like(q)

    monkeypatch.setattr(mod, "stage_backend_available", lambda: True)
    monkeypatch.setattr(mod, "windowed_biased_attention_op", lambda: fake_wba)
    with jax.default_matmul_precision(None), autocast(None):
        out = attn(x, x, trunked_attn_bias=bias, n_queries=4, n_keys=8)
    assert calls == [jnp.float32]
    assert out.shape == x.shape
