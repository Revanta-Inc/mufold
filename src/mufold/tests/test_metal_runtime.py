import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold.nn.kernels import mlx_available

requires_mlx = pytest.mark.skipif(not mlx_available(), reason="requires MLX on Apple Silicon GPU")


@requires_mlx
def test_precision_switch_reuses_one_model_without_changing_its_weights():
    from mufold.nn.linear import Linear
    from mufold.nn.precision import autocast, precision_jit

    layer = Linear(5, 3, key=jax.random.key(0))
    x = jnp.arange(10, dtype=jnp.float32).reshape(2, 5)
    project = precision_jit(lambda model, inputs: model(inputs))
    expected = layer(x)
    for precision, dtype in (
        (None, jnp.bfloat16),
        ("fp16", jnp.float16),
        ("bf16", jnp.bfloat16),
        ("fp32", jnp.float32),
    ):
        out = project(layer, x, precision=precision)
        assert out.dtype == dtype
        np.testing.assert_allclose(np.asarray(out, np.float32), expected, atol=0.05, rtol=0.01)
    with autocast(None):
        np.testing.assert_allclose(project(layer, x), expected, rtol=1e-6, atol=1e-6)
    assert layer.weight.dtype == jnp.float32


@requires_mlx
def test_triangle_attention_shared_bias_with_mask_and_partial_slab():
    from mufold.nn.triangle import TriangleAttention

    k1, k2, k3 = jax.random.split(jax.random.key(34), 3)
    layer = TriangleAttention(32, 8, 4, key=k1)
    layer = eqx.tree_at(lambda t: t.mha.linear_o.weight, layer, jax.random.normal(k2, (32, 32)) / 6)
    x = jax.random.normal(k3, (17, 17, 32))
    mask = (jnp.arange(17)[:, None] + jnp.arange(17) % 5) % 3 != 0

    def stage(layer, x, mask):
        return layer(x, mask, transpose=True, residual=True, fused_row_chunk=6)

    got = hpf_jax.filter_jit(stage)(layer, x, mask)
    want = layer(x, mask, transpose=True, residual=True, kernel="xla")
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


@requires_mlx
def test_threefry_prng_bit_exact():
    def stage(key):
        k1, k2 = jax.random.split(key)
        k3 = jax.random.fold_in(k2, 7)
        raw = jax.random.bits(k1, (5, 7), dtype=jnp.uint32)
        a = jax.random.normal(k1, (5, 7), dtype=jnp.float32)
        b = jax.random.truncated_normal(k3, -2.0, 2.0, (4, 6), dtype=jnp.float32)
        return raw, a, b

    key = jax.random.key(42)
    mlx_exec = hpf_jax.jit(stage)
    got_raw, got_a, got_b = mlx_exec(key)
    want_raw, want_a, want_b = stage(key)
    np.testing.assert_array_equal(np.asarray(got_raw), np.asarray(want_raw))
    np.testing.assert_allclose(np.asarray(got_a), np.asarray(want_a), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(got_b), np.asarray(want_b), atol=1e-6, rtol=1e-6)


@requires_mlx
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
def test_scan_pair_block_matches_jax(dtype):
    from mufold.nn.swiglu import swiglu_transition
    from mufold.nn.triangle import triangle_multiplicative_update

    rng = np.random.default_rng(5)
    layers, n, c, h = 3, 21, 64, 128

    def mk_w(shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32) * scale)

    z0 = jnp.asarray(rng.standard_normal((n, n, c), dtype=np.float32), dtype=dtype)
    mask = jnp.asarray((rng.random((n, n)) > 0.1).astype(np.float32))
    if dtype == jnp.float32:
        mask = None
    layer_ws = (
        mk_w((layers, c), 0.1) + 1.0,
        mk_w((layers, c), 0.1),
        mk_w((layers, 2 * c, c), 1 / c**0.5),
        mk_w((layers, 2 * c, c), 1 / c**0.5),
        mk_w((layers, c), 0.1) + 1.0,
        mk_w((layers, c), 0.1),
        mk_w((layers, c, c), 1 / c**0.5),
        mk_w((layers, c, c), 1 / c**0.5),
        mk_w((layers, c), 0.1) + 1.0,
        mk_w((layers, c), 0.1),
        mk_w((layers, 2 * h, c), 1 / c**0.5),
        mk_w((layers, c, h), 1 / h**0.5),
    )

    def stage(z, m, ws):
        def body(carry, w):
            nw1, nb1, wp1, wg1, nw2, nb2, wp2, wg2, snw, snb, w12, w3 = w
            carry = carry + triangle_multiplicative_update(
                carry,
                m,
                outgoing=True,
                norm_in_weight=nw1,
                norm_in_bias=nb1,
                p_in_weight=wp1.astype(dtype),
                g_in_weight=wg1.astype(dtype),
                norm_out_weight=nw2,
                norm_out_bias=nb2,
                p_out_weight=wp2.astype(dtype),
                g_out_weight=wg2.astype(dtype),
                kernel="auto",
            )
            upd = triangle_multiplicative_update(
                carry,
                m,
                outgoing=False,
                norm_in_weight=nw1,
                norm_in_bias=nb1,
                p_in_weight=wp1.astype(dtype),
                g_in_weight=wg1.astype(dtype),
                norm_out_weight=nw2,
                norm_out_bias=nb2,
                p_out_weight=wp2.astype(dtype),
                g_out_weight=wg2.astype(dtype),
                kernel="auto",
            )
            carry = swiglu_transition(carry, snw, snb, w12, w3, residual=True, update=upd, matmul_dtype=dtype)
            return carry, None

        out, _ = jax.lax.scan(body, z, ws)
        return out

    mlx_exec = hpf_jax.jit(stage)
    got = mlx_exec(z0, mask, layer_ws)

    with jax.default_device(jax.devices("cpu")[0]):
        want = stage(z0, mask, layer_ws)
    got_f32 = np.asarray(got, np.float32)
    want_f32 = np.asarray(want, np.float32)
    err = got_f32 - want_f32
    assert np.isfinite(got_f32).all()
    if dtype == jnp.float32:
        assert float(np.sqrt(np.mean(err**2))) < 1e-4
    else:
        # Compare in units of the stream precision across three recurrent blocks.
        assert np.linalg.norm(err) / np.linalg.norm(want_f32) < 3 * float(jnp.finfo(dtype).eps)
    assert float(np.max(np.abs(err))) < 0.05 * float(np.max(np.abs(want_f32)))


@requires_mlx
def test_value_and_grad_with_remat_scan_and_top_k():
    rng = np.random.default_rng(17)
    x0 = jnp.asarray(rng.standard_normal((4, 16), dtype=np.float32))
    ws = jnp.asarray(rng.standard_normal((3, 16, 16), dtype=np.float32) / 4.0)
    mask = jnp.asarray(rng.random((4, 16)) > 0.2)

    def loss_fn(x, weights, keep):
        @jax.checkpoint
        def step(carry, w):
            h = jax.nn.silu(carry @ w)
            vals, _ = jax.lax.top_k(h, 4)
            return carry + 0.1 * h, vals.sum()

        final, ys = jax.lax.scan(step, x, weights)
        val = jnp.where(keep, jnp.square(final), 0.0).mean() + 0.05 * ys.sum()
        return val, final

    got_pair, got_grad = hpf_jax.value_and_grad(loss_fn, has_aux=True)(x0, ws, mask)
    with jax.default_device(jax.devices("cpu")[0]):
        want_pair, want_grad = jax.value_and_grad(loss_fn, has_aux=True)(x0, ws, mask)

    np.testing.assert_allclose(np.asarray(got_pair[0]), np.asarray(want_pair[0]), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got_pair[1]), np.asarray(want_pair[1]), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got_grad), np.asarray(want_grad), atol=1e-5, rtol=1e-5)


def test_disable_env_falls_back_to_jax(monkeypatch):
    monkeypatch.setenv("HIGHPAIRFORMER_MLX", "0")
    assert not mlx_available()
    x = jnp.ones((4,), jnp.float32)
    out = hpf_jax.jit(lambda a: a + 1)(x)
    np.testing.assert_allclose(np.asarray(out), np.full((4,), 2.0))
