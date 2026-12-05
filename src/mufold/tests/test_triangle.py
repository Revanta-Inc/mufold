import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.kernels import FUSED, resolve_kernel
from mufold.nn.precision import autocast
from mufold.nn.triangle import TriangleAttention, TriangleWeights, _xla_update, layer_norm


def test_channel_leading_path_is_the_channels_last_definition() -> None:
    n, c, h = 6, 8, 4
    keys = jax.random.split(jax.random.key(0), 12)
    z = jax.random.normal(keys[0], (n, n, c))
    mask = (jax.random.uniform(keys[1], (n, n)) > 0.2).astype(jnp.float32)

    def normal(i: int, *shape: int) -> jax.Array:
        return jax.random.normal(keys[i], shape)

    w = TriangleWeights(
        1 + 0.1 * normal(2, c),
        0.1 * normal(3, c),
        normal(4, 2 * h, c),
        normal(5, 2 * h, c),
        1 + 0.1 * normal(6, h),
        0.1 * normal(7, h),
        normal(8, c, h),
        normal(9, c, c),
        normal(10, 2 * h),
        None,
        normal(11, c),
        None,
    )
    for outgoing in (True, False):
        z_norm = layer_norm(z, w.norm_in_weight, w.norm_in_bias)
        x = (z_norm @ w.p_in_weight.T + w.p_in_bias) * mask[..., None] * jax.nn.sigmoid(z_norm @ w.g_in_weight.T)
        a, b = x[..., :h], x[..., h:]
        spec = "ikc,jkc->ijc" if outgoing else "kic,kjc->ijc"
        x = layer_norm(jnp.einsum(spec, a, b), w.norm_out_weight, w.norm_out_bias)
        want = (x @ w.p_out_weight.T + w.p_out_bias) * jax.nn.sigmoid(z_norm @ w.g_out_weight.T)
        got = _xla_update(z, mask, w, outgoing=outgoing, eps=1e-5, fast_variance=False)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_fused_triangle_attention_chunked_matches_unchunked() -> None:
    which = resolve_kernel("auto", supported=True)
    if which not in FUSED:
        pytest.skip("fused triangle attention kernel unavailable on this backend")
    n, c, h, d = 18, 64, 2, 32
    keys = jax.random.split(jax.random.key(7), 4)
    mod = TriangleAttention(c, d, h, key=keys[0])
    z = jax.random.normal(keys[1], (n, n, c), dtype=jnp.bfloat16)
    mask = (jax.random.uniform(keys[2], (n, n)) > 0.2).astype(jnp.bfloat16)
    for compute in (jnp.bfloat16, None):
        with autocast(compute):
            for transpose in (False, True):
                for residual in (False, True):
                    full = mod(z, mask, kernel=which, transpose=transpose, residual=residual)
                    chunked = mod(z, mask, kernel=which, transpose=transpose, residual=residual, fused_row_chunk=7)
                    assert chunked.dtype == full.dtype
                    np.testing.assert_allclose(
                        np.asarray(chunked, np.float32), np.asarray(full, np.float32), rtol=2e-2, atol=2e-2
                    )
