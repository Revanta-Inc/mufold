from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.nn.attention import dot_product_attention
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import (
    autocast,
    cast,
    check_precision,
    compute_dtype,
    default_precision,
)
from mufold.nn.triangle import triangle_multiplicative_update

KEY = jax.random.key(0)


def test_linear_runs_in_the_compute_dtype_and_the_setting_is_scoped():
    lin = Linear(4, 5, key=KEY)
    x = jax.random.normal(KEY, (3, 4))
    with autocast(jnp.bfloat16):
        assert compute_dtype() == jnp.bfloat16
        y = lin(x)
        assert y.dtype == jnp.bfloat16
        assert cast(jnp.arange(3))[0].dtype == jnp.arange(3).dtype
    assert compute_dtype() is None
    np.testing.assert_allclose(np.asarray(y, np.float32), np.asarray(lin(x)), rtol=2e-2, atol=2e-2)


def test_layer_norm_keeps_input_dtype_with_float32_statistics():
    x = (jax.random.normal(KEY, (8, 64)) * 100 + 1000).astype(jnp.bfloat16)
    with autocast(jnp.bfloat16):
        y = LayerNorm(64)(x)
    assert y.dtype == jnp.bfloat16
    assert abs(float(y.astype(jnp.float32).mean())) < 0.05


def test_attention_under_autocast_returns_the_compute_dtype():
    q, k, v = (jax.random.normal(jax.random.fold_in(KEY, i), (2, 7, 4, 8)) for i in range(3))
    bias = jax.random.normal(KEY, (4, 7, 7))
    ref = dot_product_attention(q, k, v, bias)
    with autocast(jnp.bfloat16):
        out = dot_product_attention(q, k, v, bias)
    assert out.dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref), atol=5e-2)


def test_triangle_update_under_autocast():
    c = 32
    z = jax.random.normal(KEY, (6, 6, c))
    w: dict[str, Any] = {
        "norm_in_weight": jnp.ones(c),
        "norm_in_bias": jnp.zeros(c),
        "p_in_weight": jax.random.normal(jax.random.fold_in(KEY, 1), (2 * c, c)) / c**0.5,
        "g_in_weight": jax.random.normal(jax.random.fold_in(KEY, 2), (2 * c, c)) / c**0.5,
        "norm_out_weight": jnp.ones(c),
        "norm_out_bias": jnp.zeros(c),
        "p_out_weight": jax.random.normal(jax.random.fold_in(KEY, 3), (c, c)) / c**0.5,
        "g_out_weight": jax.random.normal(jax.random.fold_in(KEY, 4), (c, c)) / c**0.5,
    }
    ref = triangle_multiplicative_update(z, None, outgoing=True, kernel="xla", **w)
    with autocast(jnp.bfloat16):
        out = triangle_multiplicative_update(z, None, outgoing=True, kernel="xla", **w)
    assert out.dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(out, np.float32), np.asarray(ref), atol=5e-2)


def test_bf16_is_refused_on_the_cpu_backend_and_the_default_on_a_gpu(monkeypatch):
    from mufold.models.promera.inference import predict
    from mufold.nn import precision

    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(precision, "stage_backend_available", lambda: False)
    assert default_precision() == "fp32"
    with pytest.raises(ValueError, match="CPU backend"):
        predict(
            None,  # ty: ignore[invalid-argument-type]
            object(),  # ty: ignore[invalid-argument-type]
            key=KEY,
            precision="bf16",
        )
    check_precision("fp32")
    with pytest.raises(ValueError, match="MLX"):
        check_precision("fp16")
    monkeypatch.setattr(precision, "stage_backend_available", lambda: True)
    assert default_precision() == "bf16"
    check_precision("fp16")
    check_precision("bf16")
    monkeypatch.setattr(precision, "stage_backend_available", lambda: False)
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert default_precision() == "bf16"
    check_precision("bf16")
    with pytest.raises(ValueError, match="MLX"):
        check_precision("fp16")


def test_with_precision_honors_autocast_none_and_explicit_fp32(monkeypatch):
    from mufold.nn import precision
    from mufold.nn.precision import with_precision

    fn = with_precision(lambda: compute_dtype())
    for staged in (False, True):
        monkeypatch.setattr(precision, "stage_backend_available", lambda s=staged: s)
        assert fn(precision="fp32") == jnp.float32
        with autocast(None):
            assert fn() is None
