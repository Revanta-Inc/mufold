import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.nn import attention, kernels, precision, stages


def test_cuda_rt_backend_detection_and_precision(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(hpf_jax, "active_backend", lambda: "cuda_rt")
    assert not kernels.mlx_available()
    assert kernels.cuda_rt_available()
    assert kernels.stage_backend_available()
    assert precision.default_precision() == "bf16"
    precision.check_precision("bf16")
    precision.check_precision("fp16")
    precision.check_precision("fp32")


def test_cuda_rt_compile_stages_uses_lazy_hpf_jit(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(hpf_jax, "active_backend", lambda: "cuda_rt")
    jitted: list[str] = []

    def fake_jit(fn):
        jitted.append(fn.__name__)
        return fn

    monkeypatch.setattr(hpf_jax, "jit", fake_jit)

    def stage_a(x):
        return x + 1.0

    (exe,) = stages.compile_stages((stage_a,), (None,), (lambda _outs: (jnp.ones((2,), jnp.float32),),))
    assert jitted == ["stage_a"]
    np.testing.assert_allclose(np.asarray(exe(jnp.ones((2,), jnp.float32))), [2.0, 2.0])


def test_cuda_rt_attention_dispatches_to_biased_attention_for_supported_head_dim(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(hpf_jax, "active_backend", lambda: "cuda_rt")
    monkeypatch.setattr(hpf_jax, "supports_triangle_attention", lambda _dt, d: d in (16, 32, 64, 128))
    called: list[int] = []

    def fake_biased(q, k, v, bias, mask, *, scale):
        called.append(int(q.shape[-1]))
        return jnp.zeros_like(q)

    monkeypatch.setattr(hpf_jax, "biased_attention", fake_biased)

    q32 = jnp.ones((1, 4, 2, 32), jnp.bfloat16)
    b32 = jnp.zeros((1, 2, 4, 4), jnp.bfloat16)
    with precision.autocast(jnp.bfloat16):
        attention.dot_product_attention(q32, q32, q32, b32)
        q48 = jnp.ones((1, 4, 2, 48), jnp.bfloat16)
        attention.dot_product_attention(q48, q48, q48, b32)
    assert called == [32]


def test_public_hpf_op_probe_and_partition_cache_gc(monkeypatch):
    import gc
    import types

    import equinox as eqx

    monkeypatch.setattr(kernels, "cuda_dt", lambda: None)
    assert kernels.cuda_dt_op("supports_outer_product_mean", "outer_product_mean") is None
    monkeypatch.setattr(kernels, "cuda_dt", lambda: types.SimpleNamespace())
    assert kernels.cuda_dt_op("supports_outer_product_mean", "outer_product_mean") is None
    fake_op = lambda *a, **kw: None  # noqa: E731
    monkeypatch.setattr(
        kernels,
        "cuda_dt",
        lambda: types.SimpleNamespace(supports_outer_product_mean=lambda: True, outer_product_mean=fake_op),
    )
    assert kernels.cuda_dt_op("supports_outer_product_mean", "outer_product_mean") is fake_op
    monkeypatch.setattr(
        kernels,
        "cuda_dt",
        lambda: types.SimpleNamespace(has_opm_outer_bf16=lambda: True, opm_outer_bf16=fake_op),
    )
    assert (
        kernels.cuda_dt_op(
            "supports_outer_product_mean",
            "outer_product_mean",
            fallback_flag="has_opm_outer_bf16",
            fallback_op="opm_outer_bf16",
        )
        is fake_op
    )

    class _Mod(eqx.Module):
        w: jax.Array

    m = _Mod(jnp.ones((2,), jnp.float32))
    key = id(m)
    stages.partition_params(m)
    assert key in stages._PARTITION_CACHE
    del m
    gc.collect()
    assert key not in stages._PARTITION_CACHE
