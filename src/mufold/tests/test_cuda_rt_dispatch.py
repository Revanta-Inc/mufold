import gc

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.nn import attention, kernels, precision, stages


def test_cuda_rt_dispatch_and_partition_cache_gc(monkeypatch):
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(hpf_jax, "active_backend", lambda: "cuda_rt")
    assert kernels.cuda_rt_available()
    assert kernels.stage_backend_available()
    assert not kernels.mlx_available()
    assert precision.default_precision() == "bf16"
    precision.check_precision("bf16")

    # compile_stages uses lazy hpf_jax.jit on stage runtimes.
    jitted: list[str] = []
    monkeypatch.setattr(hpf_jax, "jit", lambda fn: (jitted.append(fn.__name__), fn)[1])
    (exe,) = stages.compile_stages((lambda x: x + 1.0,), (None,), (lambda _o: (jnp.ones((2,), jnp.float32),),))
    assert len(jitted) == 1
    np.testing.assert_allclose(np.asarray(exe(jnp.ones((2,), jnp.float32))), [2.0, 2.0])

    # dot_product_attention dispatches to biased_attention only for supported head dims.
    monkeypatch.setattr(hpf_jax, "supports_triangle_attention", lambda _dt, d: d == 32)
    called: list[int] = []
    monkeypatch.setattr(
        hpf_jax,
        "biased_attention",
        lambda q, k, v, b, m, *, scale: (called.append(int(q.shape[-1])), jnp.zeros_like(q))[1],
    )
    b = jnp.zeros((1, 2, 4, 4), jnp.bfloat16)
    with precision.autocast(jnp.bfloat16):
        attention.dot_product_attention(
            jnp.ones((1, 4, 2, 32), jnp.bfloat16),
            jnp.ones((1, 4, 2, 32), jnp.bfloat16),
            jnp.ones((1, 4, 2, 32), jnp.bfloat16),
            b,
        )
        attention.dot_product_attention(
            jnp.ones((1, 4, 2, 48), jnp.bfloat16),
            jnp.ones((1, 4, 2, 48), jnp.bfloat16),
            jnp.ones((1, 4, 2, 48), jnp.bfloat16),
            b,
        )
    assert called == [32]

    # partition_params cache entries are collected when the model is freed.
    class _Mod(eqx.Module):
        w: jax.Array

    m = _Mod(jnp.ones((2,), jnp.float32))
    key = id(m)
    stages.partition_params(m)
    assert key in stages._PARTITION_CACHE
    del m
    gc.collect()
    assert key not in stages._PARTITION_CACHE
