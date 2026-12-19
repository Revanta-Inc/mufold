import jax
import jax.numpy as jnp
import pytest
from highpairformer import jax as hpf_jax

from mufold.nn import kernels


def test_kernel_validation_and_resolution(monkeypatch):
    assert kernels.split_triangle_kernels("auto") == ("auto", "auto")
    assert kernels.split_triangle_kernels(("xla", "highpairformer")) == ("xla", "highpairformer")
    with pytest.raises(ValueError, match="unknown triangle kernel"):
        kernels.check_kernel("bogus")  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(hpf_jax, "available", lambda: True)
    assert kernels.resolve_kernel("xla") == "xla"
    assert kernels.resolve_kernel("auto") == "highpairformer"
    assert kernels.resolve_kernel("auto", supported=False) == "xla"
    with jax.default_matmul_precision("highest"):
        assert kernels.resolve_kernel("auto") == "xla"
    with pytest.raises(RuntimeError, match="outside"):
        kernels.resolve_kernel("highpairformer", supported=False)

    monkeypatch.setattr(hpf_jax, "available", lambda: False)
    assert kernels.resolve_kernel("auto") == "xla"
    with pytest.raises(RuntimeError, match="no highpairformer backend"):
        kernels.resolve_kernel("highpairformer")


def test_allow_fp8_tracks_differentiation_and_override():
    seen: dict[str, bool] = {}

    def body(x: jax.Array) -> jax.Array:
        seen["top"] = hpf_jax.fp8_allowed()
        with hpf_jax.allow_fp8(True):
            seen["on"] = hpf_jax.fp8_allowed()
        with hpf_jax.allow_fp8(False):
            seen["off"] = hpf_jax.fp8_allowed()
        return jnp.sum(x * 2.0)

    x = jnp.ones((4,))
    for fn, default in (
        (jax.jit(body), True),
        (jax.jit(jax.value_and_grad(body)), False),
        (jax.jit(lambda a: jax.jvp(body, (a,), (jnp.ones_like(a),))), False),
    ):
        seen.clear()
        fn(x)
        assert seen == {"top": default, "on": True, "off": False}
