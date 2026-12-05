from types import SimpleNamespace

import jax
import jax.numpy as jnp

from mufold.nn import kernels


def test_cuda_infer_disabled_during_differentiation_and_overridable(monkeypatch):
    fake_infer = SimpleNamespace(infer_available=lambda: True, dt_available=lambda: True)
    monkeypatch.setattr(kernels, "load_highpairformer", lambda: SimpleNamespace(infer=fake_infer))
    seen: dict[str, tuple[bool, bool]] = {}

    def record(tag: str) -> None:
        seen[tag] = (kernels.cuda_infer("auto") is fake_infer, kernels.cuda_dt() is fake_infer)

    def body(x: jax.Array) -> jax.Array:
        record("top")

        def scan_step(c: jax.Array, _: None) -> tuple[jax.Array, None]:
            record("scan")
            with kernels.fast_inference(True):
                record("on")
            return c + x, None

        c, _ = jax.lax.scan(scan_step, jnp.zeros_like(x), None, length=1)
        out = jax.checkpoint(lambda a: (record("ckpt"), a * 2.0)[1])(c)
        with kernels.fast_inference(False):
            record("off")
        return jnp.sum(out)

    x1, x2 = jnp.ones((4,)), jnp.ones((2, 4))
    cases = [
        (jax.jit(body), x1, True),
        (jax.jit(jax.value_and_grad(body)), x1, False),
        (jax.jit(jax.vmap(jax.value_and_grad(body))), x2, False),
        (jax.jit(jax.value_and_grad(lambda x: jax.vmap(body)(x).sum())), x2, False),
        (jax.jit(lambda x: jax.jvp(body, (x,), (jnp.ones_like(x),))), x1, False),
    ]
    for fn, arg, default in cases:
        seen.clear()
        fn(arg)
        assert seen == {
            "top": (default, default),
            "scan": (default, default),
            "ckpt": (default, default),
            "on": (True, True),
            "off": (False, False),
        }

    with kernels.fast_inference(False):
        try:
            with kernels.fast_inference(True):
                assert kernels.cuda_infer("auto") is fake_infer
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert kernels.cuda_infer("auto") is None
    assert kernels.cuda_infer("auto") is fake_infer
