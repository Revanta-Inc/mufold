"""Unit tests for ``mufold.stages``: registry, ``2F + 1B`` HLO verification, and fast-inference routing."""

import json
from collections.abc import Callable, Hashable, Mapping
from contextlib import contextmanager
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import stages as stages_mod
from mufold.nn import kernels as nn_kernels
from mufold.nn.kernels import cuda_rt_available, fast_inference_state
from mufold.nn.precision import Precision
from mufold.stages import (
    OpaqueHandle,
    PortSpec,
    StageExecutorCache,
    StageSpec,
    get_model_stages_cls,
    register_model_stages,
    registered_stage_models,
    unwrap_opaque,
)


class _ToyScannedStages:
    model_id: str = "toy_scan"
    precision: Precision = "fp32"

    def __init__(self, *, layers: int = 4, dim: int = 8, binding: str = "toy") -> None:
        self.binding = binding
        self.bucket_key: Hashable = (layers, dim)
        self.weights = 0.2 * jax.random.normal(jax.random.key(0), (layers, dim, dim))
        self.seen_fast: list[bool] = []
        self.seen_rt: list[bool] = []

    def stages(self) -> dict[str, StageSpec]:
        dim = int(self.weights.shape[-1])
        return {
            "scan_block": StageSpec(
                "scan_block",
                args=(
                    PortSpec("x", shape=(dim,), dtype="f32", differentiable=True),
                    PortSpec("ctx", opaque=True, opaque_kind="toy_ctx", differentiable=True, optional=True),
                ),
                out=(
                    PortSpec("y", shape=(dim,), dtype="f32", differentiable=True),
                    PortSpec("aux", shape=(dim,), dtype="f32", differentiable=True),
                ),
                default_params={"fast_inference": True},
            )
        }

    def stage_callable(
        self, name: str, *, params: Mapping[str, Any] | None = None
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        assert name == "scan_block"
        weights, binding, seen, seen_rt = self.weights, self.binding, self.seen_fast, self.seen_rt

        def run(args: dict[str, Any]) -> dict[str, Any]:
            seen.append(fast_inference_state())
            seen_rt.append(cuda_rt_available())
            x = args["x"]
            if "ctx" in args:
                x = x + unwrap_opaque(args["ctx"], kind="toy_ctx", binding=binding)["bias"]
            y, _ = jax.lax.scan(jax.checkpoint(lambda carry, w: (jnp.tanh(carry @ w) + carry, None)), x, weights)
            return {"y": y, "aux": 2.0 * y}

        return run

    def initial_handles(self) -> dict[str, Any]:
        return {}

    def metadata(self) -> dict[str, Any]:
        return {}


def test_2f_1b_hlo_scan_count_and_gradient_parity() -> None:
    stages, cache = _ToyScannedStages(layers=4, dim=8), StageExecutorCache()
    x, bias, ct_y = (jax.random.normal(jax.random.key(k), (8,)) for k in (1, 2, 3))
    args = {"x": x, "ctx": OpaqueHandle("toy_ctx", "toy", {"bias": bias, "tag": 7})}

    outs, vjp_handle = cache.run_fwd_with_res(stages, "scan_block", args)
    grads_2f1b = cache.run_bwd_from_res(vjp_handle, {"y": ct_y})
    grads_remat = cache.run_remat_vjp(stages, "scan_block", args, {"y": ct_y})

    def mono(x_in: jax.Array, bias_in: jax.Array) -> jax.Array:
        out = stages.stage_callable("scan_block")(
            {"x": x_in, "ctx": OpaqueHandle("toy_ctx", "toy", {"bias": bias_in, "tag": 7})}
        )
        return jnp.sum(out["y"] * ct_y)

    gx_ref, gb_ref = jax.grad(mono, argnums=(0, 1))(x, bias)
    for grads in (grads_2f1b, grads_remat):
        np.testing.assert_allclose(grads["x"], gx_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(grads["ctx"].value["bias"], gb_ref, atol=1e-5, rtol=1e-5)
    assert grads_2f1b["ctx"].value["tag"] is None
    assert {"y", "aux"} <= set(outs)

    assert cache.lower_fwd_with_res(stages, "scan_block", args).as_text().count("stablehlo.while") == 1
    assert cache.lower_bwd_from_res(vjp_handle, {"y": ct_y}).as_text().count("stablehlo.while") == 1
    assert cache.lower_remat_vjp(stages, "scan_block", args, {"y": ct_y}).as_text().count("stablehlo.while") == 2


def test_fast_inference_and_cuda_rt_kernel_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nn_kernels, "_has_fast_inference_backend", lambda: True)
    stages, cache = _ToyScannedStages(layers=2, dim=4), StageExecutorCache()
    x, ct = jax.random.normal(jax.random.key(4), (4,)), jnp.ones((4,), jnp.float32)

    cache.run_fwd_fast(stages, "scan_block", {"x": x})
    assert stages.seen_fast[-1] is True
    cache.run_fwd_fast(stages, "scan_block", {"x": x}, params={"fast_inference": False})
    assert stages.seen_fast[-1] is False
    _, handle = cache.run_fwd_with_res(stages, "scan_block", {"x": x})
    assert stages.seen_fast[-1] is False
    before = len(stages.seen_fast)
    cache.run_bwd_from_res(handle, {"y": ct})
    assert len(stages.seen_fast) == before  # pullback never retraces stage_callable
    cache.run_remat_vjp(stages, "scan_block", {"x": x}, {"y": ct})
    assert stages.seen_fast[-1] is False

    # Verify cuda_rt routes only fwd_fast(fast_inference=True) through filter_jit; AD paths use jax.jit.
    monkeypatch.setattr(stages_mod.hpf_jax, "active_backend", lambda: "cuda_rt")
    compilers: list[str] = []
    orig_fjit, orig_jit = stages_mod.hpf_jax.filter_jit, stages_mod.jax.jit
    in_fjit = [False]

    @contextmanager
    def _mark_fjit():
        in_fjit[0] = True
        try:
            yield
        finally:
            in_fjit[0] = False

    def spy_fjit(fn: Any = None, *, compiler_options: Any = None) -> Any:
        compilers.append("filter_jit")
        with _mark_fjit():
            wrapped = orig_fjit(fn, compiler_options=compiler_options)

        def run(*a: Any, **kw: Any) -> Any:
            with _mark_fjit():
                return wrapped(*a, **kw)

        return run

    def spy_jit(fn: Any, *a: Any, **kw: Any) -> Any:
        if in_fjit[0]:
            return orig_jit(fn, *a, **kw)
        compilers.append("jax.jit")

        def checked(*fa: Any, **fkw: Any) -> Any:
            assert not cuda_rt_available()
            return fn(*fa, **fkw)

        return orig_jit(checked, *a, **kw)

    monkeypatch.setattr(stages_mod.hpf_jax, "filter_jit", spy_fjit)
    monkeypatch.setattr(stages_mod.jax, "jit", spy_jit)
    stages2, cache2 = _ToyScannedStages(layers=2, dim=4), StageExecutorCache()

    cache2.run_fwd_fast(stages2, "scan_block", {"x": x})
    assert (compilers[-1], stages2.seen_rt[-1]) == ("filter_jit", True)
    cache2.run_fwd_fast(stages2, "scan_block", {"x": x}, params={"fast_inference": False})
    assert (compilers[-1], stages2.seen_rt[-1]) == ("jax.jit", False)
    _, h2 = cache2.run_fwd_with_res(stages2, "scan_block", {"x": x})
    assert (compilers[-1], stages2.seen_rt[-1]) == ("jax.jit", False)
    n_traces = len(stages2.seen_rt)
    cache2.run_bwd_from_res(h2, {"y": ct})
    assert compilers[-1] == "jax.jit"
    assert len(stages2.seen_rt) == n_traces
    cache2.run_remat_vjp(stages2, "scan_block", {"x": x}, {"y": ct})
    assert (compilers[-1], stages2.seen_rt[-1]) == ("jax.jit", False)
    assert compilers == ["filter_jit", "jax.jit", "jax.jit", "jax.jit", "jax.jit"]


def test_cache_eviction_opaque_guards_and_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    stages = _ToyScannedStages(layers=2, dim=4)
    trims: list[int] = []
    monkeypatch.setattr(stages_mod, "trim_host_memory", lambda: trims.append(1))
    cache = StageExecutorCache(max_entries=1)
    x1, x2 = jax.random.normal(jax.random.key(5), (4,)), jax.random.normal(jax.random.key(6), (4,))

    assert set(cache.run_fwd_fast(stages, "scan_block", {"x": x1}, out_ports=("y",))) == {"y"}
    assert set(cache.run_fwd_fast(stages, "scan_block", {"x": x2}, out_ports=("aux",))) == {"aux"}
    assert (cache.compile_count, cache.hit_count) == (1, 1)

    for bad_args, pat in (
        ({"x": x1, "ctx": OpaqueHandle("toy_ctx", "other", {"bias": x1})}, "cross-binding"),
        ({"x": x1, "ctx": OpaqueHandle("wrong_kind", "toy", {"bias": x1})}, "wrong opaque handle kind"),
        ({"x": OpaqueHandle("toy_ctx", "toy", x1)}, "does not accept an OpaqueHandle"),
    ):
        with pytest.raises(ValueError, match=pat):
            cache.run_fwd_fast(stages, "scan_block", bad_args)
    assert cache.compile_count == 1
    with pytest.raises(ValueError, match="kind"):
        unwrap_opaque(OpaqueHandle("wrong_kind", "toy", {}), kind="toy_ctx", binding="toy")

    cache.run_fwd_fast(stages, "scan_block", {"x": x1}, params={"fast_inference": False})
    assert (cache.eviction_count, len(cache), len(trims)) == (1, 1, 1)

    parsed = json.loads(json.dumps({k: s.document() for k, s in stages.stages().items()}))
    assert parsed["scan_block"]["supports_vjp"] is True
    assert parsed["scan_block"]["args"][1]["opaque_kind"] == "toy_ctx"
    assert "boltz2" in registered_stage_models()
    register_model_stages("toy_scan_test", _ToyScannedStages)
    assert get_model_stages_cls("toy_scan_test") is _ToyScannedStages
