"""Unit tests for ``mufold.stages``: registry, ``2F + 1B`` HLO verification, and unified ``filter_jit`` routing."""

import json
from collections.abc import Callable, Hashable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold import stages as stages_mod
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
        self.seen_fp8: list[bool] = []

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
                default_params={"scale": 1.0},
            )
        }

    def stage_callable(
        self, name: str, *, params: Mapping[str, Any] | None = None
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        assert name == "scan_block"
        weights, binding, seen_fp8 = self.weights, self.binding, self.seen_fp8
        scale = float((params or {}).get("scale", 1.0))

        def run(args: dict[str, Any]) -> dict[str, Any]:
            seen_fp8.append(hpf_jax.fp8_allowed())
            x = args["x"] * scale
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


def test_filter_jit_all_modes_and_allow_fp8_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    stages, cache = _ToyScannedStages(layers=2, dim=4), StageExecutorCache()
    x, ct = jax.random.normal(jax.random.key(4), (4,)), jnp.ones((4,), jnp.float32)

    compilers: list[str] = []
    orig_fjit = stages_mod.hpf_jax.filter_jit

    def spy_fjit(fn: Any = None, *, compiler_options: Any = None) -> Any:
        compilers.append("filter_jit")
        return orig_fjit(fn, compiler_options=compiler_options)

    monkeypatch.setattr(stages_mod.hpf_jax, "filter_jit", spy_fjit)

    cache.run_fwd_fast(stages, "scan_block", {"x": x})
    assert stages.seen_fp8[-1] is True
    with hpf_jax.allow_fp8(False):
        cache.run_fwd_fast(stages, "scan_block", {"x": x})
        assert stages.seen_fp8[-1] is False
    _, handle = cache.run_fwd_with_res(stages, "scan_block", {"x": x})
    assert stages.seen_fp8[-1] is False
    before = len(stages.seen_fp8)
    cache.run_bwd_from_res(handle, {"y": ct})
    assert len(stages.seen_fp8) == before  # pullback never retraces stage_callable
    cache.run_remat_vjp(stages, "scan_block", {"x": x}, {"y": ct})
    assert stages.seen_fp8[-1] is False
    assert compilers == ["filter_jit", "filter_jit", "filter_jit", "filter_jit", "filter_jit"]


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

    cache.run_fwd_fast(stages, "scan_block", {"x": x1}, params={"scale": 2.0})
    assert (cache.eviction_count, len(cache), len(trims)) == (1, 1, 1)

    parsed = json.loads(json.dumps({k: s.document() for k, s in stages.stages().items()}))
    assert parsed["scan_block"]["supports_vjp"] is True
    assert parsed["scan_block"]["args"][1]["opaque_kind"] == "toy_ctx"
    assert "boltz2" in registered_stage_models()
    register_model_stages("toy_scan_test", _ToyScannedStages)
    assert get_model_stages_cls("toy_scan_test") is _ToyScannedStages
