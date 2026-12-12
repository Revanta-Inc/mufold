"""3-tier gradient verification checks (FD, parity, optimization smoke)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.gradients._adapters import (
    AdapterConfig,
    ModelBundle,
    build_design_loss,
    confidence_output_loss,
    diffusion_output_loss,
    frozen_coordinates,
    trunk_output_loss,
)
from benchmarks.gradients._metrics import (
    FD_COS_MIN,
    FD_DEFAULT_EPSILONS,
    FD_GRAD_JIT_COS_MIN,
    FD_GRAD_JIT_REL_L2_MAX,
    FD_REL_TOL,
    PARITY_BF16_VS_FP32_COS_MIN_DIFFUSION,
    PARITY_BF16_VS_FP32_COS_MIN_TRUNK,
    PARITY_BF16_VS_FP32_NORM_RANGE,
    PARITY_HPF_VS_XLA_COS_MIN,
    PARITY_HPF_VS_XLA_NORM_RANGE,
    AdapterFactory,
    bf16_unsupported_reason,
    eval_value_and_grad,
    finite_float,
    skip_record,
    vector_cosine,
)
from benchmarks.gradients._metrics import gradient_metrics as gradient_metrics
from mufold.design.evaluation import StructureDesignLoss
from mufold.design.losses import BatchLoss
from mufold.design.optimizers import simplex_APGM
from mufold.design.validation import check_directional_derivatives, tangent_direction
from mufold.nn.kernels import fast_inference, highpairformer_available


def _bundle_factory(bundle: ModelBundle) -> AdapterFactory:
    n_bins = bundle.distogram_bins
    probe = build_design_loss(
        bundle, trunk_output_loss(bundle.task, n_distogram_bins=n_bins), AdapterConfig(precision="fp32", kernel="xla")
    )
    caps = probe.capabilities.outputs

    def build(path: str, config: AdapterConfig) -> StructureDesignLoss | None:
        if path == "trunk":
            if not caps.distogram:
                return None
            return build_design_loss(bundle, trunk_output_loss(bundle.task, n_distogram_bins=n_bins), config)
        if path == "confidence":
            if not caps.confidence or not caps.plddt_token:
                return None
            loss = confidence_output_loss(bundle.task, supports_pae=bool(caps.pae), supports_iptm=bool(caps.pae_logits))
            return build_design_loss(bundle, loss, config)
        if path == "diffusion":
            if not (caps.backbone or caps.coordinates):
                return None
            diff_cfg = replace(config, coordinate_gradients=True, sampling_steps=max(2, config.sampling_steps))
            return build_design_loss(bundle, diffusion_output_loss(), diff_cfg)
        raise ValueError(f"unknown gradient path {path!r}")

    return build


# ---------------------------------------------------------------------------
# Tier 1: Directional Finite-Difference Ground Truth
# ---------------------------------------------------------------------------


def check_path_fd(
    adapter: StructureDesignLoss,
    sequence: jax.Array,
    *,
    key: jax.Array,
    coordinates: jax.Array | None = None,
    num_directions: int = 2,
    epsilons: Sequence[float] = FD_DEFAULT_EPSILONS,
    preserve_argmax: bool = True,
    rel_tol: float = FD_REL_TOL,
    cos_min: float = FD_COS_MIN,
    grad_jit_cos_min: float = FD_GRAD_JIT_COS_MIN,
    grad_jit_rel_l2_max: float = FD_GRAD_JIT_REL_L2_MAX,
) -> dict[str, Any]:
    """Tier 1 check on one path: central FD across random simplex tangents + ``grad(jit)`` parity.

    ``epsilons=(3e-3, 1e-3)`` balances O(eps^2) truncation against fp32 rounding across deep
    folding trunks while keeping interior simplex probes strictly valid and argmax-preserving.
    """
    t0 = time.perf_counter()

    def scalar_forward(seq: jax.Array) -> jax.Array:
        val, _ = adapter.evaluate_one(seq, key=key, coordinates=coordinates)
        return val

    jitted_forward = jax.jit(scalar_forward)
    vag_fn = jax.jit(jax.value_and_grad(scalar_forward))
    grad_jit_fn = jax.grad(jitted_forward)

    with fast_inference(False):
        val_vag, g_vag = vag_fn(sequence)
        g_grad_jit = grad_jit_fn(sequence)
        val_vag_h, g_vag_h, g_grad_jit_h = jax.device_get((val_vag, g_vag, g_grad_jit))

    val_f = float(val_vag_h)
    g_vag_arr = jnp.asarray(g_vag_h, dtype=jnp.float32)
    g_grad_jit_arr = jnp.asarray(g_grad_jit_h, dtype=jnp.float32)

    vag_vs_jit = gradient_metrics(g_grad_jit_h, g_vag_h)
    grad_norm = float(np.linalg.norm(np.asarray(g_vag_h, dtype=np.float64)))
    finite_grads = bool(math.isfinite(val_f) and vag_vs_jit["finite"])

    if not finite_grads or grad_norm == 0.0:
        return {
            "status": "fail",
            "passed": False,
            "value": finite_float(val_f),
            "grad_norm": finite_float(grad_norm),
            "grad_jit_cosine": vag_vs_jit["cosine"],
            "grad_jit_rel_l2": vag_vs_jit["rel_l2"],
            "max_dir_rel_err": None,
            "dir_cosine": None,
            "dir_rel_l2": None,
            "directions": [],
            "epsilons": list(epsilons),
            "wall_s": round(time.perf_counter() - t0, 3),
            "detail": "nonfinite loss/gradient or zero gradient",
        }

    dir_keys = jax.random.split(jax.random.fold_in(key, 7919), num_directions)
    direction_reports: list[dict[str, Any]] = []
    analytic_vec: list[float] = []
    fd_vec: list[float] = []
    best_rel_errors: list[float] = []
    all_fd_finite = True

    with fast_inference(False):
        for idx, d_key in enumerate(dir_keys):
            direction = tangent_direction(jax.random.normal(d_key, sequence.shape, dtype=jnp.float32))
            raw_checks = check_directional_derivatives(
                jitted_forward,
                sequence,
                g_vag_arr,
                direction,
                epsilons=epsilons,
                preserve_argmax=preserve_argmax,
                rtol=1e12,
                atol=1e12,
                require_all=True,
            )
            analytic_jit = float(jnp.sum(g_grad_jit_arr * direction))
            finite_checks = [c for c in raw_checks if math.isfinite(c["finite_difference"])]
            if len(finite_checks) != len(raw_checks):
                all_fd_finite = False
            best = min(finite_checks, key=lambda c: c["relative_error"]) if finite_checks else raw_checks[-1]
            best_rel = float(best["relative_error"])
            best_rel_errors.append(best_rel)
            analytic_vec.append(float(best["autodiff"]))
            fd_vec.append(float(best["finite_difference"]))
            direction_reports.append(
                {
                    "index": idx,
                    "autodiff": finite_float(best["autodiff"]),
                    "autodiff_grad_jit": finite_float(analytic_jit),
                    "finite_difference": finite_float(best["finite_difference"]),
                    "best_epsilon": float(best["epsilon"]),
                    "relative_error": finite_float(best_rel),
                    "absolute_error": finite_float(best["absolute_error"]),
                    "per_epsilon": [{k: finite_float(v) for k, v in item.items()} for item in raw_checks],
                }
            )

    max_dir_rel_err = max(best_rel_errors) if best_rel_errors else float("inf")
    dir_cos = vector_cosine(np.asarray(analytic_vec), np.asarray(fd_vec))
    dir_rel_l2 = gradient_metrics(np.asarray(analytic_vec), np.asarray(fd_vec))["rel_l2"]
    grad_jit_ok = (
        vag_vs_jit["cosine"] is not None
        and vag_vs_jit["cosine"] >= grad_jit_cos_min
        and vag_vs_jit["rel_l2"] is not None
        and vag_vs_jit["rel_l2"] <= grad_jit_rel_l2_max
    )
    fd_ok = all_fd_finite and (
        max_dir_rel_err <= rel_tol
        or (dir_cos is not None and dir_cos >= cos_min and dir_rel_l2 is not None and dir_rel_l2 <= rel_tol)
    )
    passed = bool(finite_grads and grad_norm > 0.0 and grad_jit_ok and fd_ok)
    return {
        "status": "pass" if passed else "fail",
        "passed": passed,
        "value": finite_float(val_f),
        "grad_norm": finite_float(grad_norm),
        "grad_jit_cosine": vag_vs_jit["cosine"],
        "grad_jit_rel_l2": vag_vs_jit["rel_l2"],
        "max_dir_rel_err": finite_float(max_dir_rel_err),
        "dir_cosine": dir_cos,
        "dir_rel_l2": dir_rel_l2,
        "directions": direction_reports,
        "epsilons": list(epsilons),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_tier1_fd(
    factory: AdapterFactory,
    sequence: jax.Array,
    *,
    key: jax.Array,
    num_directions: int = 2,
    epsilons: Sequence[float] = FD_DEFAULT_EPSILONS,
    paths: Sequence[str] = ("trunk", "confidence", "diffusion"),
) -> dict[str, Any]:
    """Run Tier 1 FD ground-truth checks across all supported paths in fp32/XLA/highest.

    The ``trunk`` path runs with ``recycling_steps=1, stop_recycling_gradient=False`` so Tier 1 FD
    directly verifies gradients flowing through the recycling carry; ``confidence`` and
    ``diffusion`` stay at ``recycling_steps=0`` so they remain fast and isolated.
    """
    t0 = time.perf_counter()
    fp32_cfg = AdapterConfig(
        precision="fp32",
        kernel="xla",
        remat=True,
        recycling_steps=0,
        stop_recycling_gradient=True,
        coordinate_gradients=False,
        sampling_steps=2,
        straight_through=(),
        lm_input="soft",
        lm_dropout=0.0,
        matmul_precision="highest",
        augment_geometry=False,
    )
    trunk_cfg = replace(fp32_cfg, recycling_steps=1, stop_recycling_gradient=False)
    results: dict[str, Any] = {}
    cached_coords: jax.Array | None = None
    for path in paths:
        adapter = factory(path, trunk_cfg if path == "trunk" else fp32_cfg)
        if adapter is None:
            results[path] = skip_record(f"adapter does not support {path} path")
            continue
        coords: jax.Array | None = None
        if path == "confidence":
            if cached_coords is None:
                cached_coords = frozen_coordinates(adapter, sequence, key=key)
            coords = cached_coords
        results[path] = check_path_fd(
            adapter, sequence, key=key, coordinates=coords, num_directions=num_directions, epsilons=epsilons
        )

    passed = all(bool(r["passed"]) for r in results.values())
    return {
        "tier": 1,
        "tier_name": "fd",
        "status": "pass" if passed else "fail",
        "passed": passed,
        "wall_s": round(time.perf_counter() - t0, 3),
        "paths": results,
    }


# ---------------------------------------------------------------------------
# Tier 2: Backend & Precision Gradient Parity
# ---------------------------------------------------------------------------


def evaluate_parity_pair(
    cand_grad: Any,
    ref_grad: Any,
    *,
    cand_wall_s: float,
    ref_wall_s: float,
    cos_min: float,
    norm_range: tuple[float, float] | None = None,
    rel_l2_max: float | None = None,
) -> dict[str, Any]:
    """Compare two gradients against cosine, norm-ratio, relative-L2, and finiteness gates."""
    m = gradient_metrics(cand_grad, ref_grad)
    ok = bool(m["finite"]) and m["cosine"] is not None and m["cosine"] >= cos_min
    if norm_range is not None:
        lo, hi = norm_range
        ok = ok and m["norm_ratio"] is not None and (lo <= m["norm_ratio"] <= hi)
    if rel_l2_max is not None:
        ok = ok and m["rel_l2"] is not None and m["rel_l2"] <= rel_l2_max
    return {
        "status": "pass" if ok else "fail",
        "passed": ok,
        "cosine": m["cosine"],
        "norm_ratio": m["norm_ratio"],
        "rel_l2": m["rel_l2"],
        "max_abs": m["max_abs"],
        "finite": m["finite"],
        "cand_norm": m["cand_norm"],
        "ref_norm": m["ref_norm"],
        "cand_wall_s": round(cand_wall_s, 3),
        "ref_wall_s": round(ref_wall_s, 3),
        "wall_s": round(cand_wall_s + ref_wall_s, 3),
    }


def run_tier2_parity(
    factory: AdapterFactory,
    sequence: jax.Array,
    *,
    key: jax.Array,
    paths: Sequence[str] = ("trunk", "confidence", "diffusion"),
    hpf_available: bool | None = None,
) -> dict[str, Any]:
    """Run Tier 2 backend and precision gradient parity checks."""
    t0 = time.perf_counter()
    can_hpf = highpairformer_available() if hpf_available is None else hpf_available

    ref_cfg = AdapterConfig(precision="fp32", kernel="xla", remat=True, matmul_precision="highest")
    bf16_xla_cfg = AdapterConfig(precision="bf16", kernel="xla", remat=True, matmul_precision=None)
    bf16_hpf_cfg = AdapterConfig(precision="bf16", kernel="highpairformer", remat=True, matmul_precision=None)

    path_results: dict[str, Any] = {}
    cached_coords: jax.Array | None = None

    for path in paths:
        ref_adapter = factory(path, ref_cfg)
        if ref_adapter is None:
            path_results[path] = skip_record(f"adapter does not support {path} path")
            continue

        comparisons: dict[str, Any] = {}
        if not can_hpf:
            reason = "highpairformer backend unavailable on this device"
            comparisons["bf16_hpf_vs_bf16_xla"] = skip_record(reason)
            comparisons["bf16_hpf_vs_fp32_xla"] = skip_record(reason)
        else:
            bf16_skip: str | None = None
            bf16_xla_adapter: StructureDesignLoss | None = None
            bf16_hpf_adapter: StructureDesignLoss | None = None
            try:
                bf16_xla_adapter = factory(path, bf16_xla_cfg)
                bf16_hpf_adapter = factory(path, bf16_hpf_cfg)
            except ValueError as exc:
                bf16_skip = bf16_unsupported_reason(exc)
                if bf16_skip is None:
                    raise
            if bf16_skip is not None or bf16_xla_adapter is None or bf16_hpf_adapter is None:
                reason = bf16_skip or "bf16 adapter unavailable"
                comparisons["bf16_hpf_vs_bf16_xla"] = skip_record(reason)
                comparisons["bf16_hpf_vs_fp32_xla"] = skip_record(reason)
            else:
                coords: jax.Array | None = None
                if path == "confidence":
                    if cached_coords is None:
                        cached_coords = frozen_coordinates(ref_adapter, sequence, key=key)
                    coords = cached_coords
                _, g_ref, t_ref = eval_value_and_grad(ref_adapter, sequence, key=key, coordinates=coords)
                _, g_bf16_xla, t_bf16_xla = eval_value_and_grad(bf16_xla_adapter, sequence, key=key, coordinates=coords)
                _, g_bf16_hpf, t_bf16_hpf = eval_value_and_grad(bf16_hpf_adapter, sequence, key=key, coordinates=coords)
                comparisons["bf16_hpf_vs_bf16_xla"] = evaluate_parity_pair(
                    g_bf16_hpf,
                    g_bf16_xla,
                    cand_wall_s=t_bf16_hpf,
                    ref_wall_s=t_bf16_xla,
                    cos_min=PARITY_HPF_VS_XLA_COS_MIN,
                    norm_range=PARITY_HPF_VS_XLA_NORM_RANGE,
                )
                cos_thr = (
                    PARITY_BF16_VS_FP32_COS_MIN_DIFFUSION if path == "diffusion" else PARITY_BF16_VS_FP32_COS_MIN_TRUNK
                )
                comparisons["bf16_hpf_vs_fp32_xla"] = evaluate_parity_pair(
                    g_bf16_hpf,
                    g_ref,
                    cand_wall_s=t_bf16_hpf,
                    ref_wall_s=t_ref,
                    cos_min=cos_thr,
                    norm_range=PARITY_BF16_VS_FP32_NORM_RANGE,
                )

        path_passed = all(bool(c["passed"]) for c in comparisons.values())
        path_results[path] = {
            "status": "pass" if path_passed else "fail",
            "passed": path_passed,
            "comparisons": comparisons,
        }

    overall = all(bool(r["passed"]) for r in path_results.values())
    return {
        "tier": 2,
        "tier_name": "parity",
        "status": "pass" if overall else "fail",
        "passed": overall,
        "wall_s": round(time.perf_counter() - t0, 3),
        "paths": path_results,
    }


# ---------------------------------------------------------------------------
# Tier 3: Short Optimization Smoke (simplex_APGM)
# ---------------------------------------------------------------------------


def check_descent_smoke(
    loss: BatchLoss,
    init_sequence: jax.Array,
    *,
    key: jax.Array,
    n_steps: int = 5,
    stepsize: float = 0.1,
) -> dict[str, Any]:
    """Run ``n_steps`` of ``simplex_APGM`` and verify finite net loss reduction on the simplex."""
    t0 = time.perf_counter()
    losses: list[float] = []
    grad_norms: list[float] = []

    def record_step(metrics: dict[str, Any], _x: jax.Array) -> dict[str, float]:
        lv = float(np.asarray(metrics["loss"])[0])
        gn = float(np.asarray(metrics["grad_norm"])[0])
        losses.append(lv)
        grad_norms.append(gn)
        return {"step": float(metrics["step"]), "loss": lv, "grad_norm": gn}

    try:
        with fast_inference(False):
            final_x, best_x, _ = simplex_APGM(
                loss_function=loss,
                x=init_sequence,
                n_steps=n_steps,
                stepsize=stepsize,
                momentum=0.0,
                key=key,
                trajectory_fn=record_step,
            )
        final_np = np.asarray(jax.device_get(final_x), dtype=np.float64)
        best_np = np.asarray(jax.device_get(best_x), dtype=np.float64)
    except FloatingPointError as exc:
        return {
            "status": "fail",
            "passed": False,
            "all_finite": False,
            "simplex_valid": False,
            "n_steps": n_steps,
            "loss_init": finite_float(losses[0]) if losses else None,
            "loss_final": finite_float(losses[-1]) if losses else None,
            "loss_min": None,
            "loss_delta": None,
            "loss_curve": [finite_float(v) for v in losses],
            "error": str(exc),
            "wall_s": round(time.perf_counter() - t0, 3),
        }

    all_finite = bool(
        len(losses) >= 2
        and all(math.isfinite(v) for v in losses)
        and all(math.isfinite(g) for g in grad_norms)
        and np.isfinite(final_np).all()
        and np.isfinite(best_np).all()
    )
    simplex_valid = bool(
        all_finite
        and float(final_np.min()) >= -1e-6
        and float(np.max(np.abs(final_np.sum(axis=-1) - 1.0))) <= 1e-5
        and float(best_np.min()) >= -1e-6
        and float(np.max(np.abs(best_np.sum(axis=-1) - 1.0))) <= 1e-5
    )
    loss_init, loss_final = losses[0], losses[-1]
    passed = bool(all_finite and simplex_valid and loss_final < loss_init)
    return {
        "status": "pass" if passed else "fail",
        "passed": passed,
        "all_finite": all_finite,
        "simplex_valid": simplex_valid,
        "n_steps": n_steps,
        "stepsize": stepsize,
        "loss_init": finite_float(loss_init),
        "loss_final": finite_float(loss_final),
        "loss_min": finite_float(min(losses)),
        "loss_delta": finite_float(loss_final - loss_init),
        "loss_curve": [finite_float(v) for v in losses],
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def run_tier3_descent(
    factory: AdapterFactory,
    init_sequence: jax.Array,
    *,
    key: jax.Array,
    n_steps: int = 5,
    stepsize: float = 0.1,
    hpf_available: bool | None = None,
) -> dict[str, Any]:
    """Run Tier 3 short ``simplex_APGM`` smoke in ``fp32 (xla)`` and ``bf16 (highpairformer)``."""
    t0 = time.perf_counter()
    can_hpf = highpairformer_available() if hpf_available is None else hpf_available

    fp32_cfg = AdapterConfig(precision="fp32", kernel="xla", remat=True, matmul_precision="highest")
    bf16_cfg = AdapterConfig(precision="bf16", kernel="highpairformer", remat=True, matmul_precision=None)

    modes: dict[str, Any] = {}
    fp32_adapter = factory("trunk", fp32_cfg)
    assert fp32_adapter is not None
    modes["fp32_xla"] = check_descent_smoke(fp32_adapter, init_sequence, key=key, n_steps=n_steps, stepsize=stepsize)

    if not can_hpf:
        modes["bf16_highpairformer"] = skip_record("highpairformer backend unavailable on this device")
    else:
        bf16_skip: str | None = None
        bf16_adapter: StructureDesignLoss | None = None
        try:
            bf16_adapter = factory("trunk", bf16_cfg)
        except ValueError as exc:
            bf16_skip = bf16_unsupported_reason(exc)
            if bf16_skip is None:
                raise
        if bf16_skip is not None or bf16_adapter is None:
            modes["bf16_highpairformer"] = skip_record(bf16_skip or "bf16 adapter unavailable")
        else:
            modes["bf16_highpairformer"] = check_descent_smoke(
                bf16_adapter, init_sequence, key=key, n_steps=n_steps, stepsize=stepsize
            )

    overall = all(bool(m["passed"]) for m in modes.values())
    return {
        "tier": 3,
        "tier_name": "descent",
        "status": "pass" if overall else "fail",
        "passed": overall,
        "wall_s": round(time.perf_counter() - t0, 3),
        "modes": modes,
    }


def run_bundle_tier(
    bundle: ModelBundle,
    tier: int,
    *,
    seed: int = 42,
    num_directions: int = 2,
    descent_steps: int = 5,
) -> dict[str, Any]:
    """Run one verification tier (1..3) on a loaded ``ModelBundle``."""
    factory = _bundle_factory(bundle)
    seq = bundle.task.init_sequence
    key = jax.random.key(seed)

    if tier == 1:
        return run_tier1_fd(factory, seq, key=key, num_directions=num_directions)
    if tier == 2:
        return run_tier2_parity(factory, seq, key=key)
    if tier == 3:
        return run_tier3_descent(factory, seq, key=key, n_steps=descent_steps)
    raise ValueError(f"unknown tier {tier!r}; expected 1, 2, or 3")
