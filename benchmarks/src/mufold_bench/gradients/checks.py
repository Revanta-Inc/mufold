"""3-tier gradient verification checks (FD, parity, optimization smoke)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.design.evaluation import StructureDesignLoss
from mufold.design.losses import BatchLoss
from mufold.design.optimizers import simplex_APGM
from mufold.design.validation import check_directional_derivatives, tangent_direction
from mufold.nn.kernels import highpairformer_available
from mufold_bench.gradients import _adapters as ad
from mufold_bench.gradients._adapters import AdapterConfig, ModelBundle

type AdapterFactory = Callable[[str, AdapterConfig], StructureDesignLoss | None]

FD_DEFAULT_EPSILONS: tuple[float, ...] = (3e-3, 1e-3)
FD_REL_TOL, FD_COS_MIN = 0.02, 0.999
FD_GRAD_JIT_COS_MIN, FD_GRAD_JIT_REL_L2_MAX = 0.9999, 1e-3
PARITY_HPF_COS_MIN, PARITY_HPF_NORM_RANGE = 0.995, (0.95, 1.05)
PARITY_BF16_COS_MIN_TRUNK, PARITY_BF16_COS_MIN_DIFFUSION = 0.99, 0.95
PARITY_BF16_NORM_RANGE = (0.85, 1.15)


def _finite(value: float | np.floating[Any] | jax.Array) -> float | None:
    s = float(value)
    return s if math.isfinite(s) else None


def gradient_metrics(candidate: Any, reference: Any) -> dict[str, Any]:
    """Compute float64 cosine, norm ratio, relative L2, max abs error, and finiteness."""
    cand = np.asarray(candidate, dtype=np.float64).ravel()
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cn, rn = _finite(np.linalg.norm(cand)), _finite(np.linalg.norm(ref))
    if not (np.isfinite(cand).all() and np.isfinite(ref).all()) or cn is None or rn is None:
        return {
            "finite": False,
            "cand_norm": cn,
            "ref_norm": rn,
            "cosine": None,
            "norm_ratio": None,
            "rel_l2": None,
            "max_abs": None,
        }
    cos = 1.0 if cn == rn == 0.0 else (0.0 if 0.0 in (cn, rn) else float(np.clip(np.dot(cand, ref) / (cn * rn), -1, 1)))
    diff = cand - ref
    return {
        "finite": True,
        "cand_norm": cn,
        "ref_norm": rn,
        "cosine": cos,
        "norm_ratio": (cn / rn) if rn > 0.0 else (1.0 if cn == 0.0 else None),
        "rel_l2": float(np.linalg.norm(diff)) / max(rn, 1e-12),
        "max_abs": float(np.max(np.abs(diff), initial=0.0)),
    }


def _eval_vag(
    adapter: StructureDesignLoss, sequence: jax.Array, *, key: jax.Array, coordinates: jax.Array | None = None
) -> tuple[float, np.ndarray, float]:
    vag = jax.jit(jax.value_and_grad(lambda s: adapter.evaluate_one(s, key=key, coordinates=coordinates)[0]))
    t0 = time.perf_counter()
    with hpf_jax.allow_fp8(False):
        val_h, grad_h = jax.device_get(vag(sequence))
    return float(val_h), np.asarray(grad_h, dtype=np.float32), time.perf_counter() - t0


def _skip(reason: str) -> dict[str, Any]:
    return {"status": "skipped", "passed": True, "skip_reason": reason}


def _tier_result(tier: int, name: str, t0: float, key: str, items: dict[str, Any]) -> dict[str, Any]:
    ok = all(bool(r["passed"]) for r in items.values())
    return {
        "tier": tier,
        "tier_name": name,
        "status": "pass" if ok else "fail",
        "passed": ok,
        "wall_s": round(time.perf_counter() - t0, 3),
        key: items,
    }


def _try_build_bf16(
    factory: AdapterFactory, path: str, *cfgs: AdapterConfig, hpf_available: bool | None
) -> tuple[list[StructureDesignLoss] | None, str | None]:
    if not (highpairformer_available() if hpf_available is None else hpf_available):
        return None, "highpairformer backend unavailable on this device"
    try:
        built = [factory(path, cfg) for cfg in cfgs]
    except ValueError as exc:
        if any(tok in str(exc).lower() for tok in ("bfloat16", "bf16", "cpu")):
            return None, f"bf16 unsupported on this device: {exc}"
        raise
    if any(a is None for a in built):
        return None, "bf16 adapter unavailable"
    return [a for a in built if a is not None], None


def _bundle_factory(bundle: ModelBundle) -> AdapterFactory:
    caps = ad.probe_capabilities(bundle)

    def build(path: str, config: AdapterConfig) -> StructureDesignLoss | None:
        loss, _ = ad.resolve_path_loss(bundle, path, caps=caps)
        if loss is None:
            return None
        if path == "diffusion":
            config = replace(config, coordinate_gradients=True, sampling_steps=max(2, config.sampling_steps))
        return ad.build_design_loss(bundle, loss, config)

    return build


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
    """Tier 1 check on one path: central FD across random simplex tangents + ``grad(jit)`` parity."""
    t0 = time.perf_counter()
    scalar_fwd = lambda s: adapter.evaluate_one(s, key=key, coordinates=coordinates)[0]  # noqa: E731
    jitted_fwd = jax.jit(scalar_fwd)
    with hpf_jax.allow_fp8(False):
        val_vag, g_vag = jax.jit(jax.value_and_grad(scalar_fwd))(sequence)
        g_jit = jax.grad(jitted_fwd)(sequence)
        val_h, g_vag_h, g_jit_h = jax.device_get((val_vag, g_vag, g_jit))

    val_f, vag_vs_jit = float(val_h), gradient_metrics(g_jit_h, g_vag_h)
    grad_norm = float(np.linalg.norm(np.asarray(g_vag_h, dtype=np.float64)))
    finite_grads = bool(math.isfinite(val_f) and vag_vs_jit["finite"])
    out: dict[str, Any] = {
        "status": "fail",
        "passed": False,
        "value": _finite(val_f),
        "grad_norm": _finite(grad_norm),
        "grad_jit_cosine": vag_vs_jit["cosine"],
        "grad_jit_rel_l2": vag_vs_jit["rel_l2"],
        "max_dir_rel_err": None,
        "dir_cosine": None,
        "dir_rel_l2": None,
        "directions": [],
        "epsilons": list(epsilons),
    }
    if not finite_grads or grad_norm == 0.0:
        return {**out, "wall_s": round(time.perf_counter() - t0, 3), "detail": "nonfinite or zero gradient"}

    g_vag_arr, g_jit_arr = jnp.asarray(g_vag_h, jnp.float32), jnp.asarray(g_jit_h, jnp.float32)
    dir_reports, analytic_vec, fd_vec, best_rels = [], [], [], []
    all_fd_finite = True
    with hpf_jax.allow_fp8(False):
        for idx, d_key in enumerate(jax.random.split(jax.random.fold_in(key, 7919), num_directions)):
            direction = tangent_direction(jax.random.normal(d_key, sequence.shape, dtype=jnp.float32))
            raw = check_directional_derivatives(
                jitted_fwd,
                sequence,
                g_vag_arr,
                direction,
                epsilons=epsilons,
                preserve_argmax=preserve_argmax,
                rtol=1e12,
                atol=1e12,
                require_all=True,
            )
            fin = [c for c in raw if math.isfinite(c["finite_difference"])]
            all_fd_finite = all_fd_finite and len(fin) == len(raw)
            best = min(fin, key=lambda c: c["relative_error"]) if fin else raw[-1]
            best_rels.append(float(best["relative_error"]))
            analytic_vec.append(float(best["autodiff"]))
            fd_vec.append(float(best["finite_difference"]))
            dir_reports.append(
                {
                    "index": idx,
                    "autodiff": _finite(best["autodiff"]),
                    "autodiff_grad_jit": _finite(float(jnp.sum(g_jit_arr * direction))),
                    "finite_difference": _finite(best["finite_difference"]),
                    "best_epsilon": float(best["epsilon"]),
                    "relative_error": _finite(best["relative_error"]),
                    "absolute_error": _finite(best["absolute_error"]),
                    "per_epsilon": [{k: _finite(v) for k, v in item.items()} for item in raw],
                }
            )

    max_rel = max(best_rels) if best_rels else float("inf")
    dir_m = gradient_metrics(np.asarray(analytic_vec), np.asarray(fd_vec))
    dir_cos, dir_rel_l2 = dir_m["cosine"], dir_m["rel_l2"]
    c_jit, l2_jit = vag_vs_jit["cosine"], vag_vs_jit["rel_l2"]
    grad_jit_ok = (
        c_jit is not None and c_jit >= grad_jit_cos_min and l2_jit is not None and l2_jit <= grad_jit_rel_l2_max
    )
    fd_ok = all_fd_finite and (
        max_rel <= rel_tol
        or (dir_cos is not None and dir_cos >= cos_min and dir_rel_l2 is not None and dir_rel_l2 <= rel_tol)
    )
    passed = bool(finite_grads and grad_norm > 0.0 and grad_jit_ok and fd_ok)
    return {
        **out,
        "status": "pass" if passed else "fail",
        "passed": passed,
        "max_dir_rel_err": _finite(max_rel),
        "dir_cosine": dir_cos,
        "dir_rel_l2": dir_rel_l2,
        "directions": dir_reports,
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
    """Run Tier 1 FD checks in fp32/XLA/highest (trunk recycles with ``stop_recycling_gradient=False``)."""
    t0, fp32_cfg = time.perf_counter(), AdapterConfig()
    trunk_cfg = replace(fp32_cfg, recycling_steps=1, stop_recycling_gradient=False)
    results: dict[str, Any] = {}
    cached_coords: jax.Array | None = None
    for path in paths:
        if (adapter := factory(path, trunk_cfg if path == "trunk" else fp32_cfg)) is None:
            results[path] = _skip(f"adapter does not support {path} path")
            continue
        if path == "confidence" and cached_coords is None:
            cached_coords = ad.frozen_coordinates(adapter, sequence, key=key)
        coords = cached_coords if path == "confidence" else None
        results[path] = check_path_fd(
            adapter, sequence, key=key, coordinates=coords, num_directions=num_directions, epsilons=epsilons
        )
    return _tier_result(1, "fd", t0, "paths", results)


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
        ok = ok and m["norm_ratio"] is not None and (norm_range[0] <= m["norm_ratio"] <= norm_range[1])
    if rel_l2_max is not None:
        ok = ok and m["rel_l2"] is not None and m["rel_l2"] <= rel_l2_max
    return {
        "status": "pass" if ok else "fail",
        "passed": ok,
        **m,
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
    t0, ref_cfg = time.perf_counter(), AdapterConfig()
    bf16_xla = AdapterConfig(precision="bf16", kernel="xla", matmul_precision=None)
    bf16_hpf = AdapterConfig(precision="bf16", kernel="highpairformer", matmul_precision=None)
    path_results: dict[str, Any] = {}
    cached_coords: jax.Array | None = None

    for path in paths:
        if (ref_adapter := factory(path, ref_cfg)) is None:
            path_results[path] = _skip(f"adapter does not support {path} path")
            continue
        built, skip_reason = _try_build_bf16(factory, path, bf16_xla, bf16_hpf, hpf_available=hpf_available)
        if built is None:
            reason = skip_reason or "bf16 adapter unavailable"
            comparisons = {"bf16_hpf_vs_bf16_xla": _skip(reason), "bf16_hpf_vs_fp32_xla": _skip(reason)}
        else:
            if path == "confidence" and cached_coords is None:
                cached_coords = ad.frozen_coordinates(ref_adapter, sequence, key=key)
            coords = cached_coords if path == "confidence" else None
            _, g_ref, t_ref = _eval_vag(ref_adapter, sequence, key=key, coordinates=coords)
            _, g_xla, t_xla = _eval_vag(built[0], sequence, key=key, coordinates=coords)
            _, g_hpf, t_hpf = _eval_vag(built[1], sequence, key=key, coordinates=coords)
            cos_thr = PARITY_BF16_COS_MIN_DIFFUSION if path == "diffusion" else PARITY_BF16_COS_MIN_TRUNK
            comparisons = {
                "bf16_hpf_vs_bf16_xla": evaluate_parity_pair(
                    g_hpf,
                    g_xla,
                    cand_wall_s=t_hpf,
                    ref_wall_s=t_xla,
                    cos_min=PARITY_HPF_COS_MIN,
                    norm_range=PARITY_HPF_NORM_RANGE,
                ),
                "bf16_hpf_vs_fp32_xla": evaluate_parity_pair(
                    g_hpf,
                    g_ref,
                    cand_wall_s=t_hpf,
                    ref_wall_s=t_ref,
                    cos_min=cos_thr,
                    norm_range=PARITY_BF16_NORM_RANGE,
                ),
            }
        ok = all(bool(c["passed"]) for c in comparisons.values())
        path_results[path] = {"status": "pass" if ok else "fail", "passed": ok, "comparisons": comparisons}
    return _tier_result(2, "parity", t0, "paths", path_results)


def check_descent_smoke(
    loss: BatchLoss, init_sequence: jax.Array, *, key: jax.Array, n_steps: int = 5, stepsize: float = 0.1
) -> dict[str, Any]:
    """Run ``n_steps`` of ``simplex_APGM`` and verify finite net loss reduction on the simplex."""
    t0 = time.perf_counter()
    losses, grad_norms = [], []

    def record_step(metrics: dict[str, Any], _x: jax.Array) -> dict[str, float]:
        lv, gn = float(np.asarray(metrics["loss"])[0]), float(np.asarray(metrics["grad_norm"])[0])
        losses.append(lv)
        grad_norms.append(gn)
        return {"step": float(metrics["step"]), "loss": lv, "grad_norm": gn}

    error, arrays = None, ()
    try:
        with hpf_jax.allow_fp8(False):
            fx, bx, _ = simplex_APGM(
                loss_function=loss,
                x=init_sequence,
                n_steps=n_steps,
                stepsize=stepsize,
                momentum=0.0,
                key=key,
                trajectory_fn=record_step,
            )
        arrays = tuple(np.asarray(jax.device_get(x), dtype=np.float64) for x in (fx, bx))
    except FloatingPointError as exc:
        error = str(exc)

    all_finite = bool(
        error is None
        and len(losses) >= 2
        and all(math.isfinite(v) for v in (*losses, *grad_norms))
        and all(np.isfinite(a).all() for a in arrays)
    )
    simplex_valid = bool(
        all_finite
        and all(float(a.min()) >= -1e-6 and float(np.max(np.abs(a.sum(axis=-1) - 1.0))) <= 1e-5 for a in arrays)
    )
    loss_init, loss_final = (_finite(losses[0]), _finite(losses[-1])) if losses else (None, None)
    passed = bool(
        all_finite and simplex_valid and loss_init is not None and loss_final is not None and loss_final < loss_init
    )
    return {
        "status": "pass" if passed else "fail",
        "passed": passed,
        "all_finite": all_finite,
        "simplex_valid": simplex_valid,
        "n_steps": n_steps,
        "stepsize": stepsize,
        "loss_init": loss_init,
        "loss_final": loss_final,
        "loss_min": _finite(min(losses)) if (error is None and losses) else None,
        "loss_delta": _finite(losses[-1] - losses[0]) if (error is None and len(losses) >= 2) else None,
        "loss_curve": [_finite(v) for v in losses],
        "wall_s": round(time.perf_counter() - t0, 3),
        **({"error": error} if error is not None else {}),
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
    fp32_adapter = factory("trunk", AdapterConfig())
    assert fp32_adapter is not None
    bf16_cfg = AdapterConfig(precision="bf16", kernel="highpairformer", matmul_precision=None)
    built, skip_reason = _try_build_bf16(factory, "trunk", bf16_cfg, hpf_available=hpf_available)
    modes = {
        "fp32_xla": check_descent_smoke(fp32_adapter, init_sequence, key=key, n_steps=n_steps, stepsize=stepsize),
        "bf16_highpairformer": (
            _skip(skip_reason or "bf16 adapter unavailable")
            if built is None
            else check_descent_smoke(built[0], init_sequence, key=key, n_steps=n_steps, stepsize=stepsize)
        ),
    }
    return _tier_result(3, "descent", t0, "modes", modes)


def run_bundle_tier(
    bundle: ModelBundle, tier: int, *, seed: int = 42, num_directions: int = 2, descent_steps: int = 5
) -> dict[str, Any]:
    """Run one verification tier (1..3) on a loaded ``ModelBundle``."""
    factory, seq, key = _bundle_factory(bundle), bundle.task.init_sequence, jax.random.key(seed)
    if tier == 1:
        return run_tier1_fd(factory, seq, key=key, num_directions=num_directions)
    if tier == 2:
        return run_tier2_parity(factory, seq, key=key)
    if tier == 3:
        return run_tier3_descent(factory, seq, key=key, n_steps=descent_steps)
    raise ValueError(f"unknown tier {tier!r}; expected 1, 2, or 3")
