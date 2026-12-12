"""Shared numerical metrics, constants, and evaluation helpers for gradient verification."""

from __future__ import annotations

import math
import time
from typing import Any, Protocol

import jax
import numpy as np

from benchmarks.gradients._adapters import AdapterConfig
from mufold.design.evaluation import StructureDesignLoss
from mufold.nn.kernels import fast_inference

# Gate thresholds across the 3 verification tiers.
FD_DEFAULT_EPSILONS: tuple[float, ...] = (3e-3, 1e-3)
FD_REL_TOL: float = 0.02
FD_COS_MIN: float = 0.999
FD_GRAD_JIT_COS_MIN: float = 0.9999
FD_GRAD_JIT_REL_L2_MAX: float = 1e-3

PARITY_HPF_VS_XLA_COS_MIN: float = 0.995
PARITY_HPF_VS_XLA_NORM_RANGE: tuple[float, float] = (0.95, 1.05)
PARITY_BF16_VS_FP32_COS_MIN_TRUNK: float = 0.99
PARITY_BF16_VS_FP32_COS_MIN_DIFFUSION: float = 0.95
PARITY_BF16_VS_FP32_NORM_RANGE: tuple[float, float] = (0.85, 1.15)


class AdapterFactory(Protocol):
    """Build a ``StructureDesignLoss`` for a given ``(path, config)`` pair."""

    def __call__(self, path: str, config: AdapterConfig) -> StructureDesignLoss | None: ...


def finite_float(value: float | np.floating[Any] | jax.Array) -> float | None:
    scalar = float(value)
    return scalar if math.isfinite(scalar) else None


def vector_cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    if not (np.isfinite(a64).all() and np.isfinite(b64).all()):
        return None
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.clip(np.dot(a64, b64) / (na * nb), -1.0, 1.0))


def gradient_metrics(candidate: Any, reference: Any) -> dict[str, Any]:
    """Compute float64 cosine, norm ratio, relative L2, max abs error, and finiteness."""
    cand = np.asarray(candidate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    finite = bool(np.isfinite(cand).all() and np.isfinite(ref).all())
    if not finite:
        return {
            "finite": False,
            "cand_norm": finite_float(np.linalg.norm(cand)),
            "ref_norm": finite_float(np.linalg.norm(ref)),
            "cosine": None,
            "norm_ratio": None,
            "rel_l2": None,
            "max_abs": None,
        }
    cand_norm = float(np.linalg.norm(cand))
    ref_norm = float(np.linalg.norm(ref))
    diff = cand - ref
    return {
        "finite": True,
        "cand_norm": cand_norm,
        "ref_norm": ref_norm,
        "cosine": vector_cosine(cand, ref),
        "norm_ratio": (cand_norm / ref_norm) if ref_norm > 0.0 else (1.0 if cand_norm == 0.0 else None),
        "rel_l2": float(np.linalg.norm(diff)) / max(ref_norm, 1e-12),
        "max_abs": float(np.max(np.abs(diff), initial=0.0)),
    }


def eval_value_and_grad(
    adapter: StructureDesignLoss,
    sequence: jax.Array,
    *,
    key: jax.Array,
    coordinates: jax.Array | None = None,
) -> tuple[float, np.ndarray, float]:
    """Run ``jax.jit(jax.value_and_grad(...))`` on ``adapter.evaluate_one`` and return ``(val, grad, wall_s)``."""

    def scalar_forward(seq: jax.Array) -> jax.Array:
        val, _ = adapter.evaluate_one(seq, key=key, coordinates=coordinates)
        return val

    @jax.jit
    def vag(seq: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.value_and_grad(scalar_forward)(seq)

    t0 = time.perf_counter()
    with fast_inference(False):
        val, grad = vag(sequence)
        val_h, grad_h = jax.device_get((val, grad))
    return float(val_h), np.asarray(grad_h, dtype=np.float32), time.perf_counter() - t0


def skip_record(reason: str) -> dict[str, Any]:
    return {"status": "skipped", "passed": True, "skip_reason": reason}


def bf16_unsupported_reason(exc: Exception) -> str | None:
    msg = str(exc).lower()
    if "bfloat16" in msg or "bf16" in msg or "cpu" in msg:
        return f"bf16 unsupported on this device: {exc}"
    return None
