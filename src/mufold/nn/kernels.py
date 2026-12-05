import ctypes
import functools
import os
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType
from typing import Literal

import jax
from highpairformer import jax as hpf_jax

__all__ = [
    "FUSED",
    "TriangleKernel",
    "check_kernel",
    "cuda_dt",
    "cuda_infer",
    "cueq_available",
    "fast_inference",
    "highpairformer_available",
    "load_cueq",
    "load_fused",
    "mlx_available",
    "resolve_kernel",
    "resolve_triattn_kernel",
    "resolve_trimul_kernel",
]

_FAST_INFERENCE: ContextVar[bool | None] = ContextVar("mufold_fast_inference", default=None)


@contextmanager
def fast_inference(enabled: bool | None) -> Generator[None]:
    token = _FAST_INFERENCE.set(enabled)
    hpf = load_highpairformer()
    hpf_cm = hpf.fast_inference(enabled) if hpf is not None and hasattr(hpf, "fast_inference") else None
    if hpf_cm is not None:
        hpf_cm.__enter__()
    try:
        yield
    finally:
        if hpf_cm is not None:
            hpf_cm.__exit__(None, None, None)
        _FAST_INFERENCE.reset(token)


def _is_differentiating() -> bool:
    from jax._src import core
    from jax._src.interpreters import ad

    trace = core.trace_ctx.trace
    while trace is not None:
        if isinstance(trace, (ad.JVPTrace, ad.LinearizeTrace)):
            return True
        trace = getattr(trace, "parent_trace", None)
    return False


def _fast_inference_allowed() -> bool:
    override = _FAST_INFERENCE.get()
    if override is not None:
        return override
    return not _is_differentiating()


type TriangleKernel = Literal["auto", "xla", "cueq", "highpairformer"]
FUSED = ("cueq", "highpairformer")


def mlx_available() -> bool:
    return hpf_jax.active_backend() == "mlx"


def check_kernel(kernel: TriangleKernel) -> TriangleKernel:
    """Validate a kernel name without checking backend or shape availability."""
    if kernel not in ("auto", "xla", "cueq", "highpairformer"):
        raise ValueError(f"unknown triangle kernel {kernel!r}")
    return kernel


# CUDA libraries that cuequivariance's native ops link against without RPATH (cuBLASLt before cuBLAS).
_CUEQ_DEPENDENCIES = ("libnvrtc.so.[0-9]*", "libcublasLt.so.[0-9]*", "libcublas.so.[0-9]*")


def _preload_cuda_libraries() -> None:
    """Preload pip-installed NVIDIA shared libraries globally so ``libcue_ops.so`` resolves them."""
    try:
        import nvidia  # ty: ignore[unresolved-import]
    except ImportError:
        return
    roots = [Path(root) for root in nvidia.__path__]
    lib_dirs = [d for root in roots for d in (*root.glob("*/lib"), *root.glob("*/*/lib"))]
    for pattern in _CUEQ_DEPENDENCIES:
        for path in sorted(p for d in lib_dirs for p in d.glob(pattern)):
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue


@functools.cache
def load_cueq() -> ModuleType | None:
    """Import ``cuequivariance_jax`` if installed, else return None."""
    _preload_cuda_libraries()
    try:
        import cuequivariance_jax  # ty: ignore[unresolved-import]
    except ImportError:
        return None
    _memoize_cueq_kernel_lookup()
    return cuequivariance_jax


def _memoize_cueq_kernel_lookup() -> None:
    """Cache cuEquivariance's Triton dual-GEMM lookup and skip its unused 1.6M-entry AOT table."""
    try:
        from cuequivariance_jax.triangle import (  # ty: ignore[unresolved-import]
            _sigmoid_gated_dual_gemm as gemm,
        )
    except ImportError:
        return
    lookup = getattr(gemm, "_get_autotuned_kernel", None)
    if not callable(lookup) or hasattr(lookup, "cache_info"):
        return
    if os.environ.get("CUEQ_TRITON_TUNING") == "AOT":
        gemm._get_autotuned_kernel = functools.cache(lookup)
        return

    def without_table(is_forward: bool) -> object:
        table = (32, 2048 * 2048 + 1, 32)
        gemm.range = lambda *args: range(0) if args == table else range(*args)
        try:
            return lookup(is_forward)
        finally:
            del gemm.range

    gemm._get_autotuned_kernel = functools.cache(without_table)


@functools.cache
def cueq_available() -> bool:
    """True when ``cuequivariance_jax`` and Triton are available on a CUDA device."""
    if load_cueq() is None or not any(d.platform == "gpu" for d in jax.devices()):
        return False
    try:
        import triton  # noqa: F401  # ty: ignore[unresolved-import]
    except ImportError:
        return False
    return True


@functools.cache
def load_highpairformer() -> ModuleType | None:
    try:
        import highpairformer.kernels.cuda as cuda
    except ModuleNotFoundError as exc:
        if exc.name not in ("highpairformer.kernels.cuda", "highpairformer.kernels", "highpairformer"):
            raise
        return None
    return cuda


def highpairformer_available() -> bool:
    """True when a highpairformer backend (CUDA or MLX) can run on this device."""
    return hpf_jax.available()


def load_fused(which: str) -> ModuleType:
    module = hpf_jax if which == "highpairformer" else load_cueq()
    if module is None:
        raise RuntimeError(f"kernel {which!r} is not importable here")
    return module


def cuda_infer(requested: TriangleKernel = "auto") -> ModuleType | None:
    """Return `highpairformer.kernels.cuda.infer` when accelerated pair-block kernels should run, else None."""
    if requested not in ("auto", "highpairformer") or _explicit_matmul_precision() or not _fast_inference_allowed():
        return None
    hpf = load_highpairformer()
    mod = getattr(hpf, "infer", None) if hpf is not None else None
    return mod if mod is not None and mod.infer_available() else None


def cuda_dt() -> ModuleType | None:
    if _explicit_matmul_precision() or not _fast_inference_allowed():
        return None
    hpf = load_highpairformer()
    mod = getattr(hpf, "infer", None) if hpf is not None else None
    return mod if mod is not None and mod.dt_available() else None


def _explicit_matmul_precision() -> bool:
    return jax.config.jax_default_matmul_precision is not None


def resolve_kernel(requested: TriangleKernel, *, supported: bool = True) -> TriangleKernel:
    match requested:
        case "xla":
            return "xla"
        case "auto":
            if not supported or _explicit_matmul_precision():
                return "xla"
            if highpairformer_available():
                return "highpairformer"
            return "cueq" if cueq_available() else "xla"
        case "highpairformer":
            if not highpairformer_available():
                hpf = load_highpairformer()
                why = "highpairformer CUDA kernels are not installed" if hpf is None else hpf.availability()
                raise RuntimeError(f"kernel='highpairformer' cannot run here ({why}); pass kernel='xla'.")
            if not supported:
                raise RuntimeError(
                    "kernel='highpairformer' was requested but this layer's shape is outside "
                    "the fused kernel's supported range; pass kernel='xla'."
                )
            return "highpairformer"
        case "cueq":
            if not cueq_available():
                raise RuntimeError(
                    "kernel='cueq' requires cuequivariance_jax and triton on a CUDA device; "
                    "install the 'cuda13' extra, or pass kernel='xla'."
                )
            if not supported:
                raise RuntimeError(
                    "kernel='cueq' was requested but this layer's shape is outside "
                    "the fused kernel's supported range; pass kernel='xla'."
                )
            return "cueq"
        case _:
            raise ValueError(f"unknown triangle kernel {requested!r}")


def resolve_trimul_kernel(
    requested: TriangleKernel,
    z: jax.Array,
    *,
    c_hidden: int,
    has_bias: bool = False,
    fast_variance: bool = False,
    supported: bool = True,
) -> TriangleKernel:
    """Resolve the triangle-multiplication kernel for ``z`` across highpairformer (CUDA/MLX), cuEq, and XLA."""
    c_z = int(z.shape[-1])
    can_fuse = supported and (
        hpf_jax.supports_trimul(z, c_hidden=c_hidden, has_bias=has_bias, fast_variance=fast_variance)
        if requested != "cueq" and highpairformer_available()
        else (c_z == c_hidden and c_z % 32 == 0)
    )
    return resolve_kernel(requested, supported=can_fuse)


def resolve_triattn_kernel(
    requested: TriangleKernel,
    x: jax.Array,
    *,
    head_dim: int,
    masked: bool = False,
    inf: float = 1e9,
    supported: bool = True,
) -> TriangleKernel:
    """Resolve the triangle-attention kernel for ``x`` across highpairformer (CUDA/MLX), cuEq, and XLA."""
    can_fuse = supported and (
        hpf_jax.supports_triangle_attention(
            x.dtype,
            head_dim,
            ndim=x.ndim,
            square=x.shape[-3] == x.shape[-2],
            masked=masked,
            inf=inf,
        )
        if requested != "cueq" and highpairformer_available()
        else True
    )
    return resolve_kernel(requested, supported=can_fuse)
