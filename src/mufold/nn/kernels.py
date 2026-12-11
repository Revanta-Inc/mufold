import functools
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from types import ModuleType
from typing import Any, Literal

import jax
from highpairformer import jax as hpf_jax

__all__ = [
    "TriangleKernel",
    "TriangleKernelSpec",
    "check_kernel",
    "cuda_dt",
    "cuda_dt_for_attention",
    "cuda_dt_op",
    "cuda_infer",
    "cuda_rt_available",
    "fast_inference",
    "fast_inference_state",
    "highpairformer_available",
    "is_differentiating",
    "is_stage_array",
    "mlx_available",
    "resolve_kernel",
    "resolve_triattn_kernel",
    "resolve_trimul_kernel",
    "split_triangle_kernels",
    "stage_backend_available",
    "supports_biased_attention",
    "windowed_biased_attention_op",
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


def is_differentiating() -> bool:
    return _is_differentiating()


def _infer_available(mod: ModuleType | None) -> bool:
    if mod is None:
        return False
    pred = getattr(mod, "available", None) or getattr(mod, "infer_available", None)
    return bool(callable(pred) and pred())


def _dt_available(mod: ModuleType | None) -> bool:
    if mod is None:
        return False
    pred = getattr(mod, "supports_diffusion_transformer", None) or getattr(mod, "dt_available", None)
    return bool(callable(pred) and pred())


def _cuda_rt_backend() -> bool:
    """Raw check for highpairformer's CUDA stage runtime, ignoring AD and fast_inference state."""
    return hpf_jax.active_backend() == "cuda_rt"


def _has_fast_inference_backend() -> bool:
    if _cuda_rt_backend():
        return True
    if jax.default_backend() != "gpu":
        return False
    hpf = load_highpairformer()
    if hpf is None:
        return False
    mod = getattr(hpf, "infer", None)
    return hasattr(hpf, "fast_inference") or _infer_available(mod) or _dt_available(mod)


def fast_inference_state() -> bool:
    """Effective fast-inference flag for cache keying (False off CUDA)."""
    return _has_fast_inference_backend() and _fast_inference_allowed()


def _fast_inference_allowed() -> bool:
    override = _FAST_INFERENCE.get()
    if override is not None:
        return override
    return not _is_differentiating()


type TriangleKernel = Literal["auto", "xla", "highpairformer"]
type TriangleKernelSpec = TriangleKernel | tuple[TriangleKernel, TriangleKernel]


def mlx_available() -> bool:
    return hpf_jax.active_backend() == "mlx"


def cuda_rt_available() -> bool:
    """True when highpairformer's CUDA stage runtime is active and inference-only kernels are allowed."""
    return _cuda_rt_backend() and not _is_differentiating() and _fast_inference_allowed()


def stage_backend_available() -> bool:
    """True when highpairformer runs whole stages lazily on GPU (MLX or CUDA stage runtime)."""
    return hpf_jax.active_backend() in ("mlx", "cuda_rt")


def is_stage_array(leaf: Any) -> bool:
    """True when ``leaf`` is a backend-resident array from a highpairformer stage runtime."""
    if hpf_jax.is_mlx_array(leaf):
        return True
    is_cuda = getattr(hpf_jax, "is_cuda_array", None)
    return bool(is_cuda is not None and is_cuda(leaf))


def check_kernel(kernel: TriangleKernel) -> TriangleKernel:
    """Validate a kernel name without checking backend or shape availability."""
    if kernel not in ("auto", "xla", "highpairformer"):
        raise ValueError(f"unknown triangle kernel {kernel!r}")
    return kernel


def split_triangle_kernels(kernel: TriangleKernelSpec) -> tuple[TriangleKernel, TriangleKernel]:
    """Unpack a single kernel or ``(trimul_kernel, triattn_kernel)`` pair."""
    if isinstance(kernel, tuple):
        return check_kernel(kernel[0]), check_kernel(kernel[1])
    k = check_kernel(kernel)
    return k, k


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
    """True when a highpairformer backend (CUDA, cuEquivariance, or MLX) can run on this device."""
    return hpf_jax.available()


def cuda_infer(requested: TriangleKernel = "auto") -> ModuleType | None:
    """Return `highpairformer.kernels.cuda.infer` when accelerated pair-block kernels should run, else None."""
    if requested not in ("auto", "highpairformer") or _explicit_matmul_precision() or not _fast_inference_allowed():
        return None
    hpf = load_highpairformer()
    mod = getattr(hpf, "infer", None) if hpf is not None else None
    return mod if _infer_available(mod) else None


def cuda_dt() -> ModuleType | None:
    if _explicit_matmul_precision() or not _fast_inference_allowed():
        return None
    hpf = load_highpairformer()
    mod = getattr(hpf, "infer", None) if hpf is not None else None
    return mod if _dt_available(mod) else None


def cuda_dt_for_attention(head_dim: int = 48) -> ModuleType | None:
    """Return ``cuda_dt()`` when fused DT attention can run (cuDNN on GPU or CUDA stage runtime)."""
    if not ((jax.default_backend() == "gpu" and head_dim % 8 == 0 and head_dim <= 128) or cuda_rt_available()):
        return None
    return cuda_dt()


def cuda_dt_op(
    flag: str,
    op: str,
    *,
    flag_kwargs: dict[str, Any] | None = None,
) -> Any | None:
    """Return an optional fused op from ``cuda_dt()`` when its capability predicate is present and True."""
    dt = cuda_dt()
    if dt is None:
        return None
    pred = getattr(dt, flag, None)
    fn = getattr(dt, op, None)
    if callable(pred) and callable(fn):
        return fn if (pred(**flag_kwargs) if flag_kwargs else pred()) else None
    return None


def _explicit_matmul_precision() -> bool:
    return jax.config.jax_default_matmul_precision is not None


def supports_biased_attention(dtype: Any, head_dim: int, *, allow_mlx: bool = True) -> bool:
    """True when ``hpf_jax.biased_attention`` supports ``(dtype, head_dim)`` in the current scope."""
    if _explicit_matmul_precision():
        return False
    if allow_mlx and mlx_available():
        return head_dim <= 128
    return cuda_rt_available() and hpf_jax.supports_triangle_attention(dtype, head_dim)


def windowed_biased_attention_op() -> Any | None:
    """Return ``hpf_jax.windowed_biased_attention`` when available on the installed highpairformer."""
    return getattr(hpf_jax, "windowed_biased_attention", None)


def resolve_kernel(requested: TriangleKernel, *, supported: bool = True) -> TriangleKernel:
    match requested:
        case "xla":
            return "xla"
        case "auto":
            if not supported or _explicit_matmul_precision():
                return "xla"
            return "highpairformer" if highpairformer_available() else "xla"
        case "highpairformer":
            if not highpairformer_available():
                hpf = load_highpairformer()
                why = (
                    hpf.availability()
                    if hpf is not None
                    else "no highpairformer backend (CUDA, cuEquivariance, or MLX) is active on this device"
                )
                raise RuntimeError(f"kernel='highpairformer' cannot run here ({why}); pass kernel='xla'.")
            if not supported:
                raise RuntimeError(
                    "kernel='highpairformer' was requested but this layer's shape is outside "
                    "the fused kernel's supported range; pass kernel='xla'."
                )
            return "highpairformer"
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
    """Resolve the triangle-multiplication kernel for ``z`` across highpairformer (CUDA/cuEq/MLX) and XLA."""
    can_fuse = (
        supported
        and highpairformer_available()
        and hpf_jax.supports_trimul(z, c_hidden=c_hidden, has_bias=has_bias, fast_variance=fast_variance)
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
    """Resolve the triangle-attention kernel for ``x`` across highpairformer (CUDA/cuEq/MLX) and XLA."""
    can_fuse = (
        supported
        and highpairformer_available()
        and hpf_jax.supports_triangle_attention(
            x.dtype,
            head_dim,
            ndim=x.ndim,
            square=x.shape[-3] == x.shape[-2],
            masked=masked,
            inf=inf,
        )
    )
    return resolve_kernel(requested, supported=can_fuse)
