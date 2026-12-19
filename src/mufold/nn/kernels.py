from typing import Literal

import jax
from highpairformer import jax as hpf_jax

__all__ = [
    "TriangleKernel",
    "TriangleKernelSpec",
    "check_kernel",
    "highpairformer_available",
    "resolve_kernel",
    "resolve_triattn_kernel",
    "resolve_trimul_kernel",
    "split_triangle_kernels",
]

type TriangleKernel = Literal["auto", "xla", "highpairformer"]
type TriangleKernelSpec = TriangleKernel | tuple[TriangleKernel, TriangleKernel]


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


def highpairformer_available() -> bool:
    """True when a highpairformer backend (CUDA, cuEquivariance, or MLX) can run on this device."""
    return hpf_jax.available()


def resolve_kernel(requested: TriangleKernel, *, supported: bool = True) -> TriangleKernel:
    match requested:
        case "xla":
            return "xla"
        case "auto":
            if not supported or jax.config.jax_default_matmul_precision is not None:
                return "xla"
            return "highpairformer" if highpairformer_available() else "xla"
        case "highpairformer":
            if not highpairformer_available():
                raise RuntimeError(
                    "kernel='highpairformer' cannot run here (no highpairformer backend is active on this device); "
                    "pass kernel='xla'."
                )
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
