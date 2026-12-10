import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Literal
from typing import cast as type_cast

import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, DTypeLike

from mufold.nn.kernels import cuda_rt_available, mlx_available

__all__ = [
    "BF16_PAIR_ABOVE",
    "Precision",
    "autocast",
    "bf16_pair_carry",
    "cast",
    "check_precision",
    "compute_dtype",
    "default_precision",
    "dropout_residual",
    "env_threshold",
    "precision_dtype",
    "precision_jit",
    "resolve_precision",
    "threshold_cache_key",
    "with_precision",
]

# Above this token count under precision='bf16', pair representations stay in bf16 instead of widening to fp32.
BF16_PAIR_ABOVE: int = 2048


def env_threshold(env_var: str, default: int) -> int:
    """Read an integer threshold from ``env_var``, falling back to ``default``."""
    raw = os.environ.get(env_var)
    return default if raw is None else int(raw)


def threshold_cache_key() -> tuple[tuple[str, str], ...]:
    """Snapshot of active ``MUFOLD_*_ABOVE`` environment overrides for compilation-cache keying."""
    return tuple(sorted((k, v) for k, v in os.environ.items() if k.startswith("MUFOLD_") and k.endswith("_ABOVE")))


def bf16_pair_carry(n: int, *, precision: "Precision | None" = None) -> bool:
    """True when large-N pair tensors should stay in bf16 (never for fp32 or N <= 2048 by default)."""
    is_bf16 = (compute_dtype() == jnp.bfloat16) if precision is None else (precision == "bf16")
    return is_bf16 and n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)


type Precision = Literal["fp32", "fp16", "bf16"]

_COMPUTE_DTYPE: ContextVar[DTypeLike | None] = ContextVar("mufold_compute_dtype", default=None)
_PRECISION_DTYPES: dict[str, DTypeLike | None] = {"fp32": None, "fp16": jnp.float16, "bf16": jnp.bfloat16}


@contextmanager
def autocast(dtype: DTypeLike | None) -> Generator[None]:
    """Run matmul-shaped ops in `dtype` (None: leave every op in its input dtype)."""
    token = _COMPUTE_DTYPE.set(None if dtype is None else jnp.dtype(dtype))
    try:
        yield
    finally:
        _COMPUTE_DTYPE.reset(token)


def precision_dtype(precision: Precision) -> DTypeLike | None:
    """The :func:`autocast` dtype of a named precision: None (every op in its input dtype) for ``"fp32"``."""
    if precision not in _PRECISION_DTYPES:
        raise ValueError(f"unknown precision {precision!r}: expected 'fp32', 'fp16' or 'bf16'")
    return _PRECISION_DTYPES[precision]


def default_precision(*, non_mlx: Precision | None = None) -> Precision:
    """Default model precision, preserving any model-specific default outside MLX / CUDA RT."""
    if mlx_available() or cuda_rt_available():
        return "bf16"
    return non_mlx or ("fp32" if jax.default_backend() == "cpu" else "bf16")


def check_precision(precision: Precision, *, allow_cpu_bf16: bool = False) -> None:
    """Validate `precision` for the active backend (refusing bf16 on XLA CPU unless `allow_cpu_bf16`)."""
    dtype = precision_dtype(precision)
    if precision == "fp16" and not (mlx_available() or cuda_rt_available()):
        raise ValueError("precision='fp16' requires the MLX or CUDA RT backend")
    if (
        not allow_cpu_bf16
        and dtype is not None
        and jax.default_backend() == "cpu"
        and not (mlx_available() or cuda_rt_available())
    ):
        raise ValueError("precision='bf16' produces NaN on XLA's CPU backend; use 'fp32' on the CPU")


def resolve_precision(
    precision: Precision | None, *, default: Precision | None = None, allow_cpu_bf16: bool = False
) -> Precision:
    if precision is None:
        precision = default if default is not None else default_precision()
    check_precision(precision, allow_cpu_bf16=allow_cpu_bf16)
    return precision


def with_precision(
    fn: Callable[..., Any], *, jit: bool = False, compiler_options: dict[str, Any] | None = None
) -> Callable[..., Any]:
    """Scope inference projections; compiled calls specialize on the effective dtype."""

    def invoke(dtype: DTypeLike | None, args: tuple, kwargs: dict) -> Any:
        with autocast(dtype):
            return fn(*args, **kwargs)

    run = hpf_jax.filter_jit(invoke, compiler_options=compiler_options) if jit else invoke

    @wraps(fn)
    def dispatch(*args: Any, precision: Precision | None = None, **kwargs: Any) -> Any:
        if precision is None:
            # An enclosing autocast (including autocast(None)) takes precedence over the model default.
            dtype = _COMPUTE_DTYPE.get(precision_dtype(default_precision(non_mlx="fp32")))
        else:
            resolved = resolve_precision(precision)
            dtype = jnp.float32 if resolved == "fp32" else precision_dtype(resolved)
        return run(dtype, args, kwargs)

    return dispatch


def precision_jit(fn: Callable[..., Any]) -> Callable[..., Any]:
    return with_precision(fn, jit=True)


def compute_dtype() -> DTypeLike | None:
    """The active autocast dtype, or None outside any :func:`autocast`."""
    return _COMPUTE_DTYPE.get()


def cast[*Ts](*arrays: *Ts) -> tuple[*Ts]:
    dtype = _COMPUTE_DTYPE.get()
    if dtype is None:
        return arrays
    values = type_cast(tuple[Array | None, ...], arrays)
    return type_cast(
        tuple[*Ts],
        tuple(
            a.astype(dtype) if a is not None and a.dtype != dtype and jnp.issubdtype(a.dtype, jnp.floating) else a
            for a in values
        ),
    )


def dropout_residual(update: Array) -> Array:
    """Accumulates the masked residual update in float32."""
    return update.astype(jnp.float32)
