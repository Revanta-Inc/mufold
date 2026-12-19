from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypedDict, cast

import jax
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import PRNGKeyArray

from mufold.nn.kernels import TriangleKernel, TriangleKernelSpec, check_kernel
from mufold.nn.precision import Precision
from mufold.padding import PadTo
from mufold.soft import SoftInputs

__all__ = [
    "PredictionOptions",
    "RandomKey",
    "pack_triangle_kernel",
    "random_key",
    "random_seed",
    "resolve_triangle_kernels",
    "sampling_config",
    "should_keep_confidence_logits",
    "validate_fold_options",
]

type RandomKey = PRNGKeyArray | int


class PredictionOptions(TypedDict, total=False):
    """Omitted controls retain the model's defaults; counts override native sampler settings."""

    recycling_steps: int | None
    sampling_steps: int | None
    num_samples: int | None
    kernel: TriangleKernel | None
    trimul_kernel: TriangleKernel | None
    triattn_kernel: TriangleKernel | None
    precision: Precision | None
    keep_confidence_logits: bool | None
    pad_to: PadTo | None
    soft_inputs: SoftInputs | None


def validate_fold_options(options: Mapping[str, Any], cls: type[Any]) -> None:
    allowed = getattr(cls, "__optional_keys__", frozenset()) | getattr(cls, "__required_keys__", frozenset())
    unknown = options.keys() - allowed
    if unknown:
        raise TypeError(f"unexpected prediction options: {', '.join(sorted(unknown))}")


def resolve_triangle_kernels(options: Mapping[str, Any]) -> tuple[TriangleKernel, TriangleKernel]:
    """Resolve ``(trimul_kernel, triattn_kernel)`` from ``options``, falling back to ``kernel`` or ``'auto'``."""
    base = options.get("kernel")
    kernel = check_kernel("auto" if base is None else base)
    trimul = options.get("trimul_kernel")
    triattn = options.get("triattn_kernel")
    return (
        check_kernel(kernel if trimul is None else trimul),
        check_kernel(kernel if triattn is None else triattn),
    )


def pack_triangle_kernel(options: Mapping[str, Any]) -> TriangleKernelSpec:
    """Resolve options to a single kernel when equal, else ``(trimul_kernel, triattn_kernel)``."""
    tm, ta = resolve_triangle_kernels(options)
    return tm if tm == ta else (tm, ta)


def should_keep_confidence_logits(options: Mapping[str, Any]) -> bool:
    """Whether to materialize confidence logits; defaults to ``True`` only under differentiation."""
    explicit = options.get("keep_confidence_logits")
    if explicit is not None:
        return bool(explicit)
    return hpf_jax.is_differentiating()


def random_key(value: RandomKey) -> PRNGKeyArray:
    if isinstance(value, bool):
        raise ValueError("key must be a JAX random key or an integer seed")
    if isinstance(value, (int, np.integer)):
        return jax.random.key(int(value))
    if jax.random.key_data(value).ndim != 1:
        raise ValueError("key must be a single JAX random key")
    return value


def random_seed(value: RandomKey) -> int:
    """Derive a host featurization seed from a key, for native pipelines that require integers."""
    return int(jax.random.randint(random_key(value), (), 0, np.iinfo(np.int32).max))


def sampling_config[Config](
    config: Config,
    *,
    sampling_steps: int | None = None,
    num_samples: int | None = None,
    steps: str = "num_steps",
    samples: str = "num_samples",
) -> Config:
    updates: dict[str, Any] = {}
    for name, field, override in (("sampling_steps", steps, sampling_steps), ("num_samples", samples, num_samples)):
        value = getattr(config, field) if override is None else override
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        if override is not None:
            updates[field] = override
    return replace(cast(Any, config), **updates) if updates else config
