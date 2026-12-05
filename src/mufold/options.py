from dataclasses import replace
from typing import Any, TypedDict, cast

import jax
import numpy as np
from jaxtyping import PRNGKeyArray

from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision

type RandomKey = PRNGKeyArray | int


class PredictionOptions(TypedDict, total=False):
    """Omitted controls retain the model's defaults; counts override native sampler settings."""

    recycling_steps: int | None
    sampling_steps: int | None
    num_samples: int | None
    kernel: TriangleKernel
    precision: Precision | None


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
