"""When a large-N pair should wait in host memory (``highpairformer.jax.host_residual``) instead of on the device.

Decided from shapes and total device memory, never from what happens to be free at trace time, so compiled graphs
stay cacheable.
"""

import math
from typing import Any

import highpairformer.jax as hpf_jax
import jax
import jax.numpy as jnp
from jaxtyping import Array

from mufold.nn.kernels import cuda_rt_available, is_differentiating

__all__ = ["host_stash_needed"]


def _device_capacity() -> int | None:
    """Total memory of the discrete GPU running the stage; None elsewhere (unified memory, CPU) and inside autodiff."""
    if is_differentiating():
        return None
    if cuda_rt_available():
        info = hpf_jax.device_mem_info()
        return None if info is None else info[1]
    if jax.default_backend() == "gpu":
        return (jax.local_devices()[0].memory_stats() or {}).get("bytes_limit")
    return None


def _nbytes(x: Any) -> int:
    return math.prod(x.shape) * jnp.dtype(x.dtype).itemsize


def host_stash_needed(pair: Array | jax.ShapeDtypeStruct, *, live_pairs: int, weights: Any = None) -> bool:
    """Whether ``live_pairs`` arrays like ``pair`` (``[N, N, C]``) overflow the device beside a triangle update.

    Counts the arrays in ``weights`` and the workspace the backend's triangle multiplicative update needs
    (``highpairformer.jax.trimul_workspace_bytes``); when the sum exceeds the device's total memory, one of the pairs
    should wait on the host.
    """
    capacity = _device_capacity()
    if capacity is None:
        return False
    n, c = pair.shape[-2], pair.shape[-1]
    resident = sum(_nbytes(x) for x in jax.tree.leaves(weights) if hasattr(x, "dtype"))
    workspace = hpf_jax.trimul_workspace_bytes(n, c, pair.dtype) or 0
    return live_pairs * _nbytes(pair) + resident + workspace > capacity
