from typing import Any

import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, DTypeLike, Float

from mufold.nn.kernels import _fast_inference_allowed

__all__ = ["fused_swiglu_supported", "swiglu_transition", "swiglu_transition_reference"]


def fused_swiglu_supported(dtype: Any, channels: int, w12: Array, w3: Array) -> bool:
    return (
        _fast_inference_allowed()
        and jax.config.jax_default_matmul_precision is None
        and hpf_jax.supports_swiglu(dtype, channels, w12, w3)
    )


def swiglu_transition_reference(
    x: Float[Array, "... c"],
    norm_weight: Float[Array, " c"],
    norm_bias: Float[Array, " c"],
    w12: Float[Array, "two_h c"],
    w3: Float[Array, "c h"],
    eps: float,
    residual: bool,
    *,
    matmul_dtype: DTypeLike | None = None,
) -> Float[Array, "... c"]:
    comp = x.dtype if matmul_dtype is None else jnp.dtype(matmul_dtype)
    x32 = x.astype(jnp.float32)
    mean = x32.mean(-1, keepdims=True)
    centered = x32 - mean
    normed = centered * jax.lax.rsqrt(jnp.mean(jnp.square(centered), -1, keepdims=True) + eps)
    normed = (normed * norm_weight.astype(jnp.float32) + norm_bias.astype(jnp.float32)).astype(comp)
    x1, x2 = jnp.split(normed @ w12.astype(comp).T, 2, axis=-1)
    update = (jax.nn.silu(x1) * x2).astype(comp) @ w3.astype(comp).T
    return (x + update.astype(x.dtype)) if residual else update.astype(comp)


def swiglu_transition(
    x: Float[Array, "... c"],
    norm_weight: Float[Array, " c"],
    norm_bias: Float[Array, " c"],
    w12: Float[Array, "two_h c"],
    w3: Float[Array, "c h"],
    *,
    eps: float = 1e-5,
    residual: bool = True,
    update: Float[Array, "... c"] | None = None,
    matmul_dtype: DTypeLike | None = None,
) -> Float[Array, "... c"]:
    """`x + w3(silu(x1) * x2)` (or the update alone), `[x1 | x2] = w12(LayerNorm(x))`, weights torch-style."""
    comp = x.dtype if matmul_dtype is None else jnp.dtype(matmul_dtype)
    stream_dtype = x.dtype if update is None else jnp.result_type(x.dtype, update.dtype)
    if (
        x.size > 0
        and jnp.dtype(stream_dtype) in (jnp.bfloat16, jnp.float16, jnp.float32)
        and fused_swiglu_supported(comp, x.shape[-1], w12, w3)
    ):
        return hpf_jax.swiglu_transition(
            x, norm_weight, norm_bias, w12, w3, eps=eps, residual=residual, update=update, matmul_dtype=comp
        )
    x_s = x.astype(stream_dtype) if update is None else (x.astype(stream_dtype) + update.astype(stream_dtype))
    return swiglu_transition_reference(x_s, norm_weight, norm_bias, w12, w3, eps, residual, matmul_dtype=comp)
