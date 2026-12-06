from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype
from mufold.nn.scan import Stacked
from mufold.nn.swiglu import fused_swiglu_supported, swiglu_transition

__all__ = ["INTERMEDIATE_BUDGET", "PairTransition", "Transition", "pack_transitions"]

# Target size of the two expanded SwiGLU projections per row chunk.
INTERMEDIATE_BUDGET: int = 64 << 20


def _swiglu_apply(x: Array, norm: LayerNorm | None, w12: Array, fc3: Linear) -> Array:
    y = x if norm is None else norm(x)
    hidden = w12.shape[-2] // 2
    y, weight = cast(y, w12)
    ab = y @ weight.T
    return fc3(jax.nn.silu(ab[..., :hidden]) * ab[..., hidden:])


def _swiglu_chunked(
    x: Array,
    norm: LayerNorm | None,
    w12: Array,
    fc3: Linear,
    chunk_size: int | None,
    *,
    residual: bool = False,
) -> Array:
    if chunk_size is not None and chunk_size < 0:
        raise ValueError("chunk_size must be non-negative")
    if chunk_size == 0:
        out = _swiglu_apply(x, norm, w12, fc3)
        return x + out if residual else out
    rows = x.size // x.shape[-1]
    if chunk_size is None:
        hidden = w12.shape[-2] // 2
        dtype = compute_dtype() or jnp.result_type(x.dtype, w12.dtype)
        limit = max(1, INTERMEDIATE_BUDGET // (2 * hidden * jnp.dtype(dtype).itemsize))
        chunk_size = 1 << (limit.bit_length() - 1)
    if rows <= chunk_size:
        out = _swiglu_apply(x, norm, w12, fc3)
        return x + out if residual else out
    flat = x.reshape(rows, x.shape[-1])
    full_rows = (rows // chunk_size) * chunk_size
    chunks = flat[:full_rows].reshape(-1, chunk_size, x.shape[-1])
    body = jax.checkpoint(
        (lambda a: a + _swiglu_apply(a, norm, w12, fc3)) if residual else (lambda a: _swiglu_apply(a, norm, w12, fc3)),
        prevent_cse=False,
    )
    out = jax.lax.map(body, chunks).reshape(full_rows, -1)
    if full_rows != rows:
        out = jnp.concatenate((out, body(flat[full_rows:])), axis=0)
    return out.reshape(*x.shape[:-1], out.shape[-1])


class PairTransition(eqx.Module):
    layer_norm: LayerNorm
    linear_1: Linear
    linear_2: Linear

    def __init__(self, c_z: int, n: int, *, key: PRNGKeyArray) -> None:
        k1, k2 = jax.random.split(key)
        self.layer_norm = LayerNorm(c_z)
        self.linear_1 = Linear(c_z, n * c_z, key=k1, initializer="relu")
        self.linear_2 = Linear(n * c_z, c_z, key=k2, initializer="final")

    def __call__(self, z: Array, mask: Array | None = None, *, chunk_size: int | None = None) -> Array:
        if chunk_size is not None and chunk_size < 0:
            raise ValueError("chunk_size must be non-negative")

        def apply_slab(a: Array) -> Array:
            return self.linear_2(jax.nn.relu(self.linear_1(self.layer_norm(a))))

        rows = z.size // z.shape[-1]
        if chunk_size == 0:
            out = apply_slab(z)
        else:
            if chunk_size is None:
                hidden = self.linear_1.out_features
                dtype = compute_dtype() or jnp.result_type(z.dtype, self.linear_1.weight.dtype)
                limit = max(1, INTERMEDIATE_BUDGET // max(1, hidden * jnp.dtype(dtype).itemsize))
                chunk_size = 1 << (limit.bit_length() - 1)
            if rows <= chunk_size:
                out = apply_slab(z)
            else:
                flat = z.reshape(rows, z.shape[-1])
                full_rows = (rows // chunk_size) * chunk_size
                chunks = flat[:full_rows].reshape(-1, chunk_size, z.shape[-1])
                body = jax.checkpoint(apply_slab, prevent_cse=False)
                mapped = jax.lax.map(body, chunks).reshape(full_rows, -1)
                if full_rows != rows:
                    mapped = jnp.concatenate((mapped, body(flat[full_rows:])), axis=0)
                out = mapped.reshape(*z.shape[:-1], mapped.shape[-1])
        return out if mask is None else out * mask[..., None]


def _fused_swiglu(
    x: Array,
    norm: LayerNorm | None,
    w12: Array,
    fc3: Linear,
    *,
    kernel: TriangleKernel,
    residual: bool,
    update: Array | None,
) -> Array | None:
    if kernel == "xla" or norm is None or norm.weight is None or norm.bias is None or fc3.precision is not None:
        return None
    dtype = compute_dtype() or x.dtype
    if not fused_swiglu_supported(dtype, x.shape[-1], w12, fc3.weight):
        return None
    return swiglu_transition(
        x,
        norm.weight,
        norm.bias,
        w12,
        fc3.weight,
        eps=norm.eps,
        residual=residual,
        update=update,
        matmul_dtype=dtype,
    )


class Transition(eqx.Module):
    """SwiGLU two-layer MLP: ``fc3(silu(fc1(x)) * fc2(x))`` on the normalized input."""

    norm: LayerNorm | None
    fc1: Linear
    fc2: Linear
    fc3: Linear

    def __init__(
        self, dim: int, hidden: int, out_dim: int | None = None, *, key: PRNGKeyArray, use_norm: bool = True
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.norm = LayerNorm(dim) if use_norm else None
        self.fc1 = linear(dim, hidden, k1)
        self.fc2 = linear(dim, hidden, k2)
        self.fc3 = linear(hidden, out_dim or dim, k3, init="final")

    def __call__(
        self,
        x: Float[Array, "... d"],
        *,
        kernel: TriangleKernel = "xla",
        residual: bool = False,
        update: Float[Array, "... d"] | None = None,
        chunk_size: int | None = None,
    ) -> Float[Array, "... d"]:
        w12 = jnp.concatenate([self.fc1.weight, self.fc2.weight])
        if kernel != "xla" and self.fc1.precision is None and self.fc2.precision is None:
            fused = _fused_swiglu(x, self.norm, w12, self.fc3, kernel=kernel, residual=residual, update=update)
            if fused is not None:
                return fused
        if update is not None:
            x = x + update
        # fc1 and fc2 read the same input, so run them as one GEMM; row-chunk
        # large inputs (e.g. deep MSA streams) so the expanded projection stays
        # within INTERMEDIATE_BUDGET.
        return _swiglu_chunked(x, self.norm, w12, self.fc3, chunk_size, residual=residual)


class PackedTransition(eqx.Module):
    """Runtime SwiGLU view with the two input projections concatenated once."""

    norm: LayerNorm | None
    fc12_weight: Array | np.ndarray
    fc3: Linear

    def __init__(self, source: Transition) -> None:
        self.norm, self.fc3 = source.norm, source.fc3
        xp = np if isinstance(source.fc1.weight, np.ndarray) else jnp
        self.fc12_weight = xp.concatenate([source.fc1.weight, source.fc2.weight], axis=-2)

    def __call__(
        self,
        x: Array,
        *,
        kernel: TriangleKernel = "xla",
        residual: bool = False,
        update: Array | None = None,
        chunk_size: int | None = None,
    ) -> Array:
        w12 = jnp.asarray(self.fc12_weight)
        if kernel != "xla":
            fused = _fused_swiglu(x, self.norm, w12, self.fc3, kernel=kernel, residual=residual, update=update)
            if fused is not None:
                return fused
        if update is not None:
            x = x + update
        return _swiglu_chunked(x, self.norm, w12, self.fc3, chunk_size, residual=residual)


def pack_transitions(tree: Any) -> Any:
    def convert(node: Any) -> Any:
        if isinstance(node, Transition):
            return PackedTransition(node)
        if isinstance(node, Stacked):
            combined = pack_transitions(eqx.combine(node.params, node.static))
            params, static = eqx.partition(combined, eqx.is_array)
            return Stacked(params, static, node.checkpoint_indices)
        return node

    return jax.tree.map(convert, tree, is_leaf=lambda x: isinstance(x, (Transition, Stacked)))
