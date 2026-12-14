import copy

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.chunk import map_flat_rows
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype
from mufold.nn.swiglu import fused_swiglu_supported, swiglu_transition

__all__ = ["INTERMEDIATE_BUDGET", "Transition"]

# Target size of the two expanded projections of one row slab, not a limit on
# total live memory.
INTERMEDIATE_BUDGET: int = 64 << 20


class Transition(eqx.Module):
    layernorm1: LayerNorm
    linear_no_bias_a: Linear
    linear_no_bias_b: Linear
    linear_no_bias: Linear
    stacked_ab: Array | None = None

    def __init__(self, c_in: int, n: int, *, key: PRNGKeyArray) -> None:
        key_a, key_b, key_out = jax.random.split(key, 3)
        self.layernorm1 = LayerNorm(c_in)
        self.linear_no_bias_a = Linear(c_in, n * c_in, key=key_a, use_bias=False, initializer="relu")
        self.linear_no_bias_b = Linear(c_in, n * c_in, key=key_b, use_bias=False, initializer="relu")
        self.linear_no_bias = Linear(n * c_in, c_in, key=key_out, use_bias=False, initializer="zeros")

    def with_stacked_ab(self) -> "Transition":
        """This transition with both expansions' weights concatenated once (also on a stack of transitions)."""
        stacked = jnp.concatenate([self.linear_no_bias_a.weight, self.linear_no_bias_b.weight], axis=-2)
        # Not eqx.tree_at: the field is None, which it cannot tell apart from the other None nodes of a partition.
        new = copy.copy(self)
        object.__setattr__(new, "stacked_ab", stacked)
        return new

    def __call__(
        self,
        x: Float[Array, "... c"],
        *,
        chunk_size: int | None = None,
        kernel: TriangleKernel = "xla",
        residual: bool = False,
        update: Float[Array, "... c"] | None = None,
    ) -> Float[Array, "... c"]:
        if chunk_size is not None and chunk_size < 0:
            raise ValueError("chunk_size must be non-negative")
        fused = self._fused(x, residual, update=update) if kernel != "xla" else None
        if fused is not None:
            return fused
        if update is not None:
            x = x + update
        if chunk_size == 0:
            out = self._apply(x)
            return x + out if residual else out
        return self._chunked(x, chunk_size, residual=residual)

    def _weights(self) -> tuple[Array, Array] | None:
        """``(w12, w3)`` as the fused kernel takes them, or None when a projection keeps its own precision."""
        a, b, out = self.linear_no_bias_a, self.linear_no_bias_b, self.linear_no_bias
        if any(lin.precision is not None for lin in (a, b, out)):
            return None
        stacked = jnp.concatenate([a.weight, b.weight]) if self.stacked_ab is None else self.stacked_ab
        return stacked, out.weight

    def _fused(
        self, x: Float[Array, "... c"], residual: bool, *, update: Float[Array, "... c"] | None = None
    ) -> Float[Array, "... c"] | None:
        weights, norm = self._weights(), self.layernorm1
        dtype = compute_dtype() or x.dtype
        if weights is None or norm.weight is None or norm.bias is None:
            return None
        if not fused_swiglu_supported(dtype, x.shape[-1], *weights):
            return None
        return swiglu_transition(
            x, norm.weight, norm.bias, *weights, eps=norm.eps, residual=residual, update=update, matmul_dtype=dtype
        )

    def _apply(self, x: Float[Array, "... c"]) -> Float[Array, "... c"]:
        y = self.layernorm1(x)
        weights = self._weights()
        if weights is not None:
            y_c, w12 = cast(y, weights[0])
            # One GEMM for both expansions, unless the operand dtypes differ: XLA's Triton GEMMs may then run at
            # the lower precision.
            if y_c.dtype == w12.dtype:
                a_out, b_out = jnp.split(y_c @ w12.T, 2, axis=-1)
                return self.linear_no_bias(jax.nn.silu(a_out) * b_out)
        return self.linear_no_bias(jax.nn.silu(self.linear_no_bias_a(y)) * self.linear_no_bias_b(y))

    def _chunked(
        self, x: Float[Array, "... c"], chunk_size: int | None, *, residual: bool = False
    ) -> Float[Array, "... c"]:
        hidden = self.linear_no_bias_a.out_features
        dtype = jnp.dtype(
            compute_dtype()
            or jnp.result_type(x.dtype, self.linear_no_bias_a.weight.dtype, self.linear_no_bias_b.weight.dtype)
        )
        fn = (lambda a: a + self._apply(a)) if residual else self._apply
        return map_flat_rows(
            x, fn, bytes_per_row=2 * hidden * dtype.itemsize, chunk_size=chunk_size, budget=INTERMEDIATE_BUDGET
        )
