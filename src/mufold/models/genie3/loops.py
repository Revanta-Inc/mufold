from collections.abc import Callable, Sequence

import equinox as eqx
import jax

from mufold.nn.kernels import TriangleKernel, highpairformer_available, stage_backend_available

__all__ = ["run_blocks", "trimul_kernel"]


def trimul_kernel() -> TriangleKernel:
    """The latent blocks' triangle-multiplication kernel (`mufold.nn.kernels`)."""
    if jax.config.jax_default_matmul_precision is not None:
        return "xla"
    if stage_backend_available():
        return "auto"
    return "highpairformer" if highpairformer_available() else "xla"


def run_blocks[B: eqx.Module, C](blocks: Sequence[B], carry: C, apply: Callable[[B, C], C], *, what: str) -> C:
    """Apply identical blocks in sequence."""
    del what
    for block in blocks:
        carry = apply(block, carry)
    return carry
