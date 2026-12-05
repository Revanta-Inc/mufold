from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

__all__ = ["aggregate_atom_to_token", "broadcast_token_to_atom"]

type Reduction = Literal["mean", "sum"]


def broadcast_token_to_atom(
    x_token: Float[Array, "... n_token d"],
    atom_to_token_idx: Int[Array, " n_atom"],
) -> Float[Array, "... n_atom d"]:
    return x_token[..., atom_to_token_idx, :]


def aggregate_atom_to_token(
    x_atom: Float[Array, "... n_atom d"],
    atom_to_token_idx: Int[Array, " n_atom"],
    n_token: int,
    reduce: Reduction = "mean",
) -> Float[Array, "... n_token d"]:
    # CUDA scatter-add rounds atomic updates in the destination dtype. BF16
    # accumulation varies with scheduling and changes the trunk before its
    # first pairformer block. A fixed GEMM reduction accumulates in FP32 and
    # rounds once, including its transpose in reverse mode.
    membership = jax.nn.one_hot(atom_to_token_idx, n_token, dtype=jnp.float32).T
    values = jnp.where(((atom_to_token_idx >= 0) & (atom_to_token_idx < n_token))[:, None], x_atom, 0).astype(
        jnp.float32
    )
    summed = jnp.matmul(membership, values, precision=jax.lax.Precision.HIGHEST)
    if reduce == "sum":
        return summed.astype(x_atom.dtype)
    if reduce != "mean":
        raise ValueError(f"unknown reduction {reduce!r}")
    counts = membership.sum(-1)
    return (summed / jnp.maximum(counts, 1.0)[:, None]).astype(x_atom.dtype)


def block_qk(
    x: Float[Array, "..."],
    n_queries: int,
    n_keys: int,
    axis: int = -2,
) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """Cut `axis` into query trunks and their surrounding key windows."""
    from mufold.nn.attention import trunk_indices

    q_idx, k_idx, q_pad, pad_left, pad_right = trunk_indices(x.shape[axis], n_queries, n_keys)
    pad_q = [(0, 0)] * x.ndim
    pad_q[axis] = (0, q_pad)
    pad_k = [(0, 0)] * x.ndim
    pad_k[axis] = (pad_left, pad_right)
    return (
        jnp.take(jnp.pad(x, pad_q), q_idx, axis=axis),
        jnp.take(jnp.pad(x, pad_k), k_idx, axis=axis),
    )


def gather_pair_in_trunks(
    z: Float[Array, "... n n d"],
    idx_q: Int[Array, "t q"],
    idx_k: Int[Array, "t k"],
) -> Float[Array, "... t q k d"]:
    """Gather `z[..., idx_q[t, i], idx_k[t, j], :]` for every window `t`."""
    return z[..., idx_q[:, :, None], idx_k[:, None, :], :]
