"""Atom attention pads queries to whole windows and centers each key window on its query window."""

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from mufold.nn.kernels import cuda_dt_op

__all__ = [
    "broadcast_to_atoms",
    "indexing_matrix",
    "mean_over_atoms",
    "mean_over_token_atoms",
    "single_to_keys",
    "token_atom_table",
]


def indexing_matrix(K: int, W: int, H: int) -> np.ndarray:
    assert W % 2 == 0
    assert H % (W // 2) == 0
    h = H // (W // 2)
    assert h % 2 == 0
    arange = np.arange(2 * K)
    index = np.clip((arange[None, :] - arange[:, None]) + h // 2, 0, h + 1)
    index = index.reshape(K, 2, 2 * K)[:, 0, :]
    onehot = np.eye(h + 2, dtype=np.float32)[index][..., 1:-1].transpose(1, 0, 2)
    return onehot.reshape(2 * K, h * K)


def single_to_keys(single: Array, matrix: Array | None, W: int, H: int) -> Array:
    """`[..., N, D]` queries -> `[..., K, H, D]` key windows."""
    del matrix
    *lead, N, D = single.shape
    half = W // 2
    K, h = N // W, H // half
    blocks = single.reshape(*lead, 2 * K, half, D)
    pad = [(0, 0)] * len(lead) + [(h // 2 - 1, h // 2), (0, 0), (0, 0)]
    blocks = jnp.pad(blocks, pad)
    idx = 2 * np.arange(K)[:, None] + np.arange(h)[None, :]
    return blocks[..., idx, :, :].reshape(*lead, K, H, D)


def broadcast_to_atoms(
    x: Float[Array, "... M d"], atom_to_token: Int[Array, " N"], atom_mask: Array
) -> Float[Array, "... N d"]:
    """Each atom's token row, zero for padding atoms."""
    mask = atom_mask[:, None].astype(x.dtype)
    return jnp.take(x, atom_to_token, axis=-2) * mask


def mean_over_atoms(
    q: Float[Array, "... N d"], atom_to_token: Int[Array, " N"], atom_mask: Array, n_tokens: int
) -> Float[Array, "... M d"]:
    # Sum in float32 to avoid rounding after every atom.
    mask = atom_mask.astype(jnp.float32)
    counts = jax.ops.segment_sum(mask, atom_to_token, num_segments=n_tokens)
    q32 = jnp.moveaxis(q.astype(jnp.float32) * mask[:, None], -2, 0)
    summed = jax.ops.segment_sum(q32, atom_to_token, n_tokens)
    return (jnp.moveaxis(summed, 0, -2) / (counts[:, None] + 1e-6)).astype(q.dtype)


def token_atom_table(
    atom_to_token: np.ndarray, atom_mask: np.ndarray, n_tokens: int, width: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Host-side: each token's atoms, in atom order, padded to the largest token."""
    atom_to_token = np.asarray(atom_to_token)
    real = np.flatnonzero(np.asarray(atom_mask) > 0)
    tokens = atom_to_token[real]
    counts = np.bincount(tokens, minlength=n_tokens)
    largest = max(int(counts.max(initial=0)), 1)
    if width is None:
        width = largest
    elif width < largest:
        raise ValueError(f"width={width} is below the largest token's {largest} atoms")
    order = np.argsort(tokens, kind="stable")  # atom order within each token
    atoms, tokens = real[order], tokens[order]
    slot = np.arange(len(atoms)) - np.repeat(np.cumsum(counts) - counts, counts)
    index = np.zeros((n_tokens, width), np.int32)
    mask = np.zeros((n_tokens, width), np.float32)
    index[tokens, slot] = atoms
    mask[tokens, slot] = 1.0
    return index, mask


def mean_over_token_atoms(
    q: Float[Array, "... N d"], index: Int[Array, "M A"], mask: Float[Array, "M A"]
) -> Float[Array, "... M d"]:
    """`mean_over_atoms` as a gather and a masked sum over `token_atom_table`."""

    def _ref(qa: Array, ia: Array, ma: Array) -> Array:
        gathered = jnp.take(qa.astype(jnp.float32), ia, axis=-2)  # [..., M, A, d]
        summed = jnp.sum(gathered * ma[..., None], axis=-2)
        return (summed / (ma.sum(-1)[:, None] + 1e-6)).astype(qa.dtype)

    if (
        q.ndim >= 2
        and index.ndim == 2
        and mask.shape == index.shape
        and 1 <= int(index.shape[1]) <= 64
        and q.dtype in (jnp.float32, jnp.bfloat16)
        and (
            mean_fn := cuda_dt_op(
                "supports_token_atom_mean",
                "token_atom_mean",
                fallback_flag="has_token_atom_mean",
                fallback_op="token_atom_mean",
            )
        )
        is not None
    ):
        return mean_fn(q, index, mask, fallback=_ref)
    return _ref(q, index, mask)
