import numpy as np

from mufold.nn.attention import trunk_indices

__all__ = ["block_along", "window_pair_features"]


def block_along(x: np.ndarray, n_queries: int, n_keys: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut `axis` into query trunks and their surrounding key windows."""
    q_idx, k_idx, q_pad, pad_left, pad_right = trunk_indices(x.shape[axis], n_queries, n_keys)
    pad_q = [(0, 0)] * x.ndim
    pad_q[axis] = (0, q_pad)
    pad_k = [(0, 0)] * x.ndim
    pad_k[axis] = (pad_left, pad_right)
    return (
        np.take(np.pad(x, pad_q), q_idx, axis=axis),
        np.take(np.pad(x, pad_k), k_idx, axis=axis),
    )


def window_pair_features(
    ref_pos: np.ndarray,
    ref_space_uid: np.ndarray,
    *,
    n_queries: int = 32,
    n_keys: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    q_pos, k_pos = block_along(np.asarray(ref_pos), n_queries, n_keys, axis=-2)
    q_uid, k_uid = block_along(np.asarray(ref_space_uid), n_queries, n_keys, axis=-1)

    d_lm = q_pos[..., None, :] - k_pos[..., None, :, :]
    v_lm = (q_uid[..., None] == k_uid[..., None, :])[..., None]
    return d_lm.astype(np.float32), v_lm.astype(np.float32)
