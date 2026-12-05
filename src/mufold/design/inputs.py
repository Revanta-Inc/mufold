import numpy as np
from numpy.typing import ArrayLike


def token_rows(
    rows: ArrayLike, n: int, name: str, *, allow_empty: bool = False, token_mask: np.ndarray | None = None
) -> np.ndarray:
    rows = np.asarray(rows)
    if rows.ndim != 1 or (rows.size and not np.issubdtype(rows.dtype, np.integer)) or not (rows.size or allow_empty):
        raise ValueError(f"{name} must be {'an' if allow_empty else 'a nonempty'} integer vector")
    if np.any(rows < 0) or np.any(rows >= n) or len(np.unique(rows)) != len(rows):
        raise ValueError(f"{name} must be unique and in range")
    rows = rows.astype(np.int32, copy=False)
    if token_mask is not None and not np.asarray(token_mask, bool)[rows].all():
        raise ValueError(f"{name} must exclude padding")
    return rows


def design_target_rows(
    n: int, binder_rows: ArrayLike, rows: ArrayLike | None, *, token_mask: np.ndarray | None = None
) -> np.ndarray:
    binder = token_rows(binder_rows, n, "binder_rows", token_mask=token_mask)
    if rows is None:
        real = np.arange(n) if token_mask is None else np.flatnonzero(token_mask)
        rows = np.setdiff1d(real, binder)
    rows = token_rows(rows, n, "target_rows", allow_empty=True, token_mask=token_mask)
    if np.intersect1d(rows, binder).size:
        raise ValueError("binder and target rows must be disjoint")
    return rows


def check_windows(actual: tuple[int, ...], expected: tuple[int, ...]) -> None:
    """Feature windows must match the loaded model before any tracing."""
    if actual != expected:
        raise ValueError("design feature windows must match the model")
