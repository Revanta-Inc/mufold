from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import numpy as np

from mufold.design.optimizers import batched_simplex_APGM


class SharpenedDesign(NamedTuple):
    soft: jax.Array  # best evaluated soft design; start of sharpening
    final: jax.Array  # final evaluated sharpening iterate (possibly stopped early)
    best: jax.Array  # best evaluated sharpening iterate (may be less discrete)


def optimize_then_sharpen(
    loss: Any,
    x: jax.Array,
    *,
    key: jax.Array,
    sharpen_loss: Any | None = None,
    soft_steps: int = 75,
    sharpen_steps: int = 50,
    soft_stepsize: float = 0.1,
    sharpen_stepsize: float = 0.5,
    scale: float = 1.1,
    sharpen_patience: int | None = 5,
    sharpen_min_steps: int = 0,
    max_gradient_norm: float | None = None,
    normalize_gradient: bool = False,
    soft_stop_fn: Callable | None = None,
    trajectory_fn: Callable | None = None,
    logspace: bool = False,
    fixed_mask: jax.Array | None = None,
    letter_mask: jax.Array | None = None,
    backtracking_steps: int = 0,
) -> SharpenedDesign:
    """Sharpening starts from each design's best evaluated soft iterate. The two phases use independent random keys."""
    if sharpen_patience is not None and sharpen_patience < 1:
        raise ValueError("sharpen_patience must be positive, or None")
    if sharpen_min_steps < 0 or sharpen_min_steps > sharpen_steps:
        raise ValueError("sharpen_min_steps must be between zero and sharpen_steps")

    def callback(phase: str) -> Callable | None:
        if trajectory_fn is None:
            return None
        return lambda metrics, p: trajectory_fn(phase, metrics, p)

    _, soft, *_ = batched_simplex_APGM(
        loss_function=loss,
        x=x,
        key=key,
        n_steps=soft_steps,
        stepsize=soft_stepsize,
        max_gradient_norm=max_gradient_norm,
        normalize_gradient=normalize_gradient,
        trajectory_fn=callback("soft"),
        stop_fn=soft_stop_fn,
        logspace=logspace,
        fixed_mask=fixed_mask,
        letter_mask=letter_mask,
        backtracking_steps=backtracking_steps,
    )
    seen = [{tokens.tobytes()} for tokens in np.asarray(soft.argmax(-1))]
    quiet = 0  # consecutive evaluations without a new sequence

    def stop_sharpening(metrics: dict, probabilities: jax.Array) -> bool:
        nonlocal quiet
        new = False
        for found, tokens in zip(seen, np.asarray(probabilities.argmax(-1)), strict=True):
            new |= tokens.tobytes() not in found
            found.add(tokens.tobytes())
        quiet = 0 if new or metrics["step"] < sharpen_min_steps else quiet + 1
        assert sharpen_patience is not None
        return quiet >= sharpen_patience

    sharpening = loss if sharpen_loss is None else sharpen_loss
    final, best, *_ = batched_simplex_APGM(
        loss_function=sharpening,
        x=soft,
        key=jax.random.fold_in(key, 1),
        n_steps=sharpen_steps,
        stepsize=sharpen_stepsize,
        max_gradient_norm=max_gradient_norm,
        normalize_gradient=normalize_gradient,
        scale=scale,
        trajectory_fn=callback("sharpen"),
        stop_fn=stop_sharpening if sharpen_patience is not None else None,
        logspace=logspace,
        fixed_mask=fixed_mask,
        letter_mask=letter_mask,
        backtracking_steps=backtracking_steps,
    )
    return SharpenedDesign(soft, final, best)
