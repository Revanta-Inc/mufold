from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.nn.stages import NO_TRITON_GEMM_OPTIONS

from .losses import BatchLoss
from .optimizers import batch_value_and_grad


def check_native_parity(actual: Any, expected: Any, *, rtol: float = 2e-5, atol: float = 2e-6) -> float:
    """Compare native/aligned adapter arrays or pytrees; return maximum error."""
    a, a_tree = jax.tree.flatten(actual)
    b, b_tree = jax.tree.flatten(expected)
    if a_tree != b_tree:
        raise AssertionError("native and adapted output trees differ")
    errors = []
    for left, right in zip(a, b, strict=True):
        np.testing.assert_allclose(left, right, rtol=rtol, atol=atol)
        errors.append(float(np.max(np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float)), initial=0)))
    return max(errors, default=0.0)


def check_batch_independence(
    loss: BatchLoss,
    x: jax.Array,
    keys: jax.Array,
    *,
    alternative: BatchLoss | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> dict[str, float]:
    evaluate = batch_value_and_grad
    (values, _), gradients = evaluate(loss, x, keys)
    if not np.isfinite(values).all() or not np.isfinite(gradients).all():
        raise AssertionError("nonfinite sequence values or gradients")
    value_error = gradient_error = 0.0
    for i in range(len(x)):
        (v, _), g = evaluate(loss, x[i : i + 1], keys[i : i + 1])
        np.testing.assert_allclose(values[i], v[0], rtol=rtol, atol=atol)
        np.testing.assert_allclose(gradients[i], g[0], rtol=rtol, atol=atol)
        value_error = max(value_error, float(jnp.max(jnp.abs(values[i] - v[0]))))
        gradient_error = max(gradient_error, float(jnp.max(jnp.abs(gradients[i] - g[0]))))
    report = {"batch_single_value_error": value_error, "batch_single_gradient_error": gradient_error}
    if alternative is not None:
        (v, _), g = evaluate(alternative, x, keys)
        np.testing.assert_allclose(values, v, rtol=rtol, atol=atol)
        np.testing.assert_allclose(gradients, g, rtol=rtol, atol=atol)
        report["microbatch_value_error"] = float(jnp.max(jnp.abs(values - v)))
        report["microbatch_gradient_error"] = float(jnp.max(jnp.abs(gradients - g)))
    return report


def tangent_direction(values: jax.Array) -> jax.Array:
    """Normalize a nonzero direction whose twenty channels sum to zero."""
    direction = values - values.mean(-1, keepdims=True)
    norm = float(jnp.linalg.norm(direction))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("expected a finite, nonzero simplex-tangent direction")
    return direction / norm


def check_directional_derivatives(
    forward: Callable[[jax.Array], jax.Array],
    sequence: jax.Array,
    gradient: jax.Array,
    direction: jax.Array,
    *,
    epsilons: Sequence[float] = (0.003, 0.001),
    preserve_argmax: bool = False,
    rtol: float = 0.03,
    atol: float = 2e-4,
    require_all: bool = True,
) -> list[dict[str, float]]:
    if sequence.shape != gradient.shape or sequence.shape != direction.shape or sequence.shape[-1] != 20:
        raise ValueError("sequence, gradient and direction must have matching [...,20] shapes")
    if not np.isfinite(gradient).all() or not np.isfinite(direction).all():
        raise AssertionError("nonfinite gradient or direction")
    np.testing.assert_allclose(direction.sum(-1), 0, atol=2e-6)
    if float(jnp.linalg.norm(direction)) == 0 or not epsilons:
        raise ValueError("provide a nonzero direction and at least one epsilon")
    analytic = float(jnp.sum(gradient * direction))
    checks = []
    for epsilon in epsilons:
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        plus, minus = sequence + epsilon * direction, sequence - epsilon * direction
        if min(float(plus.min()), float(minus.min())) < -1e-7:
            raise ValueError("finite-difference perturbation leaves the simplex")
        if preserve_argmax and (
            not np.array_equal(plus.argmax(-1), sequence.argmax(-1))
            or not np.array_equal(minus.argmax(-1), sequence.argmax(-1))
        ):
            raise ValueError("finite-difference perturbation changes argmax geometry")
        fd = float((forward(plus) - forward(minus)) / (2 * epsilon))
        error = abs(analytic - fd)
        check = {
            "epsilon": epsilon,
            "autodiff": analytic,
            "finite_difference": fd,
            "absolute_error": error,
            "relative_error": error / max(abs(analytic), abs(fd), 1e-8),
        }
        checks.append(check)
    passed = [
        np.isfinite(c["finite_difference"]) and c["absolute_error"] <= atol + rtol * abs(analytic) for c in checks
    ]
    if not (all(passed) if require_all else any(passed)):
        raise AssertionError(f"directional derivative mismatch: {checks}")
    return checks


@hpf_jax.filter_jit(compiler_options=NO_TRITON_GEMM_OPTIONS)
def _value_and_grad(forward: Callable, x: jax.Array) -> tuple:
    return jax.value_and_grad(forward)(x)


def check_gradient_boundary(
    stopped: Callable[[jax.Array], jax.Array],
    full: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    *,
    atol: float = 1e-7,
) -> dict[str, float]:
    """A detached input preserves the forward, has zero grad, and is live in full mode."""
    stopped_value, stopped_grad = _value_and_grad(stopped, x)
    full_value, full_grad = _value_and_grad(full, x)
    np.testing.assert_allclose(stopped_value, full_value, rtol=1e-5, atol=atol)
    np.testing.assert_allclose(stopped_grad, 0, atol=atol)
    norm = float(jnp.linalg.norm(full_grad))
    if not np.isfinite(norm) or norm <= atol:
        raise AssertionError("full gradient must be finite and nonzero for this fixture")
    return {"stopped_gradient_max": float(jnp.max(jnp.abs(stopped_grad))), "full_gradient_norm": norm}


def backbone_aligned_errors(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Observed CA error [..,i,j] at residue j after aligning the N/CA/C frame of i."""
    predicted, reference = np.asarray(predicted, np.float64), np.asarray(reference, np.float64)
    if predicted.ndim < 3 or predicted.shape[-2:] != (4, 3) or reference.shape != predicted.shape[-3:]:
        raise ValueError("expected predicted [...,N,4,3] and reference [N,4,3] backbones")

    def local_positions(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ca = x[..., 1, :]
        first = x[..., 2, :] - ca
        norm = np.linalg.norm(first, axis=-1)
        first = first / np.maximum(norm[..., None], 1e-12)
        second = x[..., 0, :] - ca
        second = second - (second * first).sum(-1, keepdims=True) * first
        second_norm = np.linalg.norm(second, axis=-1)
        second = second / np.maximum(second_norm[..., None], 1e-12)
        frame = np.stack([first, second, np.cross(first, second)], axis=-1)
        delta = ca[..., None, :, :] - ca[..., :, None, :]
        positions = np.einsum("...ijc,...ick->...ijk", delta, frame)
        valid = np.isfinite(x[..., :3, :]).all(axis=(-2, -1)) & (norm > 1e-8) & (second_norm > 1e-8)
        return positions, valid

    actual, actual_mask = local_positions(predicted)
    target, target_mask = local_positions(reference)
    valid = actual_mask & target_mask
    return np.where(valid[..., :, None] & valid[..., None, :], np.linalg.norm(actual - target, axis=-1), np.nan)


def confidence_calibration(
    pae: np.ndarray,
    logits: np.ndarray,
    observed: np.ndarray,
    pair_mask: np.ndarray,
    *,
    max_pae: float = 32.0,
) -> dict[str, Any]:
    from scipy.special import logsumexp
    from scipy.stats import spearmanr

    if not np.isfinite(max_pae) or max_pae <= 0:
        raise ValueError("max_pae must be positive and finite")
    pae, logits, observed = np.asarray(pae), np.asarray(logits), np.asarray(observed)
    if pae.shape != observed.shape or logits.shape[:-1] != pae.shape or logits.shape[-1] < 2:
        raise ValueError("PAE, logits and observed errors must have matching pair axes")
    mask = np.broadcast_to(pair_mask, pae.shape) & np.isfinite(observed)
    if not np.isfinite(pae[mask]).all() or not np.isfinite(logits[mask]).all():
        raise ValueError("nonfinite confidence predictions")
    predicted, actual, scores = pae[mask], observed[mask], logits[mask]
    if not len(actual):
        return {"pairs": 0}
    bins = scores.shape[-1]
    labels = np.minimum((np.maximum(actual, 0) / max_pae * bins).astype(int), bins - 1)
    nll = logsumexp(scores, axis=-1) - scores[np.arange(len(scores)), labels]
    capped = np.minimum(actual, max_pae)
    correlation = None
    if np.ptp(predicted) > 0 and np.ptp(actual) > 0:
        correlation = float(spearmanr(predicted, actual).statistic)
    sample_correlation = None
    sample_predicted, sample_observed = [], []
    if pae.ndim > 2:
        samples = int(np.prod(pae.shape[:-2]))
        for a, b, selected in zip(
            pae.reshape(samples, -1), observed.reshape(samples, -1), mask.reshape(samples, -1), strict=True
        ):
            if selected.any():
                sample_predicted.append(float(a[selected].mean()))
                sample_observed.append(float(b[selected].mean()))
        if len(sample_predicted) > 1 and np.ptp(sample_predicted) > 0 and np.ptp(sample_observed) > 0:
            sample_correlation = float(spearmanr(sample_predicted, sample_observed).statistic)
    reliability = []
    for lo, hi in zip((0, 2, 5, 10, 20), (2, 5, 10, 20, float("inf")), strict=True):
        selected = (predicted >= lo) & (predicted < hi)
        if selected.any():
            reliability.append(
                {
                    "pae_range": [lo, None if np.isinf(hi) else hi],
                    "pairs": int(selected.sum()),
                    "predicted_mean": float(predicted[selected].mean()),
                    "observed_mean": float(actual[selected].mean()),
                }
            )
    return {
        "pairs": len(actual),
        "predicted_mean": float(predicted.mean()),
        "observed_mean": float(actual.mean()),
        "capped_observed_mean": float(capped.mean()),
        "bias_against_capped": float((predicted - capped).mean()),
        "mae_against_capped": float(np.abs(predicted - capped).mean()),
        "nll": float(nll.mean()),
        "spearman": correlation,
        "sample_rank_spearman": sample_correlation,
        "sample_predicted_means": sample_predicted,
        "sample_observed_means": sample_observed,
        "observed_above_range_fraction": float((actual >= max_pae).mean()),
        "reliability": reliability,
    }
