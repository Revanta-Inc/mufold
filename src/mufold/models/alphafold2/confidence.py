import json
from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

__all__ = [
    "compute_plddt",
    "compute_predicted_aligned_error",
    "confidence_json",
    "get_confidence_metrics",
    "pae_json",
    "predicted_tm_score",
]


def _softmax(x: Array, axis: int | None = None) -> Array:
    x = jnp.asarray(x)
    x_max = jnp.max(x, axis=axis, keepdims=True)
    exp_x_shifted = jnp.exp(x - x_max)
    return exp_x_shifted / jnp.sum(exp_x_shifted, axis=axis, keepdims=True)


def compute_plddt(logits: Float[Array, "n bins"]) -> Float[Array, " n"]:
    """Per-residue pLDDT (0-100) from the PredictedLDDTHead's logits."""
    num_bins = logits.shape[-1]
    bin_width = 1.0 / num_bins
    # Construct the grid in host float64 before casting to float32.
    bin_centers = np.arange(0.5 * bin_width, 1.0, bin_width)
    probs = _softmax(logits, axis=-1)
    predicted_lddt_ca = jnp.sum(probs * jnp.asarray(bin_centers, probs.dtype)[None, :], axis=-1)
    return predicted_lddt_ca * 100


def _calculate_bin_centers(breaks: Float[Array, " b"]) -> Float[Array, " b+1"]:
    step = breaks[1] - breaks[0]
    bin_centers = breaks + step / 2
    return jnp.concatenate([bin_centers, (bin_centers[-1] + step)[None]], axis=0)


def compute_predicted_aligned_error(logits: Float[Array, "n n bins"], breaks: Float[Array, " b"]) -> dict[str, Array]:
    aligned_confidence_probs = _softmax(logits, axis=-1)
    bin_centers = _calculate_bin_centers(breaks)
    return {
        "aligned_confidence_probs": aligned_confidence_probs,
        "predicted_aligned_error": jnp.sum(aligned_confidence_probs * bin_centers, axis=-1),
        "max_predicted_aligned_error": bin_centers[-1],
    }


def predicted_tm_score(
    logits: Float[Array, "n n bins"],
    breaks: Float[Array, " b"],
    residue_weights: Float[Array, " n"] | None = None,
    asym_id: Int[Array, " n"] | None = None,
    interface: bool = False,
) -> Float[Array, ""]:
    """pTM, or interface pTM (only pairs in different chains) with `interface`."""
    if residue_weights is None:
        # Compute d0 in float64 from the static residue count.
        residue_weights = jnp.ones(logits.shape[0], logits.dtype)
        clipped_num_res = max(logits.shape[0], 19)
        d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8
    else:
        # Fractional weights are truncated.
        num_res = jnp.sum(residue_weights).astype(jnp.int32)
        clipped_num_res = jnp.maximum(num_res, 19)
        d0 = 1.24 * (clipped_num_res - 15).astype(logits.dtype) ** (1.0 / 3) - 1.8

    bin_centers = _calculate_bin_centers(breaks)
    probs = _softmax(logits, axis=-1)

    # TM-score term per bin (Yang & Skolnick 2004, eq. 5), and its expectation.
    tm_per_bin = 1.0 / (1 + jnp.square(bin_centers) / jnp.square(d0))
    predicted_tm_term = jnp.sum(probs * tm_per_bin, axis=-1)

    pair_mask: Bool[Array, "n n"] = jnp.ones(logits.shape[:2], dtype=bool)
    if interface:
        assert asym_id is not None, "interface pTM needs asym_id"
        pair_mask *= asym_id[:, None] != asym_id[None, :]

    predicted_tm_term *= pair_mask

    pair_residue_weights = pair_mask * (residue_weights[None, :] * residue_weights[:, None])
    normed_residue_mask = pair_residue_weights / (1e-8 + jnp.sum(pair_residue_weights, axis=-1, keepdims=True))
    per_alignment = jnp.sum(predicted_tm_term * normed_residue_mask, axis=-1)
    return per_alignment[(per_alignment * residue_weights).argmax()]


def get_confidence_metrics(prediction_result: Mapping[str, Any], multimer_mode: bool) -> dict[str, Array]:
    """PLDDT, PAE, pTM, ipTM and the ranking score."""
    metrics = {"plddt": compute_plddt(prediction_result["predicted_lddt"]["logits"])}
    if "predicted_aligned_error" in prediction_result:
        pae = prediction_result["predicted_aligned_error"]
        metrics.update(compute_predicted_aligned_error(logits=pae["logits"], breaks=pae["breaks"]))
        metrics["ptm"] = predicted_tm_score(logits=pae["logits"], breaks=pae["breaks"])
        if multimer_mode:
            metrics["iptm"] = predicted_tm_score(
                logits=pae["logits"], breaks=pae["breaks"], asym_id=pae["asym_id"], interface=True
            )
            metrics["ranking_confidence"] = 0.8 * metrics["iptm"] + 0.2 * metrics["ptm"]
    if not multimer_mode:
        metrics["ranking_confidence"] = jnp.mean(metrics["plddt"])
    return metrics


def _confidence_category(score: float) -> str:
    """pLDDT band: disordered (D), low (L), medium (M), high (H)."""
    if 0 <= score < 50:
        return "D"
    if 50 <= score < 70:
        return "L"
    if 70 <= score < 90:
        return "M"
    if 90 <= score <= 100:
        return "H"
    raise ValueError(f"Invalid pLDDT score {score}")


def confidence_json(plddt: np.ndarray) -> str:
    """Per-residue pLDDT score and category as compact JSON (the AFDB format)."""
    plddt = np.asarray(plddt)
    if plddt.ndim != 1:
        raise ValueError(f"The plddt array must be rank 1, got: {plddt.shape}.")
    confidence = {
        "residueNumber": list(range(1, len(plddt) + 1)),
        "confidenceScore": [round(float(s), 2) for s in plddt],
        "confidenceCategory": [_confidence_category(s) for s in plddt],
    }
    return json.dumps(confidence, indent=None, separators=(",", ":"))


def pae_json(pae: np.ndarray, max_pae: float) -> str:
    pae = np.asarray(pae)
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1]:
        raise ValueError(f"PAE must be a square matrix, got {pae.shape}")
    rounded_errors = np.round(pae.astype(np.float64), decimals=1)
    formatted_output = [
        {
            "predicted_aligned_error": rounded_errors.tolist(),
            "max_predicted_aligned_error": float(max_pae),
        }
    ]
    return json.dumps(formatted_output, indent=None, separators=(",", ":"))
