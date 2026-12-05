import copy
import string
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "compute_plddt",
    "compute_predicted_aligned_error",
    "compute_tol",
    "get_chain_and_interface_metrics",
    "get_confidence_metrics",
    "get_interface_scores",
    "predicted_tm_score",
    "rank_models",
    "scores_json",
]

PDB_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

# --------------------------------------------------------------------------
# In-graph confidence (alphafold-colabfold common/confidence.py, use_jnp=True)
# --------------------------------------------------------------------------


def compute_tol(prev_pos: jax.Array, current_pos: jax.Array, mask: jax.Array) -> jax.Array:
    def dist(x: jax.Array) -> jax.Array:
        return jnp.sqrt(((x[:, None] - x[None, :]) ** 2).sum(-1))

    ca_idx = 1  # residue_constants.atom_order["CA"]
    sq_diff = jnp.square(dist(prev_pos[:, ca_idx]) - dist(current_pos[:, ca_idx]))
    mask_2d = mask[:, None] * mask[None, :]
    return jnp.sqrt((sq_diff * mask_2d).sum() / mask_2d.sum() + 1e-8)


def compute_plddt(logits: jax.Array) -> jax.Array:
    num_bins = logits.shape[-1]
    bin_width = 1.0 / num_bins
    bin_centers = jnp.arange(start=0.5 * bin_width, stop=1.0, step=bin_width)
    probs = jax.nn.softmax(logits, axis=-1)
    predicted_lddt_ca = (probs * bin_centers[None, :]).sum(-1)
    return predicted_lddt_ca * 100


def _calculate_bin_centers(breaks: Any, _np: Any = jnp) -> Any:
    step = breaks[1] - breaks[0]
    bin_centers = breaks + step / 2
    return _np.append(bin_centers, bin_centers[-1] + step)


def compute_predicted_aligned_error(logits: jax.Array, breaks: jax.Array) -> dict[str, jax.Array]:
    aligned_confidence_probs = jax.nn.softmax(logits, axis=-1)
    bin_centers = _calculate_bin_centers(breaks)
    pae = (aligned_confidence_probs * bin_centers).sum(-1)
    return {
        "aligned_confidence_probs": aligned_confidence_probs,
        "predicted_aligned_error": pae,
        "max_predicted_aligned_error": bin_centers[-1],
    }


def predicted_tm_score(
    logits: jax.Array,
    breaks: jax.Array,
    residue_weights: jax.Array | None = None,
    asym_id: jax.Array | None = None,
) -> jax.Array:
    """pTM, or ipTM with `asym_id` (pairs in different chains only)."""
    if residue_weights is None:
        residue_weights = jnp.ones(logits.shape[0])
    bin_centers = _calculate_bin_centers(breaks)
    num_res = residue_weights.shape[0]
    clipped_num_res = jnp.maximum(residue_weights.sum(), 19)
    d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8
    probs = jax.nn.softmax(logits, axis=-1)
    tm_per_bin = 1.0 / (1 + jnp.square(bin_centers) / jnp.square(d0))
    predicted_tm_term = (probs * tm_per_bin).sum(-1)
    if asym_id is None:
        pair_mask = jnp.full((num_res, num_res), True)
    else:
        pair_mask = asym_id[:, None] != asym_id[None, :]
    predicted_tm_term *= pair_mask
    pair_residue_weights = pair_mask * (residue_weights[None, :] * residue_weights[:, None])
    normed_residue_mask = pair_residue_weights / (1e-8 + pair_residue_weights.sum(-1, keepdims=True))
    per_alignment = (predicted_tm_term * normed_residue_mask).sum(-1)
    return (per_alignment * residue_weights).max()


def get_confidence_metrics(
    prediction_result: dict[str, Any], mask: jax.Array, rank_by: str = "plddt"
) -> dict[str, jax.Array]:
    metrics: dict[str, Any] = {}
    plddt = compute_plddt(prediction_result["predicted_lddt"]["logits"])
    metrics["plddt"] = plddt
    metrics["mean_plddt"] = (plddt * mask).sum() / mask.sum()
    if "predicted_aligned_error" in prediction_result:
        head = prediction_result["predicted_aligned_error"]
        prediction_result["pae_matrix_with_logits"] = head
        metrics.update(compute_predicted_aligned_error(head["logits"], head["breaks"]))
        metrics["ptm"] = predicted_tm_score(head["logits"], head["breaks"], residue_weights=mask)
        if "asym_id" in head:
            metrics["iptm"] = predicted_tm_score(
                head["logits"], head["breaks"], residue_weights=mask, asym_id=head["asym_id"]
            )
    if rank_by == "multimer":
        mean_score = 80 * metrics["iptm"] + 20 * metrics["ptm"]
    elif rank_by == "iptm":
        mean_score = 100 * metrics["iptm"]
    elif rank_by == "ptm":
        mean_score = 100 * metrics["ptm"]
    else:
        mean_score = metrics["mean_plddt"]
    metrics["ranking_confidence"] = mean_score
    return metrics


# --------------------------------------------------------------------------
# --calc-extra-ptm (colabfold/alphafold/extra_ptm.py), host-side
# --------------------------------------------------------------------------


def _dgram_bins(dgram: Any) -> jax.Array:
    if dgram.shape[-1] == 64:
        return jnp.append(0, jnp.linspace(2.3125, 21.6875, 63))
    if dgram.shape[-1] == 39:
        return jnp.linspace(3.25, 50.75, 39) + 1.25
    raise ValueError(f"unexpected distogram with {dgram.shape[-1]} bins")


def _contact_map(result: Mapping[str, Any], dist: float = 8.0) -> jax.Array:
    dist_logits = result["distogram"]["logits"]
    return (jax.nn.softmax(dist_logits) * (_dgram_bins(dist_logits) < dist)).sum(-1)


def _chain_indices(asym_id: np.ndarray) -> list[tuple[int, int]]:
    out = []
    for chain in np.unique(asym_id):
        positions = np.where(asym_id == chain)[0]
        out.append((positions[0], positions[-1]))
    return out


def _tm_score_modified(
    logits: Any,
    breaks: Any,
    residue_weights: Any = None,
    asym_id: Any = None,
    pair_residue_weights: Any = None,
) -> Any:
    """Per-residue (i)pTM, weights optional."""
    if residue_weights is None:
        residue_weights = jnp.ones(logits.shape[0])
    bin_centers = _calculate_bin_centers(breaks)
    num_res = residue_weights.shape[0]
    clipped_num_res = jnp.maximum(num_res, 19)
    d0 = 1.24 * (clipped_num_res - 15) ** (1.0 / 3) - 1.8
    probs = jax.nn.softmax(logits, axis=-1)
    tm_per_bin = 1.0 / (1 + jnp.square(bin_centers) / jnp.square(d0))
    predicted_tm_term = (probs * tm_per_bin).sum(-1)
    if asym_id is None:
        pair_mask = jnp.full((num_res, num_res), True)
    else:
        pair_mask = asym_id[:, None] != asym_id[None, :]
    predicted_tm_term *= pair_mask
    if pair_residue_weights is None:
        pair_residue_weights = pair_mask * (residue_weights[None, :] * residue_weights[:, None])
    normed_residue_mask = pair_residue_weights / (1e-8 + pair_residue_weights.sum(-1, keepdims=True))
    per_alignment = (predicted_tm_term * normed_residue_mask).sum(-1)
    return per_alignment * residue_weights


def _ptm_modified(inputs: Mapping[str, Any], outputs: Mapping[str, Any], interface: bool) -> Any:
    pae = {"residue_weights": inputs["seq_mask"], **outputs["predicted_aligned_error"]}
    if interface:
        if "asym_id" not in pae:
            pae["asym_id"] = inputs["asym_id"]
    else:
        pae.pop("asym_id", None)
    return _tm_score_modified(**pae)


def _actifptm_probs(
    result: Mapping[str, Any], asym_id: np.ndarray, cmap: Any, i0: int, i1: int, j0: int, j1: int
) -> Any:
    total_length = len(asym_id)
    outputs = copy.deepcopy(result)
    cmap_copy = np.zeros((total_length, total_length))
    cmap_copy[i0 : i1 + 1, j0 : j1 + 1] = cmap[i0 : i1 + 1, j0 : j1 + 1]
    cmap_copy[j0 : j1 + 1, i0 : i1 + 1] = cmap[j0 : j1 + 1, i0 : i1 + 1]
    if i1 == j1 == total_length - 1 and i0 == j0 == 0:
        cmap_copy *= asym_id[:, None] != asym_id[None, :]
    seq_mask = np.full(total_length, 0, dtype=float)
    seq_mask[np.concatenate((np.arange(i0, i1 + 1), np.arange(j0, j1 + 1)))] = 1
    pae = {
        "residue_weights": seq_mask,
        **outputs["predicted_aligned_error"],
        "asym_id": asym_id,
    }
    return _tm_score_modified(**pae, pair_residue_weights=cmap_copy)


def _actifptm_contacts(
    result: Mapping[str, Any], asym_id: np.ndarray, cmap: Any, i0: int, i1: int, j0: int, j1: int
) -> tuple[Any, np.ndarray]:
    inputs: dict[str, Any] = {}
    contacts = np.where(cmap[i0 : i1 + 1, j0 : j1 + 1] >= 0.6)
    total_length = len(asym_id)
    outputs = copy.deepcopy(result)
    if contacts[0].size > 0:
        positions = np.array(list(set(np.concatenate((contacts[0] + i0, contacts[1] + j0)))), dtype=int)
        positions.sort()
        inputs["asym_id"] = asym_id
        inputs["seq_mask"] = np.full(total_length, 0, dtype=float)
        inputs["seq_mask"][positions] = 1
        return _ptm_modified(inputs, outputs, interface=True), inputs["seq_mask"]
    return np.array([0.0]), np.full(total_length, 0, dtype=float)


def _pairwise_iptm(result: Mapping[str, Any], asym_id: np.ndarray, i0: int, i1: int, j0: int, j1: int) -> Any:
    outputs = copy.deepcopy(result)
    inputs = {"seq_mask": np.full(len(asym_id), 0, dtype=float), "asym_id": asym_id}
    inputs["seq_mask"][np.concatenate((np.arange(i0, i1 + 1), np.arange(j0, j1 + 1)))] = 1
    return _ptm_modified(inputs, outputs, interface=True)


def _per_chain_ptm(result: Mapping[str, Any], start: int, end: int) -> float:
    pae = copy.deepcopy(result)["predicted_aligned_error"]
    pae["logits"] = pae["logits"][start : end + 1, start : end + 1, :]
    pae["residue_weights"] = np.ones(end - start + 1, dtype=float)
    pae.pop("asym_id", None)
    return round(float(_tm_score_modified(**pae).max()), 3)


def get_chain_and_interface_metrics(
    result: Mapping[str, Any], asym_id: np.ndarray, use_probs_extra: bool = True
) -> dict[str, Any]:
    if asym_id.ndim > 1:
        asym_id = asym_id[0]
    full_length = len(asym_id)
    output: dict[str, Any] = {"pairwise_actifptm": {}, "pairwise_iptm": {}, "per_chain_ptm": {}}
    chains = _chain_indices(asym_id)
    weights_no_probs = np.zeros((full_length, full_length), dtype=float)
    labels = list(string.ascii_uppercase)
    cmap = _contact_map(result, 8)
    results = {"predicted_aligned_error": copy.deepcopy(result["pae_matrix_with_logits"])}
    for i, (i0, i1) in enumerate(chains):
        label_i = labels[i % len(labels)]
        for j, (j0, j1) in enumerate(chains):
            label_j = labels[j % len(labels)]
            if i < j:
                key = f"{label_i}-{label_j}"
                if not use_probs_extra:
                    residuewise, seq_mask = _actifptm_contacts(results, asym_id, cmap, i0, i1, j0, j1)
                    weights_no_probs += seq_mask[None, :] * seq_mask[:, None]
                else:
                    residuewise = _actifptm_probs(results, asym_id, cmap, i0, i1, j0, j1)
                output["pairwise_actifptm"][key] = round(float(residuewise.max()), 3)
                iptm = _pairwise_iptm(results, asym_id, i0, i1, j0, j1)
                output["pairwise_iptm"][key] = round(float(iptm.max()), 3)
        output["per_chain_ptm"][label_i] = _per_chain_ptm(results, i0, i1)
    if not use_probs_extra:
        weights_no_probs *= asym_id[:, None] != asym_id[None, :]
        pae = {
            "residue_weights": np.full(full_length, 1, dtype=float),
            **results["predicted_aligned_error"],
            "asym_id": asym_id,
        }
        actifptm = _tm_score_modified(**pae, pair_residue_weights=weights_no_probs)
    else:
        actifptm = _actifptm_probs(results, asym_id, cmap, 0, full_length - 1, 0, full_length - 1)
    output["actifptm"] = round(float(actifptm.max()), 3)
    return output


# --------------------------------------------------------------------------
# ipSAE, pDockQ, pDockQ2 (colabfold/alphafold/ipsae.py)
# --------------------------------------------------------------------------


def _ptm_kernel(pae: np.ndarray, d0: Any) -> np.ndarray:
    return 1.0 / (1.0 + (pae / d0) ** 2.0)


def _d0_array(n_res: Any) -> np.ndarray:
    length = np.maximum(26.0, np.asarray(n_res, dtype=np.float64))
    return np.maximum(1.0, 1.24 * (length - 15.0) ** (1.0 / 3.0) - 1.8)


def get_interface_scores(
    pae: np.ndarray,
    plddt: np.ndarray,
    asym_id: np.ndarray,
    atom_positions: np.ndarray,
    atom_mask: np.ndarray,
    pae_cutoff: float = 15.0,
) -> dict[str, dict[str, float]]:
    """IpSAE, pDockQ and pDockQ2 per ordered chain pair."""
    asym_id = np.asarray(asym_id)
    unique_chains = np.unique(asym_id)
    if len(unique_chains) < 2:
        return {}
    pae = np.asarray(pae, dtype=np.float64)
    plddt = np.asarray(plddt, dtype=np.float64)
    atom_positions = np.asarray(atom_positions, dtype=np.float64)
    atom_mask = np.asarray(atom_mask)
    ca_idx, cb_idx = 1, 3  # residue_constants.atom_order
    has_cb = atom_mask[:, cb_idx] > 0.5
    cb_coords = np.where(has_cb[:, None], atom_positions[:, cb_idx], atom_positions[:, ca_idx])
    distances = np.sqrt(((cb_coords[:, None] - cb_coords[None, :]) ** 2).sum(-1))
    unplaced = atom_mask[:, ca_idx] <= 0.5
    distances[unplaced, :] = np.inf
    distances[:, unplaced] = np.inf
    label = {chain: PDB_CHAIN_IDS[int(chain)] for chain in unique_chains}
    ipsae, pdockq, pdockq2 = {}, {}, {}
    for chain_1 in unique_chains:
        for chain_2 in unique_chains:
            if chain_1 == chain_2:
                continue
            key = f"{label[chain_1]}-{label[chain_2]}"
            pair_mask = np.outer(asym_id == chain_1, asym_id == chain_2)
            valid_pairs = pair_mask & (pae < pae_cutoff)
            n0_res = valid_pairs.sum(axis=1)
            d0_res = _d0_array(n0_res)
            ptm_sums = (_ptm_kernel(pae, d0_res[:, None]) * valid_pairs).sum(axis=1)
            ipsae_by_res = np.divide(ptm_sums, n0_res, out=np.zeros_like(ptm_sums), where=n0_res > 0)
            ipsae[key] = round(float(ipsae_by_res.max()), 6)
            contacts = pair_mask & (distances <= 8.0)
            n_contacts = contacts.sum()
            if n_contacts > 0:
                interface_res = contacts.any(axis=1) | contacts.any(axis=0)
                mean_plddt = plddt[interface_res].mean()
                pdockq_val = 0.724 / (1.0 + np.exp(-0.052 * (mean_plddt * np.log10(n_contacts) - 152.611))) + 0.018
                mean_ptm = _ptm_kernel(pae[contacts], 10.0).mean()
                pdockq2_val = 1.31 / (1.0 + np.exp(-0.075 * (mean_plddt * mean_ptm - 84.733))) + 0.005
            else:
                pdockq_val, pdockq2_val = 0.0, 0.0
            if chain_1 < chain_2:
                pdockq[key] = round(float(pdockq_val), 4)
            pdockq2[key] = round(float(pdockq2_val), 4)
    return {"ipsae": ipsae, "pdockq": pdockq, "pdockq2": pdockq2}


# --------------------------------------------------------------------------
# predict_structure's per-model bookkeeping
# --------------------------------------------------------------------------


def scores_json(
    result: dict[str, Any],
    *,
    asym_id: np.ndarray,
    seq_len: int,
    is_complex: bool,
    recycles: int,
    calc_extra_ptm: bool = False,
    use_probs_extra: bool = True,
) -> dict[str, Any]:
    """The dict `predict_structure` writes to `scores_<tag>.json`."""
    extra = None
    if not is_complex:
        calc_extra_ptm = False
    if calc_extra_ptm and "predicted_aligned_error" in result:
        extra = get_chain_and_interface_metrics(result, asym_id, use_probs_extra)
        result["actifptm"] = extra["actifptm"]
    result.pop("pae_matrix_with_logits", None)
    if recycles == 0:
        result.pop("tol", None)
    if not is_complex:
        result.pop("iptm", None)
    conf = {k: float(result[k]) for k in ("mean_plddt", "ptm", "iptm", "actifptm") if k in result}
    plddt = result["plddt"][:seq_len]
    scores: dict[str, Any] = {"plddt": np.around(plddt.astype(float), 2).tolist()}
    if "predicted_aligned_error" in result:
        pae = result["predicted_aligned_error"][:seq_len, :seq_len]
        scores["max_pae"] = pae.max().astype(float).item()
        scores["pae"] = np.around(pae.astype(float), 2).tolist()
        if extra is not None:
            scores.update(extra)
        for k in ("ptm", "iptm"):
            if k in conf:
                scores[k] = np.around(conf[k], 2).item()
        if is_complex:
            chains = asym_id[0] if asym_id.ndim > 1 else asym_id
            structure = result["structure_module"]
            scores.update(
                get_interface_scores(
                    pae=pae,
                    plddt=plddt,
                    asym_id=chains[:seq_len],
                    atom_positions=structure["final_atom_positions"][:seq_len],
                    atom_mask=structure["final_atom_mask"][:seq_len],
                )
            )
    return scores


def rank_models(ranking_confidences: Sequence[Any]) -> list[int]:
    """`predict_structure`'s ranking: indices, best first."""
    return [int(i) for i in np.array(ranking_confidences).argsort()[::-1]]
