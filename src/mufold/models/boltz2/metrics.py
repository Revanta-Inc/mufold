from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from mufold.models.boltz2.data.const import chain_type_ids

__all__ = [
    "CONFIDENCE_KEYS",
    "NONPOLYMER",
    "PROTEIN",
    "aggregated_metric",
    "bin_centers",
    "compute_ptms",
    "confidence_features",
    "confidence_score",
    "confidence_summary",
    "distogram_contact_probs",
    "frame_mask",
    "pde_aggregates",
    "plddt_aggregates",
    "predicted_frames",
    "rank_samples",
    "tm_function",
]

type Feats = Mapping[str, Array]

PROTEIN = chain_type_ids["PROTEIN"]
NONPOLYMER = chain_type_ids["NONPOLYMER"]

# ConfidenceHeads' ipLDDT weights.
LIGAND_WEIGHT = 20.0
INTERFACE_WEIGHT = 10.0
NON_INTERFACE_WEIGHT = 1.0
# Interface contacts (ipLDDT) are token pairs closer than this, in Angstrom.
CONTACT_CUTOFF = 8.0
# gPDE weights pairs by the distogram mass in its first 20 bins (< ~8.3 A of 64 bins).
CONTACT_BINS = 20

# The scalar fields of the writer's confidence JSON, in its order.
CONFIDENCE_KEYS = (
    "confidence_score",
    "ptm",
    "iptm",
    "ligand_iptm",
    "protein_iptm",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
)


# --------------------------------------------------------------------------------------
# Host-side tables
# --------------------------------------------------------------------------------------


def _atom_asym(feats: Mapping[str, Any]) -> np.ndarray:
    """``bmm(atom_to_token, asym_id)``: each atom's chain id (0 for all-zero rows)."""
    asym = np.asarray(feats["asym_id"])
    a2t = np.asarray(feats["atom_to_token"])
    if a2t.ndim == 2:
        return np.where(a2t.any(axis=-1), asym[a2t.argmax(axis=-1)], 0).astype(np.float64)
    pad = np.asarray(feats["atom_pad_mask"]) > 0 if "atom_pad_mask" in feats else np.ones(len(a2t), bool)
    return np.where(pad, asym[a2t], 0).astype(np.float64)


def confidence_features(feats: Mapping[str, Any], *, num_chains: int | None = None) -> dict[str, np.ndarray]:
    """Input-only tables for `frame_mask` and `compute_ptms`; merge into `feats`."""
    asym = np.asarray(feats["asym_id"])
    tok_pad = np.asarray(feats["token_pad_mask"]) > 0
    atom_pad = np.asarray(feats["atom_pad_mask"]) > 0
    mol_type = np.asarray(feats["mol_type"])
    atom_asym = _atom_asym(feats)
    n_tok = asym.shape[0]

    key = np.full(n_tok, -1, np.int32)
    atom = np.zeros(n_tok, np.int32)
    index = np.zeros(n_tok, np.int32)
    token_idx = atom_idx = 0
    # Include the padding chain ID. It contributes no real tokens or atoms.
    for c, cid in enumerate(np.unique(asym)):
        n_t = int((tok_pad & (asym == cid)).sum())
        chain_atoms = np.flatnonzero(atom_pad & (atom_asym == cid))
        n_a = chain_atoms.size
        # Read the molecule type at the running token offset.
        qualifies = token_idx < n_tok and mol_type[token_idx] == NONPOLYMER and n_a >= 3
        if qualifies:
            if n_a != n_t:
                raise ValueError(
                    f"chain {cid}: {n_a} atoms but {n_t} tokens; a NONPOLYMER chain "
                    "must be one token per atom (Boltz-2 tokenization)"
                )
            rows = token_idx + np.arange(n_a)
            if rows[-1] < n_tok:
                key[rows] = c
                atom[rows] = chain_atoms
                index[rows] = atom_idx + np.arange(n_a)
        token_idx += n_t
        atom_idx += n_a

    chain_ids = np.unique(asym[tok_pad])
    if num_chains is not None:
        if chain_ids.size > num_chains:
            raise ValueError(f"{chain_ids.size} chains exceed num_chains={num_chains}")
        chain_ids = np.pad(chain_ids, (0, num_chains - chain_ids.size), constant_values=-1)
    return {
        "conf_frame_key": key,
        "conf_frame_atom": atom,
        "conf_frame_index": index,
        "conf_chain_ids": chain_ids.astype(np.int32),
    }


# --------------------------------------------------------------------------------------
# In the model (one sample)
# --------------------------------------------------------------------------------------


def bin_centers(num_bins: int, end: float) -> np.ndarray:
    width = end / num_bins
    return (0.5 * width + width * np.arange(num_bins, dtype=np.float64)).astype(np.float32)


def _chunked_weighted_softmax(logits: Float[Array, "n n b"], weights: Float[Array, " b"]) -> Float[Array, "n n"]:
    """Row-chunked ``sum(softmax(logits.astype(f32), -1) * weights, -1)`` without materializing ``[n, n, b]`` probs."""
    n, _, b = logits.shape
    per_row = n * b * 4
    raw = max(1, (64 << 20) // max(1, per_row))
    row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))

    def slab(x: Array) -> Array:
        return jnp.sum(jax.nn.softmax(x.astype(jnp.float32), axis=-1) * weights, axis=-1)

    if n <= row_chunk:
        return slab(logits)
    full = (n // row_chunk) * row_chunk
    starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
    body = jax.checkpoint(
        lambda i0: slab(jax.lax.dynamic_slice_in_dim(logits, i0, row_chunk, axis=0)),
        prevent_cse=False,
    )
    out = jax.lax.map(body, starts).reshape(full, n)
    if full != n:
        out = jnp.concatenate((out, slab(logits[full:])), axis=0)
    return out


def distogram_contact_probs(distogram_logits: Float[Array, "n n b"]) -> Float[Array, "n n"]:
    """Sum of softmax probabilities over the first ``CONTACT_BINS`` distogram bins, row-chunked."""
    n, _, b = distogram_logits.shape
    per_row = n * b * 4
    raw = max(1, (64 << 20) // max(1, per_row))
    row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))

    def slab(x: Array) -> Array:
        return jnp.sum(jax.nn.softmax(x.astype(jnp.float32), axis=-1)[..., :CONTACT_BINS], axis=-1)

    if n <= row_chunk:
        return slab(distogram_logits)
    full = (n // row_chunk) * row_chunk
    starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
    body = jax.checkpoint(
        lambda i0: slab(jax.lax.dynamic_slice_in_dim(distogram_logits, i0, row_chunk, axis=0)),
        prevent_cse=False,
    )
    out = jax.lax.map(body, starts).reshape(full, n)
    if full != n:
        out = jnp.concatenate((out, slab(distogram_logits[full:])), axis=0)
    return out


def aggregated_metric(logits: Float[Array, "... b"], end: float = 1.0) -> Float[Array, "..."]:
    """The expectation of the binned prediction (float32)."""
    centers = jnp.asarray(bin_centers(logits.shape[-1], end))
    if logits.ndim == 3:
        return _chunked_weighted_softmax(logits, centers)
    probs = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    return jnp.sum(probs * centers, axis=-1)


def tm_function(d: Float[Array, "..."], n_res: Float[Array, ""]) -> Float[Array, "..."]:
    """The TM-score kernel ``1 / (1 + (d / d0)^2)`` with ``d0`` from the (clipped) length."""
    d0 = 1.24 * (jnp.maximum(n_res, 19.0) - 15.0) ** (1.0 / 3.0) - 1.8
    return 1.0 / (1.0 + (d / d0) ** 2)


def _frames_idx(feats: Feats) -> Array:
    frames = feats["frames_idx"]
    return frames[0] if frames.ndim == 3 else frames  # drop the ensemble axis


def predicted_frames(x: Float[Array, "N 3"], feats: Feats) -> Int[Array, "n 3"]:
    key = feats["conf_frame_key"]
    x_row = x[feats["conf_frame_atom"]]
    dist = jnp.sqrt(jnp.sum(jnp.square(x_row[None, :, :] - x_row[:, None, :]), axis=-1))
    same_chain = (key[:, None] == key[None, :]) & (key[None, :] >= 0)
    _, order = jax.lax.top_k(jnp.where(same_chain, -dist, -jnp.inf), 3)
    ranked = feats["conf_frame_index"][order]
    ligand = jnp.stack([ranked[:, 1], ranked[:, 0], ranked[:, 2]], axis=-1)
    return jnp.where((key >= 0)[:, None], ligand, _frames_idx(feats))


def frame_mask(x: Float[Array, "N 3"], feats: Feats) -> Float[Array, " n"]:
    """Tokens with a valid frame on the predicted coordinates (`compute_frame_pred`'s mask)."""
    fx = x[predicted_frames(x, feats)]  # [n, 3 (frame atom), 3]
    v1, v2 = fx[:, 1] - fx[:, 0], fx[:, 1] - fx[:, 2]
    n1 = jnp.linalg.norm(v1, axis=-1, keepdims=True)
    n2 = jnp.linalg.norm(v2, axis=-1, keepdims=True)
    cos = jnp.sum((v1 / (n1 + 1e-6)) * (v2 / (n2 + 1e-6)), axis=-1)
    valid = (jnp.abs(cos) < 0.9063) & (n1[:, 0] > 1e-2) & (n2[:, 0] > 1e-2)
    return valid.astype(jnp.float32) * feats["token_pad_mask"].astype(jnp.float32)


def _best_row(tm: Array, mask: Array) -> Array:
    """``max_i sum_j(tm * mask) / (sum_j mask + 1e-5)``: the best-aligned token's score."""
    return jnp.max(jnp.sum(tm * mask, axis=-1) / (jnp.sum(mask, axis=-1) + 1e-5))


def compute_ptms(
    pae_logits: Float[Array, "n n b"] | None,
    x: Float[Array, "N 3"],
    feats: Feats,
    *,
    tm: Float[Array, "n n"] | None = None,
) -> dict[str, Array]:
    f32 = jnp.float32
    pad = feats["token_pad_mask"].astype(f32)
    valid = frame_mask(x, feats)
    asym = feats["asym_id"]
    other_chain = (asym[None, :] != asym[:, None]).astype(f32)
    pair_ptm = valid[:, None] * pad[None, :] * pad[:, None]
    pair_iptm = pair_ptm * other_chain

    if tm is None:
        assert pae_logits is not None
        tm_value = tm_function(jnp.asarray(bin_centers(pae_logits.shape[-1], 32.0)), pad.sum())
        tm = _chunked_weighted_softmax(pae_logits, tm_value)  # [n, n]

    mol_type = feats["mol_type"]
    ligand = (mol_type == NONPOLYMER).astype(f32)
    protein = (mol_type == PROTEIN).astype(f32)
    ligand_pairs = ligand[:, None] * protein[None, :] + protein[:, None] * ligand[None, :]

    # Chain pairs, densely: row sums per partner chain by one (one-hot) matmul, at
    # full float32 precision so TF32 cannot round the summed values.
    member = (asym[:, None] == feats["conf_chain_ids"][None, :]).astype(f32)  # [n, C]
    row = valid * pad
    per_chain = jnp.matmul(tm * pad[None, :], member, precision=jax.lax.Precision.HIGHEST)
    numerator = row[:, None] * per_chain  # [i, a]
    denominator = row[:, None] * jnp.sum(pad[:, None] * member, axis=0)[None, :] + 1e-5
    per_row = numerator / denominator  # [i, a]; 0 where row i is masked
    pair_chains = jnp.max(per_row[:, :, None] * member[:, None, :], axis=0)  # [a, b]
    return {
        "ptm": _best_row(tm, pair_ptm),
        "iptm": _best_row(tm, pair_iptm),
        "ligand_iptm": _best_row(tm, pair_iptm * ligand_pairs),
        "protein_iptm": _best_row(tm, pair_iptm * protein[:, None] * protein[None, :]),
        "pair_chains_iptm": pair_chains,
    }


def plddt_aggregates(plddt: Float[Array, " n"], d: Float[Array, "n n"], feats: Feats) -> dict[str, Array]:
    f32 = jnp.float32
    pad = feats["token_pad_mask"].astype(f32)
    asym = feats["asym_id"]
    ligand = (feats["mol_type"] == NONPOLYMER).astype(f32)
    complex_plddt = jnp.sum(plddt * pad) / jnp.sum(pad)

    contact = (d < CONTACT_CUTOFF).astype(f32) * pad[None, :]
    other_chain = (asym[:, None] != asym[None, :]).astype(f32)
    interface = jnp.max(contact * other_chain * (1.0 - ligand)[:, None], axis=-1)
    non_interface = (1.0 - interface) * (1.0 - ligand)
    weight = ligand * LIGAND_WEIGHT + interface * INTERFACE_WEIGHT + non_interface * NON_INTERFACE_WEIGHT
    complex_iplddt = jnp.sum(plddt * pad * weight) / jnp.sum(pad * weight)
    return {"complex_plddt": complex_plddt, "complex_iplddt": complex_iplddt}


def pde_aggregates(
    pde: Float[Array, "n n"], distogram_logits: Float[Array, "n n b"] | Float[Array, "n n"], feats: Feats
) -> dict[str, Array]:
    f32 = jnp.float32
    pad = feats["token_pad_mask"].astype(f32)
    asym = feats["asym_id"]
    prob_contact = (
        distogram_logits.astype(f32) if distogram_logits.ndim == 2 else distogram_contact_probs(distogram_logits)
    )
    n = pad.shape[0]
    pair = pad[:, None] * pad[None, :] * (1.0 - jnp.eye(n, dtype=f32))
    weight = pair * prob_contact
    complex_pde = jnp.sum(pde * weight) / jnp.sum(weight)
    interface = weight * (asym[:, None] != asym[None, :])
    complex_ipde = jnp.sum(pde * interface) / (jnp.sum(interface) + 1e-5)
    return {"complex_pde": complex_pde, "complex_ipde": complex_ipde}


# --------------------------------------------------------------------------------------
# Host-side summary (models/boltz2.py predict_step, data/write/writer.py)
# --------------------------------------------------------------------------------------


def confidence_score(complex_plddt: Any, iptm: Any, ptm: Any) -> np.ndarray:
    """The ranking score `(4 * complex_plddt + ipTM) / 5` of every sample, float32."""
    plddt = np.asarray(complex_plddt, np.float32)
    iptm = np.asarray(iptm, np.float32)
    ptm = np.asarray(ptm, np.float32)
    # torch.allclose(a, 0): |a| <= atol + rtol * 0 with atol=1e-8.
    interface = ptm if np.all(np.abs(iptm) <= 1e-8) else iptm
    return ((np.float32(4) * plddt + interface) / np.float32(5)).astype(np.float32)


def rank_samples(score: Any) -> np.ndarray:
    """Sample indices, best first (`argsort(confidence_score, descending=True)`)."""
    return np.argsort(-np.asarray(score, np.float32), kind="stable")


def confidence_summary(outputs: Mapping[str, Any], sample: int, chain_ids: Any) -> dict[str, Any]:
    """One sample's `confidence_<id>_model_<rank>.json` contents, as the writer builds it."""
    summary: dict[str, Any] = {
        key: float(np.asarray(outputs[key], np.float32)[sample]) for key in CONFIDENCE_KEYS if key in outputs
    }
    if "pair_chains_iptm" not in outputs:
        return summary
    ids = [int(c) for c in np.asarray(chain_ids) if c >= 0]
    table = np.asarray(outputs["pair_chains_iptm"], np.float32)[sample]
    summary["chains_ptm"] = {c: float(table[a, a]) for a, c in enumerate(ids)}
    summary["pair_chains_iptm"] = {c1: {c2: float(table[a, b]) for b, c2 in enumerate(ids)} for a, c1 in enumerate(ids)}
    return summary
