import math

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from mufold.models.boltz2.model.trunk import torch_linspace

__all__ = [
    "LIGAND",
    "PROTEIN",
    "compute_distogram_entropy",
    "compute_expected_distance",
    "distogram_bin_centers",
]

type Feats = dict[str, Array]

# const.chain_type_ids: PROTEIN 0, DNA 1, RNA 2, NONPOLYMER 3.
PROTEIN = 0
LIGAND = 3


def distogram_bin_centers(num_bins: int = 64, min_dist: float = 2.0, max_dist: float = 22.0) -> Float[Array, " b"]:
    boundaries = jnp.asarray(torch_linspace(min_dist, max_dist, num_bins - 1))
    interior = (boundaries[:-1] + boundaries[1:]) * 0.5
    return jnp.concatenate([jnp.float32([1.5]), interior, jnp.float32([24.5])])


def compute_expected_distance(
    pdistogram: Float[Array, "n n b"], min_dist: float = 2.0, max_dist: float = 22.0
) -> Float[Array, "n n"]:
    probs = jax.nn.softmax(pdistogram.astype(jnp.float32), axis=-1)
    centers = distogram_bin_centers(pdistogram.shape[-1], min_dist, max_dist)
    return jnp.einsum("...b,b->...", probs, centers)


def _masked_mean(value: Float[Array, "n n"], mask: Float[Array, "n n"]) -> Float[Array, ""]:
    return jnp.sum(value * mask) / jnp.maximum(jnp.sum(mask), 1.0)


def compute_distogram_entropy(
    pdistogram: Float[Array, "n n b"],
    feats: Feats,
    custom_mask: Float[Array, " n"] | None = None,
) -> dict[str, Array]:
    """Per-pair distogram entropy, normalized by `log(num_bins)`, and its PP/PL/LL means."""
    pred = pdistogram.astype(jnp.float32)
    n_bins = pred.shape[-1]

    base = feats["token_disto_mask"] if custom_mask is None else custom_mask
    base = base.astype(jnp.float32)
    base_mask = base[None, :] * base[:, None]
    base_mask = base_mask * (1.0 - jnp.eye(base_mask.shape[0], dtype=jnp.float32))

    mol_type = feats["mol_type"]
    is_protein = (mol_type == PROTEIN).astype(jnp.float32)
    is_ligand = (mol_type == LIGAND).astype(jnp.float32)

    pp_mask = base_mask * (is_protein[:, None] * is_protein[None, :])
    ll_mask = base_mask * (is_ligand[:, None] * is_ligand[None, :])
    pl_mask = base_mask * (is_protein[:, None] * is_ligand[None, :] + is_ligand[:, None] * is_protein[None, :])

    log_q = jax.nn.log_softmax(pred, axis=-1)
    q = jnp.exp(log_q)
    h_pair = -jnp.sum(q * log_q, axis=-1) / math.log(n_bins)

    return {
        "entropy_pair": h_pair,
        "entropy_pp": _masked_mean(h_pair, pp_mask),
        "entropy_pl": _masked_mean(h_pair, pl_mask),
        "entropy_ll": _masked_mean(h_pair, ll_mask),
    }
