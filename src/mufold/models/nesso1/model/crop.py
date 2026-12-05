from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from mufold.models.nesso1.distogram import LIGAND, PROTEIN

__all__ = [
    "CROPPED_FEATS",
    "LIGAND",
    "PROTEIN",
    "affinity_pocket_mask",
    "apply_token_mask",
    "crop_feats",
    "crop_index",
    "crop_pairs",
    "crop_tokens",
    "merge_distogram",
    "min_distance_to_ligand",
    "refine_crop_size",
    "refine_pocket_mask",
    "uncrop_pairs",
    "uncrop_tokens",
]

type Feats = dict[str, Array]

# select_pocket_token_indices' cluster break: a gap of more than 3 *missing*
# residues, i.e. consecutive kept residue ids more than 4 apart.
_CLUSTER_GAP = 4

#: The token features ``Nesso1._crop_feats_by_indices`` slices. Nothing after
#: the refine crop reads any other feature.
CROPPED_FEATS = ("mol_type", "token_pad_mask", "s_esm", "asym_id", "residue_index", "affinity_token_mask")


def refine_crop_size(feats: Mapping[str, Any], *, max_tokens: int = 256) -> int:
    mol_type = np.asarray(feats["mol_type"])
    pad = np.asarray(feats["token_pad_mask"]) != 0
    n_ligand = int(np.sum((mol_type == LIGAND) & pad))
    protein = (mol_type == PROTEIN) & pad
    widest = 1
    if protein.any():
        residues = np.stack([np.asarray(feats["asym_id"])[protein], np.asarray(feats["residue_index"])[protein]], 1)
        widest = int(np.unique(residues, axis=0, return_counts=True)[1].max())
    return min(mol_type.shape[0], max(max_tokens + widest - 1, n_ligand))


def crop_index(keep: Bool[Array, " n"], size: int) -> Int[Array, " k"]:
    """The kept tokens' indices in ascending order, padded to `size` with `n`."""
    n = keep.shape[0]
    return jnp.nonzero(keep, size=size, fill_value=n)[0].astype(jnp.int32)


def crop_tokens(x: Array, index: Int[Array, " k"]) -> Array:
    """``x[index]`` along the token axis, zeros in the empty slots."""
    return x.at[index].get(mode="fill", fill_value=0)


def crop_pairs(x: Array, index: Int[Array, " k"]) -> Array:
    """``x[index][:, index]``, zeros in any pair with an empty slot."""
    return x.at[index[:, None], index[None, :]].get(mode="fill", fill_value=0)


def crop_feats(feats: Feats, index: Int[Array, " k"]) -> Feats:
    out = {k: crop_tokens(feats[k], index) for k in CROPPED_FEATS if k in feats}
    out["token_pad_mask"] = (out["token_pad_mask"] != 0) & (index < feats["token_pad_mask"].shape[0])
    return out


def uncrop_tokens(values: Array, index: Int[Array, " k"], n: int) -> Array:
    return jnp.zeros((n, *values.shape[1:]), values.dtype).at[index].set(values, mode="drop")


def uncrop_pairs(full: Float[Array, "n n ..."], cropped: Float[Array, "k k ..."], index: Int[Array, " k"]) -> Array:
    """``full[keep, keep] = cropped``: the gathered form of :func:`merge_distogram`."""
    return full.at[index[:, None], index[None, :]].set(cropped.astype(full.dtype), mode="drop")


def apply_token_mask(feats: Feats, keep: Bool[Array, " n"]) -> Feats:
    """The masked stand-in for `Nesso1._crop_feats_by_indices`."""
    pad = feats["token_pad_mask"]
    return feats | {"token_pad_mask": (pad != 0) & keep}


def merge_distogram(
    full: Float[Array, "n n b"], refined: Float[Array, "n n b"], keep: Bool[Array, " n"]
) -> Float[Array, "n n b"]:
    """`pdistogram_full[keep, keep] = pdistogram_crop` without the scatter."""
    both = keep[:, None] & keep[None, :]
    return jnp.where(both[..., None], refined, full)


def min_distance_to_ligand(d_exp: Float[Array, "n n"], feats: Feats) -> Float[Array, " n"]:
    """Each token's smallest expected distance to a *padded-valid* ligand token."""
    is_lig = (feats["mol_type"] == LIGAND) & (feats["token_pad_mask"] != 0)
    return jnp.min(jnp.where(is_lig[None, :], d_exp, jnp.inf), axis=-1)


def affinity_pocket_mask(d_exp: Float[Array, "n n"], feats: Feats, *, cutoff: float = 15.0) -> Bool[Array, " n"]:
    mol_type = feats["mol_type"]
    is_protein = mol_type == PROTEIN
    is_ligand = mol_type == LIGAND
    valid = feats["token_pad_mask"] != 0

    has_lig = jnp.any(is_ligand)
    # torch.where(is_ligand, z_exp, 1e6).min(-1): a float32 sentinel, not inf.
    min_to_ligand = jnp.min(jnp.where(is_ligand[None, :], d_exp, jnp.float32(1e6)), axis=-1)
    near = min_to_ligand <= cutoff
    pocket_with_lig = (is_ligand | (is_protein & near)) & valid
    return jnp.where(has_lig, pocket_with_lig, valid)


def refine_pocket_mask(
    d_exp: Float[Array, "n n"],
    feats: Feats,
    *,
    cutoff: float = 22.0,
    max_tokens: int = 256,
) -> Bool[Array, " n"]:
    """Retains every ligand token, then the nearest eligible protein residues. Ligand tokens alone may exceed
    max_tokens.
    """
    n = feats["mol_type"].shape[0]
    idx = jnp.arange(n)
    pad = feats["token_pad_mask"] != 0
    is_prot = (feats["mol_type"] == PROTEIN) & pad
    is_lig = (feats["mol_type"] == LIGAND) & pad
    asym = feats["asym_id"].astype(jnp.int32)
    res = feats["residue_index"].astype(jnp.int32)

    # --- 1-2: ligand, then the nearest protein tokens inside the cutoff ------
    d_lig = min_distance_to_ligand(d_exp, feats)
    within = is_prot & (d_lig <= cutoff)
    budget = max_tokens - jnp.sum(is_lig)
    # Sort by distance, breaking ties by token index.
    order = jnp.argsort(jnp.where(within, d_lig, jnp.inf), stable=True)
    rank = jnp.zeros(n, jnp.int32).at[order].set(idx.astype(jnp.int32))
    kept_prot = within & (rank < budget)
    keep0 = is_lig | kept_prot

    # --- 3: contiguous-sequence expansion -----------------------------------
    same_chain = is_prot[:, None] & is_prot[None, :] & (asym[:, None] == asym[None, :])
    same_res = same_chain & (res[:, None] == res[None, :])
    # A residue counts as kept if any of its tokens is; a chain, likewise.
    res_kept = jnp.any(same_res & kept_prot[None, :], axis=-1)
    chain_kept = jnp.any(same_chain & kept_prot[None, :], axis=-1)

    # Cluster boundaries among the kept residues of a chain: a kept residue
    # starts a cluster when no kept residue of the same chain sits within four
    # *below* it, and ends one when none sits within four above.
    delta = res[:, None] - res[None, :]
    kept_pair = same_chain & res_kept[None, :]
    has_below = jnp.any(kept_pair & (delta > 0) & (delta <= _CLUSTER_GAP), axis=-1)
    has_above = jnp.any(kept_pair & (delta < 0) & (delta >= -_CLUSTER_GAP), axis=-1)
    boundary = res_kept & (~has_below | ~has_above)

    candidate = is_prot & chain_kept & ~res_kept
    d_seq = jnp.min(
        jnp.where(same_chain & boundary[None, :], jnp.abs(delta).astype(jnp.float32), jnp.inf),
        axis=-1,
    )

    # One entry per candidate residue: its lowest-numbered token stands for it.
    first_token = jnp.min(jnp.where(same_res, idx, n), axis=-1)
    head = candidate & (first_token == idx)
    res_size = jnp.sum(same_res, axis=-1)

    # Stable distance ties follow chain ID, then residue index.
    key = jnp.where(head, d_seq, jnp.float32(jnp.inf))
    ranked = jnp.lexsort((res, asym, key))
    size = jnp.where(head, res_size, 0)[ranked]
    before = jnp.sum(keep0) + jnp.cumsum(size) - size
    accepted = jnp.zeros(n, bool).at[ranked].set(before < max_tokens) & head
    added = jnp.any(same_res & accepted[None, :], axis=-1)

    # Keep the whole ligand even when it exceeds the crop budget.
    return jnp.where(budget >= 0, keep0 | added, is_lig)
