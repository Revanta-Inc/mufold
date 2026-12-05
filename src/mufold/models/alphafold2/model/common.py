from typing import overload

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from mufold.models.alphafold2.common import residue_constants

__all__ = ["create_extra_msa_feature", "dgram_from_positions", "pseudo_beta_fn"]


def dgram_from_positions(
    positions: Float[Array, "... r 3"], num_bins: int, min_bin: float, max_bin: float
) -> Float[Array, "... r r bins"]:
    lower_breaks = jnp.square(jnp.linspace(min_bin, max_bin, num_bins))
    upper_breaks = jnp.concatenate([lower_breaks[1:], jnp.array([1e8], dtype=jnp.float32)])
    dist2 = jnp.sum(
        jnp.square(positions[..., :, None, :] - positions[..., None, :, :]),
        axis=-1,
        keepdims=True,
    )
    return (dist2 > lower_breaks).astype(jnp.float32) * (dist2 < upper_breaks).astype(jnp.float32)


@overload
def pseudo_beta_fn(aatype: Array, all_atom_positions: Array, all_atom_masks: None) -> Array: ...


@overload
def pseudo_beta_fn(aatype: Array, all_atom_positions: Array, all_atom_masks: Array) -> tuple[Array, Array]: ...


def pseudo_beta_fn(
    aatype: Int[Array, "... r"],
    all_atom_positions: Float[Array, "... r 37 3"],
    all_atom_masks: Float[Array, "... r 37"] | None,
) -> Float[Array, "... r 3"] | tuple[Float[Array, "... r 3"], Float[Array, "... r"]]:
    is_gly = aatype == residue_constants.restype_order["G"]
    ca, cb = residue_constants.atom_order["CA"], residue_constants.atom_order["CB"]
    pseudo_beta = jnp.where(is_gly[..., None], all_atom_positions[..., ca, :], all_atom_positions[..., cb, :])
    if all_atom_masks is None:
        return pseudo_beta
    mask = jnp.where(is_gly, all_atom_masks[..., ca], all_atom_masks[..., cb])
    return pseudo_beta, mask.astype(jnp.float32)


def create_extra_msa_feature(batch: dict[str, Array]) -> Float[Array, "e r 25"]:
    """One-hot extra MSA (23 classes: 20 aa, X, gap, mask) plus deletion features."""
    return jnp.concatenate(
        [
            jax.nn.one_hot(batch["extra_msa"], 23),
            batch["extra_has_deletion"][..., None],
            batch["extra_deletion_value"][..., None],
        ],
        axis=-1,
    )
