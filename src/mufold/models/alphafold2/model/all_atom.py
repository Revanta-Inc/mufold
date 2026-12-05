from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.model import r3

__all__ = [
    "atom14_to_atom37",
    "atom37_to_atom14",
    "atom37_to_torsion_angles",
    "batched_gather",
    "frames_and_literature_positions_to_atom14_pos",
    "get_chi_atom_indices",
    "torsion_angles_to_frames",
]


def batched_gather(params: Any, indices: Array, axis: int = 0, batch_dims: int = 0) -> Array:
    """Clips out-of-range indices along the gather axis."""

    def take_fn(p: Array, i: Array) -> Array:
        return jnp.take(p, i, axis=axis, mode="clip")

    for _ in range(batch_dims):
        take_fn = jax.vmap(take_fn)
    return take_fn(params, indices)


def get_chi_atom_indices() -> Int[Array, "21 4 4"]:
    """atom37 indices of the four atoms of each chi angle, per residue type."""
    chi_atom_indices = []
    for residue_name in residue_constants.restypes:
        residue_name = residue_constants.restype_1to3[residue_name]
        residue_chi_angles = residue_constants.chi_angles_atoms[residue_name]
        atom_indices = [[residue_constants.atom_order[atom] for atom in chi_angle] for chi_angle in residue_chi_angles]
        atom_indices += [[0, 0, 0, 0]] * (4 - len(atom_indices))
        chi_atom_indices.append(atom_indices)

    chi_atom_indices.append([[0, 0, 0, 0]] * 4)  # UNKNOWN residue
    return jnp.asarray(chi_atom_indices)


def atom14_to_atom37(atom14_data: Float[Array, "n 14 *c"], batch: Mapping[str, Array]) -> Float[Array, "n 37 *c"]:
    assert len(atom14_data.shape) in [2, 3]
    atom37_data = batched_gather(atom14_data, batch["residx_atom37_to_atom14"], batch_dims=1)
    if len(atom14_data.shape) == 2:
        atom37_data *= batch["atom37_atom_exists"]
    else:
        atom37_data *= batch["atom37_atom_exists"][:, :, None].astype(atom37_data.dtype)
    return atom37_data


def atom37_to_atom14(atom37_data: Float[Array, "n 37 *c"], batch: Mapping[str, Array]) -> Float[Array, "n 14 *c"]:
    assert len(atom37_data.shape) in [2, 3]
    atom14_data = batched_gather(atom37_data, batch["residx_atom14_to_atom37"], batch_dims=1)
    if len(atom37_data.shape) == 2:
        atom14_data *= batch["atom14_atom_exists"].astype(atom14_data.dtype)
    else:
        atom14_data *= batch["atom14_atom_exists"][:, :, None].astype(atom14_data.dtype)
    return atom14_data


def atom37_to_torsion_angles(
    aatype: Int[Array, "b n"],
    all_atom_pos: Float[Array, "b n 37 3"],
    all_atom_mask: Float[Array, "b n 37"],
    placeholder_for_undefined: bool = False,
) -> dict[str, Array]:
    """The 7 torsion angles of each residue as (sin, cos)."""
    # Map aatype > 20 to 'Unknown' (20).
    aatype = jnp.minimum(aatype, 20)

    num_batch, num_res = aatype.shape

    pad = jnp.zeros([num_batch, 1, 37, 3], jnp.float32)
    prev_all_atom_pos = jnp.concatenate([pad, all_atom_pos[:, :-1, :, :]], axis=1)

    pad = jnp.zeros([num_batch, 1, 37], jnp.float32)
    prev_all_atom_mask = jnp.concatenate([pad, all_atom_mask[:, :-1, :]], axis=1)

    # The four atoms that define each backbone torsion, (B, N, atoms=4, xyz=3).
    pre_omega_atom_pos = jnp.concatenate(
        [
            prev_all_atom_pos[:, :, 1:3, :],  # prev CA, C
            all_atom_pos[:, :, 0:2, :],  # this N, CA
        ],
        axis=-2,
    )
    phi_atom_pos = jnp.concatenate(
        [
            prev_all_atom_pos[:, :, 2:3, :],  # prev C
            all_atom_pos[:, :, 0:3, :],  # this N, CA, C
        ],
        axis=-2,
    )
    psi_atom_pos = jnp.concatenate(
        [
            all_atom_pos[:, :, 0:3, :],  # this N, CA, C
            all_atom_pos[:, :, 4:5, :],  # this O
        ],
        axis=-2,
    )

    # Their masks, (B, N).
    pre_omega_mask = jnp.prod(prev_all_atom_mask[:, :, 1:3], axis=-1) * jnp.prod(all_atom_mask[:, :, 0:2], axis=-1)
    phi_mask = prev_all_atom_mask[:, :, 2] * jnp.prod(all_atom_mask[:, :, 0:3], axis=-1)
    psi_mask = jnp.prod(all_atom_mask[:, :, 0:3], axis=-1) * all_atom_mask[:, :, 4]

    # The chi-angle atoms, (B, N, chis=4, atoms=4) indices -> (..., xyz=3) positions.
    chi_atom_indices = get_chi_atom_indices()
    atom_indices = batched_gather(params=chi_atom_indices, indices=aatype, axis=0, batch_dims=0)
    chis_atom_pos = batched_gather(params=all_atom_pos, indices=atom_indices, axis=-2, batch_dims=2)

    # Which chi angles each residue type has, UNK included, (B, N, chis=4).
    chi_angles_mask = jnp.asarray([*residue_constants.chi_angles_mask, [0.0, 0.0, 0.0, 0.0]])
    chis_mask = batched_gather(params=chi_angles_mask, indices=aatype, axis=0, batch_dims=0)

    # ... and whose four atoms are all present.
    chi_angle_atoms_mask = batched_gather(params=all_atom_mask, indices=atom_indices, axis=-1, batch_dims=2)
    chi_angle_atoms_mask = jnp.prod(chi_angle_atoms_mask, axis=-1)
    chis_mask = chis_mask * chi_angle_atoms_mask.astype(jnp.float32)

    # (B, N, torsions=7, atoms=4, xyz=3)
    torsions_atom_pos = jnp.concatenate(
        [
            pre_omega_atom_pos[:, :, None, :, :],
            phi_atom_pos[:, :, None, :, :],
            psi_atom_pos[:, :, None, :, :],
            chis_atom_pos,
        ],
        axis=2,
    )

    # (B, N, torsions=7)
    torsion_angles_mask = jnp.concatenate(
        [pre_omega_mask[:, :, None], phi_mask[:, :, None], psi_mask[:, :, None], chis_mask],
        axis=2,
    )

    # A frame from the first three atoms: the second on the negative x axis,
    # the third at the origin, the first in the xy plane.
    torsion_frames = r3.rigids_from_3_points(
        point_on_neg_x_axis=r3.vecs_from_tensor(torsions_atom_pos[:, :, :, 1, :]),
        origin=r3.vecs_from_tensor(torsions_atom_pos[:, :, :, 2, :]),
        point_on_xy_plane=r3.vecs_from_tensor(torsions_atom_pos[:, :, :, 0, :]),
    )

    # The fourth atom in that frame; its y and z give the angle.
    forth_atom_rel_pos = r3.rigids_mul_vecs(
        r3.invert_rigids(torsion_frames), r3.vecs_from_tensor(torsions_atom_pos[:, :, :, 3, :])
    )

    # (B, N, torsions=7, sincos=2)
    torsion_angles_sin_cos = jnp.stack([forth_atom_rel_pos.z, forth_atom_rel_pos.y], axis=-1)
    torsion_angles_sin_cos /= jnp.sqrt(jnp.sum(jnp.square(torsion_angles_sin_cos), axis=-1, keepdims=True) + 1e-8)

    # Mirror psi, because it was computed from the oxygen.
    torsion_angles_sin_cos *= jnp.asarray([1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0])[None, None, :, None]

    # Alternative angles for the atom-naming ambiguities.
    chi_is_ambiguous = batched_gather(jnp.asarray(residue_constants.chi_pi_periodic), aatype)
    mirror_torsion_angles = jnp.concatenate([jnp.ones([num_batch, num_res, 3]), 1.0 - 2.0 * chi_is_ambiguous], axis=-1)
    alt_torsion_angles_sin_cos = torsion_angles_sin_cos * mirror_torsion_angles[:, :, :, None]

    if placeholder_for_undefined:
        # Placeholder torsions for undefined angles (e.g. the N-terminal pre-omega).
        placeholder_torsions = jnp.stack(
            [
                jnp.ones(torsion_angles_sin_cos.shape[:-1]),
                jnp.zeros(torsion_angles_sin_cos.shape[:-1]),
            ],
            axis=-1,
        )
        torsion_angles_sin_cos = torsion_angles_sin_cos * torsion_angles_mask[..., None] + placeholder_torsions * (
            1 - torsion_angles_mask[..., None]
        )
        alt_torsion_angles_sin_cos = alt_torsion_angles_sin_cos * torsion_angles_mask[
            ..., None
        ] + placeholder_torsions * (1 - torsion_angles_mask[..., None])

    return {
        "torsion_angles_sin_cos": torsion_angles_sin_cos,
        "alt_torsion_angles_sin_cos": alt_torsion_angles_sin_cos,
        "torsion_angles_mask": torsion_angles_mask,
    }


def torsion_angles_to_frames(
    aatype: Int[Array, " n"],
    backb_to_global: r3.Rigids,
    torsion_angles_sin_cos: Float[Array, "n 7 2"],
) -> r3.Rigids:
    """The 8 rigid-group frames of each residue from its torsion angles, `(n, 8)`."""
    assert len(aatype.shape) == 1
    assert len(backb_to_global.rot.xx.shape) == 1
    assert len(torsion_angles_sin_cos.shape) == 3
    assert torsion_angles_sin_cos.shape[1] == 7
    assert torsion_angles_sin_cos.shape[2] == 2

    # The default frames of all rigid groups, (N, 8).
    m = batched_gather(residue_constants.restype_rigid_group_default_frame, aatype)
    default_frames = r3.rigids_from_tensor4x4(m)

    # Rotations about the x axis by the given angles.
    sin_angles = torsion_angles_sin_cos[..., 0]
    cos_angles = torsion_angles_sin_cos[..., 1]

    # A zero rotation for the backbone group.
    (num_residues,) = aatype.shape
    sin_angles = jnp.concatenate([jnp.zeros([num_residues, 1]), sin_angles], axis=-1)
    cos_angles = jnp.concatenate([jnp.ones([num_residues, 1]), cos_angles], axis=-1)
    zeros = jnp.zeros_like(sin_angles)
    ones = jnp.ones_like(sin_angles)

    # (N, 8)
    all_rots = r3.Rots(ones, zeros, zeros, zeros, cos_angles, -sin_angles, zeros, sin_angles, cos_angles)

    all_frames = r3.rigids_mul_rots(default_frames, all_rots)

    # chi2, chi3 and chi4 are relative to the previous chi frame, not the
    # backbone; chain them up.
    chi2_frame_to_frame = jax.tree.map(lambda x: x[:, 5], all_frames)
    chi3_frame_to_frame = jax.tree.map(lambda x: x[:, 6], all_frames)
    chi4_frame_to_frame = jax.tree.map(lambda x: x[:, 7], all_frames)

    chi1_frame_to_backb = jax.tree.map(lambda x: x[:, 4], all_frames)
    chi2_frame_to_backb = r3.rigids_mul_rigids(chi1_frame_to_backb, chi2_frame_to_frame)
    chi3_frame_to_backb = r3.rigids_mul_rigids(chi2_frame_to_backb, chi3_frame_to_frame)
    chi4_frame_to_backb = r3.rigids_mul_rigids(chi3_frame_to_backb, chi4_frame_to_frame)

    def _concat_frames(xall: Array, x5: Array, x6: Array, x7: Array) -> Array:
        return jnp.concatenate([xall[:, 0:5], x5[:, None], x6[:, None], x7[:, None]], axis=-1)

    all_frames_to_backb = jax.tree.map(
        _concat_frames, all_frames, chi2_frame_to_backb, chi3_frame_to_backb, chi4_frame_to_backb
    )

    # (N, 8) global frames.
    return r3.rigids_mul_rigids(jax.tree.map(lambda x: x[:, None], backb_to_global), all_frames_to_backb)


def frames_and_literature_positions_to_atom14_pos(aatype: Int[Array, " n"], all_frames_to_global: r3.Rigids) -> r3.Vecs:
    """Place each atom's idealised local position in its rigid group's frame, `(n, 14)`."""
    # The rigid group of every atom, (N, 14).
    residx_to_group_idx = batched_gather(residue_constants.restype_atom14_to_rigid_group, aatype)

    # (N, 14) frames.
    map_atoms_to_global = jax.tree.map(
        lambda x: jnp.take_along_axis(x, residx_to_group_idx, axis=-1), all_frames_to_global
    )

    # The idealised positions in those frames, (N, 14).
    lit_positions = r3.vecs_from_tensor(batched_gather(residue_constants.restype_atom14_rigid_group_positions, aatype))

    pred_positions = r3.rigids_mul_vecs(map_atoms_to_global, lit_positions)

    # Mask out non-existing atoms.
    mask = batched_gather(residue_constants.restype_atom14_mask, aatype)
    return jax.tree.map(lambda x: x * mask, pred_positions)
