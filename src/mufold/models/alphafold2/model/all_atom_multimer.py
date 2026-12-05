import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from jaxtyping import Array, Float, Int

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.model import geometry

__all__ = [
    "CHI_ATOM_INDICES",
    "RESTYPE_ATOM14_MASK",
    "RESTYPE_ATOM14_TO_ATOM37",
    "RESTYPE_ATOM37_MASK",
    "RESTYPE_ATOM37_TO_ATOM14",
    "atom14_to_atom37",
    "atom37_to_atom14",
    "compute_chi_angles",
    "frames_and_literature_positions_to_atom14_pos",
    "get_atom14_mask",
    "get_atom14_to_atom37_map",
    "get_atom37_mask",
    "get_atom37_to_atom14_map",
    "get_chi_atom_indices",
    "make_backbone_affine",
    "make_transform_from_reference",
    "torsion_angles_to_frames",
]


def _batched_gather(params: ArrayLike, indices: ArrayLike, axis: int = 0, batch_dims: int = 0) -> Array:
    """Clips out-of-range indices along the gather axis."""

    def take_fn(p: ArrayLike, i: ArrayLike) -> Array:
        return jnp.take(p, i, axis=axis, mode="clip")

    for _ in range(batch_dims):
        take_fn = jax.vmap(take_fn)
    return take_fn(params, indices)


# Build lookup tables once at import.


def _make_chi_atom_indices() -> np.ndarray:
    """Atom37 indices of the four atoms of each chi angle, `[21 restypes, 4 chis, 4 atoms]`."""
    chi_atom_indices = []
    for residue_name in residue_constants.restypes:
        residue_name = residue_constants.restype_1to3[residue_name]
        residue_chi_angles = residue_constants.chi_angles_atoms[residue_name]
        atom_indices = [[residue_constants.atom_order[atom] for atom in chi_angle] for chi_angle in residue_chi_angles]
        for _ in range(4 - len(atom_indices)):
            atom_indices.append([0, 0, 0, 0])  # chi angles not defined on the residue
        chi_atom_indices.append(atom_indices)
    chi_atom_indices.append([[0, 0, 0, 0]] * 4)  # UNK
    return np.array(chi_atom_indices)


def _make_restype_atom37_mask() -> np.ndarray:
    restype_atom37_mask = np.zeros([21, 37], dtype=np.float32)
    for restype, restype_letter in enumerate(residue_constants.restypes):
        restype_name = residue_constants.restype_1to3[restype_letter]
        for atom_name in residue_constants.residue_atoms[restype_name]:
            restype_atom37_mask[restype, residue_constants.atom_order[atom_name]] = 1
    return restype_atom37_mask


def _make_restype_atom14_mask() -> np.ndarray:
    restype_atom14_mask = []
    for rt in residue_constants.restypes:
        atom_names = residue_constants.restype_name_to_atom14_names[residue_constants.restype_1to3[rt]]
        restype_atom14_mask.append([(1.0 if name else 0.0) for name in atom_names])
    restype_atom14_mask.append([0.0] * 14)
    return np.array(restype_atom14_mask, dtype=np.float32)


def _make_restype_atom37_to_atom14() -> np.ndarray:
    """For each (restype, atom37 slot), its atom14 index; 0 where absent. ``[21, 37]``."""
    restype_atom37_to_atom14 = []
    for rt in residue_constants.restypes:
        atom_names = residue_constants.restype_name_to_atom14_names[residue_constants.restype_1to3[rt]]
        atom_name_to_idx14 = {name: i for i, name in enumerate(atom_names)}
        restype_atom37_to_atom14.append([atom_name_to_idx14.get(name, 0) for name in residue_constants.atom_types])
    restype_atom37_to_atom14.append([0] * 37)
    return np.array(restype_atom37_to_atom14, dtype=np.int32)


def _make_restype_atom14_to_atom37() -> np.ndarray:
    """For each (restype, atom14 slot), its atom37 index; 0 where empty. ``[21, 14]``."""
    restype_atom14_to_atom37 = []
    for rt in residue_constants.restypes:
        atom_names = residue_constants.restype_name_to_atom14_names[residue_constants.restype_1to3[rt]]
        restype_atom14_to_atom37.append([(residue_constants.atom_order[name] if name else 0) for name in atom_names])
    restype_atom14_to_atom37.append([0] * 14)  # UNK
    return np.array(restype_atom14_to_atom37, dtype=np.int32)


CHI_ATOM_INDICES = _make_chi_atom_indices()
RESTYPE_ATOM14_TO_ATOM37 = _make_restype_atom14_to_atom37()
RESTYPE_ATOM37_TO_ATOM14 = _make_restype_atom37_to_atom14()
RESTYPE_ATOM37_MASK = _make_restype_atom37_mask()
RESTYPE_ATOM14_MASK = _make_restype_atom14_mask()


def get_atom37_mask(aatype: Int[Array, "*n"]) -> Float[Array, "*n 37"]:
    return _batched_gather(jnp.asarray(RESTYPE_ATOM37_MASK), aatype)


def get_atom14_mask(aatype: Int[Array, "*n"]) -> Float[Array, "*n 14"]:
    return _batched_gather(jnp.asarray(RESTYPE_ATOM14_MASK), aatype)


def get_atom14_to_atom37_map(aatype: Int[Array, "*n"]) -> Int[Array, "*n 14"]:
    """Per residue, the atom37 index of each atom14 slot."""
    return _batched_gather(jnp.asarray(RESTYPE_ATOM14_TO_ATOM37), aatype)


def get_atom37_to_atom14_map(aatype: Int[Array, "*n"]) -> Int[Array, "*n 37"]:
    """Per residue, the atom14 index of each atom37 slot."""
    return _batched_gather(jnp.asarray(RESTYPE_ATOM37_TO_ATOM14), aatype)


def atom14_to_atom37(atom14_data: Array, aatype: Int[Array, " n"]) -> Array:
    """Scatter ``[N, 14(, ...)]`` per-atom data into atom37 slots, zero where absent."""
    assert len(atom14_data.shape) in [2, 3]
    idx_atom37_to_atom14 = get_atom37_to_atom14_map(aatype)
    atom37_data = _batched_gather(atom14_data, idx_atom37_to_atom14, batch_dims=1)
    atom37_mask = get_atom37_mask(aatype)
    if len(atom14_data.shape) == 2:
        atom37_data *= atom37_mask
    elif len(atom14_data.shape) == 3:
        atom37_data *= atom37_mask[:, :, None].astype(atom37_data.dtype)
    return atom37_data


def atom37_to_atom14(
    aatype: Int[Array, " n"],
    all_atom_pos: geometry.Vec3Array,
    all_atom_mask: Float[Array, "n 37"],
) -> tuple[geometry.Vec3Array, Float[Array, "n 14"]]:
    """Gather atom37 positions (and their mask) into atom14 slots."""
    residx_atom14_to_atom37 = _batched_gather(jnp.asarray(RESTYPE_ATOM14_TO_ATOM37), aatype)
    atom14_mask = _batched_gather(all_atom_mask, residx_atom14_to_atom37, batch_dims=1).astype(jnp.float32)
    # Only slots the residue type actually has.
    atom14_mask *= _batched_gather(jnp.asarray(RESTYPE_ATOM14_MASK), aatype)
    atom14_positions = jax.tree.map(lambda x: _batched_gather(x, residx_atom14_to_atom37, batch_dims=1), all_atom_pos)
    atom14_positions = atom14_mask * atom14_positions
    return atom14_positions, atom14_mask


def torsion_angles_to_frames(
    aatype: Int[Array, " n"],
    backb_to_global: geometry.Rigid3Array,
    torsion_angles_sin_cos: Float[Array, "n 7 2"],
) -> geometry.Rigid3Array:
    """The 8 rigid-group frames per residue, in the global frame (Suppl. Alg. 24)."""
    assert len(aatype.shape) == 1, f"Expected array of rank 1, got {aatype.shape}."
    assert len(backb_to_global.rotation.shape) == 1, f"Expected array of rank 1, got {backb_to_global.rotation.shape}"
    assert len(torsion_angles_sin_cos.shape) == 3, f"wrong shape {torsion_angles_sin_cos.shape}"
    assert torsion_angles_sin_cos.shape[1] == 7, f"wrong shape {torsion_angles_sin_cos.shape}"
    assert torsion_angles_sin_cos.shape[2] == 2, f"wrong shape {torsion_angles_sin_cos.shape}"

    # Default frames of every rigid group, [N, 8].
    m = _batched_gather(residue_constants.restype_rigid_group_default_frame, aatype)
    default_frames = geometry.Rigid3Array.from_array4x4(m)

    sin_angles = torsion_angles_sin_cos[..., 0]
    cos_angles = torsion_angles_sin_cos[..., 1]

    # A zero rotation for the backbone group.
    (num_residues,) = aatype.shape
    sin_angles = jnp.concatenate([jnp.zeros([num_residues, 1]), sin_angles], axis=-1)
    cos_angles = jnp.concatenate([jnp.ones([num_residues, 1]), cos_angles], axis=-1)
    zeros = jnp.zeros_like(sin_angles)
    ones = jnp.ones_like(sin_angles)

    # Rotations about the x axis, [N, 8].
    all_rots = geometry.Rot3Array(
        *(ones, zeros, zeros),
        *(zeros, cos_angles, -sin_angles),
        *(zeros, sin_angles, cos_angles),
    )
    all_frames = default_frames.compose_rotation(all_rots)

    # chi2, chi3 and chi4 are relative to the previous chi frame.
    chi1_frame_to_backb = all_frames[:, 4]
    chi2_frame_to_backb = chi1_frame_to_backb @ all_frames[:, 5]
    chi3_frame_to_backb = chi2_frame_to_backb @ all_frames[:, 6]
    chi4_frame_to_backb = chi3_frame_to_backb @ all_frames[:, 7]

    all_frames_to_backb = jax.tree.map(
        lambda *x: jnp.concatenate(x, axis=-1),
        all_frames[:, 0:5],
        chi2_frame_to_backb[:, None],
        chi3_frame_to_backb[:, None],
        chi4_frame_to_backb[:, None],
    )
    return backb_to_global[:, None] @ all_frames_to_backb


def frames_and_literature_positions_to_atom14_pos(
    aatype: Int[Array, " n"], all_frames_to_global: geometry.Rigid3Array
) -> geometry.Vec3Array:
    residx_to_group_idx = _batched_gather(residue_constants.restype_atom14_to_rigid_group, aatype)
    group_mask = jax.nn.one_hot(residx_to_group_idx, num_classes=8)  # [N, 14, 8]

    # Rigid3Array [N, 14].
    map_atoms_to_global = jax.tree.map(lambda x: jnp.sum(x[:, None, :] * group_mask, axis=-1), all_frames_to_global)
    lit_positions = geometry.Vec3Array.from_array(
        _batched_gather(residue_constants.restype_atom14_rigid_group_positions, aatype)
    )
    pred_positions = map_atoms_to_global.apply_to_point(lit_positions)

    mask = _batched_gather(residue_constants.restype_atom14_mask, aatype)
    return pred_positions * mask


def get_chi_atom_indices() -> Int[Array, "21 4 4"]:
    return jnp.asarray(CHI_ATOM_INDICES)


def compute_chi_angles(
    positions: geometry.Vec3Array,
    mask: Float[Array, "n 37"],
    aatype: Int[Array, " n"],
) -> tuple[Float[Array, "n 4"], Float[Array, "n 4"]]:
    """The four chi angles of each residue from atom37 positions, and their mask."""
    assert positions.shape[-1] == residue_constants.atom_type_num
    assert mask.shape[-1] == residue_constants.atom_type_num

    # [N, chis=4, atoms=4] atom37 indices.
    atom_indices = _batched_gather(params=get_chi_atom_indices(), indices=aatype, axis=0)
    chi_angle_atoms = jax.tree.map(
        lambda x: _batched_gather(params=x, indices=atom_indices, axis=-1, batch_dims=1),
        positions,
    )
    a, b, c, d = [chi_angle_atoms[..., i] for i in range(4)]
    chi_angles = geometry.dihedral_angle(a, b, c, d)

    # The chi mask, with UNK appended. [restypes, 4].
    chi_angles_mask = [*residue_constants.chi_angles_mask, [0.0, 0.0, 0.0, 0.0]]
    chi_mask = _batched_gather(params=jnp.asarray(chi_angles_mask), indices=aatype, axis=0)

    # ...and only where all four atoms are present.
    chi_angle_atoms_mask = _batched_gather(params=mask, indices=atom_indices, axis=-1, batch_dims=1)
    chi_angle_atoms_mask = jnp.prod(chi_angle_atoms_mask, axis=-1)
    chi_mask = chi_mask * chi_angle_atoms_mask.astype(jnp.float32)
    return chi_angles, chi_mask


def make_transform_from_reference(
    a_xyz: geometry.Vec3Array, b_xyz: geometry.Vec3Array, c_xyz: geometry.Vec3Array
) -> geometry.Rigid3Array:
    rotation = geometry.Rot3Array.from_two_vectors(c_xyz - b_xyz, a_xyz - b_xyz)
    return geometry.Rigid3Array(rotation, b_xyz)


def make_backbone_affine(
    positions: geometry.Vec3Array,
    mask: Float[Array, "n 37"],
    aatype: Int[Array, " n"],
) -> tuple[geometry.Rigid3Array, Float[Array, " n"]]:
    """The (N, CA, C) frame and its mask."""
    del aatype
    a = residue_constants.atom_order["N"]
    b = residue_constants.atom_order["CA"]
    c = residue_constants.atom_order["C"]

    rigid_mask = (mask[:, a] * mask[:, b] * mask[:, c]).astype(jnp.float32)
    rigid = make_transform_from_reference(a_xyz=positions[:, a], b_xyz=positions[:, b], c_xyz=positions[:, c])
    return rigid, rigid_mask
