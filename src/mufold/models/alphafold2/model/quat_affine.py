import functools
from collections.abc import Callable
from typing import Any, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

__all__ = [
    "QUAT_MULTIPLY",
    "QUAT_MULTIPLY_BY_VEC",
    "QUAT_TO_ROT",
    "QuatAffine",
    "apply_inverse_rot_to_vec",
    "apply_rot_to_vec",
    "make_canonical_transform",
    "make_transform_from_reference",
    "quat_multiply",
    "quat_multiply_by_vec",
    "quat_to_rot",
    "rot_list_to_tensor",
    "rot_to_quat",
    "vec_list_to_tensor",
]

# A 3x3 nested sequence of per-entry arrays, and 3 per-component arrays (or,
# where a function says so, one stacked array).
type Rot = Any
type Vec = Any

# fmt: off
QUAT_TO_ROT = np.zeros((4, 4, 3, 3), dtype=np.float32)

QUAT_TO_ROT[0, 0] = [[ 1, 0, 0], [ 0, 1, 0], [ 0, 0, 1]]  # rr
QUAT_TO_ROT[1, 1] = [[ 1, 0, 0], [ 0,-1, 0], [ 0, 0,-1]]  # ii
QUAT_TO_ROT[2, 2] = [[-1, 0, 0], [ 0, 1, 0], [ 0, 0,-1]]  # jj
QUAT_TO_ROT[3, 3] = [[-1, 0, 0], [ 0,-1, 0], [ 0, 0, 1]]  # kk

QUAT_TO_ROT[1, 2] = [[ 0, 2, 0], [ 2, 0, 0], [ 0, 0, 0]]  # ij
QUAT_TO_ROT[1, 3] = [[ 0, 0, 2], [ 0, 0, 0], [ 2, 0, 0]]  # ik
QUAT_TO_ROT[2, 3] = [[ 0, 0, 0], [ 0, 0, 2], [ 0, 2, 0]]  # jk

QUAT_TO_ROT[0, 1] = [[ 0, 0, 0], [ 0, 0,-2], [ 0, 2, 0]]  # ir
QUAT_TO_ROT[0, 2] = [[ 0, 0, 2], [ 0, 0, 0], [-2, 0, 0]]  # jr
QUAT_TO_ROT[0, 3] = [[ 0,-2, 0], [ 2, 0, 0], [ 0, 0, 0]]  # kr

QUAT_MULTIPLY = np.zeros((4, 4, 4), dtype=np.float32)
QUAT_MULTIPLY[:, :, 0] = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]]
QUAT_MULTIPLY[:, :, 1] = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]]
QUAT_MULTIPLY[:, :, 2] = [[0, 0, 1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, 1, 0, 0]]
QUAT_MULTIPLY[:, :, 3] = [[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0]]
# fmt: on

QUAT_MULTIPLY_BY_VEC = QUAT_MULTIPLY[:, 1:, :]


def rot_to_quat(rot: Rot | Array, unstack_inputs: bool = False) -> Float[Array, "... 4"]:
    """The sign of the quaternion is arbitrary."""
    if unstack_inputs:
        rot = [jnp.moveaxis(x, -1, 0) for x in jnp.moveaxis(rot, -2, 0)]

    [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = rot

    # fmt: off
    k = [[ xx + yy + zz,      zy - yz,      xz - zx,      yx - xy],
         [      zy - yz, xx - yy - zz,      xy + yx,      xz + zx],
         [      xz - zx,      xy + yx, yy - xx - zz,      yz + zy],
         [      yx - xy,      xz + zx,      yz + zy, zz - xx - yy]]
    # fmt: on
    k = (1.0 / 3.0) * jnp.stack([jnp.stack(x, axis=-1) for x in k], axis=-2)

    # Eigenvalues come in non-decreasing order.
    _, qs = jnp.linalg.eigh(k)
    return qs[..., -1]


def rot_list_to_tensor(rot_list: Rot) -> Float[Array, "... 3 3"]:
    """A 3x3 nested list of arrays as one ``[..., 3, 3]`` array."""
    return jnp.stack(
        [
            jnp.stack(rot_list[0], axis=-1),
            jnp.stack(rot_list[1], axis=-1),
            jnp.stack(rot_list[2], axis=-1),
        ],
        axis=-2,
    )


def vec_list_to_tensor(vec_list: Vec) -> Float[Array, "... 3"]:
    return jnp.stack(vec_list, axis=-1)


def quat_to_rot(normalized_quat: Float[Array, "... 4"]) -> list[list[Array]]:
    """A unit quaternion as a 3x3 nested list of rotation-matrix entries."""
    rot_tensor = jnp.sum(
        np.reshape(QUAT_TO_ROT, (4, 4, 9)) * normalized_quat[..., :, None, None] * normalized_quat[..., None, :, None],
        axis=(-3, -2),
    )
    rot = jnp.moveaxis(rot_tensor, -1, 0)  # unstack
    return [[rot[0], rot[1], rot[2]], [rot[3], rot[4], rot[5]], [rot[6], rot[7], rot[8]]]


def quat_multiply_by_vec(quat: Float[Array, "... 4"], vec: Float[Array, "... 3"]) -> Array:
    """Multiply a quaternion by a pure-vector quaternion ``(0, vec)``."""
    return jnp.sum(QUAT_MULTIPLY_BY_VEC * quat[..., :, None, None] * vec[..., None, :, None], axis=(-3, -2))


def quat_multiply(quat1: Float[Array, "... 4"], quat2: Float[Array, "... 4"]) -> Array:
    return jnp.sum(QUAT_MULTIPLY * quat1[..., :, None, None] * quat2[..., None, :, None], axis=(-3, -2))


def apply_rot_to_vec(rot: Rot | Array, vec: Vec | Array, unstack: bool = False) -> list[Array]:
    """``rot @ vec`` on per-component arrays (`unstack`: `vec` is ``[n, 3]``)."""
    if unstack:
        x, y, z = (vec[:, i] for i in range(3))
    else:
        x, y, z = vec
    return [
        rot[0][0] * x + rot[0][1] * y + rot[0][2] * z,
        rot[1][0] * x + rot[1][1] * y + rot[1][2] * z,
        rot[2][0] * x + rot[2][1] * y + rot[2][2] * z,
    ]


def apply_inverse_rot_to_vec(rot: Rot, vec: Vec) -> list[Array]:
    """``rot^T @ vec``: the inverse of a rotation is its transpose."""
    return [
        rot[0][0] * vec[0] + rot[1][0] * vec[1] + rot[2][0] * vec[2],
        rot[0][1] * vec[0] + rot[1][1] * vec[1] + rot[2][1] * vec[2],
        rot[0][2] * vec[0] + rot[1][2] * vec[1] + rot[2][2] * vec[2],
    ]


def _expand[T](tree: T, extra_dims: int) -> T:
    for _ in range(extra_dims):
        tree = jax.tree.map(functools.partial(jnp.expand_dims, axis=-1), tree)
    return tree


class QuatAffine(eqx.Module):
    """Rotation (a quaternion, and its matrix) followed by a translation."""

    quaternion: Any  # [..., 4], or None
    rotation: tuple[tuple[Array, ...], ...]
    translation: tuple[Array, ...]

    def __init__(
        self,
        quaternion: Float[Array, "... 4"] | None,
        translation: Vec | Array,
        rotation: Rot | Array | None = None,
        normalize: bool = True,
        unstack_inputs: bool = False,
    ) -> None:
        if quaternion is not None:
            assert quaternion.shape[-1] == 4

        if unstack_inputs:
            if rotation is not None:
                rotation = [jnp.moveaxis(x, -1, 0) for x in jnp.moveaxis(rotation, -2, 0)]
            translation = jnp.moveaxis(translation, -1, 0)

        if normalize and quaternion is not None:
            quaternion = quaternion / jnp.linalg.norm(quaternion, axis=-1, keepdims=True)

        if rotation is None:
            assert quaternion is not None, "QuatAffine needs a quaternion or a rotation"
            rotation = quat_to_rot(quaternion)

        self.quaternion = quaternion
        self.rotation = tuple(tuple(row) for row in rotation)
        self.translation = tuple(translation)

        assert all(len(row) == 3 for row in self.rotation)
        assert len(self.rotation) == 3
        assert len(self.translation) == 3

    def to_tensor(self) -> Float[Array, "... 7"]:
        """``[..., 7]``: the quaternion, then the translation."""
        return jnp.concatenate([self.quaternion, *(jnp.expand_dims(x, axis=-1) for x in self.translation)], axis=-1)

    def apply_tensor_fn(self, tensor_fn: Callable[[Array], Array]) -> Self:
        return type(self)(
            tensor_fn(self.quaternion),
            [tensor_fn(x) for x in self.translation],
            rotation=[[tensor_fn(x) for x in row] for row in self.rotation],
            normalize=False,
        )

    def apply_rotation_tensor_fn(self, tensor_fn: Callable[[Array], Array]) -> Self:
        """A new QuatAffine with `tensor_fn` applied to the rotation part only."""
        return type(self)(
            tensor_fn(self.quaternion),
            list(self.translation),
            rotation=[[tensor_fn(x) for x in row] for row in self.rotation],
            normalize=False,
        )

    def scale_translation(self, position_scale: float) -> Self:
        return type(self)(
            self.quaternion,
            [x * position_scale for x in self.translation],
            rotation=[list(row) for row in self.rotation],
            normalize=False,
        )

    @classmethod
    def from_tensor(cls, tensor: Float[Array, "... 7"], normalize: bool = False) -> Self:
        """Inverse of :meth:`to_tensor`; the rotation is recomputed from the quaternion."""
        quaternion, tx, ty, tz = jnp.split(tensor, [4, 5, 6], axis=-1)
        return cls(quaternion, [tx[..., 0], ty[..., 0], tz[..., 0]], normalize=normalize)

    def pre_compose(self, update: Float[Array, "... 6"]) -> Self:
        vector_quaternion_update, x, y, z = jnp.split(update, [3, 4, 5], axis=-1)
        trans_update = [
            jnp.squeeze(x, axis=-1),
            jnp.squeeze(y, axis=-1),
            jnp.squeeze(z, axis=-1),
        ]

        new_quaternion = self.quaternion + quat_multiply_by_vec(self.quaternion, vector_quaternion_update)

        trans_update = apply_rot_to_vec(self.rotation, trans_update)
        new_translation = [
            self.translation[0] + trans_update[0],
            self.translation[1] + trans_update[1],
            self.translation[2] + trans_update[2],
        ]

        return type(self)(new_quaternion, new_translation)

    def apply_to_point(self, point: Vec, extra_dims: int = 0) -> list[Array]:
        rotation = _expand(self.rotation, extra_dims)
        translation = _expand(self.translation, extra_dims)
        rot_point = apply_rot_to_vec(rotation, point)
        return [
            rot_point[0] + translation[0],
            rot_point[1] + translation[1],
            rot_point[2] + translation[2],
        ]

    def invert_point(self, transformed_point: Vec, extra_dims: int = 0) -> list[Array]:
        rotation = _expand(self.rotation, extra_dims)
        translation = _expand(self.translation, extra_dims)
        rot_point = [
            transformed_point[0] - translation[0],
            transformed_point[1] - translation[1],
            transformed_point[2] - translation[2],
        ]
        return apply_inverse_rot_to_vec(rotation, rot_point)


def _multiply(a: Array, b: Array) -> Array:
    """3x3 matrix product of ``[3, 3, batch]`` stacks, entry by entry."""
    return jnp.stack(
        [
            jnp.array(
                [
                    a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
                    a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
                    a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
                ]
            ),
            jnp.array(
                [
                    a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
                    a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
                    a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
                ]
            ),
            jnp.array(
                [
                    a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
                    a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
                    a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
                ]
            ),
        ]
    )


def make_canonical_transform(
    n_xyz: Float[Array, "b 3"], ca_xyz: Float[Array, "b 3"], c_xyz: Float[Array, "b 3"]
) -> tuple[Float[Array, "b 3"], Float[Array, "b 3 3"]]:
    """Translation and rotation that put CA at the origin, C on +x and N in the xy plane."""
    assert len(n_xyz.shape) == 2, n_xyz.shape
    assert n_xyz.shape[-1] == 3, n_xyz.shape
    assert n_xyz.shape == ca_xyz.shape == c_xyz.shape, (n_xyz.shape, ca_xyz.shape, c_xyz.shape)

    # Place CA at the origin.
    translation = -ca_xyz
    n_xyz = n_xyz + translation
    c_xyz = c_xyz + translation

    # Place C on the x-axis.
    c_x, c_y, c_z = (c_xyz[:, i] for i in range(3))
    # Rotate by angle c1 in the x-y plane (around the z-axis).
    sin_c1 = -c_y / jnp.sqrt(1e-20 + c_x**2 + c_y**2)
    cos_c1 = c_x / jnp.sqrt(1e-20 + c_x**2 + c_y**2)
    zeros = jnp.zeros_like(sin_c1)
    ones = jnp.ones_like(sin_c1)
    c1_rot_matrix = jnp.stack(
        [
            jnp.array([cos_c1, -sin_c1, zeros]),
            jnp.array([sin_c1, cos_c1, zeros]),
            jnp.array([zeros, zeros, ones]),
        ]
    )

    # Rotate by angle c2 in the x-z plane (around the y-axis).
    sin_c2 = c_z / jnp.sqrt(1e-20 + c_x**2 + c_y**2 + c_z**2)
    cos_c2 = jnp.sqrt(c_x**2 + c_y**2) / jnp.sqrt(1e-20 + c_x**2 + c_y**2 + c_z**2)
    c2_rot_matrix = jnp.stack(
        [
            jnp.array([cos_c2, zeros, sin_c2]),
            jnp.array([zeros, ones, zeros]),
            jnp.array([-sin_c2, zeros, cos_c2]),
        ]
    )

    c_rot_matrix = _multiply(c2_rot_matrix, c1_rot_matrix)
    n_xyz = jnp.stack(apply_rot_to_vec(c_rot_matrix, n_xyz, unstack=True)).T

    # Place N in the x-y plane.
    _, n_y, n_z = (n_xyz[:, i] for i in range(3))
    # Rotate by angle alpha in the y-z plane (around the x-axis).
    sin_n = -n_z / jnp.sqrt(1e-20 + n_y**2 + n_z**2)
    cos_n = n_y / jnp.sqrt(1e-20 + n_y**2 + n_z**2)
    n_rot_matrix = jnp.stack(
        [
            jnp.array([ones, zeros, zeros]),
            jnp.array([zeros, cos_n, -sin_n]),
            jnp.array([zeros, sin_n, cos_n]),
        ]
    )

    return translation, jnp.transpose(_multiply(n_rot_matrix, c_rot_matrix), [2, 0, 1])


def make_transform_from_reference(
    n_xyz: Float[Array, "b 3"], ca_xyz: Float[Array, "b 3"], c_xyz: Float[Array, "b 3"]
) -> tuple[Float[Array, "b 3 3"], Float[Array, "b 3"]]:
    translation, rotation = make_canonical_transform(n_xyz, ca_xyz, c_xyz)
    return jnp.transpose(rotation, (0, 2, 1)), -translation
