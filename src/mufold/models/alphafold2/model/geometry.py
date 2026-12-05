from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, DTypeLike, Float, PRNGKeyArray

__all__ = [
    "Rigid3Array",
    "Rot3Array",
    "Vec3Array",
    "cross",
    "dihedral_angle",
    "dot",
    "euclidean_distance",
    "norm",
    "normalized",
    "random_gaussian_vector",
    "square_euclidean_distance",
    "unstack",
]

type Scalar = float | Array


def unstack(value: Array, axis: int = -1) -> list[Array]:
    """Split `value` along `axis` into squeezed slices."""
    return [jnp.squeeze(v, axis=axis) for v in jnp.split(value, value.shape[axis], axis=axis)]


class _StructOfArray(eqx.Module):
    """Shape, dtype, `len` and indexing shared by the struct-of-array types."""

    # Let NumPy scalars fall back to the struct’s reflected operator.
    __array_ufunc__ = None

    @property
    def shape(self) -> tuple[int, ...]:
        return jax.tree.leaves(self)[0].shape

    @property
    def dtype(self) -> Any:
        return jax.tree.leaves(self)[0].dtype

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of unsized object")  # matches jax.numpy
        return self.shape[0]

    def __getitem__(self, key: Any) -> Any:
        return jax.tree.map(lambda x: x[key], self)


class Vec3Array(_StructOfArray):
    x: Float[Array, "*batch"]
    y: Float[Array, "*batch"]
    z: Float[Array, "*batch"]

    def __add__(self, other: Vec3Array) -> Vec3Array:
        return jax.tree.map(lambda x, y: x + y, self, other)

    def __sub__(self, other: Vec3Array) -> Vec3Array:
        return jax.tree.map(lambda x, y: x - y, self, other)

    def __mul__(self, other: Scalar) -> Vec3Array:
        return jax.tree.map(lambda x: x * other, self)

    def __rmul__(self, other: Scalar) -> Vec3Array:
        return self * other

    def __truediv__(self, other: Scalar) -> Vec3Array:
        return jax.tree.map(lambda x: x / other, self)

    def __neg__(self) -> Vec3Array:
        return jax.tree.map(lambda x: -x, self)

    def __pos__(self) -> Vec3Array:
        return jax.tree.map(lambda x: x, self)

    def cross(self, other: Vec3Array) -> Vec3Array:
        new_x = self.y * other.z - self.z * other.y
        new_y = self.z * other.x - self.x * other.z
        new_z = self.x * other.y - self.y * other.x
        return Vec3Array(new_x, new_y, new_z)

    def dot(self, other: Vec3Array) -> Array:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def norm(self, epsilon: float = 1e-6) -> Array:
        """The norm, with its square clipped below at ``epsilon**2`` (no NaN gradient)."""
        norm2 = self.dot(self)
        if epsilon:
            norm2 = jnp.maximum(norm2, epsilon**2)
        return jnp.sqrt(norm2)

    def norm2(self) -> Array:
        return self.dot(self)

    def normalized(self, epsilon: float = 1e-6) -> Vec3Array:
        return self / self.norm(epsilon)

    @classmethod
    def zeros(cls, shape: tuple[int, ...] | int, dtype: DTypeLike = jnp.float32) -> Vec3Array:
        return cls(jnp.zeros(shape, dtype), jnp.zeros(shape, dtype), jnp.zeros(shape, dtype))

    def to_array(self) -> Float[Array, "*batch 3"]:
        return jnp.stack([self.x, self.y, self.z], axis=-1)

    @classmethod
    def from_array(cls, array: Float[Array, "*batch 3"]) -> Vec3Array:
        return cls(*unstack(array))


def square_euclidean_distance(vec1: Vec3Array, vec2: Vec3Array, epsilon: float = 1e-6) -> Array:
    """``|vec1 - vec2|^2``, clipped below at `epsilon` (not squared) when it is nonzero."""
    difference = vec1 - vec2
    distance = difference.dot(difference)
    if epsilon:
        distance = jnp.maximum(distance, epsilon)
    return distance


def dot(vector1: Vec3Array, vector2: Vec3Array) -> Array:
    return vector1.dot(vector2)


def cross(vector1: Vec3Array, vector2: Vec3Array) -> Vec3Array:
    return vector1.cross(vector2)


def norm(vector: Vec3Array, epsilon: float = 1e-6) -> Array:
    return vector.norm(epsilon)


def normalized(vector: Vec3Array, epsilon: float = 1e-6) -> Vec3Array:
    return vector.normalized(epsilon)


def euclidean_distance(vec1: Vec3Array, vec2: Vec3Array, epsilon: float = 1e-6) -> Array:
    """``|vec1 - vec2|``, its square clipped below at ``epsilon**2``."""
    distance_sq = square_euclidean_distance(vec1, vec2, epsilon**2)
    return jnp.sqrt(distance_sq)


def dihedral_angle(a: Vec3Array, b: Vec3Array, c: Vec3Array, d: Vec3Array) -> Array:
    """The torsion angle of the points (a, b, c, d), in `[-pi, pi]`."""
    v1 = a - b
    v2 = b - c
    v3 = d - c

    c1 = v1.cross(v2)
    c2 = v3.cross(v2)
    c3 = c2.cross(c1)

    v2_mag = v2.norm()
    return jnp.arctan2(c3.dot(v2), v2_mag * c1.dot(c2))


def random_gaussian_vector(shape: tuple[int, ...], key: PRNGKeyArray, dtype: DTypeLike = jnp.float32) -> Vec3Array:
    return Vec3Array.from_array(jax.random.normal(key, (*shape, 3), dtype))


class Rot3Array(_StructOfArray):
    """A batch of 3x3 rotation matrices as nine arrays (``rotation_matrix.Rot3Array``)."""

    xx: Float[Array, "*batch"]
    xy: Float[Array, "*batch"]
    xz: Float[Array, "*batch"]
    yx: Float[Array, "*batch"]
    yy: Float[Array, "*batch"]
    yz: Float[Array, "*batch"]
    zx: Float[Array, "*batch"]
    zy: Float[Array, "*batch"]
    zz: Float[Array, "*batch"]

    def inverse(self) -> Rot3Array:
        return Rot3Array(
            *(self.xx, self.yx, self.zx),
            *(self.xy, self.yy, self.zy),
            *(self.xz, self.yz, self.zz),
        )

    def apply_to_point(self, point: Vec3Array) -> Vec3Array:
        return Vec3Array(
            self.xx * point.x + self.xy * point.y + self.xz * point.z,
            self.yx * point.x + self.yy * point.y + self.yz * point.z,
            self.zx * point.x + self.zy * point.y + self.zz * point.z,
        )

    def apply_inverse_to_point(self, point: Vec3Array) -> Vec3Array:
        return self.inverse().apply_to_point(point)

    def __matmul__(self, other: Rot3Array) -> Rot3Array:
        c0 = self.apply_to_point(Vec3Array(other.xx, other.yx, other.zx))
        c1 = self.apply_to_point(Vec3Array(other.xy, other.yy, other.zy))
        c2 = self.apply_to_point(Vec3Array(other.xz, other.yz, other.zz))
        return Rot3Array(c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z)

    @classmethod
    def identity(cls, shape: tuple[int, ...] | int, dtype: DTypeLike = jnp.float32) -> Rot3Array:
        ones = jnp.ones(shape, dtype=dtype)
        zeros = jnp.zeros(shape, dtype=dtype)
        return cls(ones, zeros, zeros, zeros, ones, zeros, zeros, zeros, ones)

    @classmethod
    def from_two_vectors(cls, e0: Vec3Array, e1: Vec3Array) -> Rot3Array:
        """The frame with `e0` on the positive x axis and `e1` in the xy plane (y > 0)."""
        e0 = e0.normalized()
        c = e1.dot(e0)
        e1 = (e1 - c * e0).normalized()
        e2 = e0.cross(e1)
        return cls(e0.x, e1.x, e2.x, e0.y, e1.y, e2.y, e0.z, e1.z, e2.z)

    @classmethod
    def from_array(cls, array: Float[Array, "*batch 3 3"]) -> Rot3Array:
        return cls(*(entry for row in unstack(array, axis=-2) for entry in unstack(row, axis=-1)))

    def to_array(self) -> Float[Array, "*batch 3 3"]:
        return jnp.stack(
            [
                jnp.stack([self.xx, self.xy, self.xz], axis=-1),
                jnp.stack([self.yx, self.yy, self.yz], axis=-1),
                jnp.stack([self.zx, self.zy, self.zz], axis=-1),
            ],
            axis=-2,
        )

    @classmethod
    def from_quaternion(
        cls,
        w: Array,
        x: Array,
        y: Array,
        z: Array,
        normalize: bool = True,
        epsilon: float = 1e-6,
    ) -> Rot3Array:
        """The rotation of quaternion ``(w, x, y, z)``, normalized by ``rsqrt(max(eps, |q|^2))``."""
        if normalize:
            inv_norm = jax.lax.rsqrt(jnp.maximum(epsilon, w**2 + x**2 + y**2 + z**2))
            w = w * inv_norm
            x = x * inv_norm
            y = y * inv_norm
            z = z * inv_norm
        xx = 1 - 2 * (jnp.square(y) + jnp.square(z))
        xy = 2 * (x * y - w * z)
        xz = 2 * (x * z + w * y)
        yx = 2 * (x * y + w * z)
        yy = 1 - 2 * (jnp.square(x) + jnp.square(z))
        yz = 2 * (y * z - w * x)
        zx = 2 * (x * z - w * y)
        zy = 2 * (y * z + w * x)
        zz = 1 - 2 * (jnp.square(x) + jnp.square(y))
        return cls(xx, xy, xz, yx, yy, yz, zx, zy, zz)

    @classmethod
    def random_uniform(cls, key: PRNGKeyArray, shape: tuple[int, ...], dtype: DTypeLike = jnp.float32) -> Rot3Array:
        """Haar-uniform rotations from normalized Gaussian quaternions."""
        w, x, y, z = unstack(jax.random.normal(key, (*shape, 4), dtype=dtype))
        return cls.from_quaternion(w, x, y, z)


class Rigid3Array(_StructOfArray):
    """A batch of rigid transforms ``x -> R x + t`` (``rigid_matrix_vector.Rigid3Array``)."""

    rotation: Rot3Array
    translation: Vec3Array

    def __matmul__(self, other: Rigid3Array) -> Rigid3Array:
        new_rotation = self.rotation @ other.rotation
        new_translation = self.apply_to_point(other.translation)
        return Rigid3Array(new_rotation, new_translation)

    def inverse(self) -> Rigid3Array:
        inv_rotation = self.rotation.inverse()
        inv_translation = inv_rotation.apply_to_point(-self.translation)
        return Rigid3Array(inv_rotation, inv_translation)

    def apply_to_point(self, point: Vec3Array) -> Vec3Array:
        return self.rotation.apply_to_point(point) + self.translation

    def apply_inverse_to_point(self, point: Vec3Array) -> Vec3Array:
        new_point = point - self.translation
        return self.rotation.apply_inverse_to_point(new_point)

    def compose_rotation(self, other_rotation: Rot3Array) -> Rigid3Array:
        rot = self.rotation @ other_rotation
        trans = jax.tree.map(lambda x: jnp.broadcast_to(x, rot.shape), self.translation)
        return Rigid3Array(rot, trans)

    @classmethod
    def identity(cls, shape: tuple[int, ...] | int, dtype: DTypeLike = jnp.float32) -> Rigid3Array:
        return cls(Rot3Array.identity(shape, dtype=dtype), Vec3Array.zeros(shape, dtype=dtype))

    def scale_translation(self, factor: Scalar) -> Rigid3Array:
        return Rigid3Array(self.rotation, self.translation * factor)

    def to_array(self) -> Float[Array, "*batch 3 4"]:
        """``[R | t]``: the rotation with the translation as a fourth column."""
        rot_array = self.rotation.to_array()
        vec_array = self.translation.to_array()
        return jnp.concatenate([rot_array, vec_array[..., None]], axis=-1)

    @classmethod
    def from_array(cls, array: Float[Array, "*batch 3 4"]) -> Rigid3Array:
        rot = Rot3Array.from_array(array[..., :3])
        vec = Vec3Array.from_array(array[..., -1])
        return cls(rot, vec)

    @classmethod
    def from_array4x4(cls, array: Float[Array, "*batch 4 4"]) -> Rigid3Array:
        """From homogeneous 4x4 matrices (the bottom row is ignored)."""
        assert array.shape[-1] == 4
        assert array.shape[-2] == 4
        rotation = Rot3Array(
            *(array[..., 0, 0], array[..., 0, 1], array[..., 0, 2]),
            *(array[..., 1, 0], array[..., 1, 1], array[..., 1, 2]),
            *(array[..., 2, 0], array[..., 2, 1], array[..., 2, 2]),
        )
        translation = Vec3Array(array[..., 0, 3], array[..., 1, 3], array[..., 2, 3])
        return cls(rotation, translation)
