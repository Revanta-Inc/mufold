import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float, PRNGKeyArray

__all__ = [
    "augment_coordinates",
    "center_coordinates",
    "random_rotations",
    "rotations_from_normals",
    "weighted_rigid_align",
]


def center_coordinates(
    coords: Float[Array, "... N 3"],
    mask: Float[Array, "... N"] | None = None,
    *,
    min_weight: float = 0.0,
    eps: float = 0.0,
) -> Float[Array, "... N 3"]:
    """With a mask, subtracts the weighted atom centroid."""
    if mask is None:
        return coords - coords.mean(axis=-2, keepdims=True)
    weight = mask[..., None]
    denom = jnp.maximum(weight.sum(axis=-2, keepdims=True), min_weight) + eps
    return coords - (coords * weight).sum(axis=-2, keepdims=True) / denom


def augment_coordinates(
    coords: Float[Array, "... N 3"],
    rotation: Float[Array, "... 3 3"],
    translation: Float[Array, "... 3"],
    *,
    mask: Float[Array, "... N"] | None = None,
    min_weight: float = 0.0,
    precision: jax.lax.Precision | None = None,
) -> Float[Array, "... N 3"]:
    """Center, right-multiply by a rotation, and translate; padded atoms are retained."""
    centered = center_coordinates(coords, mask, min_weight=min_weight)
    return jnp.matmul(centered, rotation, precision=precision) + translation[..., None, :]


def _quat_to_rotation(w: Array, x: Array, y: Array, z: Array, *, two_s: float | Array = 2.0) -> Float[Array, "... 3 3"]:
    m = jnp.stack(
        [
            1.0 - two_s * (y * y + z * z),
            two_s * (x * y - w * z),
            two_s * (x * z + w * y),
            two_s * (x * y + w * z),
            1.0 - two_s * (x * x + z * z),
            two_s * (y * z - w * x),
            two_s * (x * z - w * y),
            two_s * (y * z + w * x),
            1.0 - two_s * (x * x + y * y),
        ],
        axis=-1,
    )
    return m.reshape(*w.shape, 3, 3)


def rotations_from_normals(normals: Float[Array, "... 4"]) -> Float[Array, "... 3 3"]:
    """Uses four independent standard-normal draws per quaternion."""
    o = normals
    s = jnp.sum(o * o, axis=-1)
    o = o / jnp.where(o[..., 0] < 0, -1.0, 1.0)[..., None] / jnp.sqrt(s)[..., None]
    two_s = 2.0 / jnp.sum(o * o, axis=-1)
    return _quat_to_rotation(o[..., 0], o[..., 1], o[..., 2], o[..., 3], two_s=two_s)


def random_rotations(key: PRNGKeyArray, n: int) -> Float[Array, "n 3 3"]:
    """A uniform rotation from a normalized quaternion."""
    return rotations_from_normals(jax.random.normal(key, (n, 4)))


def weighted_rigid_align(
    true_coords: Float[Array, "... N 3"],
    pred_coords: Float[Array, "... N 3"],
    weights: Float[Array, "... N"],
    mask: Float[Array, "... N"],
    *,
    stop_alignment_gradient: bool = True,
    min_weight: float = 0.0,
    precision: jax.lax.Precision | None = None,
) -> Float[Array, "... N 3"]:
    return hpf_jax.weighted_rigid_align(
        true_coords,
        pred_coords,
        weights,
        mask,
        min_weight=min_weight,
        stop_alignment_gradient=stop_alignment_gradient,
        precision=precision,
    )
