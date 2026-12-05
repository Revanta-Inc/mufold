import jax.numpy as jnp
from jaxtyping import Array, Float, Int

__all__ = [
    "abs_dihedral",
    "angle",
    "dihedral",
    "distance",
    "out_of_plane_energy",
]

# Coincident atoms need a nonzero denominator.
EPS = 1e-8


def _gather(coords: Float[Array, "... n 3"], idx: Int[Array, " m"]) -> Float[Array, "... m 3"]:
    return coords[..., idx, :]


def distance(coords: Float[Array, "... n 3"], index: Int[Array, "2 m"]) -> Float[Array, "... m"]:
    """Distance between each indexed atom pair."""
    r = _gather(coords, index[0]) - _gather(coords, index[1])
    return jnp.maximum(jnp.linalg.norm(r, axis=-1), EPS)


def angle(coords: Float[Array, "... n 3"], index: Int[Array, "3 m"]) -> Float[Array, "... m"]:
    """Angle at the middle atom of each triple, in radians on [0, pi]."""
    r_ji = _gather(coords, index[0]) - _gather(coords, index[1])
    r_jk = _gather(coords, index[2]) - _gather(coords, index[1])
    cross = jnp.cross(r_ji, r_jk, axis=-1)
    dot = jnp.sum(r_ji * r_jk, axis=-1) + EPS
    return jnp.arctan2(jnp.linalg.norm(cross, axis=-1), dot)


def dihedral(coords: Float[Array, "... n 3"], index: Int[Array, "4 m"]) -> Float[Array, "... m"]:
    """Signed torsion angle of each quadruple (i-j-k-l), in radians."""
    r_ij = _gather(coords, index[1]) - _gather(coords, index[0])
    r_kj = _gather(coords, index[1]) - _gather(coords, index[2])
    r_kl = _gather(coords, index[3]) - _gather(coords, index[2])

    m = jnp.cross(r_ij, r_kj, axis=-1)
    n = jnp.cross(r_kj, r_kl, axis=-1)
    w = jnp.cross(m, n, axis=-1)
    phi = jnp.arctan2(jnp.linalg.norm(w, axis=-1), jnp.sum(m * n, axis=-1) + EPS)
    # Exactly planar trans configurations have zero signed volume and yield a torsion of zero.
    return -phi * jnp.sign(jnp.sum(r_ij * n, axis=-1))


def abs_dihedral(coords: Float[Array, "... n 3"], index: Int[Array, "4 m"]) -> Float[Array, "... m"]:
    return jnp.abs(dihedral(coords, index))


def out_of_plane_energy(
    coords: Float[Array, "... n 3"],
    index: Int[Array, "4 m"],
    *,
    zero_tol: float = 1e-10,
) -> Float[Array, "... m"]:
    p1, p3, p2, p4 = (_gather(coords, index[i]) for i in (0, 1, 2, 3))
    r_ji, r_jk, r_jl = p1 - p2, p3 - p2, p4 - p2

    l2 = [jnp.sum(r * r, axis=-1) for r in (r_ji, r_jk, r_jl)]
    valid = (l2[0] > zero_tol) & (l2[1] > zero_tol) & (l2[2] > zero_tol)
    unit = [r / jnp.maximum(jnp.sqrt(sq), EPS)[..., None] for r, sq in zip((r_ji, r_jk, r_jl), l2, strict=True)]

    normal = jnp.cross(-unit[0], unit[1], axis=-1)
    l2_n = jnp.sum(normal * normal, axis=-1)
    normal = normal / jnp.maximum(jnp.sqrt(l2_n), EPS)[..., None]

    cos_y = jnp.clip(
        jnp.where(valid & (l2_n > zero_tol), jnp.sum(normal * unit[2], axis=-1), 0.0),
        -1.0,
        1.0,
    )
    sin_y = jnp.maximum(jnp.sqrt(jnp.maximum(1.0 - cos_y * cos_y, 0.0)), EPS)
    return 1.0 - sin_y
