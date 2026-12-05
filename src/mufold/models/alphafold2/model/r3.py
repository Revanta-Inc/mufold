import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from mufold.models.alphafold2.model.quat_affine import QuatAffine

__all__ = [
    "Rigids",
    "Rots",
    "Vecs",
    "invert_rigids",
    "invert_rots",
    "rigids_from_3_points",
    "rigids_from_list",
    "rigids_from_quataffine",
    "rigids_from_tensor4x4",
    "rigids_from_tensor_flat9",
    "rigids_from_tensor_flat12",
    "rigids_mul_rigids",
    "rigids_mul_rots",
    "rigids_mul_vecs",
    "rigids_to_list",
    "rigids_to_quataffine",
    "rigids_to_tensor_flat9",
    "rigids_to_tensor_flat12",
    "rots_from_tensor3x3",
    "rots_from_two_vecs",
    "rots_mul_rots",
    "rots_mul_vecs",
    "squared_difference",
    "vecs_add",
    "vecs_cross_vecs",
    "vecs_dot_vecs",
    "vecs_from_tensor",
    "vecs_robust_norm",
    "vecs_robust_normalize",
    "vecs_squared_distance",
    "vecs_sub",
    "vecs_to_tensor",
]


class Vecs(eqx.Module):
    x: Float[Array, "..."]
    y: Float[Array, "..."]
    z: Float[Array, "..."]


class Rots(eqx.Module):
    """An array of 3x3 rotation matrices, one array per entry (``r3.Rots``)."""

    xx: Float[Array, "..."]
    xy: Float[Array, "..."]
    xz: Float[Array, "..."]
    yx: Float[Array, "..."]
    yy: Float[Array, "..."]
    yz: Float[Array, "..."]
    zx: Float[Array, "..."]
    zy: Float[Array, "..."]
    zz: Float[Array, "..."]


class Rigids(eqx.Module):
    rot: Rots
    trans: Vecs


def _rots_entries(m: Rots) -> list[Array]:
    return [m.xx, m.xy, m.xz, m.yx, m.yy, m.yz, m.zx, m.zy, m.zz]


def squared_difference(x: Array, y: Array) -> Array:
    return jnp.square(x - y)


def invert_rigids(r: Rigids) -> Rigids:
    inv_rots = invert_rots(r.rot)
    t = rots_mul_vecs(inv_rots, r.trans)
    inv_trans = Vecs(-t.x, -t.y, -t.z)
    return Rigids(inv_rots, inv_trans)


def invert_rots(m: Rots) -> Rots:
    """Inverse (transpose) of rotations `m`."""
    return Rots(m.xx, m.yx, m.zx, m.xy, m.yy, m.zy, m.xz, m.yz, m.zz)


def rigids_from_3_points(point_on_neg_x_axis: Vecs, origin: Vecs, point_on_xy_plane: Vecs) -> Rigids:
    m = rots_from_two_vecs(
        e0_unnormalized=vecs_sub(origin, point_on_neg_x_axis),
        e1_unnormalized=vecs_sub(point_on_xy_plane, origin),
    )
    return Rigids(rot=m, trans=origin)


def rigids_from_list(l: list[Array]) -> Rigids:
    """Rigids from a flat list of 12 arrays (9 rotation entries, 3 translation)."""
    assert len(l) == 12
    return Rigids(Rots(*(l[:9])), Vecs(*(l[9:])))


def rigids_from_quataffine(a: QuatAffine) -> Rigids:
    return Rigids(Rots(*[x for row in a.rotation for x in row]), Vecs(*a.translation))


def rigids_from_tensor4x4(m: Float[Array, "... 4 4"]) -> Rigids:
    """Rigids from homogeneous ``[..., 4, 4]`` transforms."""
    assert m.shape[-1] == 4
    assert m.shape[-2] == 4
    return Rigids(
        Rots(
            m[..., 0, 0],
            m[..., 0, 1],
            m[..., 0, 2],
            m[..., 1, 0],
            m[..., 1, 1],
            m[..., 1, 2],
            m[..., 2, 0],
            m[..., 2, 1],
            m[..., 2, 2],
        ),
        Vecs(m[..., 0, 3], m[..., 1, 3], m[..., 2, 3]),
    )


def rigids_from_tensor_flat9(m: Float[Array, "... 9"]) -> Rigids:
    """Flat9 encoding: the rotation's first two columns, then the translation."""
    assert m.shape[-1] == 9
    e0 = Vecs(m[..., 0], m[..., 1], m[..., 2])
    e1 = Vecs(m[..., 3], m[..., 4], m[..., 5])
    trans = Vecs(m[..., 6], m[..., 7], m[..., 8])
    return Rigids(rot=rots_from_two_vecs(e0, e1), trans=trans)


def rigids_from_tensor_flat12(m: Float[Array, "... 12"]) -> Rigids:
    """Flat12 encoding: 9 rotation entries (row-major), then the translation."""
    assert m.shape[-1] == 12
    x = jnp.moveaxis(m, -1, 0)  # unstack
    return Rigids(Rots(*x[:9]), Vecs(*x[9:]))


def rigids_mul_rigids(a: Rigids, b: Rigids) -> Rigids:
    return Rigids(rots_mul_rots(a.rot, b.rot), vecs_add(a.trans, rots_mul_vecs(a.rot, b.trans)))


def rigids_mul_rots(r: Rigids, m: Rots) -> Rigids:
    """Compose rigid transformations `r` with rotations `m`."""
    return Rigids(rots_mul_rots(r.rot, m), r.trans)


def rigids_mul_vecs(r: Rigids, v: Vecs) -> Vecs:
    return vecs_add(rots_mul_vecs(r.rot, v), r.trans)


def rigids_to_list(r: Rigids) -> list[Array]:
    return [*_rots_entries(r.rot), r.trans.x, r.trans.y, r.trans.z]


def rigids_to_quataffine(r: Rigids) -> QuatAffine:
    """The QuatAffine for `r` (without a quaternion), inverse of :func:`rigids_from_quataffine`."""
    return QuatAffine(
        quaternion=None,
        rotation=[
            [r.rot.xx, r.rot.xy, r.rot.xz],
            [r.rot.yx, r.rot.yy, r.rot.yz],
            [r.rot.zx, r.rot.zy, r.rot.zz],
        ],
        translation=[r.trans.x, r.trans.y, r.trans.z],
    )


def rigids_to_tensor_flat9(r: Rigids) -> Float[Array, "... 9"]:
    """Flat9 encoding: the rotation's first two columns, then the translation."""
    rot, trans = r.rot, r.trans
    return jnp.stack([rot.xx, rot.yx, rot.zx, rot.xy, rot.yy, rot.zy, trans.x, trans.y, trans.z], axis=-1)


def rigids_to_tensor_flat12(r: Rigids) -> Float[Array, "... 12"]:
    """Flat12 encoding: 9 rotation entries (row-major), then the translation."""
    return jnp.stack(rigids_to_list(r), axis=-1)


def rots_from_tensor3x3(m: Float[Array, "... 3 3"]) -> Rots:
    """Rots from ``[..., 3, 3]`` matrices."""
    assert m.shape[-1] == 3
    assert m.shape[-2] == 3
    return Rots(
        m[..., 0, 0],
        m[..., 0, 1],
        m[..., 0, 2],
        m[..., 1, 0],
        m[..., 1, 1],
        m[..., 1, 2],
        m[..., 2, 0],
        m[..., 2, 1],
        m[..., 2, 2],
    )


def rots_from_two_vecs(e0_unnormalized: Vecs, e1_unnormalized: Vecs) -> Rots:
    """Rotations whose x axis is along `e0` and whose xy plane contains `e1` (Gram-Schmidt)."""
    # Normalize the unit vector for the x-axis, e0.
    e0 = vecs_robust_normalize(e0_unnormalized)

    # Make e1 perpendicular to e0.
    c = vecs_dot_vecs(e1_unnormalized, e0)
    e1 = Vecs(
        e1_unnormalized.x - c * e0.x,
        e1_unnormalized.y - c * e0.y,
        e1_unnormalized.z - c * e0.z,
    )
    e1 = vecs_robust_normalize(e1)

    # e2 is the cross product of e0 and e1.
    e2 = vecs_cross_vecs(e0, e1)

    return Rots(e0.x, e1.x, e2.x, e0.y, e1.y, e2.y, e0.z, e1.z, e2.z)


def rots_mul_rots(a: Rots, b: Rots) -> Rots:
    """Composition of rotations `a` and `b`."""
    c0 = rots_mul_vecs(a, Vecs(b.xx, b.yx, b.zx))
    c1 = rots_mul_vecs(a, Vecs(b.xy, b.yy, b.zy))
    c2 = rots_mul_vecs(a, Vecs(b.xz, b.yz, b.zz))
    return Rots(c0.x, c1.x, c2.x, c0.y, c1.y, c2.y, c0.z, c1.z, c2.z)


def rots_mul_vecs(m: Rots, v: Vecs) -> Vecs:
    """Apply rotations `m` to vectors `v`."""
    return Vecs(
        m.xx * v.x + m.xy * v.y + m.xz * v.z,
        m.yx * v.x + m.yy * v.y + m.yz * v.z,
        m.zx * v.x + m.zy * v.y + m.zz * v.z,
    )


def vecs_add(v1: Vecs, v2: Vecs) -> Vecs:
    return Vecs(v1.x + v2.x, v1.y + v2.y, v1.z + v2.z)


def vecs_dot_vecs(v1: Vecs, v2: Vecs) -> Array:
    return v1.x * v2.x + v1.y * v2.y + v1.z * v2.z


def vecs_cross_vecs(v1: Vecs, v2: Vecs) -> Vecs:
    return Vecs(
        v1.y * v2.z - v1.z * v2.y,
        v1.z * v2.x - v1.x * v2.z,
        v1.x * v2.y - v1.y * v2.x,
    )


def vecs_from_tensor(x: Float[Array, "... 3"]) -> Vecs:
    """Vecs from a ``[..., 3]`` array."""
    assert x.shape[-1] == 3
    return Vecs(x[..., 0], x[..., 1], x[..., 2])


def vecs_robust_normalize(v: Vecs, epsilon: float = 1e-8) -> Vecs:
    norms = vecs_robust_norm(v, epsilon)
    return Vecs(v.x / norms, v.y / norms, v.z / norms)


def vecs_robust_norm(v: Vecs, epsilon: float = 1e-8) -> Array:
    """``sqrt(|v|^2 + epsilon)``: finite gradient at zero."""
    return jnp.sqrt(jnp.square(v.x) + jnp.square(v.y) + jnp.square(v.z) + epsilon)


def vecs_sub(v1: Vecs, v2: Vecs) -> Vecs:
    return Vecs(v1.x - v2.x, v1.y - v2.y, v1.z - v2.z)


def vecs_squared_distance(v1: Vecs, v2: Vecs) -> Array:
    return squared_difference(v1.x, v2.x) + squared_difference(v1.y, v2.y) + squared_difference(v1.z, v2.z)


def vecs_to_tensor(v: Vecs) -> Float[Array, "... 3"]:
    """A ``[..., 3]`` array, inverse of :func:`vecs_from_tensor`."""
    return jnp.stack([v.x, v.y, v.z], axis=-1)
