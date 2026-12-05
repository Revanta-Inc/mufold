import jax.numpy as jnp
from jaxtyping import Array


def frames(xyz: Array, x: Array, y: Array, z: Array) -> Array:
    axis = xyz[x] - xyz[y]
    axis /= jnp.linalg.norm(axis, axis=-1, keepdims=True)
    ca = xyz[z] - xyz[x]
    normal = jnp.cross(axis, ca)
    fallback = jnp.where(
        (jnp.abs(axis[..., 0]) < 0.99)[..., None], jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0])
    )
    degenerate = (jnp.linalg.norm(ca, axis=-1) < 1e-6) | (
        jnp.linalg.norm(normal, axis=-1) < 0.01 * jnp.linalg.norm(ca, axis=-1)
    )
    normal = jnp.where(degenerate[..., None], jnp.cross(axis, fallback), normal)
    normal /= jnp.linalg.norm(normal, axis=-1, keepdims=True)
    tangent = jnp.cross(normal, axis)
    tangent /= jnp.linalg.norm(tangent, axis=-1, keepdims=True)
    result = jnp.broadcast_to(jnp.eye(4, dtype=xyz.dtype), (len(xyz), 4, 4))
    return result.at[:, :3, :3].set(jnp.stack((axis, tangent, normal), -2)).at[:, 3, :3].set(xyz)


def inverse(ht: Array) -> Array:
    rotation = jnp.swapaxes(ht[..., :3, :3], -1, -2)
    result = jnp.broadcast_to(jnp.eye(4, dtype=ht.dtype), ht.shape)
    return (
        result.at[..., :3, :3]
        .set(rotation)
        .at[..., 3, :3]
        .set(-jnp.einsum("...i,...ij->...j", ht[..., 3, :3], rotation))
    )


def bond_transform(dofs: Array) -> Array:
    pp, theta, distance, pc = (dofs[..., k] for k in range(4))
    cpp, spp, cpc, spc, cth, sth = jnp.cos(pp), jnp.sin(pp), jnp.cos(pc), jnp.sin(pc), jnp.cos(theta), jnp.sin(theta)
    zero, one = jnp.zeros_like(pp), jnp.ones_like(pp)
    return jnp.stack(
        (
            jnp.stack((cth, cpp * sth, spp * sth, zero), -1),
            jnp.stack((-cpc * sth, cpc * cpp * cth - spc * spp, cpp * spc + cpc * cth * spp, zero), -1),
            jnp.stack((spc * sth, -cpp * cth * spc - cpc * spp, cpc * cpp - cth * spc * spp, zero), -1),
            jnp.stack((distance * cth, distance * cpp * sth, distance * spp * sth, one), -1),
        ),
        -2,
    )


def forward(local: Array, parents: tuple[int, ...]) -> Array:
    """Evaluate the fixed residue tree without loop-carried coordinate buffers."""
    transforms = [local[..., 0, :, :]]
    for i in range(1, len(parents)):
        transforms.append(local[..., i, :, :] @ transforms[parents[i]])
    return jnp.stack(transforms, axis=-3)[..., 3, :3]


def rotate_child_frame(local: Array, node: Array, angle: Array) -> Array:
    """Add phi_c without changing the bond origin or its parent rotation."""
    cs, sn = jnp.cos(angle), jnp.sin(angle)
    y, z = local[..., node, 1, :], local[..., node, 2, :]
    local = local.at[..., node, 1, :].set(cs[..., None] * y + sn[..., None] * z)
    return local.at[..., node, 2, :].set(-sn[..., None] * y + cs[..., None] * z)


def torsion(xyz: Array) -> Array:
    f, g, h = xyz[..., 0, :] - xyz[..., 1, :], xyz[..., 1, :] - xyz[..., 2, :], xyz[..., 3, :] - xyz[..., 2, :]
    a, b = jnp.cross(f, g), jnp.cross(h, g)
    return jnp.arctan2(-jnp.sum(g * jnp.cross(a, b), -1) / jnp.linalg.norm(g, axis=-1), jnp.sum(a * b, -1))
