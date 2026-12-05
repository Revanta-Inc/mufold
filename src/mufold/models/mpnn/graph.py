from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax import Array

from mufold.models.mpnn.layers import gather_nodes, linear, norm, positional_encoding


def _neighbors(ca: Array, mask: Array, k: int) -> Array:
    valid = mask[:, :, None] & mask[:, None, :]
    delta = ca[:, None] - ca[:, :, None]
    dist = valid * jnp.sqrt(jnp.sum(delta * delta, -1) + 1e-6)
    dist = dist + (~valid) * jnp.max(dist, -1, keepdims=True)
    # JAX's top_k is a descending sort. The index order matters to the MPNN
    # layers only for ties; stable argsort gives deterministic self ordering.
    return jnp.argsort(dist, axis=-1, stable=True)[:, :, : min(k, ca.shape[1])]


def _rbf(d: Array) -> Array:
    means = jnp.linspace(2.0, 22.0, 16, dtype=d.dtype)
    return jnp.exp(-jnp.square((d[..., None] - means) / 1.25))


def _pos(idx: Array, residue_idx: Array, chain: Array, p: Mapping[str, Array], ca_only: bool) -> Array:
    offset = residue_idx[:, :, None] - gather_nodes(residue_idx[..., None], idx)[..., 0]
    same = chain[:, :, None] == gather_nodes(chain[..., None], idx)[..., 0]
    if not ca_only:
        return positional_encoding(offset, same, p)
    key = "features.embeddings.linear"
    pos_idx = jnp.where(same, jnp.clip(offset + 32, 0, 64), 65)
    return p[f"{key}.weight"].T[pos_idx] + p[f"{key}.bias"]


def backbone_graph(
    xyz: Array,
    atom_mask: Array,
    residue_mask: Array,
    residue_idx: Array,
    chain: Array,
    p: Mapping[str, Array],
    k: int = 48,
) -> tuple[Array, Array]:
    """Foundry N/CA/C/O/virtual-CB edge features from [B,L,4,3]."""
    n, ca, c, _ = (xyz[:, :, i] for i in range(4))
    b1, b2 = n - ca, c - ca
    cb = ca + 0.58273431 * jnp.cross(b1, b2) - 0.56802827 * b1 - 0.54067466 * b2
    x = jnp.concatenate((xyz, cb[:, :, None]), -2)
    m = jnp.concatenate((atom_mask, jnp.all(atom_mask[:, :, :3], -1)[..., None]), -1)
    idx = _neighbors(ca * atom_mask[:, :, 1, None], residue_mask, k)
    xj, mj = (
        gather_nodes(x.reshape(*x.shape[:2], -1), idx).reshape(*idx.shape, 5, 3),
        gather_nodes(m, idx),
    )
    d = jnp.sqrt(jnp.sum(jnp.square(x[:, :, None, :, None] - xj[:, :, :, None]), -1) + 1e-6)
    rbf = _rbf(d) * m[:, :, None, :, None, None] * mj[:, :, :, None, :, None]
    raw = jnp.concatenate((_pos(idx, residue_idx, chain, p, False), rbf.reshape(*idx.shape, -1)), -1)
    prefix = "graph_featurization_module"
    return norm(linear(raw, p, f"{prefix}.edge_embedding"), p, f"{prefix}.edge_norm"), idx


def _normalize(x: Array) -> Array:
    return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x * x, axis=-1, keepdims=True), 1e-12))


def _ca_orientations(ca: Array, idx: Array) -> tuple[Array, Array]:
    """Legacy CA-only angle and frame features, matching CA_ProteinFeatures."""
    d = ca[:, 1:] - ca[:, :-1]
    norm_d = jnp.linalg.norm(d, axis=-1)
    u = _normalize(d * ((norm_d > 3.6) & (norm_d < 4.0))[..., None])
    u2, u1, u0 = u[:, :-2], u[:, 1:-1], u[:, 2:]
    n2, n1 = _normalize(jnp.cross(u2, u1)), _normalize(jnp.cross(u1, u0))
    cosa = jnp.clip(-jnp.sum(u1 * u0, -1), -1 + 1e-6, 1 - 1e-6)
    cosd = jnp.clip(jnp.sum(n2 * n1, -1), -1 + 1e-6, 1 - 1e-6)
    angle, dihedral = jnp.arccos(cosa), jnp.sign(jnp.sum(u2 * n1, -1)) * jnp.arccos(cosd)
    v = jnp.stack((jnp.cos(angle), jnp.sin(angle) * jnp.cos(dihedral), jnp.sin(angle) * jnp.sin(dihedral)), -1)
    v = jnp.pad(v, ((0, 0), (1, 2), (0, 0)))
    o1 = _normalize(u2 - u1)
    frames = jnp.stack((o1, n2, jnp.cross(o1, n2)), -2)
    frames = jnp.pad(frames, ((0, 0), (1, 2), (0, 0), (0, 0)))
    f_neighbor = gather_nodes(frames.reshape(*frames.shape[:2], 9), idx).reshape(*idx.shape, 3, 3)
    delta = gather_nodes(ca, idx) - ca[:, :, None]
    direction = _normalize(jnp.einsum("blij,blkj->blki", frames, delta))
    rotation = jnp.einsum("blij,blkjm->blkim", jnp.swapaxes(frames, -1, -2), f_neighbor)
    diag = jnp.diagonal(rotation, axis1=-2, axis2=-1)
    rxx, ryy, rzz = diag[..., 0], diag[..., 1], diag[..., 2]
    magnitude = 0.5 * jnp.sqrt(jnp.abs(1 + jnp.stack((rxx - ryy - rzz, -rxx + ryy - rzz, -rxx - ryy + rzz), -1)))
    signs = jnp.sign(
        jnp.stack(
            (
                rotation[..., 2, 1] - rotation[..., 1, 2],
                rotation[..., 0, 2] - rotation[..., 2, 0],
                rotation[..., 1, 0] - rotation[..., 0, 1],
            ),
            -1,
        )
    )
    w = jnp.sqrt(jax.nn.relu(1 + jnp.sum(diag, -1, keepdims=True))) / 2
    quat = _normalize(jnp.concatenate((signs * magnitude, w), -1))
    return v, jnp.concatenate((direction, quat), -1)


def ca_graph(
    ca: Array,
    residue_mask: Array,
    residue_idx: Array,
    chain: Array,
    p: Mapping[str, Array],
    k: int = 48,
) -> tuple[Array, Array]:
    idx = _neighbors(ca, residue_mask, k)
    previous = jnp.pad(ca[:, :-1], ((0, 0), (1, 0), (0, 0)))
    following = jnp.pad(ca[:, 1:], ((0, 0), (0, 1), (0, 0)))
    coords = (ca, previous, following)
    rbf = []
    for a, b in ((0, 0), (1, 1), (2, 2), (1, 0), (1, 2), (0, 1), (0, 2), (2, 1), (2, 0)):
        delta = coords[a][:, :, None] - gather_nodes(coords[b], idx)
        rbf.append(_rbf(jnp.sqrt(jnp.sum(delta * delta, -1) + 1e-6)))
    _, orientation = _ca_orientations(ca, idx)
    raw = jnp.concatenate((_pos(idx, residue_idx, chain, p, True), *rbf, orientation), -1)
    return norm(linear(raw, p, "features.edge_embedding"), p, "features.norm_edges"), idx
