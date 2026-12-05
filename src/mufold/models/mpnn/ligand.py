from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jax import Array

from mufold.models.mpnn.encodings import PERIODIC_TABLE_GROUPS, PERIODIC_TABLE_PERIODS
from mufold.models.mpnn.layers import dec_layer, linear, norm


def _rbf(distance: Array) -> Array:
    return jnp.exp(-jnp.square((distance[..., None] - jnp.linspace(2, 22, 16)) / 1.25))


def _normalize(x: Array) -> Array:
    return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x * x, -1, keepdims=True), 1e-12))


def _angles(backbone: Array, y: Array) -> Array:
    center, atom1, atom2 = backbone[:, 1], backbone[:, 0], backbone[:, 2]
    b1 = _normalize(atom1 - center)
    b2 = atom2 - center
    b2 = _normalize(b2 - b1 * jnp.sum(b1 * b2, -1, keepdims=True))
    b3 = jnp.cross(b1, b2)
    local = jnp.einsum("lip,lmp->lmi", jnp.stack((b1, b2, b3), -2), y - center[:, None])
    xy = jnp.sqrt(local[..., 0] ** 2 + local[..., 1] ** 2 + 1e-8)
    length = jnp.linalg.norm(local, axis=-1) + 1e-8
    return jnp.stack((local[..., 0] / xy, local[..., 1] / xy, xy / length, local[..., 2] / length), -1)


def select_context_atoms(
    xyz: Array,
    atom_mask: Array,
    residue_mask: Array,
    ligand_xyz: Array,
    ligand_mask: Array,
    *,
    ligand_owner: Array | None = None,
    protein_neighbors: Array | None = None,
    ligand_anchor_mask: Array | None = None,
    anchor_distance: float = 8.0,
) -> tuple[Array, Array]:
    """Return selected atom indices and masks [residue,min(25,atoms)]."""
    b1, b2 = xyz[:, 0] - xyz[:, 1], xyz[:, 2] - xyz[:, 1]
    cb = xyz[:, 1] + 0.58273431 * jnp.cross(b1, b2) - 0.56802827 * b1 - 0.54067466 * b2
    virtual_mask = jnp.all(atom_mask[:, :3], -1)
    distance = jnp.linalg.norm(cb[:, None] * virtual_mask[:, None, None] - ligand_xyz[None], axis=-1)
    present = residue_mask[:, None] & ligand_mask[None]
    valid = present
    if ligand_owner is not None:
        if protein_neighbors is None:
            raise ValueError("owned side-chain atoms require protein neighbor rows")
        nearby = jnp.any(ligand_owner[None, :, None] == protein_neighbors[:, None, :16], -1)
        valid &= (ligand_owner[None] < 0) | nearby
    if ligand_anchor_mask is not None:
        if ligand_anchor_mask.shape != distance.shape:
            raise ValueError("ligand_anchor_mask must have shape [residue,atom]")
        anchor = present & ligand_anchor_mask.astype(bool) & virtual_mask[:, None]
        anchor &= jnp.isfinite(distance) & (distance <= anchor_distance)
        valid |= anchor
        # Negative scores reserve slots for nearby anchors; ordinary distances
        # remain nonnegative. Stable sorting also preserves atom tie ordering.
        distance = jnp.where(anchor, distance - anchor_distance - 1.0, distance)
    adjusted = jnp.where(valid, distance, 10000.0)
    selected = jnp.argsort(adjusted, axis=-1, stable=True)[:, : min(25, ligand_xyz.shape[0])]
    return selected, jnp.take_along_axis(valid, selected, axis=-1)


def ligand_features(
    xyz: Array,
    atom_mask: Array,
    residue_mask: Array,
    ligand_xyz: Array,
    ligand_type: Array,
    ligand_mask: Array,
    p: Mapping[str, Array],
    *,
    ligand_owner: Array | None = None,
    protein_neighbors: Array | None = None,
    ligand_anchor_mask: Array | None = None,
    anchor_distance: float = 8.0,
) -> tuple[Array, Array, Array, Array]:
    """Return protein-ligand edges, ligand nodes/edges and selected atom mask."""
    length = xyz.shape[0]
    b1, b2 = xyz[:, 0] - xyz[:, 1], xyz[:, 2] - xyz[:, 1]
    cb = xyz[:, 1] + 0.58273431 * jnp.cross(b1, b2) - 0.56802827 * b1 - 0.54067466 * b2
    virtual_mask = jnp.all(atom_mask[:, :3], -1)
    selected, y_mask = select_context_atoms(
        xyz,
        atom_mask,
        residue_mask,
        ligand_xyz,
        ligand_mask,
        ligand_owner=ligand_owner,
        protein_neighbors=protein_neighbors,
        ligand_anchor_mask=ligand_anchor_mask,
        anchor_distance=anchor_distance,
    )
    y, y_type = ligand_xyz[selected], ligand_type[selected]
    atom_type = jnp.concatenate(
        (
            jax.nn.one_hot(y_type, 119),
            jax.nn.one_hot(jnp.asarray(PERIODIC_TABLE_GROUPS)[y_type], 19),
            jax.nn.one_hot(jnp.asarray(PERIODIC_TABLE_PERIODS)[y_type], 8),
        ),
        -1,
    )
    prefix = "graph_featurization_module"
    type_embed = linear(atom_type, p, f"{prefix}.embed_atom_type_features")
    backbone_virtual = jnp.concatenate((xyz, cb[:, None]), -2)
    mask_virtual = jnp.concatenate((atom_mask, virtual_mask[:, None]), -1)
    delta = y[:, :, None] - backbone_virtual[:, None]
    distance = jnp.sqrt(jnp.sum(delta * delta, -1) + 1e-6)
    rbf = _rbf(distance) * y_mask[:, :, None, None] * mask_virtual[:, None, :, None]
    raw = jnp.concatenate((rbf.reshape(length, y.shape[1], 80), type_embed, _angles(xyz, y)), -1)
    protein_edges = norm(linear(raw, p, f"{prefix}.node_embedding"), p, f"{prefix}.node_norm")
    ligand_nodes = norm(
        linear(atom_type, p, f"{prefix}.ligand_subgraph_node_embedding"),
        p,
        f"{prefix}.ligand_subgraph_node_norm",
    )
    y_delta = y[:, :, None] - y[:, None]
    y_distance = jnp.sqrt(jnp.sum(y_delta * y_delta, -1) + 1e-6)
    y_rbf = _rbf(y_distance) * y_mask[:, :, None, None] * y_mask[:, None, :, None]
    ligand_edges = norm(
        linear(y_rbf, p, f"{prefix}.ligand_subgraph_edge_embedding"),
        p,
        f"{prefix}.ligand_subgraph_edge_norm",
    )
    return protein_edges, ligand_nodes, ligand_edges, y_mask


def encode_ligand_context(
    h_v: Array,
    protein_edges: Array,
    ligand_nodes: Array,
    ligand_edges: Array,
    ligand_mask: Array,
    residue_mask: Array,
    p: Mapping[str, Array],
) -> Array:
    edge = linear(protein_edges, p, "W_protein_to_ligand_edges_embed")
    context = linear(h_v, p, "W_protein_encoding_embed")
    nodes = linear(ligand_nodes, p, "W_ligand_nodes_embed")
    edges = linear(ligand_edges, p, "W_ligand_edges_embed")
    edge_mask = ligand_mask[:, :, None] & ligand_mask[:, None, :]
    for i in range(2):
        # The destination ligand nodes are deliberately absent from this edge.
        nodes = dec_layer(
            nodes[None],
            edges[None],
            p,
            f"ligand_context_encoder_layers.{i}",
            ligand_mask[None],
            edge_mask[None],
        )[0]
        context = dec_layer(
            context[None],
            jnp.concatenate((edge, nodes), -1)[None],
            p,
            f"protein_ligand_context_encoder_layers.{i}",
            residue_mask[None],
            ligand_mask[None],
        )[0]
    final = linear(context, p, "W_final_context_embed")
    return h_v + norm(final, p, "final_context_norm")
