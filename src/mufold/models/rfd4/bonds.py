from collections.abc import Hashable, Sequence
from itertools import pairwise

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from mufold import AtomArray
from mufold.atom_array import ccd_bonds as bonds_in_residue
from mufold.models.rfd4.constants import ATOM_NAMES, C_IDXGRP, C_SEQ, RESIDUES


def separate_entities(entity: np.ndarray, chains: np.ndarray, rows: np.ndarray) -> None:
    for chain in np.unique(chains[rows]):
        entity[chains == chain] = entity.max() + 1


def assign_entities(f: dict[str, np.ndarray], tokens: Sequence[Hashable]) -> None:
    """Identical molecules share an entity. Chains with masked residues get their own."""
    entities: dict[tuple[Hashable, ...], int] = {}
    for molecule in np.unique(f["molecule_iid"]):
        rows = np.flatnonzero(f["molecule_iid"] == molecule).tolist()
        f["molecule_entity_id"][rows] = entities.setdefault(tuple(tokens[r] for r in rows), len(entities))
    separate_entities(f["molecule_entity_id"], f["chain_iid"], f[C_SEQ] == 0)


def add_protein_bonds(features: dict[str, np.ndarray], sources: list[tuple[AtomArray, np.ndarray]]) -> None:
    """Merge CCD and backbone bonds with source BondLists without modifying the inputs."""
    f = features
    n = len(f["padding_mask"])
    slots = [{name: slot for slot, name in enumerate(ATOM_NAMES[r]) if name} for r in f["residue_type"]]
    atom_edges: dict[tuple[int, int], int] = {}

    def add_edge(row_a: int, name_a: str, row_b: int, name_b: str, kind: int) -> None:
        slot_a, slot_b = slots[row_a].get(name_a), slots[row_b].get(name_b)
        if slot_a is None or slot_b is None:
            return
        if not (f["atom37_mask"][row_a, slot_a] and f["atom37_mask"][row_b, slot_b]):
            return
        a, b = sorted((row_a * 37 + slot_a, row_b * 37 + slot_b))
        atom_edges[a, b] = int(kind)

    for row, residue in enumerate(f["residue_type"]):
        if residue:
            for (a, b), kind in (bonds_in_residue(RESIDUES[residue]) or {}).items():
                add_edge(row, a, row, b, kind)

    adjacency = np.zeros((n, n), np.int32)
    ordering = f["canonical_polymer_ordering"]
    for chain in np.unique(f["chain_iid"]):
        rows = np.flatnonzero(f["chain_iid"] == chain)
        for a, b in pairwise(rows):
            gap = max(int(f["residue_index"][b]) - int(f["residue_index"][a]), 1)
            adjacency[a, b] = adjacency[b, a] = min(gap, 65)
            if gap == 1:
                ordering[b, a], ordering[a, b] = 1, -1
                add_edge(int(a), "C", int(b), "N", 1)

    for atoms, rows in sources:
        if atoms.bonds is None:
            continue
        for a, b, kind in atoms.bonds.as_array():
            add_edge(int(rows[a]), str(atoms.atom_name[a]), int(rows[b]), str(atoms.atom_name[b]), kind)

    # Biotite's ANY/QUADRUPLE/AROMATIC types map to order 1; coordination is 4.
    bond_orders = (1, 1, 2, 3, 1, 1, 2, 3, 4, 1)
    for (a, b), kind in atom_edges.items():
        row_a, slot_a = divmod(a, 37)
        row_b, slot_b = divmod(b, 37)
        f["incident_bond_type_counts"][row_a, slot_a, kind] += 1
        f["incident_bond_type_counts"][row_b, slot_b, kind] += 1
        if row_a == row_b:
            continue
        adjacency[row_a, row_b] = adjacency[row_b, row_a] = 1
        name_a, name_b = ATOM_NAMES[f["residue_type"][row_a], slot_a], ATOM_NAMES[f["residue_type"][row_b], slot_b]
        if (name_a, name_b) == ("C", "N"):
            ordering[row_b, row_a], ordering[row_a, row_b] = 1, -1
        elif (name_a, name_b) == ("N", "C"):
            ordering[row_a, row_b], ordering[row_b, row_a] = 1, -1
        order = bond_orders[kind]
        previous = f["bond_order"][row_a, row_b]
        f["bond_order"][row_a, row_b] = f["bond_order"][row_b, row_a] = min(previous, order) if previous else order
        f["bond_mask"][row_a, row_b] = f["bond_mask"][row_b, row_a] = 1
        if kind in (5, 6, 7, 9):
            f["is_aromatic"][row_a, row_b] = f["is_aromatic"][row_b, row_a] = 1

    graph = csr_matrix(adjacency)
    f["molecule_iid"] = connected_components(graph, directed=False)[1].astype(np.int32)
    f[C_IDXGRP] = f["molecule_iid"].copy()
    # Backbone linkages use residue order. Pair features are blank across independent index groups.
    same_group = f[C_IDXGRP][:, None] == f[C_IDXGRP][None, :]
    ordering[~same_group] = 0
    suppress = (ordering != 0) | ~same_group
    for name in ("bond_mask", "bond_order", "is_aromatic"):
        f[name][suppress] = 0
    distances = shortest_path(graph, directed=False, method="D")
    f["token_bond_path_length"] = np.where(same_group & np.isfinite(distances), np.minimum(distances, 65), 0).astype(
        np.int32
    )
    f["source_bonds"] = np.asarray([(a, b, kind) for (a, b), kind in atom_edges.items()], np.int32).reshape(-1, 3)
