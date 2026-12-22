from collections import deque
from dataclasses import dataclass
from itertools import pairwise

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from mufold.atom_array import AtomArray, BondType, get_residue_starts

from ._topology import ProteinTopology
from .blocks import BlockScorer
from .cartbonded import prepare_cartbonded
from .disulfide import find_disulfides, prepare_disulfides
from .hbond import HBond, hbond_database
from .lkball import LKBall
from .nonbonded import Nonbonded, database
from .scoring import Beta2016, ScoreFunction
from .statistical import StatisticalScore


@dataclass(frozen=True)
class PreparedSystem:
    """One immutable scoring topology, with coordinates in input atom order."""

    scorer: ScoreFunction
    coordinates: Array
    residue_types: tuple[str, ...]
    topology: ProteinTopology | None = None
    blocks: BlockScorer | None = None


def _edge(a: int, b: int) -> tuple[int, int]:
    return min(a, b), max(a, b)


def _bond_distances(n: int, bonds: set[tuple[int, int]]) -> np.ndarray:
    """Only distances through four bonds matter; disconnected/far pairs are 5."""
    neighbors = [set() for _ in range(n)]
    for a, b in bonds:
        neighbors[a].add(b)
        neighbors[b].add(a)
    distances = np.full((n, n), 5, np.int32)
    for start in range(n):
        distances[start, start] = 0
        queue = deque([start])
        while queue:
            a = queue.popleft()
            step = distances[start, a] + 1
            if step >= 5:
                continue
            for b in neighbors[a]:
                if step < distances[start, b]:
                    distances[start, b] = step
                    queue.append(b)
    return distances


def prepare(
    atoms: AtomArray, *, tile_size: int = 32, weights: np.ndarray | None = None, score_function: str = "beta2016"
) -> PreparedSystem:
    """Type a complete all-atom protein, preserving coordinates and atom order."""
    if score_function not in ("subset", "beta2016"):
        raise ValueError("score_function must be 'subset' or 'beta2016'")
    if not isinstance(atoms, AtomArray) or not len(atoms) or not np.isfinite(atoms.coord).all():
        raise ValueError("prepare requires a nonempty AtomArray with finite coordinates")
    if "occupancy" in atoms.get_annotation_categories() and np.any(atoms.occupancy <= 0):
        raise ValueError("select resolved atoms with positive occupancy before preparation")
    templates = database()["residues"]
    hbond_templates = hbond_database()["residues"]
    n = len(atoms)
    types = np.empty(n, np.int32)
    charges = np.empty(n, np.float32)
    representatives = np.empty(n, np.int32)
    bonds: set[tuple[int, int]] = set()
    connections: dict[int, str] = {}
    sulfurs = []
    residue_types, residues, atom_maps = [], [], []
    donors, acceptors = [], []
    donor_proxies, acceptor_proxies = [], []
    residue_indices = np.empty(n, np.int32)
    identities = set()
    typed = "tmol_residue_type" in atoms.get_annotation_categories()
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    for start, stop in pairwise(starts):
        residue = atoms[start:stop]
        identity = (str(residue.chain_id[0]), int(residue.res_id[0]), str(residue.ins_code[0]))
        if identity in identities:
            raise ValueError(f"duplicate residue identity {identity}")
        identities.add(identity)
        names = residue.atom_name.tolist()
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate atom names in residue {identity}; select one alternate location")
        candidates = [
            name
            for name, record in templates.items()
            if record["name3"] == residue.res_name[0] and set(record["atom_names"]) == set(names)
        ]
        if typed:
            explicit = set(residue.get_annotation("tmol_residue_type").tolist())
            if len(explicit) != 1:
                raise ValueError("tmol_residue_type must be uniform within each residue")
            candidates = [name for name in candidates if name in explicit]
        if len(candidates) != 1:
            raise ValueError(
                f"residue {identity} ({residue.res_name[0]}) does not uniquely match a complete Tmol protein template; "
                "supply every atom including hydrogens/termini and select protonation explicitly"
            )
        name = candidates[0]
        record = templates[name]
        local_to_input = np.array([start + names.index(atom) for atom in record["atom_names"]], np.int32)
        atom_maps.append(local_to_input)
        types[local_to_input] = record["atom_types"]
        charges[local_to_input] = record["charges"]
        representatives[local_to_input] = local_to_input[record["elec_representatives"]]
        residue_indices[local_to_input] = len(residue_types)
        for h, d, kind, proxy in hbond_templates[name]["donors"]:
            donors.append([int(local_to_input[h]), int(local_to_input[d]), kind])
            donor_proxies.append(int(local_to_input[proxy]))
        for a, b, b0, kind, hybrid, proxy in hbond_templates[name]["acceptors"]:
            acceptors.append([int(local_to_input[a]), int(local_to_input[b]), int(local_to_input[b0]), kind, hybrid])
            acceptor_proxies.append(int(local_to_input[proxy]))
        bonds.update(_edge(int(local_to_input[a]), int(local_to_input[b])) for a, b in record["bonds"])
        connections.update(
            (int(local_to_input[index]), connection) for connection, index in record["connections"].items()
        )
        residues.append(
            (
                identity,
                {connection: int(local_to_input[index]) for connection, index in record["connections"].items()},
            )
        )
        if record["name3"] == "CYS" and ("dslf" in record["connections"] or not typed):
            sulfurs.append(start + names.index("SG"))
        residue_types.append(name)
    fulfilled = set()
    if atoms.bonds is None:
        for (id_a, a), (id_b, b) in pairwise(residues):
            if id_a[0] == id_b[0] and "up" in a and "down" in b:
                if not (id_b[1] == id_a[1] + 1 or (id_b[1] == id_a[1] and id_b[2])):
                    raise ValueError("provide explicit peptide bonds across residue numbering gaps")
                bonds.add(_edge(a["up"], b["down"]))
                fulfilled.update((a["up"], b["down"]))
    else:
        for a, b, kind in atoms.bonds.as_array():
            if kind == BondType.COORDINATION:
                raise ValueError("coordination bonds are unsupported by the protein templates")
            pair = _edge(int(a), int(b))
            if pair in bonds:
                continue
            if {connections.get(int(a)), connections.get(int(b))} in ({"up", "down"}, {"dslf"}):
                if a in fulfilled or b in fulfilled:
                    raise ValueError("multiple covalent partners for a residue connection")
                bonds.add(pair)
                fulfilled.update(pair)
            else:
                raise ValueError(f"bond {pair} is inconsistent with the selected protein templates")
    for pair in find_disulfides([i for i in sulfurs if i not in fulfilled], atoms.coord):
        if any(connections.get(i) != "dslf" for i in pair):
            raise ValueError(
                f"SG atoms {pair} are within disulfide bonding distance but carry HG; "
                "remove both HG, or annotate tmol_residue_type to keep the cysteines reduced"
            )
        bonds.add(pair)
        fulfilled.update(pair)
    if set(connections) != fulfilled:
        raise ValueError("unfulfilled residue connections; check chain breaks, termini and disulfides")
    residue_connections = [
        (int(residue_indices[a]), connections[a], int(residue_indices[b]), connections[b])
        for a, b in sorted(bonds)
        if residue_indices[a] != residue_indices[b]
    ]
    paths = _bond_distances(n, bonds)
    elec_paths = paths[representatives[:, None], representatives[None, :]]
    donor_rows = np.asarray(donors, np.int32).reshape(-1, 3)
    acceptor_rows = np.asarray(acceptors, np.int32).reshape(-1, 5)
    same_residue = residue_indices[donor_rows[:, 0, None]] == residue_indices[acceptor_rows[:, 0]]
    # Exported proxies use 32-atom tiles independently of tile_size.
    hbond_paths = np.where(
        same_residue,
        paths[donor_rows[:, 0, None], acceptor_rows[:, 0]],
        paths[np.asarray(donor_proxies, np.int32)[:, None], np.asarray(acceptor_proxies, np.int32)],
    )
    topology = ProteinTopology(residue_types, atom_maps, residue_connections)
    scorer = ScoreFunction(
        Nonbonded(types, charges, paths, elec_paths, tile_size=tile_size, coordinates=atoms.coord),
        HBond(n, donor_rows, acceptor_rows, hbond_paths, tile_size=tile_size),
        prepare_cartbonded(n, residue_types, atom_maps, residue_connections),
        prepare_disulfides(topology),
        weights=weights if score_function == "subset" else None,
    )
    if score_function == "beta2016":
        scorer = Beta2016(scorer, LKBall(topology, scorer.nonbonded), StatisticalScore(topology, n), weights=weights)
    blocks = BlockScorer.from_system(topology, scorer, bonds=bonds, coordinates=atoms.coord)
    return PreparedSystem(
        scorer,
        jnp.asarray(atoms.coord.copy()),
        tuple(residue_types),
        topology,
        blocks,
    )
