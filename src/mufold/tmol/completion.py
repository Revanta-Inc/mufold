import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from mufold.atom_array import AtomArray, BondList, BondType, get_residue_starts

from ._cystine import add_cystines, completion_record
from ._parameters import parameter_bytes
from .disulfide import find_disulfides
from .nonbonded import REFERENCE_REVISION, database


@cache
def completion_database() -> dict[str, Any]:
    data = json.loads(parameter_bytes("completion_parameters.json.zst"))
    if data["revision"] != REFERENCE_REVISION:
        raise ValueError("atom-completion tables do not match the pinned protein database")
    add_cystines(data["residues"], database()["residues"], completion_record)
    return data


def build_coordinate(parent: Array, grandparent: Array, great_grandparent: Array, geometry: Array) -> Array:
    axis = parent - grandparent
    axis /= jnp.linalg.norm(axis, axis=-1, keepdims=True)
    normal = jnp.cross(axis, great_grandparent - grandparent)
    collinear = jnp.sum(normal * normal, axis=-1) == 0
    fallback = jnp.where(
        ((axis[..., 0] != 1) & (axis[..., 0] != -1))[..., None],
        jnp.asarray([1, 0, 0], parent.dtype),
        jnp.asarray([0, 1, 0], parent.dtype),
    )
    normal = jnp.where(collinear[..., None], jnp.cross(axis, fallback), normal)
    normal /= jnp.linalg.norm(normal, axis=-1, keepdims=True)
    tangent = jnp.cross(normal, axis)
    phi, angle, distance = geometry[..., 0], geometry[..., 1], geometry[..., 2]
    theta = jnp.pi - angle
    offset = distance[..., None] * (
        jnp.cos(theta)[..., None] * axis
        + (jnp.sin(theta) * jnp.cos(phi))[..., None] * tangent
        + (jnp.sin(theta) * jnp.sin(phi))[..., None] * normal
    )
    # The native analytic Jacobian is identity for the parent and zero for
    # the other anchors when they are collinear, despite the arbitrary frame.
    offset = jnp.where(collinear[..., None], jax.lax.stop_gradient(offset), offset)
    return parent + offset


class AtomCompletion(eqx.Module):
    input_to_output: Array
    added_indices: Array
    ancestors: Array
    geometry: Array
    used_backup: Array
    n_input: int = eqx.field(static=True)
    n_output: int = eqx.field(static=True)

    def __call__(self, coordinates: Array) -> Array:
        if coordinates.shape != (self.n_input, 3):
            raise ValueError(f"coordinates must have shape ({self.n_input},3)")
        result = jnp.zeros((self.n_output, 3), coordinates.dtype).at[self.input_to_output].set(coordinates)
        if len(self.added_indices):
            xyz = coordinates[self.ancestors]
            added = build_coordinate(xyz[:, 0], xyz[:, 1], xyz[:, 2], self.geometry)
            result = result.at[self.added_indices].set(added)
        return result


@dataclass(frozen=True)
class CompletedStructure:
    """Independent atom metadata and the matching differentiable coordinate map."""

    atoms: AtomArray
    builder: AtomCompletion
    input_to_output: np.ndarray
    added: np.ndarray
    residue_types: tuple[str, ...]


def _residue_connections(
    atoms: AtomArray, starts: np.ndarray, types: Sequence[str | None]
) -> dict[tuple[int, str], tuple[int, str]]:
    residue_index = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    peers: dict[tuple[int, str], tuple[int, str]] = {}

    def connect(left: int, right: int, ports: tuple[str, str] = ("up", "down")) -> None:
        a, b = (left, ports[0]), (right, ports[1])
        if a in peers or b in peers:
            raise ValueError("multiple covalent partners for a residue connection")
        peers[a], peers[b] = b, a

    if atoms.bonds is None:
        for left in range(len(starts) - 2):
            a, b = starts[left], starts[left + 1]
            if atoms.chain_id[a] != atoms.chain_id[b]:
                continue
            if not (
                atoms.res_id[b] == atoms.res_id[a] + 1 or (atoms.res_id[b] == atoms.res_id[a] and atoms.ins_code[b])
            ):
                raise ValueError("provide explicit peptide bonds across residue numbering gaps")
            connect(left, left + 1)
    else:
        for a, b, kind in atoms.bonds.as_array():
            if kind == BondType.COORDINATION:
                raise ValueError("coordination bonds are unsupported by protein completion")
            left, right = int(residue_index[a]), int(residue_index[b])
            if left == right:
                continue
            if atoms.atom_name[a] == atoms.atom_name[b] == "SG":
                connect(left, right, ("dslf", "dslf"))
                continue
            if atoms.atom_name[a] == "N" and atoms.atom_name[b] == "C":
                a, b, left, right = b, a, right, left
            if atoms.atom_name[a] != "C" or atoms.atom_name[b] != "N":
                raise ValueError(
                    "only peptide and disulfide connections are supported; other crosslinks need templates"
                )
            connect(left, right)
    sulfurs = [
        i
        for i in np.flatnonzero((atoms.res_name == "CYS") & (atoms.atom_name == "SG")).tolist()
        if (residue_index[i], "dslf") not in peers and (types[residue_index[i]] or "CYD").startswith("CYD")
    ]
    for a, b in find_disulfides(sulfurs, atoms.coord):
        connect(int(residue_index[a]), int(residue_index[b]), ("dslf", "dslf"))
    return peers


def complete_atoms(atoms: AtomArray, *, residue_types: Sequence[str | None] | None = None) -> CompletedStructure:
    """Add missing hydrogens and backbone O/OXT without moving observed atoms."""
    if not isinstance(atoms, AtomArray) or not len(atoms) or not np.isfinite(atoms.coord).all():
        raise ValueError("complete_atoms requires a nonempty AtomArray with finite coordinates")
    categories = atoms.get_annotation_categories()
    if "occupancy" in categories and np.any(atoms.occupancy <= 0):
        raise ValueError("select resolved atoms with positive occupancy before completion")
    starts = get_residue_starts(atoms, add_exclusive_stop=True)
    if residue_types is not None and (isinstance(residue_types, str) or len(residue_types) != len(starts) - 1):
        raise ValueError("residue_types must contain one template name or None per residue")
    protein, construction = database()["residues"], completion_database()["residues"]
    if "tmol_residue_type" in categories:
        requested = atoms.get_annotation("tmol_residue_type")[starts[:-1]].tolist()
    else:
        requested = [None] * (len(starts) - 1) if residue_types is None else residue_types
    peers = _residue_connections(atoms, starts, requested)
    selected, input_maps, output_maps = [], [], []
    sources, output_names, output_elements, generated = [], [], [], []
    input_to_output = np.empty(len(atoms), np.int32)
    identities = set()
    for r, (start, stop) in enumerate(pairwise(starts)):
        residue = atoms[start:stop]
        identity = (str(residue.chain_id[0]), int(residue.res_id[0]), str(residue.ins_code[0]))
        if identity in identities:
            raise ValueError(f"duplicate residue identity {identity}")
        identities.add(identity)
        names = residue.atom_name.tolist()
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate atom names in residue {identity}; select one alternate location")
        explicit = residue_types[r] if residue_types is not None else None
        if "tmol_residue_type" in categories:
            declared = set(residue.get_annotation("tmol_residue_type").tolist())
            if len(declared) != 1 or (explicit is not None and explicit not in declared):
                raise ValueError("tmol_residue_type must be uniform and agree with residue_types")
            explicit = declared.pop()
        connections = {name for name in ("down", "up", "dslf") if (r, name) in peers}
        if "dslf" in connections and "HG" in names:
            raise ValueError(
                f"disulfide-bonded cysteine {identity} carries HG; "
                "remove it, or select a CYS residue type to keep the cysteine reduced"
            )
        candidates = []
        for name, record in protein.items():
            if record["name3"] != residue.res_name[0] or set(record["connections"]) != connections:
                continue
            if explicit is not None and name != explicit:
                continue
            if not set(names) <= set(record["atom_names"]):
                continue
            missing = set(record["atom_names"]) - set(names)
            spec = construction[name]
            if all(
                spec["is_leaf"][i] and (element == "H" or atom in ("O", "OXT"))
                for i, (atom, element) in enumerate(zip(record["atom_names"], spec["elements"], strict=True))
                if atom in missing
            ):
                candidates.append(name)
        if len(candidates) != 1:
            raise ValueError(
                f"residue {identity} ({residue.res_name[0]}) has {len(candidates)} compatible completion templates; "
                "all side-chain heavy atoms are required, and ambiguous histidine/protonation "
                "needs an explicit residue type"
            )
        name = candidates[0]
        record, spec = protein[name], construction[name]
        if any(
            str(element).upper() != spec["elements"][record["atom_names"].index(atom)]
            for atom, element in zip(names, residue.element, strict=True)
        ):
            raise ValueError(f"element annotations disagree with the selected template for residue {identity}")
        selected.append(name)
        input_map = {atom: int(start + i) for i, atom in enumerate(names)}
        input_maps.append(input_map)
        missing_names = [atom for atom in record["atom_names"] if atom not in input_map]
        out_start = len(sources)
        input_to_output[start:stop] = out_start + np.arange(stop - start)
        output_map = {atom: out_start + i for i, atom in enumerate(names + missing_names)}
        output_maps.append(output_map)
        sources.extend(range(start, stop))
        output_names.extend(names)
        output_elements.extend(residue.element.tolist())
        for atom in missing_names:
            i = record["atom_names"].index(atom)
            parent = spec["ancestors"][i][0][0]
            if parent < 0 or record["atom_names"][parent] not in input_map:
                raise ValueError(f"missing observed parent for {name}/{atom}")
            sources.append(input_map[record["atom_names"][parent]])
            output_names.append(atom)
            output_elements.append(spec["elements"][i])
            generated.append((r, i, output_map[atom]))
    bond_types = {1: BondType.SINGLE, 2: BondType.DOUBLE, 3: BondType.TRIPLE, 4: BondType.AROMATIC}
    bonds = {}
    for r, name in enumerate(selected):
        record = protein[name]
        for (a, b), kind in zip(record["bonds"], construction[name]["bond_types"], strict=True):
            pair = tuple(sorted((output_maps[r][record["atom_names"][a]], output_maps[r][record["atom_names"][b]])))
            bonds[pair] = bond_types[kind]
        for port, atom, partner in (("up", "C", "N"), ("dslf", "SG", "SG")):
            if (r, port) in peers:
                other, _ = peers[r, port]
                bonds[tuple(sorted((output_maps[r][atom], output_maps[other][partner])))] = BondType.SINGLE
    if atoms.bonds is not None:
        for a, b, kind in atoms.bonds.as_array():
            pair = tuple(sorted((int(input_to_output[a]), int(input_to_output[b]))))
            if pair not in bonds:
                raise ValueError(f"bond {(int(a), int(b))} disagrees with the selected templates")
            bonds[pair] = kind

    def resolve(r: int, uaid: list[int]) -> int:
        local, connection, separation = uaid
        if local < 0:
            if connection < 0 or connection >= len(construction[selected[r]]["connections"]):
                return -1
            peer = peers.get((r, construction[selected[r]]["connections"][connection]))
            if peer is None:
                return -1
            r, connection_name = peer
            spec = construction[selected[r]]
            port = spec["connections"].index(connection_name)
            local = spec["downstream"][port][separation]
        return input_maps[r].get(protein[selected[r]]["atom_names"][local], -1) if local >= 0 else -1

    ancestors, geometry, backup, added_indices = [], [], [], []
    for r, atom, out_index in generated:
        spec = construction[selected[r]]
        refs = [resolve(r, uaid) for uaid in spec["ancestors"][atom]]
        use_backup = min(refs) < 0
        if use_backup:
            refs = [resolve(r, uaid) for uaid in spec["backup_ancestors"][atom]]
        if min(refs) < 0:
            raise ValueError(
                f"no observed construction frame for {selected[r]}/{protein[selected[r]]['atom_names'][atom]}"
            )
        if np.array_equal(atoms.coord[refs[0]], atoms.coord[refs[1]]):
            raise ValueError("construction parent and grandparent have coincident coordinates")
        ancestors.append(refs)
        geometry.append(spec["backup_geometry" if use_backup else "geometry"][atom])
        backup.append(use_backup)
        added_indices.append(out_index)
    builder = AtomCompletion(
        jnp.asarray(input_to_output),
        jnp.asarray(added_indices, jnp.int32),
        jnp.asarray(np.asarray(ancestors, np.int32).reshape(-1, 3)),
        jnp.asarray(np.asarray(geometry, np.float32).reshape(-1, 3)),
        jnp.asarray(backup, bool),
        len(atoms),
        len(sources),
    )
    source = atoms.copy()
    source.bonds = None
    output = source[np.asarray(sources)].copy()
    output.atom_name = np.asarray(output_names)
    output.element = np.asarray(output_elements)
    output.coord = np.asarray(builder(jnp.asarray(atoms.coord))).copy()
    output.bonds = BondList(
        len(output), np.asarray([(*pair, kind) for pair, kind in bonds.items()], np.int32).reshape(-1, 3)
    )
    added = np.zeros(len(output), bool)
    added[added_indices] = True
    for annotation in ("b_factor", "charge", "formal_charge"):
        if annotation in categories:
            output.get_annotation(annotation)[added_indices] = 0
    if "occupancy" in categories:
        output.occupancy[added_indices] = 1
    if "atom_id" in categories:
        output.atom_id[added_indices] = np.max(atoms.atom_id) + np.arange(1, len(added_indices) + 1)
    for annotation in ("label_atom_id", "auth_atom_id"):
        if annotation in categories:
            output.set_annotation(
                annotation, np.where(added, np.asarray(output_names), output.get_annotation(annotation))
            )
    output.set_annotation(
        "tmol_residue_type", np.asarray([selected[r] for r, names in enumerate(output_maps) for _ in names])
    )
    return CompletedStructure(output, builder, input_to_output, added, tuple(selected))
