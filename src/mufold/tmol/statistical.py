import json
from functools import cache
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._cystine import add_cystines, statistical_record
from ._parameters import parameter_arrays, parameter_bytes
from ._spline import periodic_spline
from ._topology import ProteinTopology
from .cartbonded import _dihedral
from .nonbonded import REFERENCE_REVISION, database, interface_masks

TERMS = ("omega", "rama", "dunbrack_rot", "dunbrack_rotdev", "dunbrack_semirot", "ref")


@cache
def statistical_database() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    metadata = json.loads(parameter_bytes("statistical_parameters.json.zst"))
    if metadata["revision"] != REFERENCE_REVISION:
        raise ValueError("statistical tables do not match the pinned protein database")
    add_cystines(metadata["residues"], database()["residues"], statistical_record)
    tables = parameter_arrays("statistical_parameters.npz")
    return metadata, tables


def measure_torsions(coordinates: Array, indices: Array, defaults: Array) -> Array:
    valid = jnp.all(indices >= 0, axis=-1)
    dummy = jnp.asarray([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], coordinates.dtype)
    xyz = jnp.where(valid[..., None, None], coordinates[jnp.maximum(indices, 0)], dummy)
    angles = _dihedral(*(xyz[..., i, :] for i in range(4)))
    return jnp.where(valid, angles, defaults)


def periodic_difference(value: Array) -> Array:
    wrapped = (value + jnp.pi) % (2 * jnp.pi) - jnp.pi
    return jnp.where((wrapped == -jnp.pi) & (value > 0), jnp.pi, wrapped)


def backbone_entry_values(
    tables: dict[str, Array], angles: Array, valid_backbone: Array, rama_ids: Array, omega_ids: Array
) -> tuple[Array, Array]:
    phipsi, omega = angles[:, :2], angles[:, 2]
    rt = jnp.maximum(rama_ids, 0)
    rp = tables["rama_table_params"][rt]
    rama = periodic_spline(tables["rama_tables"], (phipsi - rp[:, :2]) / rp[:, 2:], rt)
    op = tables["omega_table_params"][omega_ids]
    point = (phipsi - op[:, :2]) / op[:, 2:]
    mu = periodic_spline(tables["omega_tables"][:, 0], point, omega_ids)
    sigma = periodic_spline(tables["omega_tables"][:, 1], point, omega_ids)
    offset = omega * (180 / jnp.pi) - mu
    offset = jnp.where(offset < -180, offset + 360, offset)
    statistical = jnp.log(sigma / 6) + offset**2 / (2 * sigma**2)
    simple_offset = jnp.where(omega > jnp.pi / 2, omega - jnp.pi, jnp.where(omega < -jnp.pi / 2, omega + jnp.pi, omega))
    simple = 32.8 * simple_offset**2
    omega_val = jnp.where(valid_backbone & (jnp.abs(omega) >= jnp.pi / 2), statistical, simple)
    return omega_val, jnp.where(valid_backbone & (rama_ids >= 0), rama, 0.0)


def dunbrack_entry_values(
    tables: dict[str, Array], metadata: dict[str, Array], angles: Array
) -> tuple[Array, Array, Array]:
    m, t = metadata, tables
    chi = angles[:, 2:]
    threshold = jnp.asarray(np.float32(2 * np.pi / 3), angles.dtype)
    bins = jnp.where(chi < -threshold, 1, jnp.where(chi < 0, 2, jnp.where(chi < threshold, 0, 1)))
    code = jnp.zeros(len(angles), jnp.int32)
    for k in range(4):
        code = jnp.where(k < m["n_rotameric_chi"], code * 3 + bins[:, k], code)
    offset = m["rotamer_index_to_table_index_offset"] + code
    assignment = t["rotameric_rotind2tableind"][offset]
    semi_assignment = t["semirotameric_rotind2tableind"][offset]
    table_set = m["rotamer_table_set"]
    points = (angles[:, :2] - t["rotameric_bb_start"][table_set]) % t["rotameric_bb_periodicity"][table_set]
    points /= t["rotameric_bb_step"][table_set]
    prob_ids = jnp.where(m["rotameric_index"] >= 0, m["probability_table_offset"] + assignment, 0)
    prob = periodic_spline(t["rotameric_neglnprob_tables"], points, prob_ids)
    mean_ids = m["mean_table_offset"][:, None] + m["n_chi"][:, None] * assignment[:, None] + jnp.arange(4)
    valid_chi = jnp.arange(4)[None] < m["n_rotameric_chi"][:, None]
    mean_ids = jnp.where(valid_chi, mean_ids, 0)
    repeated_points = jnp.repeat(points, 4, axis=0)
    mean = periodic_spline(t["rotameric_mean_tables"], repeated_points, mean_ids.reshape(-1)).reshape(-1, 4)
    sigma = periodic_spline(t["rotameric_sdev_tables"], repeated_points, mean_ids.reshape(-1)).reshape(-1, 4)
    deviation = jnp.sum(jnp.where(valid_chi, periodic_difference(chi - mean) ** 2 / (2 * sigma**2), 0.0), axis=1)
    semi_set = jnp.maximum(m["semirotameric_index"], 0)
    semi_chi = jnp.take_along_axis(angles, (m["n_chi"] + 1)[:, None], axis=1)
    semi_point = (jnp.concatenate((angles[:, :2], semi_chi), axis=1) - t["semirot_start"][semi_set]) % t[
        "semirot_periodicity"
    ][semi_set]
    semi_point /= t["semirot_step"][semi_set]
    semi_ids = jnp.where(m["semirotameric_index"] >= 0, m["semirotameric_tableset_offset"] + semi_assignment, 0)
    semi = periodic_spline(t["semirotameric_tables"], semi_point, semi_ids)
    return (
        jnp.where(m["rotameric_index"] >= 0, prob, 0.0),
        deviation,
        jnp.where(m["semirotameric_index"] >= 0, semi, 0.0),
    )


class Backbone(eqx.Module):
    indices: Array
    valid_backbone: Array
    rama_ids: Array
    omega_ids: Array
    owners: Array
    active: Array
    tables: dict[str, Array]
    n_atoms: int = eqx.field(static=True)

    def __init__(self, topology: ProteinTopology, n_atoms: int) -> None:
        metadata, tables = statistical_database()
        records = metadata["residues"]
        indices, rama, omega, owners = [], [], [], []
        for r, name in enumerate(topology.residue_types):
            peer = topology.peers.get((r, "up"))
            if peer is None:
                continue
            other, _ = peer
            record = records[name]["backbone"]
            prepro = records[topology.residue_types[other]]["backbone"]["is_pro"]
            atoms = [topology.torsion(r, tor) for tor in record["torsions"]]
            if record["omega"][prepro] < 0 or atoms[2][0] < 0:
                continue
            indices.append(atoms)
            rama.append(record["rama"][prepro])
            omega.append(record["omega"][prepro])
            owners.append(
                [
                    int(
                        topology.atom_maps[i][
                            database()["residues"][topology.residue_types[i]]["atom_names"].index("CA")
                        ]
                    )
                    for i in (r, other)
                ]
            )
        self.indices = jnp.asarray(np.asarray(indices, np.int32).reshape(-1, 3, 4))
        self.valid_backbone = jnp.all(self.indices[:, :2] >= 0, axis=(1, 2))
        self.rama_ids, self.omega_ids = jnp.asarray(rama, jnp.int32), jnp.asarray(omega, jnp.int32)
        self.owners = jnp.asarray(np.asarray(owners, np.int32).reshape(-1, 2))
        self.active = jnp.ones(len(indices), bool)
        self.tables = {name: jnp.asarray(value) for name, value in tables.items() if not name.startswith("dun_")}
        self.n_atoms = n_atoms

    def interface(self, a: np.ndarray, b: np.ndarray) -> "Backbone":
        a, b = interface_masks(self.n_atoms, a, b)
        owners = self.owners
        selected = (jnp.asarray(a)[owners[:, 0]] & jnp.asarray(b)[owners[:, 1]]) | (
            jnp.asarray(b)[owners[:, 0]] & jnp.asarray(a)[owners[:, 1]]
        )
        return eqx.tree_at(lambda s: s.active, self, self.active & selected)

    def values(self, coordinates: Array) -> Array:
        angles = measure_torsions(coordinates, self.indices, jnp.zeros(3, coordinates.dtype))
        omega_val, rama_val = backbone_entry_values(
            self.tables, angles, self.valid_backbone, self.rama_ids, self.omega_ids
        )
        return jnp.stack((jnp.sum(jnp.where(self.active, omega_val, 0)), jnp.sum(jnp.where(self.active, rama_val, 0))))


class Dunbrack(eqx.Module):
    indices: Array
    owners: Array
    metadata: dict[str, Array]
    tables: dict[str, Array]
    active: Array

    def __init__(self, topology: ProteinTopology) -> None:
        metadata, tables = statistical_database()
        fields = (
            "rotamer_table_set",
            "rotameric_index",
            "semirotameric_index",
            "n_chi",
            "n_rotameric_chi",
            "probability_table_offset",
            "mean_table_offset",
            "rotamer_index_to_table_index_offset",
            "semirotameric_tableset_offset",
        )
        gathered: dict[str, list[int]] = {field: [] for field in fields}
        indices, owners = [], []
        for r, name in enumerate(topology.residue_types):
            record = metadata["residues"][name]["dunbrack"]
            if record["rotamer_table_set"] < 0:
                continue
            torsions = [topology.torsion(r, tor) for tor in record["dih_uaids"]]
            torsions.extend([[-1] * 4] * (6 - len(torsions)))
            indices.append(torsions)
            owners.append(int(topology.atom_maps[r][database()["residues"][name]["atom_names"].index("CA")]))
            for field in fields:
                gathered[field].append(record[field])
        self.indices = jnp.asarray(np.asarray(indices, np.int32).reshape(-1, 6, 4))
        self.owners = jnp.asarray(owners, jnp.int32)
        self.metadata = {name: jnp.asarray(value, jnp.int32) for name, value in gathered.items()}
        self.tables = {name[4:]: jnp.asarray(value) for name, value in tables.items() if name.startswith("dun_")}
        self.active = jnp.ones(len(indices), bool)

    def values(self, coordinates: Array) -> Array:
        default = jnp.asarray([-np.pi / 3, np.pi / 3, 0, 0, 0, 0], coordinates.dtype)
        angles = measure_torsions(coordinates, self.indices, default)
        prob, deviation, semi = dunbrack_entry_values(self.tables, self.metadata, angles)
        return jnp.stack(
            (
                jnp.sum(jnp.where(self.active, prob, 0.0)),
                jnp.sum(jnp.where(self.active, deviation, 0.0)),
                jnp.sum(jnp.where(self.active, semi, 0.0)),
            )
        )


class StatisticalScore(eqx.Module):
    backbone: Backbone
    dunbrack: Dunbrack
    reference: Array
    reference_active: Array
    owners: Array

    def __init__(self, topology: ProteinTopology, n_atoms: int) -> None:
        self.backbone = Backbone(topology, n_atoms)
        self.dunbrack = Dunbrack(topology)
        self.reference = jnp.asarray(
            [statistical_database()[0]["residues"][name]["ref"] for name in topology.residue_types], jnp.float32
        )
        self.reference_active = jnp.ones(len(topology.residue_types), bool)
        self.owners = jnp.asarray(
            [
                int(mapping[database()["residues"][name]["atom_names"].index("CA")])
                for name, mapping in zip(topology.residue_types, topology.atom_maps, strict=True)
            ],
            jnp.int32,
        )

    def interface(self, a: np.ndarray, b: np.ndarray) -> "StatisticalScore":
        return eqx.tree_at(
            lambda s: (s.backbone, s.dunbrack.active, s.reference_active),
            self,
            (
                self.backbone.interface(a, b),
                jnp.zeros_like(self.dunbrack.active),
                jnp.zeros_like(self.reference_active),
            ),
        )

    def values(self, coordinates: Array) -> Array:
        return jnp.concatenate(
            (
                self.backbone.values(coordinates),
                self.dunbrack.values(coordinates),
                jnp.sum(jnp.where(self.reference_active, self.reference, 0))[None],
            )
        )
