import json
from collections import defaultdict
from dataclasses import dataclass
from functools import cache, partial
from itertools import product
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._cystine import add_cystines, packing_record
from ._kinematics import bond_transform, forward, frames, inverse, rotate_child_frame, torsion
from ._parameters import parameter_arrays, parameter_bytes
from ._spline import periodic_spline
from .nonbonded import REFERENCE_REVISION, database
from .prepare import PreparedSystem
from .statistical import measure_torsions, statistical_database


@cache
def packing_database() -> dict[str, Any]:
    data = json.loads(parameter_bytes("packing_parameters.json.zst"))
    if data["revision"] != REFERENCE_REVISION:
        raise ValueError("packing parameters do not match the pinned protein database")
    add_cystines(data["residues"], database()["residues"], packing_record)
    return data


@cache
def _sampling_host() -> dict[str, np.ndarray]:
    return parameter_arrays("rotamer_sampling.npz")


@cache
def sampling_database(device: jax.Device) -> dict[str, Array]:
    _, scoring = statistical_database()
    data = {k: jax.device_put(v, device) for k, v in _sampling_host().items()}
    for name in ("rotameric_mean_tables", "rotameric_sdev_tables"):
        data[name] = jax.device_put(scoring[f"dun_{name}"], device)
    return data


@partial(jax.jit, static_argnames=("table_set", "n"))
def _sample(t: dict[str, Array], table_set: int, n: int, xyz: Array, indices: Array) -> tuple[Array, Array, Array]:
    angles = measure_torsions(xyz, indices, jnp.asarray([-np.pi / 3, np.pi / 3], xyz.dtype))
    point = (angles - t["rotameric_bb_start"][table_set]) % t["rotameric_bb_periodicity"][table_set]
    point /= t["rotameric_bb_step"][table_set]
    point = jnp.where(point >= 36, 0, point)
    offset = t["n_rotamers_for_tableset_offsets"][table_set]
    # Interpolate only this residue's library, keeping coverage selection and
    # its allocations on the host while interpolation remains native JAX.
    order = t["sorted_rotamer_2_rotamer"][point[0].astype(jnp.int32), point[1].astype(jnp.int32)]
    ranks = jnp.arange(n)
    local = order[offset + ranks]
    ids = offset + local
    probs = periodic_spline(t["rotameric_prob_tables"], jnp.broadcast_to(point, (n, 2)), ids)
    return local, probs, point


@jax.jit
def _means(t: dict[str, Array], point: Array, ids: Array) -> Array:
    return periodic_spline(t["rotameric_mean_tables"], jnp.broadcast_to(point, (len(ids), 2)), ids)


class ResidueBuilder(eqx.Module):
    ids: Array
    parents: tuple[int, ...] = eqx.field(static=True)
    frame_x: Array
    frame_y: Array
    frame_z: Array
    copied: Array
    retained: Array
    ideal: Array
    chi_atoms: Array
    chi_nodes: Array
    chi_numbers: Array
    chi_controllable: Array
    chi_corrections: Array
    ideal_phi_c: Array

    def __init__(self, record: dict[str, Any]) -> None:
        kin = record["kinematics"]
        ids = np.asarray(kin["id"], np.int32)
        kfo = np.asarray(kin["kinforest_idx"], np.int32)
        copied = np.isin(ids, record["copied_atoms"])
        parents = np.asarray(kin["parent"], np.int32)
        retained = copied.copy()
        for i in range(1, len(ids)):
            retained[i] &= retained[parents[i]]
        chis = record["chis"]
        self.ids, self.parents = jnp.asarray(ids), tuple(map(int, np.maximum(parents, 0)))
        self.frame_x, self.frame_y, self.frame_z = (
            jnp.asarray(kin[k], jnp.int32) for k in ("frame_x", "frame_y", "frame_z")
        )
        self.copied, self.retained = jnp.asarray(copied), jnp.asarray(retained)
        dofs = jnp.asarray(kin["dofs_ideal"], jnp.float32)
        self.ideal, self.ideal_phi_c = bond_transform(dofs), dofs[:, 3]
        self.chi_atoms = jnp.asarray(np.asarray([kfo[c["atoms"]] for c in chis], np.int32).reshape(-1, 4))
        self.chi_nodes = jnp.asarray([kfo[c["atoms"][2]] for c in chis], jnp.int32)
        self.chi_numbers = jnp.asarray([c["number"] - 1 for c in chis], jnp.int32)
        self.chi_controllable = jnp.asarray([c["controllable"] for c in chis], bool)
        self.chi_corrections = jnp.asarray([c["correction"] for c in chis], jnp.float32)

    def __call__(self, xyz: Array, chi: Array) -> Array:
        original = xyz[self.ids]
        global_frames = frames(original, self.frame_x, self.frame_y, self.frame_z)
        measured = global_frames @ inverse(global_frames[jnp.asarray(self.parents)])
        measured = measured.at[0].set(global_frames[0])
        local = jnp.where(self.copied[:, None, None], measured, self.ideal)
        local = jnp.broadcast_to(local, (len(chi), *local.shape))
        intended = chi[:, self.chi_numbers]
        for k in range(len(self.chi_nodes)):
            node = self.chi_nodes[k]
            delta = intended[:, k] - self.chi_corrections[k] - self.ideal_phi_c[node]
            local = rotate_child_frame(local, node, delta)
        trial = forward(local, self.parents)
        actual = torsion(trial[:, self.chi_atoms])
        for k in range(len(self.chi_nodes)):
            delta = jnp.where(self.chi_controllable[k], intended[:, k] - actual[:, k], 0)
            local = rotate_child_frame(local, self.chi_nodes[k], delta)
        result = forward(local, self.parents)
        result = jnp.where(self.retained[None, :, None], original, result)
        return jnp.zeros_like(result).at[:, self.ids].set(result)


@jax.jit
def _build_sampled(
    builder: ResidueBuilder, tables: dict[str, Array], xyz: Array, point: Array, mean_ids: Array, expanded: Array
) -> Array:
    means = _means(tables, point, mean_ids.reshape(-1)).reshape(mean_ids.shape)
    chi = jnp.concatenate((jnp.repeat(means, len(expanded), 0), jnp.tile(expanded, (len(means), 1))), -1)
    return jnp.concatenate((builder(xyz, chi), xyz[None]))


_build_fixed = jax.jit(lambda builder, xyz, chi: jnp.concatenate((builder(xyz, chi), xyz[None])))
_current_from_system = jax.jit(lambda xyz, mapping: xyz[mapping][None])


@partial(jax.jit, static_argnames=("table_set", "n"))
def _sample_group(
    t: dict[str, Array], table_set: int, n: int, xyz: Array, indices: Array
) -> tuple[Array, Array, Array]:
    return jax.vmap(lambda i: _sample(t, table_set, n, xyz, i))(indices)


@jax.jit
def _build_group(
    builder: ResidueBuilder,
    tables: dict[str, Array],
    xyz: Array,
    mappings: Array,
    points: Array,
    mean_ids: Array,
    expanded: Array,
) -> tuple[Array, ...]:
    result = jax.vmap(lambda m, p, ids: _build_sampled(builder, tables, xyz[m], p, ids, expanded))(
        mappings, points, mean_ids
    )
    return tuple(result[k] for k in range(len(mappings)))


@jax.jit
def _fixed_from_system(builder: ResidueBuilder, xyz: Array, mapping: Array, chi: Array) -> Array:
    return _build_fixed(builder, xyz[mapping], chi)


@cache
def _residue_builder(name: str, device: jax.Device) -> ResidueBuilder:
    with jax.default_device(device):
        return ResidueBuilder(packing_database()["residues"][name])


@dataclass(frozen=True)
class RotamerSet:
    """Per-residue coordinates in native template atom order; current is last."""

    coordinates: tuple[Array, ...]
    atom_maps: tuple[np.ndarray, ...]

    @property
    def counts(self) -> np.ndarray:
        return np.asarray([len(x) for x in self.coordinates], np.int32)


def build_rotamers(
    system: PreparedSystem, *, coordinates: Array | None = None, packable: np.ndarray | None = None
) -> RotamerSet:
    topology = system.topology
    if topology is None:
        raise ValueError("rotamer generation requires a system returned by prepare")
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    if xyz.shape != system.coordinates.shape or not np.isfinite(xyz).all():
        raise ValueError("rotamer coordinates must match the prepared system and be finite")
    count = len(topology.residue_types)
    packable = np.ones(count, bool) if packable is None else np.asarray(packable)
    if packable.shape != (count,) or packable.dtype != bool:
        raise ValueError("packable must be a boolean mask with one entry per residue")
    if not packable.any():
        return RotamerSet(tuple(_current_from_system(xyz, m) for m in topology.atom_maps), topology.atom_maps)
    tables, sampling_host = sampling_database(xyz.device), _sampling_host()
    groups = defaultdict(list)
    for r, name in enumerate(topology.residue_types):
        sampling = packing_database()["residues"][name]["sampling"]
        table_set = sampling["rottable_set_for_bt"]
        if packable[r] and table_set >= 0:
            groups[table_set].append((r, [topology.torsion(r, tor) for tor in sampling["bbdihe_uaids"]]))
    batches = [
        _sample_group(
            tables,
            table_set,
            int(sampling_host["n_rotamers_for_tableset"][table_set]),
            xyz,
            np.asarray([i for _, i in residues], np.int32),
        )
        for table_set, residues in groups.items()
    ]
    sampled = {}
    for residues, (orders, probabilities, points) in zip(groups.values(), jax.device_get(batches), strict=True):
        for (r, _), order, probability, point in zip(residues, orders, probabilities, points, strict=True):
            sampled[r] = order, probability, point
    build_groups = defaultdict(list)
    result: dict[int, Array] = {}
    for r, (name, mapping) in enumerate(zip(topology.residue_types, topology.atom_maps, strict=True)):
        if not packable[r]:
            result[r] = _current_from_system(xyz, mapping)
            continue
        record = packing_database()["residues"][name]
        sampling = record["sampling"]
        table_set = sampling["rottable_set_for_bt"]
        if table_set < 0:
            chi = jnp.zeros((1, len(record["chis"])), xyz.dtype)
            result[r] = _fixed_from_system(_residue_builder(name, xyz.device), xyz, mapping, chi)
            continue
        n = int(sampling_host["n_rotamers_for_tableset"][table_set])
        order, probability, point = sampled[r]
        selected = order[:n][np.r_[0, np.cumsum(probability[: n - 1], dtype=np.float32)] <= 0.98]
        nchi = int(sampling_host["nchi_for_table_set"][table_set])
        mean_ids = (
            int(sampling_host["rotameric_meansdev_tableset_offsets"][table_set])
            + selected[:, None] * nchi
            + np.arange(nchi)
        ).astype(np.int32)
        counts = sampling["non_dunbrack_sample_counts"]
        # Native sampling treats every residue as buried, including tyrosine's hydroxyl grid.
        extras = [sampling["non_dunbrack_samples"][k][1][: counts[k][1]] for k in range(nchi, len(counts))]
        expanded = (
            np.asarray(list(product(*extras)), np.float32).reshape(-1, len(extras))
            if extras
            else np.empty((1, 0), np.float32)
        )
        build_groups[name, len(mean_ids)].append((r, mapping, point, mean_ids, expanded))
    for (name, _), residues in build_groups.items():
        mappings = np.stack([m for _, m, _, _, _ in residues])
        points = np.stack([p for _, _, p, _, _ in residues])
        ids = np.stack([i for _, _, _, i, _ in residues])
        coordinates = _build_group(
            _residue_builder(name, xyz.device), tables, xyz, mappings, points, ids, residues[0][4]
        )
        for (r, *_), coordinates_r in zip(residues, coordinates, strict=True):
            result[r] = coordinates_r
    return RotamerSet(tuple(result[r] for r in range(count)), topology.atom_maps)
