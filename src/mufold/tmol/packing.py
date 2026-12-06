"""Unified block-pair interaction graph construction and parallel simulated annealing."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._metal import metal_anneal, metal_available, metal_score_rotamer_pairs
from ._triton import triton_available, triton_score_rotamer_pairs
from .blocks import BlockScorer, BlockTopology, build_block_waters, score_block_pairs
from .cartbonded import CartBonded, _dihedral
from .prepare import PreparedSystem
from .rotamers import RotamerSet, build_rotamers
from .scoring import Beta2016
from .statistical import (
    Backbone,
    Dunbrack,
    StatisticalScore,
    backbone_entry_values,
    dunbrack_entry_values,
    measure_torsions,
)


@dataclass(frozen=True)
class PackingOptions:
    seed: int = 0
    outer_iterations: int = 20
    inner_iterations_factor: int = 5
    score_batch_size: int = 256
    max_pair_entries: int = 2_000_000
    n_trajectories: int = 1

    def __post_init__(self) -> None:
        for name, minimum in (
            ("seed", 0),
            ("outer_iterations", 2),
            ("inner_iterations_factor", 1),
            ("score_batch_size", 1),
            ("max_pair_entries", 1),
            ("n_trajectories", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**32:
            raise ValueError("packing seed must fit an unsigned 32-bit integer")


_DEFAULT_PACKING_OPTIONS = PackingOptions()


@dataclass(frozen=True)
class InteractionGraph:
    baseline: float
    one_body: tuple[np.ndarray, ...]
    pairs: tuple[tuple[int, int, np.ndarray], ...]
    current_energy: float | None = None

    def energy(self, assignment: np.ndarray) -> float:
        assignment = np.asarray(assignment)
        if assignment.shape != (len(self.one_body),) or assignment.dtype.kind not in "iu":
            raise ValueError("assignment must contain one integer rotamer index per residue")
        if any(k < 0 or k >= len(e) for k, e in zip(assignment, self.one_body, strict=True)):
            raise ValueError("assignment contains an out-of-range rotamer index")
        return (
            self.baseline
            + sum(float(e[k]) for k, e in zip(assignment, self.one_body, strict=True))
            + sum(float(e[assignment[a], assignment[b]]) for a, b, e in self.pairs)
        )


_scores = jax.jit(lambda scorer, xyz: scorer(xyz[0])[None] if len(xyz) == 1 else jax.vmap(scorer)(xyz))


@partial(jax.jit, static_argnames=("chunk",))
def _score_pair_jobs(
    topo: BlockTopology,
    weights: Array,
    rot_xyz: Array,
    rot_waters: Array | None,
    k1: Array,
    k2: Array,
    r1: Array,
    r2: Array,
    valid: Array,
    *,
    chunk: int,
) -> Array:
    """Evaluate all pairwise rotamer jobs (intra, frozen, two-body) in one compiled loop."""
    pw = jnp.concatenate((weights[:5], weights[10:14])) if topo.has_beta2016 else weights[:5]
    n_chunks = len(k1) // chunk
    output = jnp.zeros((n_chunks, chunk), rot_xyz.dtype)

    def step(c: Array, acc: Array) -> Array:
        start = c * chunk
        ck1 = jax.lax.dynamic_slice(k1, (start,), (chunk,))
        ck2 = jax.lax.dynamic_slice(k2, (start,), (chunk,))
        cr1 = jax.lax.dynamic_slice(r1, (start,), (chunk,))
        cr2 = jax.lax.dynamic_slice(r2, (start,), (chunk,))
        cv = jax.lax.dynamic_slice(valid, (start,), (chunk,))
        w1 = None if rot_waters is None else rot_waters[ck1]
        w2 = None if rot_waters is None else rot_waters[ck2]
        return acc.at[c].set(score_block_pairs(topo, rot_xyz[ck1], rot_xyz[ck2], cr1, cr2, cv, w1=w1, w2=w2) @ pw)

    return jax.lax.fori_loop(0, n_chunks, step, output).reshape(-1)


def _cartbonded_energy_host(kind: int, xyz: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Evaluate Cartesian bonded subgraphs [M, arity, 3] directly in NumPy float32."""
    if not len(params):
        return np.empty(0, np.float64)
    pts, p = np.asarray(xyz, np.float32), np.asarray(params, np.float32)
    if kind == 0:
        d = pts[:, 0] - pts[:, 1]
        delta = np.sqrt(np.sum(d * d, axis=-1)) - p[:, 0]
        return (0.5 * p[:, 1] * delta * delta).astype(np.float64)
    if kind == 1:
        u, v = pts[:, 0] - pts[:, 1], pts[:, 2] - pts[:, 1]
        cn = np.sqrt(np.sum(np.cross(u, v) ** 2, axis=-1))
        un, vn = np.sqrt(np.sum(u * u, axis=-1)), np.sqrt(np.sum(v * v, axis=-1))
        delta = 2.0 * np.arctan2(cn, un * vn + np.sum(u * v, axis=-1)) - p[:, 0]
        return (0.5 * p[:, 1] * delta * delta).astype(np.float64)
    f, g, h = pts[:, 0] - pts[:, 1], pts[:, 1] - pts[:, 2], pts[:, 3] - pts[:, 2]
    na, nb = np.cross(f, g), np.cross(h, g)
    cos = np.sum(na * nb, axis=-1) / (np.sqrt(np.sum(na * na, axis=-1)) * np.sqrt(np.sum(nb * nb, axis=-1)))
    sign = np.where(np.sum(g * np.cross(na, nb), axis=-1) >= 0, -1.0, 1.0)
    tor = (sign * np.arccos(np.clip(cos, -1.0, 1.0))).astype(np.float32)
    phases = tor[:, None] * np.arange(1, 4, dtype=np.float32) - p[:, 3:]
    return np.sum(p[:, :3] * (np.cos(phases) + 1.0), axis=1).astype(np.float64)


@jax.jit
def _eval_dunbrack_entries(dun: Dunbrack, coords: Array, entry_ids: Array, weights: Array) -> Array:
    valid = jnp.all(dun.indices[entry_ids] >= 0, axis=-1)
    dummy = jnp.asarray([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], coords.dtype)
    xyz = jnp.where(valid[..., None, None], coords, dummy)
    default = jnp.asarray([-np.pi / 3, np.pi / 3, 0, 0, 0, 0], coords.dtype)
    angles = jnp.where(valid, _dihedral(*(xyz[..., i, :] for i in range(4))), default)
    meta = {k: v[entry_ids] for k, v in dun.metadata.items()}
    prob, dev, semi = dunbrack_entry_values(dun.tables, meta, angles)
    return weights[0] * prob + weights[1] * dev + weights[2] * semi


@jax.jit
def _eval_backbone_entries(bb: Backbone, coords: Array, entry_ids: Array, weights: Array) -> Array:
    valid = jnp.all(bb.indices[entry_ids] >= 0, axis=-1)
    dummy = jnp.asarray([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1]], coords.dtype)
    xyz = jnp.where(valid[..., None, None], coords, dummy)
    angles = jnp.where(valid, _dihedral(*(xyz[..., i, :] for i in range(4))), jnp.zeros(3, coords.dtype))
    omega_val, rama_val = backbone_entry_values(
        bb.tables, angles, bb.valid_backbone[entry_ids], bb.rama_ids[entry_ids], bb.omega_ids[entry_ids]
    )
    return weights[0] * omega_val + weights[1] * rama_val


def _add_bonded_and_statistical(
    cart: CartBonded,
    stat: StatisticalScore | None,
    weights_host: np.ndarray,
    coordinates_host: np.ndarray,
    conformers_host: list[np.ndarray],
    atom_maps: tuple[np.ndarray, ...],
    one_body: list[np.ndarray],
    pair_tables: dict[tuple[int, int], np.ndarray],
    molten_mask: np.ndarray,
    frozen_neighbors: dict[int, set[int]],
) -> None:
    """Accumulate CartBonded, Dunbrack, Backbone, and Ref into one_body and pair_tables."""
    n_atoms = len(coordinates_host)
    res_of = np.empty(n_atoms, np.int32)
    local_of = np.empty(n_atoms, np.int32)
    for r, mapping in enumerate(atom_maps):
        res_of[mapping], local_of[mapping] = r, np.arange(len(mapping))

    for kind in range(5):
        w = float(weights_host[5 + kind])
        active_all = np.asarray(cart.active[kind], bool)
        if w == 0.0 or not active_all.any():
            continue
        atoms_all = np.asarray(cart.indices[kind])[active_all]
        params_all = np.asarray(cart.parameters[kind])[active_all]
        res_ids = res_of[atoms_all]
        rmin, rmax = res_ids.min(axis=1), res_ids.max(axis=1)

        # Intra-residue subgraphs
        intra_mask = (rmin == rmax) & molten_mask[rmin]
        if intra_mask.any():
            for r in np.unique(rmin[intra_mask]):
                sel = intra_mask & (rmin == r)
                pts = conformers_host[r][:, local_of[atoms_all[sel]]]
                e = _cartbonded_energy_host(
                    kind, pts.reshape(-1, pts.shape[2], 3), np.tile(params_all[sel], (pts.shape[0], 1))
                ).reshape(pts.shape[0], pts.shape[1])
                one_body[r] += w * e.sum(axis=1)

        # Inter-residue subgraphs (spanning two residues a < b)
        inter = rmin < rmax
        for a, b in set(zip(rmin[inter].tolist(), rmax[inter].tolist(), strict=True)):
            ma, mb = bool(molten_mask[a]), bool(molten_mask[b])
            if not (ma or mb):
                continue
            sel = inter & (rmin == a) & (rmax == b)
            a_idx, p_sel = atoms_all[sel], params_all[sel]
            in_a, in_b, loc = res_of[a_idx] == a, res_of[a_idx] == b, local_of[a_idx]
            base_pts = coordinates_host[a_idx]
            if ma != mb:
                molten_r, frozen_r, in_m = (a, b, in_a) if ma else (b, a, in_b)
                if frozen_r not in frozen_neighbors[molten_r]:
                    continue
                c_m = len(conformers_host[molten_r])
                pts = np.broadcast_to(base_pts, (c_m, *base_pts.shape)).copy()
                pts[:, in_m] = conformers_host[molten_r][:, loc[in_m]]
                e = _cartbonded_energy_host(kind, pts.reshape(-1, a_idx.shape[1], 3), np.tile(p_sel, (c_m, 1))).reshape(
                    c_m, len(p_sel)
                )
                one_body[molten_r] += w * e.sum(axis=1)
            elif (a, b) in pair_tables:
                a_const = not in_a.any() or np.all(
                    conformers_host[a][:, loc[in_a]] == conformers_host[a][-1:, loc[in_a]]
                )
                b_const = not in_b.any() or np.all(
                    conformers_host[b][:, loc[in_b]] == conformers_host[b][-1:, loc[in_b]]
                )
                if a_const and b_const:
                    pair_tables[a, b] += w * float(_cartbonded_energy_host(kind, base_pts, p_sel).sum())
                else:
                    ca, cb = len(conformers_host[a]), len(conformers_host[b])
                    pts = np.broadcast_to(base_pts, (ca, cb, *base_pts.shape)).copy()
                    pts[:, :, in_a] = conformers_host[a][:, None, loc[in_a]]
                    pts[:, :, in_b] = conformers_host[b][None, :, loc[in_b]]
                    e = _cartbonded_energy_host(
                        kind, pts.reshape(-1, a_idx.shape[1], 3), np.tile(p_sel, (ca * cb, 1))
                    ).reshape(ca, cb, len(p_sel))
                    pair_tables[a, b] += w * e.sum(axis=2)

    if stat is None:
        return

    # Reference energies
    ref_vals, ref_act = np.asarray(stat.reference, np.float64), np.asarray(stat.reference_active, bool)
    for r in np.flatnonzero(molten_mask & ref_act):
        one_body[r] += float(weights_host[19]) * ref_vals[r]

    # Dunbrack energies (batched across all molten residues in one call)
    dun = stat.dunbrack
    dun_owners, dun_indices = res_of[np.asarray(dun.owners)], np.asarray(dun.indices)
    dun_coords, dun_ids, dun_slices = [], [], []
    for entry_id in np.flatnonzero(np.asarray(dun.active, bool)):
        r = int(dun_owners[entry_id])
        if not molten_mask[r]:
            continue
        idx = dun_indices[entry_id]
        safe = np.maximum(idx, 0)
        c_r = len(conformers_host[r])
        pts = np.broadcast_to(coordinates_host[safe], (c_r, 6, 4, 3)).copy()
        in_r = (idx >= 0) & (res_of[safe] == r)
        pts[:, in_r] = conformers_host[r][:, local_of[safe[in_r]]]
        dun_coords.append(pts)
        dun_ids.append(np.full(c_r, entry_id, np.int32))
        dun_slices.append((r, c_r))
    if dun_coords:
        dun_w = jnp.asarray(weights_host[16:19], jnp.float32)
        dun_e = np.asarray(
            _eval_dunbrack_entries(
                dun,
                jnp.asarray(np.concatenate(dun_coords, axis=0)),
                jnp.asarray(np.concatenate(dun_ids, axis=0)),
                dun_w,
            ),
            np.float64,
        )
        # Match baseline scorer bit-for-bit on the current (-1) conformer even on exact 0-rad bin edges.
        cur_default = jnp.asarray([-np.pi / 3, np.pi / 3, 0, 0, 0, 0], jnp.float32)
        cur_angles = measure_torsions(jnp.asarray(coordinates_host, jnp.float32), dun.indices, cur_default)
        cp, cd, cs = dunbrack_entry_values(dun.tables, dun.metadata, cur_angles)
        cur_dun = np.asarray(dun_w[0] * cp + dun_w[1] * cd + dun_w[2] * cs, np.float64)
        cursor = 0
        for (r, c_r), eid in zip(dun_slices, [int(x[0]) for x in dun_ids], strict=True):
            seg = dun_e[cursor : cursor + c_r].copy()
            seg[-1] = cur_dun[eid]
            one_body[r] += seg
            cursor += c_r

    # Backbone (omega + rama) energies — batched into ONE JAX call across all entries!
    bb = stat.backbone
    bb_owners, bb_indices = np.asarray(bb.owners), np.asarray(bb.indices)
    bb_w = jnp.asarray(weights_host[14:16], jnp.float32)
    bb_pts_list: list[np.ndarray] = []
    bb_ids_list: list[np.ndarray] = []
    bb_targets: list[tuple[str, int, int, int, int]] = []
    for entry_id in np.flatnonzero(np.asarray(bb.active, bool)):
        r1, r2 = int(res_of[bb_owners[entry_id, 0]]), int(res_of[bb_owners[entry_id, 1]])
        a, b = (r1, r2) if r1 < r2 else (r2, r1)
        ma, mb = bool(molten_mask[a]), bool(molten_mask[b])
        if not (ma or mb):
            continue
        idx = bb_indices[entry_id]
        safe = np.maximum(idx, 0)
        base = coordinates_host[safe]
        in_a, in_b = (idx >= 0) & (res_of[safe] == a), (idx >= 0) & (res_of[safe] == b)
        if ma != mb:
            molten_r, frozen_r, in_m = (a, b, in_a) if ma else (b, a, in_b)
            if frozen_r not in frozen_neighbors[molten_r]:
                continue
            m_const = not in_m.any() or np.all(
                conformers_host[molten_r][:, local_of[safe[in_m]]]
                == conformers_host[molten_r][-1:, local_of[safe[in_m]]]
            )
            if m_const:
                bb_pts_list.append(base[None])
                bb_ids_list.append(np.asarray([entry_id], np.int32))
                bb_targets.append(("one_const", molten_r, 0, 1, 0))
            else:
                c_m = len(conformers_host[molten_r])
                pts = np.broadcast_to(base, (c_m, 3, 4, 3)).copy()
                pts[:, in_m] = conformers_host[molten_r][:, local_of[safe[in_m]]]
                bb_pts_list.append(pts)
                bb_ids_list.append(np.full(c_m, entry_id, np.int32))
                bb_targets.append(("one", molten_r, 0, c_m, 0))
        elif (a, b) in pair_tables:
            a_const = not in_a.any() or np.all(
                conformers_host[a][:, local_of[safe[in_a]]] == conformers_host[a][-1:, local_of[safe[in_a]]]
            )
            b_const = not in_b.any() or np.all(
                conformers_host[b][:, local_of[safe[in_b]]] == conformers_host[b][-1:, local_of[safe[in_b]]]
            )
            if a_const and b_const:
                bb_pts_list.append(base[None])
                bb_ids_list.append(np.asarray([entry_id], np.int32))
                bb_targets.append(("pair_const", a, b, 1, 1))
            else:
                ca, cb = len(conformers_host[a]), len(conformers_host[b])
                pts = np.broadcast_to(base, (ca, cb, 3, 4, 3)).copy()
                pts[:, :, in_a] = conformers_host[a][:, None, local_of[safe[in_a]]]
                pts[:, :, in_b] = conformers_host[b][None, :, local_of[safe[in_b]]]
                bb_pts_list.append(pts.reshape(-1, 3, 4, 3))
                bb_ids_list.append(np.full(ca * cb, entry_id, np.int32))
                bb_targets.append(("pair", a, b, ca, cb))
    if bb_pts_list:
        bb_e = np.asarray(
            _eval_backbone_entries(
                bb,
                jnp.asarray(np.concatenate(bb_pts_list, axis=0)),
                jnp.asarray(np.concatenate(bb_ids_list, axis=0)),
                bb_w,
            ),
            np.float64,
        )
        cursor = 0
        for mode, a, b, ca, cb in bb_targets:
            if mode == "one_const":
                one_body[a] += float(bb_e[cursor])
                cursor += 1
            elif mode == "one":
                one_body[a] += bb_e[cursor : cursor + ca]
                cursor += ca
            elif mode == "pair_const":
                pair_tables[a, b] += float(bb_e[cursor])
                cursor += 1
            else:
                pair_tables[a, b] += bb_e[cursor : cursor + ca * cb].reshape(ca, cb)
                cursor += ca * cb


def impose_rotamers(coordinates: Array, rotamers: RotamerSet, assignment: np.ndarray) -> Array:
    xyz, assignment = jnp.asarray(coordinates), np.asarray(assignment)
    if (
        assignment.shape != rotamers.counts.shape
        or assignment.dtype.kind not in "iu"
        or np.any((assignment < 0) | (assignment >= rotamers.counts))
    ):
        raise ValueError("invalid rotamer assignment")
    for mapping, conformers, selected in zip(rotamers.atom_maps, rotamers.coordinates, assignment, strict=True):
        xyz = xyz.at[mapping].set(conformers[int(selected)])
    return xyz


def interaction_graph(
    system: PreparedSystem,
    rotamers: RotamerSet,
    *,
    coordinates: Array | None = None,
    options: PackingOptions = _DEFAULT_PACKING_OPTIONS,
) -> InteractionGraph:
    return _interaction_graph(system, rotamers, coordinates=coordinates, options=options)


def _interaction_graph(
    system: PreparedSystem,
    rotamers: RotamerSet,
    *,
    coordinates: Array | None = None,
    options: PackingOptions = _DEFAULT_PACKING_OPTIONS,
    current_energy: float | None = None,
) -> InteractionGraph:
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    if (
        system.topology is None
        or len(rotamers.coordinates) != len(system.residue_types)
        or len(rotamers.atom_maps) != len(system.residue_types)
    ):
        raise ValueError("rotamers must match the prepared protein topology")
    conformers_host = [np.asarray(c) for c in jax.device_get(rotamers.coordinates)]
    coordinates_host = np.asarray(xyz)
    for mapping, expected, conformers in zip(
        rotamers.atom_maps, system.topology.atom_maps, conformers_host, strict=True
    ):
        if (
            not np.array_equal(mapping, expected)
            or conformers.ndim != 3
            or conformers.shape[1:] != (len(mapping), 3)
            or not len(conformers)
        ):
            raise ValueError("rotamer atom layout does not match the prepared topology")
        if not np.isfinite(conformers).all() or not np.array_equal(conformers[-1], coordinates_host[mapping]):
            raise ValueError("rotamers must be finite and include current coordinates as their last conformer")

    counts = rotamers.counts
    n_res = len(counts)
    blocks = (
        eqx.tree_at(lambda b: b.weights, system.blocks, system.scorer.weights)
        if system.blocks is not None and system.blocks.blocks.has_beta2016 == isinstance(system.scorer, Beta2016)
        else BlockScorer.from_system(system.topology, system.scorer)
    )
    topo, weights = blocks.blocks, system.scorer.weights
    weights_host = np.asarray(weights, np.float64)

    low = np.stack([c.min((0, 1)) for c in conformers_host]).astype(np.float64)
    high = np.stack([c.max((0, 1)) for c in conformers_host]).astype(np.float64)
    cutoff = max(
        float(system.scorer.nonbonded.lj_globals["max_dis"]),
        float(system.scorer.nonbonded.elec_globals["max_dis"]),
        float(system.scorer.hbond.globals["threshold_distance"]),
    )
    connected = np.zeros((n_res, n_res), bool)
    for (a, _), (b, _) in system.topology.peers.items():
        connected[a, b] = connected[b, a] = True
    molten_mask = counts > 1
    molten_ids, frozen_ids = np.flatnonzero(molten_mask), np.flatnonzero(~molten_mask)
    radius = cutoff * (1 + 8 * np.finfo(np.float32).eps)

    ai, bi = np.triu_indices(len(molten_ids), 1)
    a_idx, b_idx = molten_ids[ai], molten_ids[bi]
    gap = np.maximum(np.maximum(low[a_idx] - high[b_idx], low[b_idx] - high[a_idx]), 0.0)
    keep = (np.sum(gap * gap, -1) < radius * radius) | connected[a_idx, b_idx]
    selected_pairs = tuple(zip(a_idx[keep].tolist(), b_idx[keep].tolist(), strict=True))
    pair_entries = int(sum(int(counts[a]) * int(counts[b]) for a, b in selected_pairs))
    if pair_entries > options.max_pair_entries:
        raise ValueError(
            f"packing needs {pair_entries} pair entries, exceeding max_pair_entries={options.max_pair_entries}"
        )

    baseline = float(_scores(blocks, xyz[None])[0]) if current_energy is None else float(current_energy)
    if not len(molten_ids):
        return InteractionGraph(baseline, tuple(np.zeros(1, np.float64) for _ in range(n_res)), (), baseline)

    offsets = np.r_[0, np.cumsum(counts[:-1])].astype(np.int32)
    current_idx = offsets + counts - 1
    rot_xyz_host = np.zeros((int(counts.sum()), topo.block_size, 3), np.dtype(xyz.dtype))
    template_order = np.asarray(topo.template_order)
    for r, conf in enumerate(conformers_host):
        rot_xyz_host[offsets[r] : offsets[r] + counts[r], : conf.shape[1]] = conf[:, template_order[r, : conf.shape[1]]]
    rot_xyz = jnp.asarray(rot_xyz_host)
    rot_res_id = jnp.asarray(np.repeat(np.arange(n_res, dtype=np.int32), counts))
    rot_waters = build_block_waters(topo, rot_xyz, rot_res_id) if topo.has_beta2016 else None

    k1_parts, k2_parts, r1_parts, r2_parts = [], [], [], []
    intra_slices = [(r, int(counts[r])) for r in molten_ids.tolist()]
    for r, c_r in intra_slices:
        ks = offsets[r] + np.arange(c_r, dtype=np.int32)
        k1_parts.append(ks)
        k2_parts.append(ks)
        r1_parts.append(np.full(c_r, r, np.int32))
        r2_parts.append(np.full(c_r, r, np.int32))

    frozen_neighbors: dict[int, set[int]] = {r: set() for r in molten_ids.tolist()}
    frozen_slices: list[tuple[int, int, int]] = []
    if len(frozen_ids):
        for r in molten_ids.tolist():
            f_gap = np.maximum(np.maximum(low[r] - high[frozen_ids], low[frozen_ids] - high[r]), 0.0)
            nbrs = frozen_ids[connected[r, frozen_ids] | (np.sum(f_gap * f_gap, -1) < radius * radius)]
            frozen_neighbors[r] = set(nbrs.tolist())
            if not len(nbrs):
                continue
            ks = np.repeat(offsets[r] + np.arange(counts[r], dtype=np.int32), len(nbrs))
            fs = np.tile(current_idx[nbrs], counts[r])
            rs, fn = np.full(len(ks), r, np.int32), np.tile(nbrs.astype(np.int32), counts[r])
            swap = rs > fn
            k1_parts.append(np.where(swap, fs, ks))
            k2_parts.append(np.where(swap, ks, fs))
            r1_parts.append(np.where(swap, fn, rs))
            r2_parts.append(np.where(swap, rs, fn))
            frozen_slices.append((r, int(counts[r]), len(nbrs)))

    def _eval_jobs(
        target_topo: BlockTopology,
        target_xyz: Array,
        target_waters: Array | None,
        k1_arr: np.ndarray,
        k2_arr: np.ndarray,
        r1_arr: np.ndarray,
        r2_arr: np.ndarray,
    ) -> np.ndarray:
        n_j = len(k1_arr)
        if n_j == 0:
            return np.zeros((0,), np.float64)
        if target_xyz.dtype == jnp.float32 and not jax.config.jax_enable_x64 and triton_available(target_topo.platform):
            out = np.asarray(
                triton_score_rotamer_pairs(
                    target_topo,
                    weights,
                    target_xyz,
                    target_waters,
                    jnp.asarray(k1_arr),
                    jnp.asarray(k2_arr),
                    jnp.asarray(r1_arr),
                    jnp.asarray(r2_arr),
                ),
                np.float64,
            )
        elif (
            target_xyz.dtype == jnp.float32
            and not jax.config.jax_enable_x64
            and target_topo.platform == "cpu"
            and metal_available()
        ):
            out = np.asarray(
                metal_score_rotamer_pairs(
                    target_topo,
                    weights,
                    target_xyz,
                    target_waters,
                    jnp.asarray(k1_arr),
                    jnp.asarray(k2_arr),
                    jnp.asarray(r1_arr),
                    jnp.asarray(r2_arr),
                ),
                np.float64,
            )
        else:
            chunk = min(options.score_batch_size, 1 << max(4, (n_j - 1).bit_length()))
            padded = ((n_j + chunk - 1) // chunk) * chunk
            pad = padded - n_j
            out = np.asarray(
                _score_pair_jobs(
                    target_topo,
                    weights,
                    target_xyz,
                    target_waters,
                    jnp.asarray(np.pad(k1_arr, (0, pad))),
                    jnp.asarray(np.pad(k2_arr, (0, pad))),
                    jnp.asarray(np.pad(r1_arr, (0, pad))),
                    jnp.asarray(np.pad(r2_arr, (0, pad))),
                    jnp.asarray(np.arange(padded) < n_j),
                    chunk=chunk,
                )[:n_j],
                np.float64,
            )
        if not np.isfinite(out).all():
            raise ValueError("rotamer scoring produced nonfinite energies")
        return out

    # Exact backbone-sidechain factorization: E(a_i, b_j) = E_non_sc(a_i, b_0) + E_non_sc(a_0, b_j)
    # - E_non_sc(a_0, b_0) + E_sc(a_i, b_j), with E_sc evaluated only on compacted moving sidechains
    # whose per-rotamer bounding spheres overlap within cutoff!
    am_host = np.asarray(topo.atom_mask, bool)
    moving_mask = np.zeros_like(am_host)
    for r in molten_ids.tolist():
        blk_r = rot_xyz_host[offsets[r] : offsets[r] + counts[r]]
        moving_mask[r] = am_host[r] & np.any(blk_r != blk_r[-1:], axis=(0, 2))
    if rot_waters is not None:
        rw_host = np.asarray(rot_waters)
        for r in molten_ids.tolist():
            w_r = rw_host[offsets[r] : offsets[r] + counts[r]]
            moving_mask[r, : topo.polar_size] |= am_host[r, : topo.polar_size] & np.any(w_r != w_r[-1:], axis=(0, 2, 3))
    use_sc_split = len(selected_pairs) > 0 and pair_entries >= 128 and bool(moving_mask.any())

    pair_slices: list[tuple[int, int, int, int]] = []
    sc_k1_parts: list[np.ndarray] = []
    sc_k2_parts: list[np.ndarray] = []
    sc_r1_parts: list[np.ndarray] = []
    sc_r2_parts: list[np.ndarray] = []
    sc_pair_meta: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []

    if use_sc_split:
        topo_sc, gather_slots, water_slots = topo.sidechain_subtopology(moving_mask)
        # Per-rotamer sidechain bounding spheres over moving atoms + any moving H-bond vertices
        sc_centers = np.zeros((int(counts.sum()), 3), np.float64)
        sc_radii = np.zeros((int(counts.sum()),), np.float64)
        has_sc = np.zeros((n_res,), bool)
        don_h, dv_sc = np.asarray(topo.donors, np.int32), np.asarray(topo_sc.donor_valid, bool)
        acc_h, av_sc = np.asarray(topo.acceptors, np.int32), np.asarray(topo_sc.acc_valid, bool)
        for r in molten_ids.tolist():
            sph_mask = moving_mask[r].copy()
            for di in np.flatnonzero(dv_sc[r]):
                sph_mask[don_h[r, di, 0]] = True
            for ai in np.flatnonzero(av_sc[r]):
                sph_mask[acc_h[r, ai, 0]] = True
            if not sph_mask.any():
                continue
            has_sc[r] = True
            pts = rot_xyz_host[offsets[r] : offsets[r] + counts[r]][:, sph_mask].astype(np.float64)
            cen = pts.mean(axis=1)
            rad_r = np.linalg.norm(pts - cen[:, None, :], axis=-1).max(axis=1)
            sc_centers[offsets[r] : offsets[r] + counts[r]] = cen
            sc_radii[offsets[r] : offsets[r] + counts[r]] = rad_r

        for a, b in selected_pairs:
            ca, cb = int(counts[a]), int(counts[b])
            oa, ob = int(offsets[a]), int(offsets[b])
            a0, b0 = int(current_idx[a]), int(current_idx[b])
            # 1D reference jobs on full topology: (a_i, b_0) and (a_0, b_j)
            k1_parts.append(oa + np.arange(ca, dtype=np.int32))
            k2_parts.append(np.full(ca, b0, np.int32))
            r1_parts.append(np.full(ca, a, np.int32))
            r2_parts.append(np.full(ca, b, np.int32))
            k1_parts.append(np.full(cb, a0, np.int32))
            k2_parts.append(ob + np.arange(cb, dtype=np.int32))
            r1_parts.append(np.full(cb, a, np.int32))
            r2_parts.append(np.full(cb, b, np.int32))
            pair_slices.append((a, b, ca, cb))

            if has_sc[a] and has_sc[b]:
                ca_c, ca_r = sc_centers[oa : oa + ca], sc_radii[oa : oa + ca]
                cb_c, cb_r = sc_centers[ob : ob + cb], sc_radii[ob : ob + cb]
                d2 = np.sum((ca_c[:, None, :] - cb_c[None, :, :]) ** 2, axis=-1)
                reach = ca_r[:, None] + cb_r[None, :] + radius
                ci, cj = np.nonzero(d2 < reach * reach)
                ci, cj = ci.astype(np.int32), cj.astype(np.int32)
                if len(ci):
                    sc_k1_parts.append(oa + ci)
                    sc_k2_parts.append(ob + cj)
                    sc_r1_parts.append(np.full(len(ci), a, np.int32))
                    sc_r2_parts.append(np.full(len(ci), b, np.int32))
                sc_pair_meta.append((a, b, ca, cb, ci, cj))
            else:
                empty_i = np.zeros((0,), np.int32)
                sc_pair_meta.append((a, b, ca, cb, empty_i, empty_i))
    else:
        for a, b in selected_pairs:
            ca, cb = int(counts[a]), int(counts[b])
            k1_parts.append(np.repeat(offsets[a] + np.arange(ca, dtype=np.int32), cb))
            k2_parts.append(np.tile(offsets[b] + np.arange(cb, dtype=np.int32), ca))
            r1_parts.append(np.full(ca * cb, a, np.int32))
            r2_parts.append(np.full(ca * cb, b, np.int32))
            pair_slices.append((a, b, ca, cb))

    k1, k2, r1, r2 = map(np.concatenate, (k1_parts, k2_parts, r1_parts, r2_parts))
    energies = _eval_jobs(topo, rot_xyz, rot_waters, k1, k2, r1, r2)

    one_body = [np.zeros(int(counts[r]), np.float64) for r in range(n_res)]
    cursor = 0
    for r, c_r in intra_slices:
        one_body[r] += energies[cursor : cursor + c_r]
        cursor += c_r
    for r, c_r, n_f in frozen_slices:
        one_body[r] += energies[cursor : cursor + c_r * n_f].reshape(c_r, n_f).sum(axis=1)
        cursor += c_r * n_f

    pair_tables: dict[tuple[int, int], np.ndarray] = {}
    if use_sc_split:
        if sc_k1_parts:
            rot_res_host = np.repeat(np.arange(n_res, dtype=np.int32), counts)
            rot_idx_all = np.arange(int(counts.sum()), dtype=np.int32)[:, None]
            rot_xyz_sc = jnp.asarray(rot_xyz_host[rot_idx_all, gather_slots[rot_res_host]])
            rot_waters_sc = (
                None
                if rot_waters is None
                else rot_waters[jnp.arange(int(counts.sum()))[:, None], jnp.asarray(water_slots[rot_res_host])]
            )
            sc_k1, sc_k2, sc_r1, sc_r2 = map(np.concatenate, (sc_k1_parts, sc_k2_parts, sc_r1_parts, sc_r2_parts))
            sc_energies = _eval_jobs(topo_sc, rot_xyz_sc, rot_waters_sc, sc_k1, sc_k2, sc_r1, sc_r2)
        else:
            sc_energies = np.zeros((0,), np.float64)
        sc_cursor = 0
        for (a, b, ca, cb), (_, _, _, _, ci, cj) in zip(pair_slices, sc_pair_meta, strict=True):
            e_row = energies[cursor : cursor + ca]
            cursor += ca
            e_col = energies[cursor : cursor + cb]
            cursor += cb
            sc_mat = np.zeros((ca, cb), np.float64)
            if len(ci):
                sc_mat[ci, cj] = sc_energies[sc_cursor : sc_cursor + len(ci)]
                sc_cursor += len(ci)
            row_non_sc = e_row - sc_mat[:, -1]
            col_non_sc = e_col - sc_mat[-1, :]
            pair_tables[a, b] = row_non_sc[:, None] + col_non_sc[None, :] - row_non_sc[-1] + sc_mat
    else:
        for a, b, ca, cb in pair_slices:
            pair_tables[a, b] = energies[cursor : cursor + ca * cb].reshape(ca, cb).copy()
            cursor += ca * cb

    _add_bonded_and_statistical(
        blocks.cartbonded,
        blocks.statistical,
        weights_host,
        coordinates_host,
        conformers_host,
        rotamers.atom_maps,
        one_body,
        pair_tables,
        molten_mask,
        frozen_neighbors,
    )
    pairs = tuple((a, b, pair_tables[a, b]) for a, b in selected_pairs)
    background = baseline - sum(float(e[-1]) for e in one_body) - sum(float(t[-1, -1]) for _, _, t in pairs)
    return InteractionGraph(background, tuple(one_body), pairs, baseline)


def _metropolis(temperature: Array, uniform: Array, delta: Array, previous: Array, quench: Array) -> Array:
    delta, previous, temperature, uniform = (
        jnp.asarray(x, jnp.float32) for x in (delta, previous, temperature, uniform)
    )
    normalized = jnp.where(previous > 1, delta / previous, delta)
    temperature = jnp.where(quench, 1, temperature)
    return (delta < 0) | (~quench & (uniform < jnp.exp(jnp.minimum(-normalized / temperature, 0))))


@jax.jit
def _anneal(
    one: Array,
    pairs: Array,
    offsets: Array,
    neighbors: Array,
    pair_offsets: Array,
    own_stride: Array,
    other_stride: Array,
    initial: Array,
    proposals: Array,
    uniforms: Array,
    rotamer_residue: Array,
    rotamer_local: Array,
) -> tuple[Array, Array]:
    def energy(assignment: Array) -> Array:
        e1 = jnp.sum(one[offsets + assignment])
        idx = pair_offsets + own_stride * assignment[:, None] + other_stride * assignment[neighbors]
        return e1 + 0.5 * jnp.sum(jnp.where(pair_offsets >= 0, pairs[jnp.maximum(idx, 0)], 0))

    best_energy = energy(initial)

    def outer(
        state: tuple[Array, Array, Array, Array, Array], entry: tuple[Array, Array, Array]
    ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
        current, current_energy, best, best_e, naccepts = state
        iteration, proposed, uniform = entry
        quench = iteration == proposals.shape[0] - 1
        current = jnp.where(quench, best, current)
        current_energy = jax.lax.cond(quench, lambda: energy(current), lambda: current_energy)
        temperature = (
            jnp.asarray(np.float32(100 - 0.3), one.dtype) * jnp.exp(-iteration.astype(one.dtype))
            + jnp.asarray(0.3, jnp.float32)
        ).astype(jnp.float32)

        def step(
            state: tuple[Array, Array, Array, Array, Array], move: tuple[Array, Array]
        ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
            current, current_energy, best, best_e, naccepts = state
            proposed, uniform = move
            r, candidate = rotamer_residue[proposed], rotamer_local[proposed]
            previous = current[r]
            others = current[neighbors[r]]
            old_idx = pair_offsets[r] + own_stride[r] * previous + other_stride[r] * others
            new_idx = pair_offsets[r] + own_stride[r] * candidate + other_stride[r] * others
            old_pairs = jnp.where(pair_offsets[r] >= 0, pairs[jnp.maximum(old_idx, 0)], 0)
            new_pairs = jnp.where(pair_offsets[r] >= 0, pairs[jnp.maximum(new_idx, 0)], 0)
            prev_e = one[offsets[r] + previous] + jnp.sum(old_pairs)
            delta = one[offsets[r] + candidate] - one[offsets[r] + previous] + jnp.sum(new_pairs - old_pairs)
            accept = _metropolis(temperature, uniform, delta, prev_e, quench)
            current = current.at[r].set(jnp.where(accept, candidate, previous))
            current_energy += jnp.where(accept, delta, 0)
            naccepts += accept.astype(jnp.int32)
            rebase = naccepts > 1000
            current_energy = jax.lax.cond(rebase, lambda: energy(current), lambda: current_energy)
            naccepts = jnp.where(rebase, 0, naccepts)
            improved = accept & (current_energy < best_e)
            return (
                current,
                current_energy,
                jnp.where(improved, current, best),
                jnp.where(improved, current_energy, best_e),
                naccepts,
            ), None

        state, _ = jax.lax.scan(step, (current, current_energy, best, best_e, naccepts), (proposed, uniform))
        return state, None

    state, _ = jax.lax.scan(
        outer,
        (initial, best_energy, initial, best_energy, jnp.zeros((), jnp.int32)),
        (jnp.arange(proposals.shape[0]), proposals, uniforms),
    )
    return state[2], energy(state[2])


@partial(jax.jit, static_argnames=("outer_iterations", "inner_factor", "n_trajectories"))
def _seeded_anneal(
    one: Array,
    pairs: Array,
    counts: Array,
    layout: Array,
    all_residues: Array,
    all_local: Array,
    seed: Array,
    *,
    outer_iterations: int,
    inner_factor: int,
    n_trajectories: int = 1,
) -> Array:
    offsets = jnp.cumsum(counts) - counts
    neighbors, pair_offsets, own_stride, other_stride = (layout[:, :, k] for k in (0, 1, 2, 3))
    inner = inner_factor * len(all_local)

    def run_one(key: Array) -> tuple[Array, Array]:
        initial_key, proposal_key, uniform_key, quench_key = jax.random.split(key, 4)
        initial = jax.random.randint(initial_key, counts.shape, 0, counts, dtype=jnp.int32)
        proposals = jax.random.randint(proposal_key, (outer_iterations, inner), 0, len(all_local), dtype=jnp.int32)
        quench = jnp.concatenate(
            [
                jax.random.permutation(jax.random.fold_in(quench_key, i), jnp.arange(len(all_local), dtype=jnp.int32))
                for i in range(inner_factor)
            ]
        )
        proposals = proposals.at[-1].set(quench)
        uniforms = jax.random.uniform(uniform_key, proposals.shape, dtype=jnp.float32)
        return _anneal(
            one,
            pairs,
            offsets,
            neighbors,
            pair_offsets,
            own_stride,
            other_stride,
            initial,
            proposals,
            uniforms,
            all_residues,
            all_local,
        )

    base_key = jax.random.PRNGKey(seed)
    if n_trajectories == 1:
        return run_one(base_key)[0]
    assignments, energies = jax.vmap(run_one)(jax.random.split(base_key, n_trajectories))
    return assignments[jnp.argmin(energies)]


def anneal(
    graph: InteractionGraph, *, options: PackingOptions = _DEFAULT_PACKING_OPTIONS, on_device: bool = False
) -> np.ndarray:
    """Run seeded (optionally parallel multi-trajectory) simulated annealing."""
    counts = np.asarray([len(e) for e in graph.one_body], np.int32)
    molten = np.flatnonzero(counts > 1)
    if not len(molten):
        return counts - 1
    all_residues = np.repeat(molten, counts[molten]).astype(np.int32)
    all_local = np.concatenate([np.arange(counts[r]) for r in molten]).astype(np.int32)
    rows: list[list[tuple[int, int, int, int]]] = [[] for _ in counts]
    tables, offset = [], 0
    for a, b, table in graph.pairs:
        rows[a].append((b, offset, int(counts[b]), 1))
        rows[b].append((a, offset, 1, int(counts[b])))
        tables.append(table.ravel())
        offset += table.size
    degree = max(1, max(map(len, rows)))
    layout = np.zeros((len(counts), degree, 4), np.int32)
    layout[:, :, 1] = -1
    for r, row in enumerate(rows):
        if row:
            layout[r, : len(row)] = row
    one_host = np.concatenate(graph.one_body)
    pairs_host = np.concatenate(tables) if tables else np.zeros(1)

    if not on_device and metal_available():
        metal_best = metal_anneal(
            one_host,
            pairs_host,
            counts,
            layout,
            all_residues,
            all_local,
            seed=options.seed,
            outer_iterations=options.outer_iterations,
            inner_factor=options.inner_iterations_factor,
            n_trajectories=options.n_trajectories,
        )
        if metal_best is not None:
            return metal_best

    if on_device:
        return np.asarray(
            _seeded_anneal(
                jnp.asarray(one_host, jnp.float32),
                jnp.asarray(pairs_host, jnp.float32),
                jnp.asarray(counts),
                jnp.asarray(layout),
                jnp.asarray(all_residues),
                jnp.asarray(all_local),
                np.uint32(options.seed),
                outer_iterations=options.outer_iterations,
                inner_factor=options.inner_iterations_factor,
                n_trajectories=options.n_trajectories,
            )
        )

    with jax.default_device(jax.devices("cpu")[0]), jax.enable_x64():
        return np.asarray(
            _seeded_anneal(
                jnp.asarray(one_host, jnp.float64),
                jnp.asarray(pairs_host, jnp.float64),
                jnp.asarray(counts),
                jnp.asarray(layout),
                jnp.asarray(all_residues),
                jnp.asarray(all_local),
                np.uint32(options.seed),
                outer_iterations=options.outer_iterations,
                inner_factor=options.inner_iterations_factor,
                n_trajectories=options.n_trajectories,
            )
        )


@dataclass(frozen=True)
class PackingResult:
    coordinates: Array
    energy: float
    initial_energy: float
    assignment: np.ndarray
    rotamer_counts: np.ndarray
    graph_energy: float
    execution_device: str = "unknown"


def pack_rotamers(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    packable: np.ndarray | None = None,
    options: PackingOptions = _DEFAULT_PACKING_OPTIONS,
) -> PackingResult:
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    return _pack_rotamers(system, xyz, build_rotamers(system, coordinates=xyz, packable=packable), options)


def _pack_rotamers(
    system: PreparedSystem,
    xyz: Array,
    rotamers: RotamerSet,
    options: PackingOptions,
    *,
    current_energy: float | None = None,
) -> PackingResult:
    graph = _interaction_graph(system, rotamers, coordinates=xyz, options=options, current_energy=current_energy)
    assert graph.current_energy is not None
    initial_energy, dev = graph.current_energy, str(xyz.device)
    if not np.any(rotamers.counts > 1):
        return PackingResult(
            xyz, initial_energy, initial_energy, rotamers.counts - 1, rotamers.counts, initial_energy, dev
        )
    assignment = anneal(graph, options=options)
    packed = impose_rotamers(xyz, rotamers, assignment)
    blocks = (
        eqx.tree_at(lambda b: b.weights, system.blocks, system.scorer.weights)
        if system.blocks is not None and system.blocks.blocks.has_beta2016 == isinstance(system.scorer, Beta2016)
        else system.scorer
    )
    energy = float(_scores(blocks, packed[None])[0])
    if not np.isfinite(energy):
        raise ValueError("packed coordinates produced a nonfinite energy")
    if energy > initial_energy:
        assignment, packed, energy = rotamers.counts - 1, xyz, initial_energy
    return PackingResult(packed, energy, initial_energy, assignment, rotamers.counts, graph.energy(assignment), dev)
