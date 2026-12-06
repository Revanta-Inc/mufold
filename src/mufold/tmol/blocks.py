"""Block-level (residue-block) molecular representation, PoseStack, and unified block-pair scoring."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._metal import metal_available, metal_score_block_pairs
from ._neighbors import compact_indices
from ._pallas import pallas_available, pallas_score_block_pairs
from ._radial_parameters import RadialParameters, global_radial_parameters
from .cartbonded import CartBonded
from .completion import build_coordinate
from .hbond import _norm, hbond_database, hbond_score
from .lkball import _WATER_ANGLES, _WATER_DISTANCE, _WATER_TORSIONS, _fraction, water_bridge
from .nonbonded import database
from .potentials import elec
from .scoring import Beta2016, ScoreFunction
from .statistical import StatisticalScore

if TYPE_CHECKING:
    from ._topology import ProteinTopology
    from .prepare import PreparedSystem

_MAX_DONORS = 8
_MAX_ACCEPTORS = 4
_MAX_WATERS = 8


def _round_up(value: int, step: int) -> int:
    return max(step, ((value + step - 1) // step) * step)


def _pad0(arr: Array, pad: int, constant_values: int | float | bool = 0) -> Array:
    if pad <= 0:
        return arr
    return jnp.pad(arr, ((0, pad), *((0, 0) for _ in range(arr.ndim - 1))), constant_values=constant_values)


def _local_bond_distances(n_atoms: int, bonds: set[tuple[int, int]]) -> list[dict[int, int]]:
    """Compute all atom pairs within 4 bonds in O(n_atoms) time."""
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for a, b in bonds:
        adj[a].append(b)
        adj[b].append(a)
    distances: list[dict[int, int]] = []
    for start in range(n_atoms):
        seen = {start: 0}
        queue = deque([start])
        while queue:
            u = queue.popleft()
            step = seen[u] + 1
            if step >= 5:
                continue
            for v in adj[u]:
                if v not in seen:
                    seen[v] = step
                    queue.append(v)
        distances.append(seen)
    return distances


class BlockTopology(eqx.Module):
    """Linear O(n_res) residue-block topology with [polar | apolar heavy | H] slot ordering."""

    # Per-residue atom tables [R, A]
    atom_indices: Array
    template_order: Array
    atom_mask: Array
    atom_types: Array  # global database atom-type indices
    lj_radius: Array
    charges: Array
    water_valid: Array  # [R, P, 4]
    region_a: Array  # [R, A]
    region_b: Array  # [R, A]

    # Packed H-bond tables: donors [R, 8, 3] = (h, d, type), acceptors [R, 4, 4] = (a, b, b0, type)
    donors: Array
    donor_valid: Array
    acceptors: Array
    acc_valid: Array

    # Packed virtual-water frames: water_donors [R, 8, 4] = (d, h, slot_a, slot_w),
    # water_acceptors [R, 8, 5] = (a, b, b0, slot_a, slot_w)
    water_donors: Array
    water_donor_mask: Array
    water_acceptors: Array
    water_acc_ring: Array
    water_acc_geom: Array
    water_acc_mask: Array

    # O(n_res) bonded residue-pair exclusion tables (index 0 = non-bonded default)
    pair_path_id: Array  # [R, R]
    bonded_paths: Array  # [K, A, A]
    bonded_elec_paths: Array  # [K, A, A]
    bonded_hb_fwd: Array  # [K, D, Acc]
    bonded_hb_rev: Array  # [K, D, Acc]

    # Shared physical parameters
    radial: RadialParameters
    elec_globals: dict[str, Array]
    hbond_pair_params: dict[str, Array]
    hbond_polynomials: dict[str, dict[str, Array]]
    hbond_globals: dict[str, Array]
    water_distance: Array

    # Static sizes and kernel metadata
    n_atoms: int = eqx.field(static=True)
    n_res: int = eqx.field(static=True)
    block_size: int = eqx.field(static=True)
    heavy_size: int = eqx.field(static=True)
    polar_size: int = eqx.field(static=True)
    has_beta2016: bool = eqx.field(static=True)
    cutoff: float = eqx.field(static=True)
    water_distance_val: float = eqx.field(static=True)
    platform: str = eqx.field(static=True)
    pair_capacity: int = eqx.field(static=True, default=0)

    @classmethod
    def from_prepared(
        cls,
        topology: ProteinTopology,
        scorer: ScoreFunction,
        bonds: set[tuple[int, int]] | None = None,
        *,
        block_size: int | None = None,
        heavy_size: int | None = None,
        polar_size: int | None = None,
        coordinates: np.ndarray | Array | None = None,
    ) -> BlockTopology:
        nb, hb = scorer.nonbonded, scorer.hbond
        has_beta = isinstance(scorer, Beta2016)
        n_atoms, n_res = nb.n_atoms, len(topology.residue_types)
        templates, hb_templates = database()["residues"], hbond_database()["residues"]
        is_h_db = np.asarray(database()["type_params"]["is_hydrogen"], bool)
        lj_r_flat = np.asarray(nb.type_params["lj_radius"], np.float32)[:n_atoms]
        charges_flat = np.asarray(nb.charges, np.float32)[:n_atoms]

        # Compute [polar heavy | apolar heavy | H] slot permutation per residue.
        orders, inv_orders = [], []
        max_polar, max_heavy, max_atoms = 1, 1, 1
        for name, mapping in zip(topology.residue_types, topology.atom_maps, strict=True):
            k = len(mapping)
            rec_types = templates[name]["atom_types"]
            hb_rec = hb_templates[name]
            polar_set: set[int] = set()
            if has_beta:
                polar_set.update(int(d) for _, d, *_ in hb_rec["donors"])
                polar_set.update(int(a) for a, b, b0, *_ in hb_rec["acceptors"] if b != b0)
            polar_idx = [i for i in range(k) if i in polar_set and not is_h_db[rec_types[i]]]
            apolar_idx = [i for i in range(k) if i not in polar_set and not is_h_db[rec_types[i]]]
            h_idx = [i for i in range(k) if is_h_db[rec_types[i]]]
            order = polar_idx + apolar_idx + h_idx
            inv = [0] * k
            for ni, oi in enumerate(order):
                inv[oi] = ni
            orders.append(order)
            inv_orders.append(inv)
            max_polar = max(max_polar, len(polar_idx))
            max_heavy = max(max_heavy, len(polar_idx) + len(apolar_idx))
            max_atoms = max(max_atoms, k)

        p_max = max_polar if polar_size is None else polar_size
        h_max = max_heavy if heavy_size is None else heavy_size
        a_max = _round_up(max_atoms, 4) if block_size is None else block_size
        if p_max < max_polar or h_max < max_heavy or a_max < max_atoms:
            raise ValueError("requested block dimensions are smaller than residue atom counts")

        atom_indices = np.zeros((n_res, a_max), np.int32)
        template_order = np.zeros((n_res, a_max), np.int32)
        atom_mask = np.zeros((n_res, a_max), bool)
        atom_types = np.zeros((n_res, a_max), np.int32)
        lj_radius = np.zeros((n_res, a_max), np.float32)
        charges = np.zeros((n_res, a_max), np.float32)
        water_valid = np.zeros((n_res, p_max, 4), bool)

        donors = np.zeros((n_res, _MAX_DONORS, 3), np.int32)
        donor_valid = np.zeros((n_res, _MAX_DONORS), bool)
        donor_proxy = np.zeros((n_res, _MAX_DONORS), np.int32)
        acceptors = np.zeros((n_res, _MAX_ACCEPTORS, 4), np.int32)
        acc_valid = np.zeros((n_res, _MAX_ACCEPTORS), bool)
        acc_proxy = np.zeros((n_res, _MAX_ACCEPTORS), np.int32)

        w_donors = np.zeros((n_res, _MAX_WATERS, 4), np.int32)
        w_donors[:, :, 2] = p_max
        w_d_mask = np.zeros((n_res, _MAX_WATERS), bool)
        w_accs = np.zeros((n_res, _MAX_WATERS, 5), np.int32)
        w_accs[:, :, 3] = p_max
        w_a_ring = np.zeros((n_res, _MAX_WATERS), bool)
        w_a_geom = np.zeros((n_res, _MAX_WATERS, 3), np.float32)
        w_a_mask = np.zeros((n_res, _MAX_WATERS), bool)

        elec_rep_flat = np.empty(n_atoms, np.int32)
        res_of_atom = np.empty(n_atoms, np.int32)
        for r, (name, mapping, order, inv) in enumerate(
            zip(topology.residue_types, topology.atom_maps, orders, inv_orders, strict=True)
        ):
            k = len(mapping)
            reordered = mapping[order]
            rec_types = np.asarray(templates[name]["atom_types"], np.int32)
            atom_indices[r, :k] = reordered
            template_order[r, :k] = order
            atom_mask[r, :k] = True
            atom_types[r, :k] = rec_types[order]
            lj_radius[r, :k] = lj_r_flat[reordered]
            charges[r, :k] = charges_flat[reordered]
            res_of_atom[mapping] = r
            elec_rep_flat[mapping] = mapping[templates[name]["elec_representatives"]]

            hb_rec = hb_templates[name]
            attached: dict[int, int] = {}
            for idx, (h, d, kind, proxy) in enumerate(hb_rec["donors"]):
                nh, nd = inv[h], inv[d]
                donors[r, idx] = (nh, nd, kind)
                donor_valid[r, idx] = True
                donor_proxy[r, idx] = inv[proxy]
                if has_beta:
                    slot = attached.get(nd, 0)
                    water_valid[r, nd, slot] = True
                    w_donors[r, idx] = (nd, nh, nd, slot)
                    w_d_mask[r, idx] = True
                    attached[nd] = slot + 1

            wa_idx = 0
            for idx, (a, b, b0, kind, hybrid, proxy) in enumerate(hb_rec["acceptors"]):
                na, nb_, nb0 = inv[a], inv[b], inv[b0]
                acceptors[r, idx] = (na, nb_, nb0, kind)
                acc_valid[r, idx] = True
                acc_proxy[r, idx] = inv[proxy]
                if has_beta and b != b0:
                    for t_idx, tor in enumerate(_WATER_TORSIONS[hybrid - 1]):
                        slot = attached.get(na, 0) + t_idx
                        water_valid[r, na, slot] = True
                        w_accs[r, wa_idx] = (na, nb_, nb0, na, slot)
                        w_a_ring[r, wa_idx] = hybrid == 3
                        w_a_geom[r, wa_idx] = (tor, _WATER_ANGLES[hybrid - 1], _WATER_DISTANCE)
                        w_a_mask[r, wa_idx] = True
                        wa_idx += 1

        if bonds is not None:
            local_dist = _local_bond_distances(n_atoms, bonds)
            bonded_res: set[tuple[int, int]] = {(r, r) for r in range(n_res)}
            for u, seen in enumerate(local_dist):
                ru = int(res_of_atom[u])
                for v in seen:
                    rv = int(res_of_atom[v])
                    if ru <= rv:
                        bonded_res.add((ru, rv))

            def get_dist(u: int, v: int) -> int:
                return local_dist[u].get(v, 5)
        else:
            paths_host = np.asarray(nb.paths)[:n_atoms, :n_atoms]
            bonded_res = {(r, r) for r in range(n_res)}
            cu, cv = np.nonzero(paths_host < 5)
            for u, v in zip(cu.tolist(), cv.tolist(), strict=True):
                ru, rv = int(res_of_atom[u]), int(res_of_atom[v])
                if ru <= rv:
                    bonded_res.add((ru, rv))

            def get_dist(u: int, v: int) -> int:
                return int(paths_host[u, v])

        sorted_bonded = sorted(bonded_res)
        n_bonded = len(sorted_bonded)
        pair_path_id = np.zeros((n_res, n_res), np.int32)
        bonded_paths = np.full((n_bonded + 1, a_max, a_max), 5, np.int32)
        bonded_elec_paths = np.full((n_bonded + 1, a_max, a_max), 5, np.int32)
        bonded_hb_fwd = np.ones((n_bonded + 1, _MAX_DONORS, _MAX_ACCEPTORS), bool)
        bonded_hb_rev = np.ones((n_bonded + 1, _MAX_DONORS, _MAX_ACCEPTORS), bool)

        for k, (r1, r2) in enumerate(sorted_bonded, start=1):
            pair_path_id[r1, r2] = k
            m1 = atom_indices[r1, : len(topology.atom_maps[r1])]
            m2 = atom_indices[r2, : len(topology.atom_maps[r2])]
            for a1, u in enumerate(m1.tolist()):
                eu = int(elec_rep_flat[u])
                for a2, v in enumerate(m2.tolist()):
                    bonded_paths[k, a1, a2] = get_dist(u, v)
                    bonded_elec_paths[k, a1, a2] = get_dist(eu, int(elec_rep_flat[v]))
            same = r1 == r2
            for di in np.flatnonzero(donor_valid[r1]):
                u = int(m1[donors[r1, di, 0] if same else donor_proxy[r1, di]])
                for ai in np.flatnonzero(acc_valid[r2]):
                    v = int(m2[acceptors[r2, ai, 0] if same else acc_proxy[r2, ai]])
                    bonded_hb_fwd[k, di, ai] = get_dist(u, v) >= 5
            if not same:
                for di in np.flatnonzero(donor_valid[r2]):
                    u = int(m2[donor_proxy[r2, di]])
                    for ai in np.flatnonzero(acc_valid[r1]):
                        v = int(m1[acc_proxy[r1, ai]])
                        bonded_hb_rev[k, di, ai] = get_dist(u, v) >= 5

        reg_a_flat = np.asarray(nb.region_a, bool)[:n_atoms]
        reg_b_flat = np.asarray(nb.region_b, bool)[:n_atoms]
        device = nb.charges.device
        assert isinstance(device, jax.Device)

        rad = global_radial_parameters(device)
        cutoff_val = float(np.asarray(rad.cutoff))
        pair_cap = 0
        if coordinates is not None and n_res > 0:
            coords_host = np.asarray(coordinates, np.float32)
            b_xyz = coords_host[atom_indices]
            cnt = np.maximum(atom_mask.sum(axis=1, keepdims=True), 1)
            centers = np.where(atom_mask[..., None], b_xyz, 0.0).sum(axis=1) / cnt
            diff = np.where(atom_mask[..., None], b_xyz - centers[:, None, :], 0.0)
            radii = np.sqrt(np.sum(diff * diff, axis=-1).max(axis=1))
            ui, uj = np.triu_indices(n_res)
            max_cut = max(
                cutoff_val, float(np.asarray(nb.elec_globals["max_dis"])), float(np.asarray(hb.globals["max_ha_dis"]))
            )
            d2 = np.sum((centers[ui] - centers[uj]) ** 2, axis=-1)
            reach = radii[ui] + radii[uj] + max_cut + 1e-4
            n_active = int(((ui == uj) | (d2 < reach * reach)).sum())
            total_pairs = len(ui)
            pair_cap = min(total_pairs, 1 << max(5, max(1, int(n_active * 1.25) - 1).bit_length()))
        return cls(
            atom_indices=jnp.asarray(atom_indices, jnp.int32),
            template_order=jnp.asarray(template_order, jnp.int32),
            atom_mask=jnp.asarray(atom_mask),
            atom_types=jnp.asarray(atom_types, jnp.int32),
            lj_radius=jnp.asarray(lj_radius, jnp.float32),
            charges=jnp.asarray(charges, jnp.float32),
            water_valid=jnp.asarray(water_valid),
            region_a=jnp.asarray(np.where(atom_mask, reg_a_flat[atom_indices], False)),
            region_b=jnp.asarray(np.where(atom_mask, reg_b_flat[atom_indices], False)),
            donors=jnp.asarray(donors, jnp.int32),
            donor_valid=jnp.asarray(donor_valid),
            acceptors=jnp.asarray(acceptors, jnp.int32),
            acc_valid=jnp.asarray(acc_valid),
            water_donors=jnp.asarray(w_donors, jnp.int32),
            water_donor_mask=jnp.asarray(w_d_mask),
            water_acceptors=jnp.asarray(w_accs, jnp.int32),
            water_acc_ring=jnp.asarray(w_a_ring),
            water_acc_geom=jnp.asarray(w_a_geom, jnp.float32),
            water_acc_mask=jnp.asarray(w_a_mask),
            pair_path_id=jnp.asarray(pair_path_id, jnp.int32),
            bonded_paths=jnp.asarray(bonded_paths, jnp.int32),
            bonded_elec_paths=jnp.asarray(bonded_elec_paths, jnp.int32),
            bonded_hb_fwd=jnp.asarray(bonded_hb_fwd),
            bonded_hb_rev=jnp.asarray(bonded_hb_rev),
            radial=rad,
            elec_globals=nb.elec_globals,
            hbond_pair_params=hb.pair_params,
            hbond_polynomials=hb.polynomials,
            hbond_globals=hb.globals,
            water_distance=jnp.asarray(_WATER_DISTANCE, jnp.float32),
            n_atoms=n_atoms,
            n_res=n_res,
            block_size=a_max,
            heavy_size=h_max,
            polar_size=p_max,
            has_beta2016=has_beta,
            cutoff=cutoff_val,
            water_distance_val=float(_WATER_DISTANCE),
            platform=device.platform,
            pair_capacity=pair_cap,
        )

    def with_regions(self, region_a: np.ndarray, region_b: np.ndarray) -> BlockTopology:
        idx, mask = np.asarray(self.atom_indices), np.asarray(self.atom_mask)
        return eqx.tree_at(
            lambda s: (s.region_a, s.region_b),
            self,
            (jnp.asarray(np.where(mask, region_a[idx], False)), jnp.asarray(np.where(mask, region_b[idx], False))),
        )

    def gather(self, coordinates: Array) -> Array:
        """Gather flat [n_atoms, 3] coordinates into block layout [n_res, block_size, 3]."""
        return coordinates[self.atom_indices]

    def scatter(self, block_coordinates: Array) -> Array:
        """Scatter block layout [n_res, block_size, 3] back to flat [n_atoms, 3] coordinates."""
        padded = jnp.zeros((self.n_atoms + 1, 3), block_coordinates.dtype)
        dest = jnp.where(self.atom_mask, self.atom_indices, self.n_atoms)
        return padded.at[dest.reshape(-1)].set(block_coordinates.reshape(-1, 3))[: self.n_atoms]

    def sidechain_subtopology(self, moving_mask: np.ndarray) -> tuple[BlockTopology, np.ndarray, np.ndarray]:
        """Build a compacted sidechain-only BlockTopology for fast rotamer-pair scoring.

        Only moving atoms have ``atom_mask=True``; any fixed vertex needed as an H-bond
        donor/acceptor reference (e.g. CA/CB) is placed in a trailing slot with ``atom_mask=False``.
        Returns ``(topo_sc, gather_slots [R, B_sc], water_slots [R, P_sc])``.
        """
        am_h = np.asarray(self.atom_mask, bool)
        mov = np.asarray(moving_mask, bool) & am_h
        don_h, dv_h = np.asarray(self.donors, np.int32), np.asarray(self.donor_valid, bool)
        acc_h, av_h = np.asarray(self.acceptors, np.int32), np.asarray(self.acc_valid, bool)
        n_res, p_old, h_old, b_old = self.n_res, self.polar_size, self.heavy_size, self.block_size

        # Determine per-residue compacted slot lists: [mov_polar | mov_apolar | mov_H | fixed_hb_anchors]
        polar_lists: list[list[int]] = []
        apolar_lists: list[list[int]] = []
        h_lists: list[list[int]] = []
        anchor_lists: list[list[int]] = []
        dv_sc = np.zeros_like(dv_h)
        av_sc = np.zeros_like(av_h)

        for r in range(n_res):
            p_l = [s for s in range(p_old) if mov[r, s]]
            ap_l = [s for s in range(p_old, h_old) if mov[r, s]]
            h_l = [s for s in range(h_old, b_old) if mov[r, s]]
            mov_set = set(p_l) | set(ap_l) | set(h_l)
            anchors: set[int] = set()
            for di in np.flatnonzero(dv_h[r]):
                dh, dd = int(don_h[r, di, 0]), int(don_h[r, di, 1])
                if dh in mov_set or dd in mov_set:
                    dv_sc[r, di] = True
                    for v in (dh, dd):
                        if v not in mov_set:
                            anchors.add(v)
            for ai in np.flatnonzero(av_h[r]):
                aa, ab, ab0 = int(acc_h[r, ai, 0]), int(acc_h[r, ai, 1]), int(acc_h[r, ai, 2])
                if aa in mov_set or ab in mov_set or ab0 in mov_set:
                    av_sc[r, ai] = True
                    for v in (aa, ab, ab0):
                        if v not in mov_set:
                            anchors.add(v)
            polar_lists.append(p_l)
            apolar_lists.append(ap_l)
            h_lists.append(h_l)
            anchor_lists.append(sorted(anchors))

        p_sc = max(1, max((len(x) for x in polar_lists), default=0))
        h_sc = max(
            p_sc, max((len(p_l) + len(ap_l) for p_l, ap_l in zip(polar_lists, apolar_lists, strict=True)), default=0)
        )
        max_tail = max((len(h_l) + len(an_l) for h_l, an_l in zip(h_lists, anchor_lists, strict=True)), default=0)
        b_sc = _round_up(max(h_sc + max_tail, 1), 4)

        gather_slots = np.zeros((n_res, b_sc), np.int32)
        water_slots = np.zeros((n_res, p_sc), np.int32)
        am_sc = np.zeros((n_res, b_sc), bool)
        wv_old = np.asarray(self.water_valid, bool)
        wv_sc = np.zeros((n_res, p_sc, 4), bool)
        don_sc = np.zeros_like(don_h)
        acc_sc = np.zeros_like(acc_h)

        for r in range(n_res):
            inv_map: dict[int, int] = {}
            for new_s, old_s in enumerate(polar_lists[r]):
                gather_slots[r, new_s] = old_s
                water_slots[r, new_s] = old_s
                am_sc[r, new_s] = True
                wv_sc[r, new_s] = wv_old[r, old_s]
                inv_map[old_s] = new_s
            cur = len(polar_lists[r])
            for old_s in apolar_lists[r]:
                gather_slots[r, cur] = old_s
                am_sc[r, cur] = True
                inv_map[old_s] = cur
                cur += 1
            cur = max(cur, h_sc)
            for old_s in h_lists[r]:
                gather_slots[r, cur] = old_s
                am_sc[r, cur] = True
                inv_map[old_s] = cur
                cur += 1
            for old_s in anchor_lists[r]:
                gather_slots[r, cur] = old_s
                # Trailing anchor vertices keep atom_mask=False (H-bond geometry only!)
                inv_map[old_s] = cur
                cur += 1
            for di in np.flatnonzero(dv_sc[r]):
                don_sc[r, di] = (inv_map[int(don_h[r, di, 0])], inv_map[int(don_h[r, di, 1])], int(don_h[r, di, 2]))
            for ai in np.flatnonzero(av_sc[r]):
                acc_sc[r, ai] = (
                    inv_map[int(acc_h[r, ai, 0])],
                    inv_map[int(acc_h[r, ai, 1])],
                    inv_map[int(acc_h[r, ai, 2])],
                    int(acc_h[r, ai, 3]),
                )

        rr = np.arange(n_res)[:, None]
        at_sc = np.asarray(self.atom_types, np.int32)[rr, gather_slots]
        lj_sc = np.asarray(self.lj_radius, np.float32)[rr, gather_slots]
        ch_sc = np.asarray(self.charges, np.float32)[rr, gather_slots]
        ra_sc = np.asarray(self.region_a, bool)[rr, gather_slots]
        rb_sc = np.asarray(self.region_b, bool)[rr, gather_slots]
        ai_sc = np.asarray(self.atom_indices, np.int32)[rr, gather_slots]

        pid_h = np.asarray(self.pair_path_id, np.int32)
        bp_old = np.asarray(self.bonded_paths, np.int32)
        ep_old = np.asarray(self.bonded_elec_paths, np.int32)
        bp_sc = np.full((len(bp_old), b_sc, b_sc), 5, np.int32)
        ep_sc = np.full((len(ep_old), b_sc, b_sc), 5, np.int32)
        nz_r1, nz_r2 = np.nonzero(pid_h)
        for r1, r2 in zip(nz_r1.tolist(), nz_r2.tolist(), strict=True):
            k = int(pid_h[r1, r2])
            g1, g2 = gather_slots[r1], gather_slots[r2]
            bp_sc[k] = bp_old[k][np.ix_(g1, g2)]
            ep_sc[k] = ep_old[k][np.ix_(g1, g2)]

        topo_sc = eqx.tree_at(
            lambda s: (
                s.atom_indices,
                s.atom_mask,
                s.atom_types,
                s.lj_radius,
                s.charges,
                s.water_valid,
                s.region_a,
                s.region_b,
                s.donors,
                s.donor_valid,
                s.acceptors,
                s.acc_valid,
                s.bonded_paths,
                s.bonded_elec_paths,
            ),
            self,
            (
                jnp.asarray(ai_sc, jnp.int32),
                jnp.asarray(am_sc),
                jnp.asarray(at_sc, jnp.int32),
                jnp.asarray(lj_sc, jnp.float32),
                jnp.asarray(ch_sc, jnp.float32),
                jnp.asarray(wv_sc),
                jnp.asarray(ra_sc),
                jnp.asarray(rb_sc),
                jnp.asarray(don_sc, jnp.int32),
                jnp.asarray(dv_sc),
                jnp.asarray(acc_sc, jnp.int32),
                jnp.asarray(av_sc),
                jnp.asarray(bp_sc, jnp.int32),
                jnp.asarray(ep_sc, jnp.int32),
            ),
        )
        object.__setattr__(topo_sc, "block_size", b_sc)
        object.__setattr__(topo_sc, "heavy_size", h_sc)
        object.__setattr__(topo_sc, "polar_size", p_sc)
        return topo_sc, gather_slots, water_slots


def build_block_waters(topo: BlockTopology, block_xyz: Array, residue_ids: Array | None = None) -> Array:
    """Build virtual LKBall waters [..., polar_size, 4, 3] for polar heavy atoms only."""
    r = jnp.arange(topo.n_res, dtype=jnp.int32) if residue_ids is None else residue_ids
    a_max, p_max, dtype = topo.block_size, topo.polar_size, block_xyz.dtype

    def _one(xyz: Array, res: Array) -> Array:
        wd = topo.water_donors[res]
        d_pos, h_pos = xyz[wd[:, 0]], xyz[wd[:, 1]]
        diff = jnp.where(topo.water_donor_mask[res][:, None], h_pos - d_pos, jnp.asarray([1.0, 0.0, 0.0], dtype))
        donor_w = d_pos + topo.water_distance * diff / _norm(diff)[:, None]

        wa = topo.water_acceptors[res]
        a_mask = topo.water_acc_mask[res][:, None]
        a_pos = jnp.where(a_mask, xyz[wa[:, 0]], jnp.asarray([0.0, 0.0, 0.0], dtype))
        b_pos = jnp.where(a_mask, xyz[wa[:, 1]], jnp.asarray([1.0, 0.0, 0.0], dtype))
        b0_pos = jnp.where(a_mask, xyz[wa[:, 2]], jnp.asarray([1.0, 1.0, 0.0], dtype))
        b_eff = jnp.where(topo.water_acc_ring[res][:, None], 0.5 * (b_pos + b0_pos), b_pos)
        acc_w = build_coordinate(a_pos, b_eff, b0_pos, topo.water_acc_geom[res])

        waters = jnp.zeros((p_max + 1, 4, 3), dtype)
        waters = waters.at[wd[:, 2], wd[:, 3]].set(donor_w)
        return waters.at[wa[:, 3], wa[:, 4]].set(acc_w)[:p_max]

    flat_xyz = block_xyz.reshape(-1, a_max, 3)
    flat_r = jnp.broadcast_to(r, block_xyz.shape[:-2]).reshape(-1)
    return jax.vmap(_one)(flat_xyz, flat_r).reshape(*block_xyz.shape[:-2], p_max, 4, 3)


def _hbond_block_dir(
    topo: BlockTopology,
    xyz_d: Array,
    xyz_a: Array,
    rd: Array,
    ra: Array,
    hb_elig: Array,
    reg_a_d: Array,
    reg_b_d: Array,
    reg_a_a: Array,
    reg_b_a: Array,
    pair_valid: Array,
    *,
    compact: bool = True,
) -> Array:
    """Evaluate directed (rd donors -> ra acceptors) H-bonds for [P] block pairs."""
    dtype = xyz_d.dtype
    p_idx = jnp.arange(len(rd))[:, None]
    d_tab, a_tab = topo.donors[rd], topo.acceptors[ra]
    dh, dd, dt = d_tab[..., 0], d_tab[..., 1], d_tab[..., 2]
    aa, ab, ab0, at = a_tab[..., 0], a_tab[..., 1], a_tab[..., 2], a_tab[..., 3]

    h_pos, d_pos = xyz_d[p_idx, dh], xyz_d[p_idx, dd]
    a_pos, b_pos, b0_pos = xyz_a[p_idx, aa], xyz_a[p_idx, ab], xyz_a[p_idx, ab0]
    ra_h, rb_h = reg_a_d[p_idx, dh], reg_b_d[p_idx, dh]
    ra_a, rb_a = reg_a_a[p_idx, aa], reg_b_a[p_idx, aa]
    regions = (ra_h[:, :, None] & rb_a[:, None, :]) | (rb_h[:, :, None] & ra_a[:, None, :])

    ha_dist2 = jnp.sum((h_pos[:, :, None, :] - a_pos[:, None, :, :]) ** 2, axis=-1)
    active = (
        pair_valid[:, None, None]
        & topo.donor_valid[rd][:, :, None]
        & topo.acc_valid[ra][:, None, :]
        & hb_elig
        & regions
        & (ha_dist2 < topo.hbond_globals["max_ha_dis"] ** 2)
    )

    def _dense() -> Array:
        d_b = jnp.where(active[..., None], d_pos[:, :, None, :], jnp.asarray([3.0, 0.3, 0.2], dtype))
        h_b = jnp.where(active[..., None], h_pos[:, :, None, :], jnp.asarray([2.0, 0.2, 0.1], dtype))
        a_b = jnp.where(active[..., None], a_pos[:, None, :, :], jnp.asarray([0.0, 0.0, 0.0], dtype))
        b_b = jnp.where(active[..., None], b_pos[:, None, :, :], jnp.asarray([-1.0, 0.0, 0.0], dtype))
        b0_b = jnp.where(active[..., None], b0_pos[:, None, :, :], jnp.asarray([-1.0, 1.0, 0.0], dtype))
        dt_b, at_b = dt[:, :, None], at[:, None, :]
        pair_p = {name: val[dt_b, at_b] for name, val in topo.hbond_pair_params.items()}
        polys = {
            name: {field: val[dt_b, at_b] for field, val in poly.items()}
            for name, poly in topo.hbond_polynomials.items()
        }
        return jnp.sum(
            jnp.where(active, hbond_score(d_b, h_b, a_b, b_b, b0_b, pair_p, polys, topo.hbond_globals), 0.0), (-2, -1)
        )

    n_pairs = len(rd)
    total_slots = n_pairs * _MAX_DONORS * _MAX_ACCEPTORS
    hb_cap = max(32, min(total_slots, 1 << max(5, (max(1, n_pairs) - 1).bit_length())))
    if not compact or total_slots <= hb_cap * 2:
        return _dense()

    sel, fits = compact_indices(active.reshape(-1), hb_cap)

    def _sparse() -> Array:
        sel_ok = sel < total_slots
        safe_sel = jnp.minimum(sel, total_slots - 1)
        sp = safe_sel // (_MAX_DONORS * _MAX_ACCEPTORS)
        rem = safe_sel % (_MAX_DONORS * _MAX_ACCEPTORS)
        sd = rem // _MAX_ACCEPTORS
        sa = rem % _MAX_ACCEPTORS
        d_s = jnp.where(sel_ok[:, None], d_pos[sp, sd], jnp.asarray([3.0, 0.3, 0.2], dtype))
        h_s = jnp.where(sel_ok[:, None], h_pos[sp, sd], jnp.asarray([2.0, 0.2, 0.1], dtype))
        a_s = jnp.where(sel_ok[:, None], a_pos[sp, sa], jnp.asarray([0.0, 0.0, 0.0], dtype))
        b_s = jnp.where(sel_ok[:, None], b_pos[sp, sa], jnp.asarray([-1.0, 0.0, 0.0], dtype))
        b0_s = jnp.where(sel_ok[:, None], b0_pos[sp, sa], jnp.asarray([-1.0, 1.0, 0.0], dtype))
        dt_s, at_s = dt[sp, sd], at[sp, sa]
        pair_p = {name: val[dt_s, at_s] for name, val in topo.hbond_pair_params.items()}
        polys = {
            name: {field: val[dt_s, at_s] for field, val in poly.items()}
            for name, poly in topo.hbond_polynomials.items()
        }
        e_s = jnp.where(sel_ok, hbond_score(d_s, h_s, a_s, b_s, b0_s, pair_p, polys, topo.hbond_globals), 0.0)
        return jnp.zeros((n_pairs,), dtype).at[sp].add(e_s)

    return jax.lax.cond(fits, _sparse, _dense)


def _score_block_pairs_jax(
    topo: BlockTopology,
    xyz1: Array,
    xyz2: Array,
    r1: Array,
    r2: Array,
    pair_valid: Array,
    *,
    w1: Array | None = None,
    w2: Array | None = None,
    compact_hbond: bool = True,
) -> Array:
    """Pure-JAX pairwise energy kernel over [P] canonical (r1 <= r2) residue-block pairs."""
    a_max, h_max, p_max = topo.block_size, topo.heavy_size, topo.polar_size
    dtype = xyz1.dtype
    is_self = r1 == r2
    path_id = topo.pair_path_id[r1, r2]
    paths, elec_paths = topo.bonded_paths[path_id], topo.bonded_elec_paths[path_id]

    ra1, rb1 = topo.region_a[r1], topo.region_b[r1]
    ra2, rb2 = topo.region_a[r2], topo.region_b[r2]
    regions = (ra1[:, :, None] & rb2[:, None, :]) | (rb1[:, :, None] & ra2[:, None, :])
    triu = jnp.arange(a_max)[:, None] < jnp.arange(a_max)[None, :]
    base_mask = pair_valid[:, None, None] & topo.atom_mask[r1][:, :, None] & topo.atom_mask[r2][:, None, :] & regions
    base_mask = base_mask & jnp.where(is_self[:, None, None], triu[None], True)

    nb_active = base_mask & ((paths >= 4) | (elec_paths >= 4))
    delta = jnp.where(
        nb_active[..., None], xyz1[:, :, None, :] - xyz2[:, None, :, :], jnp.asarray([1.0, 0.0, 0.0], dtype)
    )
    dist = _norm(delta)

    t1, t2 = topo.atom_types[r1], topo.atom_types[r2]
    atr, rep = topo.radial.lj_score_by_type(dist, paths, t1[:, :, None], t2[:, None, :])
    coulomb = elec(dist, topo.charges[r1][:, :, None], topo.charges[r2][:, None, :], elec_paths, topo.elec_globals)

    dist_hh, paths_hh, base_hh = dist[:, :h_max, :h_max], paths[:, :h_max, :h_max], base_mask[:, :h_max, :h_max]
    t1_h, t2_h = t1[:, :h_max, None], t2[:, None, :h_max]
    iso_12 = topo.radial.directed_by_type(dist_hh, paths_hh, t1_h, t2_h)
    iso_21 = topo.radial.directed_by_type(dist_hh, paths_hh, t2_h, t1_h)

    nb_terms = jnp.stack(
        (
            jnp.sum(jnp.where(nb_active, atr, 0.0), axis=(-2, -1)),
            jnp.sum(jnp.where(nb_active, rep, 0.0), axis=(-2, -1)),
            jnp.sum(jnp.where(base_hh & (paths_hh >= 4), iso_12 + iso_21, 0.0), axis=(-2, -1)),
            jnp.sum(jnp.where(nb_active, coulomb, 0.0), axis=(-2, -1)),
        ),
        axis=-1,
    )
    hb_fwd = _hbond_block_dir(
        topo, xyz1, xyz2, r1, r2, topo.bonded_hb_fwd[path_id], ra1, rb1, ra2, rb2, pair_valid, compact=compact_hbond
    )
    hb_rev = _hbond_block_dir(
        topo,
        xyz2,
        xyz1,
        r2,
        r1,
        topo.bonded_hb_rev[path_id],
        ra2,
        rb2,
        ra1,
        rb1,
        pair_valid & ~is_self,
        compact=compact_hbond,
    )
    hb_term = (hb_fwd + hb_rev)[:, None]
    if not topo.has_beta2016:
        return jnp.concatenate((nb_terms, hb_term), axis=-1)

    assert w1 is not None
    assert w2 is not None
    wv1, wv2 = topo.water_valid[r1], topo.water_valid[r2]
    has_w1, has_w2 = jnp.any(wv1, axis=-1), jnp.any(wv2, axis=-1)
    lk_hh = base_hh & (paths_hh > 3) & (dist_hh < topo.radial.cutoff)

    iso_1 = jnp.where(lk_hh[:, :p_max, :] & has_w1[:, :, None], iso_12[:, :p_max, :], 0.0)
    frac_1 = _fraction(
        jnp.sum((w1[:, :, None, :, :] - xyz2[:, None, :h_max, None, :]) ** 2, axis=-1),
        wv1[:, :, None, :],
        jnp.maximum((1.4 + topo.lj_radius[r2][:, None, :h_max]) ** 2 - 3.709, 0.0)[..., None],
        3.709,
        (-1,),
    )
    iso_2 = jnp.where(lk_hh[:, :, :p_max] & has_w2[:, None, :], iso_21[:, :, :p_max], 0.0)
    frac_2 = _fraction(
        jnp.sum((w2[:, None, :, :, :] - xyz1[:, :h_max, None, None, :]) ** 2, axis=-1),
        wv2[:, None, :, :],
        jnp.maximum((1.4 + topo.lj_radius[r1][:, :h_max, None]) ** 2 - 3.709, 0.0)[..., None],
        3.709,
        (-1,),
    )
    act_pp = lk_hh[:, :p_max, :p_max] & has_w1[:, :, None] & has_w2[:, None, :]
    bridge = water_bridge(
        dist_hh[:, :p_max, :p_max],
        w1[:, :, None, :, :],
        w2[:, None, :, :, :],
        wv1[:, :, None, :],
        wv2[:, None, :, :],
        topo.water_distance,
    )
    iso_pp = iso_1[:, :, :p_max] + iso_2[:, :p_max, :]
    lk_terms = jnp.stack(
        (
            jnp.sum(iso_1, axis=(-2, -1)) + jnp.sum(iso_2, axis=(-2, -1)),
            jnp.sum(iso_1 * frac_1, axis=(-2, -1)) + jnp.sum(iso_2 * frac_2, axis=(-2, -1)),
            jnp.sum(jnp.where(act_pp, iso_pp * bridge, 0.0), axis=(-2, -1)),
            jnp.sum(jnp.where(act_pp, bridge, 0.0), axis=(-2, -1)),
        ),
        axis=-1,
    )
    return jnp.concatenate((nb_terms, hb_term, lk_terms), axis=-1)


def score_block_pairs(
    topo: BlockTopology,
    xyz1: Array,
    xyz2: Array,
    r1: Array,
    r2: Array,
    pair_valid: Array,
    *,
    w1: Array | None = None,
    w2: Array | None = None,
    compact_hbond: bool = True,
) -> Array:
    """Unified pairwise energy kernel dispatching to Pallas (CUDA), Metal (MLX), or pure JAX."""
    if xyz1.dtype == jnp.float32 and not jax.config.jax_enable_x64:
        if pallas_available(topo.platform):
            return pallas_score_block_pairs(topo, xyz1, xyz2, r1, r2, pair_valid, w1=w1, w2=w2)
        if topo.platform == "cpu" and metal_available():
            return metal_score_block_pairs(topo, xyz1, xyz2, r1, r2, pair_valid, w1=w1, w2=w2)
    return _score_block_pairs_jax(topo, xyz1, xyz2, r1, r2, pair_valid, w1=w1, w2=w2, compact_hbond=compact_hbond)


def block_neighbor_pairs(
    block_xyz: Array, atom_mask: Array, cutoff: Array | float, *, per_res: int = 12, capacity: int = 0
) -> tuple[Array, Array, Array, Array]:
    """Coarse O(n_res^2) residue bounding-sphere neighbor pruning."""
    n_res = block_xyz.shape[0]
    i, j = jnp.triu_indices(n_res)
    total = len(i)
    counts = jnp.maximum(jnp.sum(atom_mask, axis=1, keepdims=True), 1)
    xyz = jax.lax.stop_gradient(block_xyz)
    centers = jnp.sum(jnp.where(atom_mask[..., None], xyz, 0.0), axis=1) / counts
    diff = jnp.where(atom_mask[..., None], xyz - centers[:, None, :], 0.0)
    radii = jnp.sqrt(jnp.max(jnp.sum(diff * diff, axis=-1), axis=1))
    d2 = jnp.sum((centers[i] - centers[j]) ** 2, axis=-1)
    reach = radii[i] + radii[j] + cutoff + 1e-4
    active = (i == j) | (d2 < reach * reach)

    cap = min(total, capacity) if capacity > 0 else min(total, 1 << max(0, (per_res * n_res - 1).bit_length()))
    if total <= 32 or total <= cap:
        return i, j, active, jnp.asarray(True)
    selected, fits = compact_indices(active, cap)
    return i[jnp.minimum(selected, total - 1)], j[jnp.minimum(selected, total - 1)], selected < total, fits


def _all_block_pairs_chunked(topo: BlockTopology, block_xyz: Array, waters: Array | None, chunk: int = 64) -> Array:
    """Exact overflow fallback: chunked scan over all upper-triangular residue pairs."""
    i, j = jnp.triu_indices(topo.n_res)
    total = len(i)
    n_chunks = (total + chunk - 1) // chunk
    pad = n_chunks * chunk - total
    i_pad, j_pad = _pad0(i, pad), _pad0(j, pad)
    v_pad = jnp.arange(n_chunks * chunk) < total
    n_out = 9 if topo.has_beta2016 else 5

    out_dtype = jnp.result_type(block_xyz.dtype, 0.0)

    def step(c: Array, acc: Array) -> Array:
        start = c * chunk
        r1 = jax.lax.dynamic_slice(i_pad, (start,), (chunk,))
        r2 = jax.lax.dynamic_slice(j_pad, (start,), (chunk,))
        val = jax.lax.dynamic_slice(v_pad, (start,), (chunk,))
        w1 = None if waters is None else waters[r1]
        w2 = None if waters is None else waters[r2]
        return acc + jnp.sum(
            score_block_pairs(topo, block_xyz[r1], block_xyz[r2], r1, r2, val, w1=w1, w2=w2, compact_hbond=False),
            axis=0,
        ).astype(out_dtype)

    return jax.lax.fori_loop(0, n_chunks, step, jnp.zeros(n_out, out_dtype))


def score_blocks_whole(topo: BlockTopology, block_xyz: Array) -> Array:
    """Score all pairwise terms (nonbonded + hbond [+ lkball]) on [n_res, block_size, 3]."""
    waters = build_block_waters(topo, block_xyz) if topo.has_beta2016 else None
    cutoff = jnp.maximum(
        jnp.maximum(topo.radial.cutoff, topo.elec_globals["max_dis"]), topo.hbond_globals["max_ha_dis"]
    )
    r1, r2, valid, fits = block_neighbor_pairs(block_xyz, topo.atom_mask, cutoff, capacity=topo.pair_capacity)
    out_dtype = jnp.result_type(block_xyz.dtype, 0.0)

    def sparse() -> Array:
        w1 = None if waters is None else waters[r1]
        w2 = None if waters is None else waters[r2]
        return jnp.sum(
            score_block_pairs(topo, block_xyz[r1], block_xyz[r2], r1, r2, valid, w1=w1, w2=w2), axis=0
        ).astype(out_dtype)

    return jax.lax.cond(fits, sparse, lambda: _all_block_pairs_chunked(topo, block_xyz, waters))


class BlockScorer(eqx.Module):
    """Unified block-level scorer evaluating all 10 (subset) or 20 (beta2016) terms."""

    blocks: BlockTopology
    cartbonded: CartBonded
    statistical: StatisticalScore | None
    weights: Array

    @classmethod
    def from_system(
        cls,
        topology: ProteinTopology,
        scorer: ScoreFunction,
        bonds: set[tuple[int, int]] | None = None,
        *,
        block_size: int | None = None,
        heavy_size: int | None = None,
        polar_size: int | None = None,
        coordinates: np.ndarray | Array | None = None,
    ) -> BlockScorer:
        blocks = BlockTopology.from_prepared(
            topology,
            scorer,
            bonds,
            block_size=block_size,
            heavy_size=heavy_size,
            polar_size=polar_size,
            coordinates=coordinates,
        )
        return cls(
            blocks, scorer.cartbonded, scorer.statistical if isinstance(scorer, Beta2016) else None, scorer.weights
        )

    def interface(self, region_a: np.ndarray, region_b: np.ndarray) -> BlockScorer:
        return eqx.tree_at(
            lambda s: (s.blocks, s.cartbonded, s.statistical),
            self,
            (
                self.blocks.with_regions(region_a, region_b),
                self.cartbonded.interface(region_a, region_b),
                None if self.statistical is None else self.statistical.interface(region_a, region_b),
            ),
        )

    def values(self, coordinates: Array) -> Array:
        pair_terms = score_blocks_whole(self.blocks, self.blocks.gather(coordinates))
        cart = self.cartbonded.values(coordinates)
        if self.statistical is None:
            return jnp.concatenate((pair_terms, cart))
        return jnp.concatenate((pair_terms[:5], cart, pair_terms[5:], self.statistical.values(coordinates)))

    def __call__(self, coordinates: Array) -> Array:
        return jnp.dot(self.weights, self.values(coordinates))


def _pad_scorer(
    sc: BlockScorer, max_res: int, max_bonded: int, max_atoms: int, max_cart: tuple[int, ...], max_bb: int, max_dun: int
) -> BlockScorer:
    topo = sc.blocks
    pr, pk = max_res - topo.n_res, max_bonded - len(topo.bonded_paths)
    blk = eqx.tree_at(
        lambda s: (
            s.atom_indices,
            s.template_order,
            s.atom_mask,
            s.atom_types,
            s.lj_radius,
            s.charges,
            s.water_valid,
            s.region_a,
            s.region_b,
            s.donors,
            s.donor_valid,
            s.acceptors,
            s.acc_valid,
            s.water_donors,
            s.water_donor_mask,
            s.water_acceptors,
            s.water_acc_ring,
            s.water_acc_geom,
            s.water_acc_mask,
            s.pair_path_id,
            s.bonded_paths,
            s.bonded_elec_paths,
            s.bonded_hb_fwd,
            s.bonded_hb_rev,
        ),
        topo,
        (
            _pad0(topo.atom_indices, pr),
            _pad0(topo.template_order, pr),
            _pad0(topo.atom_mask, pr),
            _pad0(topo.atom_types, pr),
            _pad0(topo.lj_radius, pr),
            _pad0(topo.charges, pr),
            _pad0(topo.water_valid, pr),
            _pad0(topo.region_a, pr),
            _pad0(topo.region_b, pr),
            _pad0(topo.donors, pr),
            _pad0(topo.donor_valid, pr),
            _pad0(topo.acceptors, pr),
            _pad0(topo.acc_valid, pr),
            jnp.pad(topo.water_donors, ((0, pr), (0, 0), (0, 0)), constant_values=topo.polar_size),
            _pad0(topo.water_donor_mask, pr),
            jnp.pad(topo.water_acceptors, ((0, pr), (0, 0), (0, 0)), constant_values=topo.polar_size),
            _pad0(topo.water_acc_ring, pr),
            _pad0(topo.water_acc_geom, pr),
            _pad0(topo.water_acc_mask, pr),
            jnp.pad(topo.pair_path_id, ((0, pr), (0, pr))),
            _pad0(topo.bonded_paths, pk, 5),
            _pad0(topo.bonded_elec_paths, pk, 5),
            _pad0(topo.bonded_hb_fwd, pk, True),
            _pad0(topo.bonded_hb_rev, pk, True),
        ),
    )
    object.__setattr__(blk, "n_res", max_res)
    object.__setattr__(blk, "n_atoms", max_atoms)
    object.__setattr__(blk, "pair_capacity", 0)

    cart = eqx.tree_at(
        lambda s: (s.indices, s.parameters, s.active),
        sc.cartbonded,
        tuple(
            tuple(_pad0(arr, cap - len(arr)) for arr, cap in zip(group, max_cart, strict=True))
            for group in (sc.cartbonded.indices, sc.cartbonded.parameters, sc.cartbonded.active)
        ),
    )
    object.__setattr__(cart, "n_atoms", max_atoms)

    stat = sc.statistical
    if stat is not None:
        bb, dun = stat.backbone, stat.dunbrack
        p_bb, p_dun, p_ref = max_bb - len(bb.active), max_dun - len(dun.active), max_res - len(stat.reference_active)
        bb = eqx.tree_at(
            lambda s: (s.indices, s.valid_backbone, s.rama_ids, s.omega_ids, s.owners, s.active),
            bb,
            (
                _pad0(bb.indices, p_bb, -1),
                _pad0(bb.valid_backbone, p_bb),
                _pad0(bb.rama_ids, p_bb, -1),
                _pad0(bb.omega_ids, p_bb),
                _pad0(bb.owners, p_bb),
                _pad0(bb.active, p_bb),
            ),
        )
        object.__setattr__(bb, "n_atoms", max_atoms)
        dun = eqx.tree_at(
            lambda s: (s.indices, s.owners, s.metadata, s.active),
            dun,
            (
                _pad0(dun.indices, p_dun, -1),
                _pad0(dun.owners, p_dun),
                {k: _pad0(v, p_dun) for k, v in dun.metadata.items()},
                _pad0(dun.active, p_dun),
            ),
        )
        stat = eqx.tree_at(
            lambda s: (s.backbone, s.dunbrack, s.reference, s.reference_active, s.owners),
            stat,
            (bb, dun, _pad0(stat.reference, p_ref), _pad0(stat.reference_active, p_ref), _pad0(stat.owners, p_ref)),
        )
    return BlockScorer(blk, cart, stat, sc.weights)


class PoseStack(eqx.Module):
    """Batched multi-pose container supporting homogeneous or heterogeneous protein stacks."""

    scorers: BlockScorer
    coordinates: Array  # [B, max_atoms, 3]
    atom_mask: Array  # [B, max_atoms]
    n_poses: int = eqx.field(static=True)
    n_atoms_per_pose: tuple[int, ...] = eqx.field(static=True)
    homogeneous: bool = eqx.field(static=True)

    @classmethod
    def from_coordinates(cls, system: PreparedSystem, coordinates: Array) -> PoseStack:
        xyz = jnp.asarray(coordinates)
        if xyz.ndim != 3 or xyz.shape[1:] != system.coordinates.shape:
            raise ValueError(f"coordinates must have shape (B, {system.coordinates.shape[0]}, 3)")
        if system.topology is None or system.blocks is None:
            raise ValueError("PoseStack requires a system returned by prepare")
        b, n = xyz.shape[0], xyz.shape[1]
        return cls(system.blocks, xyz, jnp.ones((b, n), bool), b, (n,) * b, True)

    @classmethod
    def from_systems(cls, systems: Sequence[PreparedSystem]) -> PoseStack:
        if not systems:
            raise ValueError("PoseStack.from_systems requires at least one PreparedSystem")
        block_list, topo_list = [], []
        for s in systems:
            if s.topology is None or s.blocks is None:
                raise ValueError("all systems must be returned by prepare")
            topo_list.append(s.topology)
            block_list.append(s.blocks)
        is_beta = isinstance(systems[0].scorer, Beta2016)
        if any(isinstance(s.scorer, Beta2016) != is_beta for s in systems):
            raise ValueError("all systems in a PoseStack must use the same score_function")

        max_atoms = max(len(s.coordinates) for s in systems)
        max_res = max(len(s.residue_types) for s in systems)
        max_block = max(b.blocks.block_size for b in block_list)
        max_heavy = max(b.blocks.heavy_size for b in block_list)
        max_polar = max(b.blocks.polar_size for b in block_list)

        scorers = [
            BlockScorer.from_system(topo, s.scorer, block_size=max_block, heavy_size=max_heavy, polar_size=max_polar)
            for s, topo in zip(systems, topo_list, strict=True)
        ]
        max_bonded = max(len(sc.blocks.bonded_paths) for sc in scorers)
        max_cart = tuple(max(len(sc.cartbonded.indices[k]) for sc in scorers) for k in range(5))
        max_bb = max((len(sc.statistical.backbone.active) for sc in scorers if sc.statistical is not None), default=0)
        max_dun = max((len(sc.statistical.dunbrack.active) for sc in scorers if sc.statistical is not None), default=0)

        padded = [_pad_scorer(sc, max_res, max_bonded, max_atoms, max_cart, max_bb, max_dun) for sc in scorers]
        coords = [_pad0(s.coordinates, max_atoms - len(s.coordinates)) for s in systems]
        masks = [jnp.arange(max_atoms) < len(s.coordinates) for s in systems]
        stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *padded)
        return cls(
            stacked,
            jnp.stack(coords),
            jnp.stack(masks),
            len(systems),
            tuple(len(s.coordinates) for s in systems),
            False,
        )

    def values(self, coordinates: Array | None = None) -> Array:
        xyz = self.coordinates if coordinates is None else coordinates
        return (
            jax.vmap(self.scorers.values)(xyz)
            if self.homogeneous
            else jax.vmap(lambda s, x: s.values(x))(self.scorers, xyz)
        )

    def score(self, coordinates: Array | None = None) -> Array:
        xyz = self.coordinates if coordinates is None else coordinates
        return jax.vmap(self.scorers)(xyz) if self.homogeneous else jax.vmap(lambda s, x: s(x))(self.scorers, xyz)

    def value_and_grad(self, coordinates: Array | None = None) -> tuple[Array, Array]:
        xyz = self.coordinates if coordinates is None else coordinates
        if self.homogeneous:
            return jax.vmap(jax.value_and_grad(self.scorers))(xyz)
        return jax.vmap(lambda s, x: jax.value_and_grad(s)(x))(self.scorers, xyz)
