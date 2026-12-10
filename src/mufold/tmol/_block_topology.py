"""Block-level (residue-block) topology representation and slot-compaction helpers."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._radial_parameters import RadialParameters, global_radial_parameters
from .hbond import hbond_database
from .lkball import _WATER_ANGLES, _WATER_DISTANCE, _WATER_TORSIONS
from .nonbonded import database
from .scoring import Beta2016, ScoreFunction

if TYPE_CHECKING:
    from ._topology import ProteinTopology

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
