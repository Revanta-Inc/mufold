"""Block-level pairwise scoring, virtual-water construction, and neighbor pruning."""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ._block_topology import _MAX_ACCEPTORS, _MAX_DONORS, BlockTopology, _pad0
from ._metal import metal_available, metal_score_block_pairs
from ._neighbors import compact_indices
from ._triton import triton_available, triton_score_block_pairs
from .completion import build_coordinate
from .hbond import _norm, hbond_score
from .lkball import _fraction, water_bridge
from .potentials import elec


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
    """Unified pairwise energy kernel dispatching to Triton (CUDA), Metal (MLX), or pure JAX."""
    if xyz1.dtype == jnp.float32 and not jax.config.jax_enable_x64:
        blocks_mod = sys.modules.get("mufold.tmol.blocks")
        is_triton = getattr(blocks_mod, "triton_available", triton_available)
        is_metal = getattr(blocks_mod, "metal_available", metal_available)
        if is_triton(topo.platform):
            return triton_score_block_pairs(topo, xyz1, xyz2, r1, r2, pair_valid, w1=w1, w2=w2)
        if topo.platform == "cpu" and is_metal():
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
