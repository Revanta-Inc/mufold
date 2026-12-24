"""Chromatic block-parallel primal-dual Lagrangian Potts-Gibbs solver.

Key properties:
  - Empirical site-energy scale ``Delta_E`` calibration for exact scale invariance across arbitrary
    loss magnitudes and sequence lengths.
  - Batched ``G``-component global Matérn-5/2 + RFF energy evaluation supporting arbitrary numbers
    of Pareto channels plus optional scalar residual GP.
  - Soft primal-dual Lagrangian trust-ball penalty during sweeps, vectorized greedy-revert
    projection onto ``D(x, anchor) <= rho``, and hard-constrained zero-temperature polish.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .basis import matern52_and_deriv_d2

__all__ = [
    "GlobalTerms",
    "GraphLayout",
    "build_contact_graph_and_layout",
    "collapse_weights_to_potts",
    "solve_potts_batch",
]


class GraphLayout(NamedTuple):
    """Static-shape contact-graph coloring and symmetric adjacency."""

    neighbors: np.ndarray  # int32[L_pad, d_max]
    nb_weights: np.ndarray  # float32[L_pad, d_max]
    adj_idx: np.ndarray  # int32[L_pad, D_adj]
    adj_mask: np.ndarray  # bool[L_pad, D_adj]
    dir_to_adj_fwd: np.ndarray  # int32[L_pad, d_max]
    dir_to_adj_rev: np.ndarray  # int32[L_pad, d_max]
    color_sites: np.ndarray  # int32[C_max, M_c]
    color_mask: np.ndarray  # bool[C_max, M_c]


def build_contact_graph_and_layout(
    elite_contacts: np.ndarray | None,
    L: int,
    L_pad: int,
    free_mask: np.ndarray,  # bool[L_pad]
    *,
    d_max: int = 8,
    gamma_c_sq: float = 1.0,
    D_adj: int = 16,
    C_max: int = 16,
    include_bb_local4: bool = True,
) -> GraphLayout:
    """Build bounded-degree 3D+backbone contact graph, symmetric adjacency, and chromatic coloring."""
    free_idx = np.flatnonzero(free_mask[:L])
    neighbors = np.zeros((L_pad, d_max), dtype=np.int32)
    nb_weights = np.zeros((L_pad, d_max), dtype=np.float32)

    pos = np.arange(L)
    sep = np.abs(pos[:, None] - pos[None, :])
    score = np.where((sep >= 1) & (sep <= 4), 0.25 * (0.7 ** np.maximum(sep - 1, 0)), 0.0)
    if elite_contacts is not None:
        c = np.clip(0.5 * (elite_contacts[:L, :L] + elite_contacts[:L, :L].T), 0.0, 1.0).astype(np.float64)
        np.fill_diagonal(c, 0.0)
        score = score + float(gamma_c_sq) * c

    fixed_L = ~free_mask[:L]
    score[fixed_L, :] = 0.0
    score[:, fixed_L] = 0.0
    np.fill_diagonal(score, 0.0)

    for i in free_idx:
        row = score[i]
        nz = np.flatnonzero(row > 1e-8)
        if len(nz) == 0:
            continue
        top = nz[np.argsort(row[nz])[::-1][:d_max]]
        w = np.sqrt(np.maximum(row[top], 0.0))
        w = w / np.sqrt(np.sum(w * w) + 1e-12)
        neighbors[i, : len(top)] = top.astype(np.int32)
        nb_weights[i, : len(top)] = w.astype(np.float32)

    adj_sets: list[dict[int, float]] = [{} for _ in range(L_pad)]
    for i_raw in free_idx:
        i = int(i_raw)
        for k in range(d_max):
            if nb_weights[i, k] > 0.0:
                j, w_ij = int(neighbors[i, k]), float(nb_weights[i, k])
                adj_sets[i][j] = max(adj_sets[i].get(j, 0.0), w_ij)
                adj_sets[j][i] = max(adj_sets[j].get(i, 0.0), w_ij)
        if include_bb_local4:
            for d in range(1, 5):
                for j in (i - d, i + d):
                    if 0 <= j < L and free_mask[j]:
                        w_bb = 0.05 * (0.7 ** (d - 1))
                        adj_sets[i][j] = max(adj_sets[i].get(j, 0.0), w_bb)
                        adj_sets[j][i] = max(adj_sets[j].get(i, 0.0), w_bb)

    directed_pairs = {
        (min(int(i), int(neighbors[i, k])), max(int(i), int(neighbors[i, k])))
        for i in free_idx
        for k in range(d_max)
        if nb_weights[i, k] > 0.0
    }
    for i in range(L):
        if len(adj_sets[i]) > D_adj:
            items = sorted(
                adj_sets[i].items(),
                key=lambda kv: (1 if (min(i, kv[0]), max(i, kv[0])) in directed_pairs else 0, kv[1]),
                reverse=True,
            )
            adj_sets[i] = dict(items[:D_adj])
            for dropped, _ in items[D_adj:]:
                adj_sets[dropped].pop(i, None)

    adj_idx = np.zeros((L_pad, D_adj), dtype=np.int32)
    adj_mask = np.zeros((L_pad, D_adj), dtype=bool)
    slot_lookup: list[dict[int, int]] = [{} for _ in range(L_pad)]
    for i in range(L):
        for m, j in enumerate(sorted(adj_sets[i], key=lambda nb: adj_sets[i][nb], reverse=True)[:D_adj]):
            adj_idx[i, m], adj_mask[i, m], slot_lookup[i][j] = j, True, m

    dir_to_adj_fwd = np.zeros((L_pad, d_max), dtype=np.int32)
    dir_to_adj_rev = np.zeros((L_pad, d_max), dtype=np.int32)
    for i in free_idx:
        for k in range(d_max):
            if nb_weights[i, k] > 0.0:
                j = int(neighbors[i, k])
                if j in slot_lookup[i] and int(i) in slot_lookup[j]:
                    dir_to_adj_fwd[i, k] = slot_lookup[i][j]
                    dir_to_adj_rev[i, k] = slot_lookup[j][int(i)]
                else:
                    nb_weights[i, k] = 0.0

    # Fixed static M_c bucket so rebuilding the contact graph never triggers XLA recompiles.
    M_c = max(16, (L_pad + 3) // 4)
    node_color = np.full(L_pad, -1, dtype=np.int32)
    buckets: list[list[int]] = [[] for _ in range(C_max)]
    for i in sorted(free_idx.tolist(), key=lambda u: len(adj_sets[u]), reverse=True):
        used = {int(node_color[j]) for j in adj_sets[i] if node_color[j] >= 0}
        avail = [c for c in range(C_max) if len(buckets[c]) < M_c] or list(range(C_max))
        free_colors = [c for c in avail if c not in used]
        chosen = (
            free_colors[0]
            if free_colors
            else min(avail, key=lambda c: (sum(1 for j in adj_sets[i] if node_color[j] == c), len(buckets[c])))
        )
        node_color[i] = chosen
        buckets[chosen].append(int(i))

    color_sites = np.zeros((C_max, M_c), dtype=np.int32)
    color_mask = np.zeros((C_max, M_c), dtype=bool)
    for c in range(C_max):
        for idx_c, site in enumerate(buckets[c][:M_c]):
            color_sites[c, idx_c], color_mask[c, idx_c] = site, True

    return GraphLayout(
        neighbors, nb_weights, adj_idx, adj_mask, dir_to_adj_fwd, dir_to_adj_rev, color_sites, color_mask
    )


@functools.partial(jax.jit, static_argnames=("r1", "d_max", "re", "D_adj"))
def collapse_weights_to_potts(
    w_batch: jax.Array,  # [B_s, L_pad, p]
    col_scales: jax.Array,  # [p]
    phi1: jax.Array,  # [20, r1]
    phie: jax.Array,  # [20, re]
    neighbors: jax.Array,  # int32[L_pad, d_max]
    nb_weights: jax.Array,  # float32[L_pad, d_max]
    dir_to_adj_fwd: jax.Array,  # int32[L_pad, d_max]
    dir_to_adj_rev: jax.Array,  # int32[L_pad, d_max]
    site_mask: jax.Array,  # bool[L_pad]
    energy_scale: jax.Array,
    *,
    r1: int,
    d_max: int,
    re: int,
    D_adj: int,
) -> tuple[jax.Array, jax.Array]:
    """Collapse primal weights ``w[B_s, L_pad, p]`` into symmetric Potts tensors ``(H, J_adj)``."""
    B_s, L_pad, _ = w_batch.shape
    dtype = w_batch.dtype
    s1, s_ctx, s2 = col_scales[0], col_scales[r1], col_scales[r1 + d_max * re]
    sf = energy_scale * site_mask.astype(dtype)

    H = jnp.einsum("blr,ar->bla", w_batch[:, :, :r1] * (s1 * sf[None, :, None]), phi1)

    n_ctx = d_max * re
    w_ctx = w_batch[:, :, r1 : r1 + n_ctx].reshape(B_s, L_pad, d_max, re)
    w_ctx = w_ctx * (s_ctx * sf[None, :, None, None] * nb_weights[None, :, :, None])
    H = H.at[:, neighbors, :].add(jnp.einsum("blkr,ar->blka", w_ctx, phie))

    w_pair = w_batch[:, :, r1 + n_ctx :].reshape(B_s, L_pad, d_max, re, re)
    w_pair = w_pair * (s2 * sf[None, :, None, None, None] * nb_weights[None, :, :, None, None])
    J_dir = jnp.einsum("blkaq,cq->blkac", jnp.einsum("ap,blkpq->blkaq", phie, w_pair), phie)

    J_adj = jnp.zeros((B_s, L_pad, D_adj, 20, 20), dtype=dtype)
    idx_i = jnp.broadcast_to(jnp.arange(L_pad, dtype=jnp.int32)[:, None], (L_pad, d_max))
    J_adj = J_adj.at[:, idx_i, dir_to_adj_fwd, :, :].add(J_dir)
    J_adj = J_adj.at[:, neighbors, dir_to_adj_rev, :, :].add(jnp.swapaxes(J_dir, -2, -1))
    return H, J_adj


class GlobalTerms(NamedTuple):
    """Batched stack of ``G`` Matérn-5/2 + RFF global GP terms evaluated incrementally inside Potts-Gibbs."""

    d2_table: jax.Array  # [L_pad, 20, T_max]
    alpha_g: jax.Array  # [G, T_max]
    inv_ell2: jax.Array  # [G]
    rff_w_aa: jax.Array  # [G, L_pad, 20, F]
    rff_b: jax.Array  # [G, F]
    rff_coef: jax.Array  # [G, F]


def _eval_global_energy_exact(
    x: jax.Array, g: GlobalTerms, valid_mask: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    idx_L = jnp.arange(x.shape[0], dtype=jnp.int32)
    vm = valid_mask.astype(g.d2_table.dtype)
    D2_vec = jnp.sum(g.d2_table[idx_L, x, :], axis=0) * vm
    k_mat, _ = matern52_and_deriv_d2(D2_vec[None, :] * g.inv_ell2[:, None])
    rff_phase = jnp.sum(g.rff_w_aa[:, idx_L, x, :], axis=1) + g.rff_b
    return jnp.sum(g.alpha_g * k_mat * vm[None, :]) + jnp.sum(g.rff_coef * jnp.cos(rff_phase)), D2_vec, rff_phase


def _eval_full_energy_exact(
    x: jax.Array,
    H: jax.Array,
    J_adj: jax.Array,
    adj_idx: jax.Array,
    adj_mask: jax.Array,
    g: GlobalTerms,
    valid_mask: jax.Array,
) -> jax.Array:
    idx_L = jnp.arange(x.shape[0], dtype=jnp.int32)
    idx_D = jnp.arange(adj_idx.shape[1], dtype=jnp.int32)[None, :]
    e_1 = jnp.sum(H[idx_L, x])
    e_2 = 0.5 * jnp.sum(J_adj[idx_L[:, None], idx_D, x[:, None], x[adj_idx]] * adj_mask.astype(H.dtype))
    e_g, _, _ = _eval_global_energy_exact(x, g, valid_mask)
    return e_1 + e_2 + e_g


def _linearized_global_delta(
    sites: jax.Array, x_cur: jax.Array, D2_vec: jax.Array, rff_phase: jax.Array, g: GlobalTerms, valid_mask: jax.Array
) -> jax.Array:
    vm = valid_mask.astype(g.d2_table.dtype)
    x_s, m_ar = x_cur[sites], jnp.arange(sites.shape[0], dtype=jnp.int32)
    _, dk_dd2 = matern52_and_deriv_d2(D2_vec[None, :] * g.inv_ell2[:, None])
    slope_d2 = jnp.sum(g.alpha_g * dk_dd2 * g.inv_ell2[:, None], axis=0) * vm
    d2_s = g.d2_table[sites]
    dE = jnp.einsum("mat,t->ma", d2_s - d2_s[m_ar, x_s, :][:, None, :], slope_d2)
    w_s = g.rff_w_aa[:, sites, :, :]
    return dE + jnp.einsum("gmaf,gf->ma", w_s - w_s[:, m_ar, x_s, :][:, :, None, :], -g.rff_coef * jnp.sin(rff_phase))


def _apply_site_updates(
    x: jax.Array,
    sites: jax.Array,
    a_new: jax.Array,
    x_old: jax.Array,
    changed: jax.Array,
    D2_v: jax.Array,
    rff_p: jax.Array,
    cur_dist: jax.Array,
    d_anc: jax.Array,
    g: GlobalTerms,
    valid_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    ch_f = changed.astype(D2_v.dtype)
    vm = valid_mask.astype(D2_v.dtype)
    d2_step = g.d2_table[sites, a_new] - g.d2_table[sites, x_old]
    rff_step = g.rff_w_aa[:, sites, a_new, :] - g.rff_w_aa[:, sites, x_old, :]
    safe_sites = jnp.where(changed, sites, x.shape[0])
    return (
        x.at[safe_sites].set(a_new),
        jnp.maximum(D2_v + jnp.sum(d2_step * ch_f[:, None], 0), 0.0) * vm,
        rff_p + jnp.sum(rff_step * ch_f[None, :, None], axis=1),
        jnp.maximum(cur_dist + jnp.sum((d_anc[sites, a_new] - d_anc[sites, x_old]) * ch_f), 0.0),
    )


def _solve_single_chain(
    anchor_seq: jax.Array,
    H: jax.Array,
    J_adj: jax.Array,
    H_rep: jax.Array,
    g: GlobalTerms,
    adj_idx: jax.Array,
    adj_mask: jax.Array,
    color_sites: jax.Array,
    color_mask: jax.Array,
    dist_aa: jax.Array,
    site_weights: jax.Array,
    free_mask: jax.Array,
    allowed_mask: jax.Array,
    valid_mask: jax.Array,
    trust_radius: jax.Array,
    key: jax.Array,
    *,
    n_sweeps: int = 5,
) -> tuple[jax.Array, jax.Array]:
    """Single chain of scale-invariant primal-dual chromatic Gibbs + trust-ball projection + polish."""
    L_pad, D_adj, dtype = anchor_seq.shape[0], adj_idx.shape[1], H.dtype
    idx_L, idx_D = jnp.arange(L_pad, dtype=jnp.int32), jnp.arange(D_adj, dtype=jnp.int32)
    inf_val = jnp.asarray(jnp.inf, dtype=dtype)
    d_anc = site_weights[:, None] * dist_aa[:, anchor_seq].T
    use_ball, rho = trust_radius > 0.0, jnp.maximum(trust_radius, 1e-6)

    # 1) Empirical site-energy scale Delta_E at anchor.
    _, D2_0, rff_0 = _eval_global_energy_exact(anchor_seq, g, valid_mask)
    j_loc_0 = jnp.sum(
        J_adj[idx_L[:, None], idx_D[None, :], :, anchor_seq[adj_idx]] * adj_mask[:, :, None].astype(dtype), axis=1
    )
    h_loc_0 = H + j_loc_0 + _linearized_global_delta(idx_L, anchor_seq, D2_0, rff_0, g, valid_mask)
    n_allow = jnp.maximum(jnp.sum(allowed_mask.astype(dtype)), 1.0)
    mean_a = jnp.sum(jnp.where(allowed_mask[None, :], h_loc_0, 0.0), axis=-1, keepdims=True) / n_allow
    var_a = jnp.sum(jnp.where(allowed_mask[None, :], (h_loc_0 - mean_a) ** 2, 0.0), axis=-1) / n_allow
    std_sorted = jnp.sort(jnp.where(free_mask, jnp.sqrt(jnp.maximum(var_a, 0.0)), jnp.inf))
    raw_de = std_sorted[jnp.maximum(jnp.sum(free_mask.astype(jnp.int32)), 1) // 2]
    Delta_E = jnp.where(jnp.isfinite(raw_de) & (raw_de > 1e-15), jnp.maximum(raw_de, 1e-12), jnp.asarray(1.0, dtype))
    H_eff = H + Delta_E * H_rep
    gain_tol = 1e-6 * Delta_E

    # 2) Bisection for initial Lagrangian multiplier lam_0.
    def bisect_body(_: jax.Array, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo, hi = carry
        mid = 0.5 * (lo + hi)
        a_star = jnp.argmin(jnp.where(allowed_mask[None, :], h_loc_0 + Delta_E * H_rep + mid * d_anc, inf_val), axis=-1)
        d_star = jnp.sum(jnp.where(free_mask, d_anc[idx_L, a_star], 0.0))
        return jnp.where(d_star > rho, mid, lo), jnp.where(d_star > rho, hi, mid)

    lo0, hi0 = jax.lax.fori_loop(0, 8, bisect_body, (jnp.asarray(0.0, dtype), 12.0 * Delta_E))
    lam_0 = jnp.where(use_ball, 0.5 * (lo0 + hi0), 0.0)

    # 3) Chromatic block-parallel primal-dual Gibbs sweeps.
    temps = (
        jnp.concatenate([Delta_E * jnp.geomspace(1.5, 0.05, n_sweeps - 1).astype(dtype), jnp.zeros((1,), dtype=dtype)])
        if n_sweeps > 1
        else jnp.zeros((1,), dtype=dtype)
    )

    def color_update(carry: tuple, c_idx: jax.Array) -> tuple[tuple, None]:
        x, D2_v, rff_p, cur_dist, lam, temp, k_rng = carry
        sites = color_sites[c_idx]
        cmask = color_mask[c_idx] & free_mask[sites]
        M_c = sites.shape[0]
        k_rng, k_sub = jax.random.split(k_rng)

        m_ar = jnp.arange(M_c, dtype=jnp.int32)[:, None]
        j_field = jnp.sum(
            J_adj[sites][m_ar, idx_D[None, :], :, x[adj_idx[sites]]] * adj_mask[sites][:, :, None].astype(dtype), axis=1
        )
        dE_glob = _linearized_global_delta(sites, x, D2_v, rff_p, g, valid_mask)
        E_cand = jnp.where(allowed_mask[None, :], H_eff[sites] + j_field + dE_glob + lam * d_anc[sites], inf_val)

        gumbel = -jnp.log(-jnp.log(jnp.clip(jax.random.uniform(k_sub, (M_c, 20)), 1e-7, 1.0 - 1e-7)))
        logits = jnp.where(
            allowed_mask[None, :],
            -(E_cand - jnp.min(E_cand, axis=-1, keepdims=True)) / jnp.maximum(temp, 1e-12 * Delta_E),
            -inf_val,
        )
        a_new = jnp.where(temp > 0.0, jnp.argmax(logits + gumbel, axis=-1), jnp.argmin(E_cand, axis=-1)).astype(
            jnp.int32
        )
        x_old_s = x[sites]
        a_fin = jnp.where(cmask, a_new, x_old_s)
        x, D2_v, rff_p, cur_dist = _apply_site_updates(
            x, sites, a_fin, x_old_s, cmask & (a_fin != x_old_s), D2_v, rff_p, cur_dist, d_anc, g, valid_mask
        )
        return (x, D2_v, rff_p, cur_dist, lam, temp, k_rng), None

    C_max = color_sites.shape[0]

    def sweep_body(carry: tuple, sw_idx: jax.Array) -> tuple[tuple, None]:
        x, D2_v, rff_p, cur_dist, lam, k_rng = carry
        k_rng, k_perm = jax.random.split(k_rng)
        (x, D2_v, rff_p, cur_dist, lam, _, k_rng), _ = jax.lax.scan(
            color_update, (x, D2_v, rff_p, cur_dist, lam, temps[sw_idx], k_rng), jax.random.permutation(k_perm, C_max)
        )
        lam_next = jnp.where(use_ball, jnp.maximum(0.0, lam + 0.5 * Delta_E * (cur_dist - rho) / rho), 0.0)
        return (x, D2_v, rff_p, cur_dist, lam_next, k_rng), None

    (x, *_), _ = jax.lax.scan(
        sweep_body,
        (anchor_seq, D2_0, rff_0, jnp.asarray(0.0, dtype), lam_0, key),
        jnp.arange(n_sweeps, dtype=jnp.int32),
    )
    cur_dist = jnp.sum(jnp.where(free_mask, d_anc[idx_L, x], 0.0))
    _, D2_v, rff_p = _eval_global_energy_exact(x, g, valid_mask)

    # 4) Exact hard trust-ball projection (greedy revert by energy-cost / freed-distance ratio).
    def proj_body(st: tuple) -> tuple:
        x_p, D2_p, rff_pp, dist_p, step = st
        mutated = free_mask & (x_p != anchor_seq)
        j_all = jnp.sum(J_adj[idx_L[:, None], idx_D[None, :], :, x_p[adj_idx]] * adj_mask[:, :, None].astype(dtype), 1)
        h_all = H_eff + j_all + _linearized_global_delta(idx_L, x_p, D2_p, rff_pp, g, valid_mask)
        ratio = jnp.where(
            mutated, (h_all[idx_L, anchor_seq] - h_all[idx_L, x_p]) / jnp.maximum(d_anc[idx_L, x_p], 1e-6), jnp.inf
        )
        i_rev = jnp.argmin(ratio)
        old_a, new_a, do_rev = x_p[i_rev], anchor_seq[i_rev], mutated[i_rev]
        rf, vm = do_rev.astype(dtype), valid_mask.astype(dtype)
        return (
            jnp.where(do_rev, x_p.at[i_rev].set(new_a), x_p),
            jnp.maximum(D2_p + rf * (g.d2_table[i_rev, new_a] - g.d2_table[i_rev, old_a]), 0.0) * vm,
            rff_pp + rf * (g.rff_w_aa[:, i_rev, new_a, :] - g.rff_w_aa[:, i_rev, old_a, :]),
            jnp.maximum(dist_p - rf * d_anc[i_rev, old_a], 0.0),
            step + 1,
        )

    x, D2_v, rff_p, cur_dist, _ = jax.lax.while_loop(
        lambda st: use_ball & (st[3] > rho + 1e-5) & (st[4] < L_pad),
        proj_body,
        (x, D2_v, rff_p, cur_dist, jnp.asarray(0, jnp.int32)),
    )

    # 5) Final hard-constrained zero-temperature polish consuming residual slack.
    def hard_color_polish(carry: tuple, c_idx: jax.Array) -> tuple[tuple, None]:
        x_p, D2_p, rff_pp, dist_p = carry
        sites = color_sites[c_idx]
        cmask = color_mask[c_idx] & free_mask[sites]
        M_c = sites.shape[0]
        m_ar = jnp.arange(M_c, dtype=jnp.int32)[:, None]

        j_field = jnp.sum(
            J_adj[sites][m_ar, idx_D[None, :], :, x_p[adj_idx[sites]]] * adj_mask[sites][:, :, None].astype(dtype),
            axis=1,
        )
        E_cand = jnp.where(
            allowed_mask[None, :],
            H_eff[sites] + j_field + _linearized_global_delta(sites, x_p, D2_p, rff_pp, g, valid_mask),
            inf_val,
        )
        x_old_s = x_p[sites]
        e_old = E_cand[m_ar[:, 0], x_old_s]
        rem = jnp.maximum(rho - dist_p, 0.0)
        dd_all = d_anc[sites] - d_anc[sites, x_old_s][:, None]
        E_feas = jnp.where((~use_ball) | (dd_all <= rem + 1e-6), E_cand, inf_val)
        a_prop = jnp.argmin(E_feas, axis=-1).astype(jnp.int32)
        dd_prop = d_anc[sites, a_prop] - d_anc[sites, x_old_s]
        gain = e_old - E_feas[m_ar[:, 0], a_prop]

        good = cmask & jnp.isfinite(gain) & (gain > gain_tol) & (a_prop != x_old_s)
        acc_free = good & ((~use_ball) | (dd_prop <= 0.0))
        rem_eff = rem + jnp.sum(jnp.where(acc_free, -dd_prop, 0.0))
        pos_mask = good & use_ball & (dd_prop > 0.0)
        ord_p = jnp.argsort(-jnp.where(pos_mask, gain / jnp.maximum(dd_prop, 1e-6), -1.0))
        csum = jnp.cumsum(jnp.where(pos_mask[ord_p], dd_prop[ord_p], 0.0))
        acc_pos = jnp.zeros((M_c,), dtype=jnp.bool_).at[ord_p].set(pos_mask[ord_p] & (csum <= rem_eff + 1e-6))

        accept = acc_free | acc_pos
        a_fin = jnp.where(accept, a_prop, x_old_s)
        return _apply_site_updates(x_p, sites, a_fin, x_old_s, accept, D2_p, rff_pp, dist_p, d_anc, g, valid_mask), None

    (x, *_), _ = jax.lax.scan(hard_color_polish, (x, D2_v, rff_p, cur_dist), jnp.arange(C_max, dtype=jnp.int32))
    return x, _eval_full_energy_exact(x, H_eff, J_adj, adj_idx, adj_mask, g, valid_mask)


@functools.partial(jax.jit, static_argnames=("n_restarts", "n_sweeps", "all_restarts"))
def solve_potts_batch(
    anchor_seqs: jax.Array,  # int32[B_w, L_pad]
    H_batch: jax.Array,  # [B_w, L_pad, 20]
    J_adj_batch: jax.Array,  # [B_w, L_pad, D_adj, 20, 20]
    H_rep_batch: jax.Array,  # [B_w, L_pad, 20]
    d2_table: jax.Array,  # [L_pad, 20, T_max]
    alpha_g_batch: jax.Array,  # [B_w, G, T_max]
    inv_ell2: jax.Array,  # [G]
    rff_W_aa_batch: jax.Array,  # [B_w, G, L_pad, 20, F]
    rff_b_batch: jax.Array,  # [B_w, G, F]
    rff_coef_batch: jax.Array,  # [B_w, G, F]
    adj_idx: jax.Array,
    adj_mask: jax.Array,
    color_sites: jax.Array,
    color_mask: jax.Array,
    dist_aa: jax.Array,
    site_weights: jax.Array,
    free_mask: jax.Array,
    allowed_mask: jax.Array,
    valid_mask: jax.Array,
    trust_radii: jax.Array,  # [B_w]
    key: jax.Array,
    *,
    n_restarts: int = 4,
    n_sweeps: int = 5,
    all_restarts: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Solve ``B_w`` slots x ``n_restarts`` chains in parallel.

    Returns the lowest-energy sequence per slot, or every chain ``[B_w, n_restarts, L_pad]`` with ``all_restarts``.
    """
    B_w = anchor_seqs.shape[0]
    keys = jax.random.split(key, B_w * n_restarts).reshape(B_w, n_restarts, *key.shape)

    def solve_one_slot(
        anc: jax.Array,
        H: jax.Array,
        J: jax.Array,
        Hr: jax.Array,
        ag: jax.Array,
        rw: jax.Array,
        rb: jax.Array,
        rc: jax.Array,
        rho: jax.Array,
        slot_keys: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        g_terms = GlobalTerms(d2_table=d2_table, alpha_g=ag, inv_ell2=inv_ell2, rff_w_aa=rw, rff_b=rb, rff_coef=rc)
        xs, es = jax.vmap(
            lambda k: _solve_single_chain(
                anc,
                H,
                J,
                Hr,
                g_terms,
                adj_idx,
                adj_mask,
                color_sites,
                color_mask,
                dist_aa,
                site_weights,
                free_mask,
                allowed_mask,
                valid_mask,
                rho,
                k,
                n_sweeps=n_sweeps,
            )
        )(slot_keys)
        if all_restarts:
            return xs, es
        best_r = jnp.argmin(es)
        return xs[best_r], es[best_r]

    return jax.vmap(solve_one_slot)(
        anchor_seqs,
        H_batch,
        J_adj_batch,
        H_rep_batch,
        alpha_g_batch,
        rff_W_aa_batch,
        rff_b_batch,
        rff_coef_batch,
        trust_radii,
        keys,
    )
