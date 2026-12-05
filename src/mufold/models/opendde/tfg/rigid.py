from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from mufold.models.opendde.tfg.clash import (
    HARD,
    SOFT,
    W_REFINE,
    W_SEARCH,
    cdist_distance,
    clash_terms,
    nearest_fixed_distance,
    rodrigues,
)
from mufold.models.opendde.tfg.potentials import vdw_radii

TARGET = 4.5  # epitope: energy pulls each counted residue within TARGET
GATE = 5.0  # epitope: a residue is reached within GATE

# Contact coarse-search grid: 25 normals x 12 turns x 5 radii = 1,500 candidates.
_CONTACT_RADII = (5.5, 7.5, 10.0, 15.0, 20.0)
_CONTACT_TURNS = tuple(i * math.pi / 6.0 for i in range(12))
_CONTACT_NORMALS = 25
_CONTACT_CANDIDATES = _CONTACT_NORMALS * len(_CONTACT_TURNS) * len(_CONTACT_RADII)

# Epitope coarse-search grid: (1 + 12 + 24) or 24 axes x 24 spins x 5 standoffs = 4,440 or 2,880.
NORMAL_RADIUS = 12.0
TILT_DEGREES = 15.0
TILT_AZIMUTHS = 12
FIBONACCI_AXES = 24
SPINS = 24
STANDOFFS = (2.0, 4.0, 6.0, 9.0, 12.0)
TIP_FRACTION = 0.1
PATCH_FRACTION = 0.10
PATCH_MINIMUM = 100

__all__ = [
    "GATE",
    "HARD",
    "SOFT",
    "TARGET",
    "GroupMinTerm",
    "PairTerm",
    "RigidConfig",
    "RigidPlan",
    "approach_axes",
    "contact_groups",
    "epitope_active",
    "epitope_groups",
    "group_contact_terms",
    "group_min_distance",
    "intervention_schedule",
    "reached_count",
    "refine",
    "refine_epitope",
    "refine_rigid_contact",
    "rigid_mode",
    "search",
    "search_epitope",
    "search_rigid_contact",
    "x0_step_active",
]


@dataclass(frozen=True, slots=True)
class RigidConfig:
    contact: str = "auto"  # "auto" | "on" | "off" | "control"
    late_pass: bool = True
    late_start: int = 190
    late_every: int = 2
    early_pass: bool = True
    early_start: int = 100
    early_every: int = 3
    early_last: int = 189

    def __post_init__(self) -> None:
        if self.contact not in ("auto", "on", "off", "control"):
            raise ValueError(f"rigid.contact must be one of auto/on/off/control, got {self.contact!r}")
        if self.late_every < 1 or self.early_every < 1:
            raise ValueError("rigid.late_every and rigid.early_every must be >= 1")


# ======================================================================================
# Contact & epitope energy terms
# ======================================================================================
class PairTerm:
    """Contact mode: ``P`` atom pairs ``(ma[i], fb[i])`` with distance windows ``[lower_i, upper_i]``."""

    def __init__(
        self,
        fixed: Float[Array, "s n 3"],
        ma: Int[Array, " p"],
        fb: Int[Array, " p"],
        lower: Float[Array, " p"],
        upper: Float[Array, " p"],
        *,
        tol: float = 1e-6,
    ) -> None:
        self.fixed = jnp.asarray(fixed, jnp.float32)
        self.ma = jnp.asarray(ma, jnp.int32)
        self.fb = jnp.asarray(fb, jnp.int32)
        self.lower = jnp.asarray(lower, jnp.float32)
        self.upper = jnp.asarray(upper, jnp.float32)
        self.tol = float(tol)
        self.D = int(self.ma.size)

    def _anchor(self, x: Array) -> Array:
        anchor = self.fixed[:, self.fb]
        return anchor if x.ndim == 3 else anchor[:, None]

    def _pair(self, x: Array) -> tuple[Array, Array, Array]:
        pair_vec = x[..., self.ma, :] - self._anchor(x)
        pair_d = jnp.maximum(jnp.linalg.norm(pair_vec, axis=-1), 1e-6)
        violation = jnp.maximum(pair_d - self.upper, 0.0) - jnp.maximum(self.lower - pair_d, 0.0)
        return pair_vec, pair_d, violation

    def energy(self, x: Array) -> tuple[Array, Array]:
        _, pair_d, violation = self._pair(x)
        return jnp.sum(violation * violation, axis=-1), pair_d

    def energy_grad(self, x: Array) -> tuple[Array, Array, Array]:
        pair_vec, pair_d, violation = self._pair(x)
        contact_grad = jnp.where(
            (pair_d > 1e-6)[..., None],
            violation[..., None] * pair_vec / pair_d[..., None],
            0.0,
        )
        grad = jnp.zeros_like(x).at[:, self.ma].add(contact_grad)
        return jnp.sum(violation * violation, axis=-1), grad, pair_d

    def satisfied(self, pair_d: Array) -> Bool[Array, " s"]:
        return jnp.all((pair_d >= self.lower - self.tol) & (pair_d <= self.upper + self.tol), axis=-1)

    def search_exact(self, x: Array) -> Array:
        d = jnp.linalg.norm(x[..., self.ma, :] - self._anchor(x), axis=-1)
        err = jnp.maximum(d - self.upper, 0.0) + jnp.maximum(self.lower - d, 0.0)
        return 0.5 * jnp.sum(err * err, axis=-1)


@jax.jit
def _group_min_distance_jit(
    a: Float[Array, "q m 3"],
    b: Float[Array, "s n 3"],
    inst_of_pose: Int[Array, " q"],
    grp: Int[Array, "ng ngm"],
    para: Int[Array, " p"],
) -> tuple[Float[Array, "q ng"], Int[Array, "q ng"], Int[Array, "q ng"]]:
    ng, ngm = grp.shape[0], grp.shape[1]
    p_len = para.shape[0]
    valid = grp >= 0
    grp_safe = jnp.maximum(grp, 0)
    block_p = 128
    rem = p_len % block_p
    pad = (block_p - rem) % block_p
    para_pad = jnp.pad(para, (0, pad), mode="edge") if pad else para
    p_mask = (jnp.arange(p_len + pad) < p_len).reshape(-1, block_p)
    para_blks = para_pad.reshape(-1, block_p)
    p_offs = jnp.arange(p_len + pad, dtype=jnp.int32).reshape(-1, block_p)

    def one_pose(aq: Array, s: Array) -> tuple[Array, Array, Array]:
        gp = b[s][grp_safe]  # [ng, ngm, 3]
        slot_offs = jnp.arange(ngm, dtype=jnp.int32)[None, :, None] * p_len  # [1, ngm, 1]

        def step(
            carry: tuple[Array, Array],
            blk: tuple[Array, Array, Array],
        ) -> tuple[tuple[Array, Array], None]:
            best_d, best_idx = carry
            p_idx, pm, po = blk  # [BP]
            pa = aq[p_idx]  # [BP, 3]
            d = cdist_distance(gp[:, :, None, :], pa[None, None, :, :])  # [ng, ngm, BP]
            ok = valid[:, :, None] & pm[None, None, :]
            d = jnp.where(ok, d, jnp.inf)
            blk_min = jnp.min(d, axis=(1, 2))  # [ng]
            flat_idx = slot_offs + po[None, None, :]
            cand_idx = jnp.min(jnp.where(d == blk_min[:, None, None], flat_idx, jnp.int32(2**31 - 1)), axis=(1, 2))
            take = blk_min < best_d
            eq = blk_min == best_d
            best_idx = jnp.where(take, cand_idx, jnp.where(eq, jnp.minimum(best_idx, cand_idx), best_idx))
            best_d = jnp.where(take, blk_min, best_d)
            return (best_d, best_idx), None

        init = (jnp.full((ng,), jnp.inf, jnp.float32), jnp.zeros((ng,), jnp.int32))
        (dmin, arg), _ = jax.lax.scan(step, init, (para_blks, p_mask, p_offs))
        return dmin, arg // p_len, arg % p_len

    return jax.vmap(one_pose)(a, inst_of_pose)


def group_min_distance(
    a: Float[Array, "q m 3"],
    b: Float[Array, "s n 3"],
    inst_of_pose: Int[Array, " q"],
    grp: Int[Array, "ng ngm"],
    para: Int[Array, " p"],
) -> tuple[Float[Array, "q ng"], Int[Array, "q ng"], Int[Array, "q ng"]]:
    return _group_min_distance_jit(
        jnp.asarray(a, jnp.float32),
        jnp.asarray(b, jnp.float32),
        jnp.asarray(inst_of_pose, jnp.int32),
        jnp.asarray(grp, jnp.int32),
        jnp.asarray(para, jnp.int32),
    )


def group_contact_terms(d: Float[Array, "... ng"], k: int) -> tuple[Array, Array, Array]:
    order = jnp.argsort(d, axis=-1, stable=True)[..., :k]
    ordered = jnp.take_along_axis(d, order, axis=-1)
    violation = jnp.maximum(ordered - TARGET, 0.0)
    return 0.5 * jnp.sum(violation * violation, axis=-1), violation, order


def reached_count(d: Float[Array, "... ng"]) -> Int[Array, "..."]:
    """Number of epitope groups within ``GATE`` Å of the paratope."""
    return jnp.sum(d <= GATE, axis=-1)


class GroupMinTerm:
    def __init__(
        self,
        fixed: Float[Array, "s n 3"],
        grp: Int[Array, "ng ngm"],
        para: Int[Array, " p"],
        k: int,
    ) -> None:
        self.fixed = jnp.asarray(fixed, jnp.float32)
        self.grp = jnp.asarray(grp, jnp.int32)
        self.para = jnp.asarray(para, jnp.int32)
        self.k = int(k)
        self.D = self.k

    def distances(self, x: Array) -> tuple[Array, Array, Array]:
        k_poses = 1 if x.ndim == 3 else x.shape[1]
        s, m = x.shape[0], x.shape[-2]
        inst = jnp.repeat(jnp.arange(s, dtype=jnp.int32), k_poses)
        d, a_slot, p_slot = group_min_distance(x.reshape(s * k_poses, m, 3), self.fixed, inst, self.grp, self.para)
        if x.ndim == 3:
            return d, a_slot, p_slot
        ng = self.grp.shape[0]
        return d.reshape(s, k_poses, ng), a_slot.reshape(s, k_poses, ng), p_slot.reshape(s, k_poses, ng)

    def energy(self, x: Array) -> tuple[Array, Array]:
        d, _, _ = self.distances(x)
        _, violation, _ = group_contact_terms(d, self.k)
        return jnp.sum(violation * violation, axis=-1), d

    def energy_grad(self, x: Array) -> tuple[Array, Array, Array]:
        s = x.shape[0]
        d, a_slot, p_slot = self.distances(x)
        _, violation, top = group_contact_terms(d, self.k)
        rows = jnp.arange(s, dtype=jnp.int32)[:, None]
        a_sel = jnp.take_along_axis(a_slot, top, axis=-1)
        p_sel = jnp.take_along_axis(p_slot, top, axis=-1)
        fa_idx = jnp.maximum(self.grp, 0)[top, a_sel]  # [S, k]
        fa = self.fixed[rows, fa_idx]  # [S, k, 3]
        mp = self.para[p_sel]  # [S, k]
        vec = x[rows, mp] - fa
        dist = jnp.maximum(jnp.linalg.norm(vec, axis=-1), 1e-6)
        contrib = violation[..., None] * vec / dist[..., None]
        grad = jnp.zeros_like(x).at[rows, mp].add(contrib)
        return jnp.sum(violation * violation, axis=-1), grad, d

    def satisfied(self, d: Array) -> Bool[Array, " s"]:
        return reached_count(d) >= self.k

    def search_exact(self, x: Array) -> Array:
        d, _, _ = self.distances(x)
        return group_contact_terms(d, self.k)[0]


# ======================================================================================
# Rigid-body refinement and coarse search
# ======================================================================================
@functools.partial(jax.jit, static_argnames=("d_norm", "n_backtrack"))
def _propose_backtrack(
    moving: Float[Array, "s m 3"],
    grad: Float[Array, "s m 3"],
    *,
    d_norm: int,
    n_backtrack: int,
) -> Float[Array, "s k m 3"]:
    s, m, _ = moving.shape
    eye = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (s, 3, 3))
    scales = jnp.asarray([0.5**b for b in range(n_backtrack)], dtype=jnp.float32)
    center = jnp.mean(moving, axis=1, keepdims=True)
    centered = moving - center
    translation = -0.2 * jnp.sum(grad, axis=1) / float(d_norm)
    t_norm = jnp.maximum(jnp.linalg.norm(translation, axis=-1, keepdims=True), 0.5)
    translation = translation * (0.5 / t_norm)
    torque = jnp.sum(jnp.cross(centered, grad), axis=1)
    inertia = jnp.sum(centered * centered, axis=(1, 2))[:, None, None] * eye - jnp.einsum(
        "smi,smj->sij", centered, centered
    )
    rotation = (-0.15 * m / float(d_norm)) * jnp.linalg.solve(inertia + 1e-3 * eye, torque[..., None])[..., 0]
    r_norm = jnp.maximum(jnp.linalg.norm(rotation, axis=-1, keepdims=True), 0.03)
    rotation = rotation * (0.03 / r_norm)
    matrix = rodrigues(rotation[:, None] * scales[None, :, None])  # [S, K, 3, 3]
    rotated = jnp.einsum("smc,skdc->skmd", centered, matrix)
    return rotated + center[:, None] + translation[:, None, None] * scales[None, :, None, None]


def refine(
    x0: Float[Array, "s m 3"],
    ra: Float[Array, " m"],
    b: Float[Array, "s n 3"],
    rb: Float[Array, " n"],
    term: PairTerm | GroupMinTerm,
    *,
    iterations: int = 40,
    n_backtrack: int = 10,
) -> tuple[Float[Array, "s m 3"], Int[Array, " s"], dict[str, Any]]:
    """Rigid gradient descent with 10-step backtracking and severe-clash rejection."""
    out_dtype = x0.dtype
    moving = jnp.asarray(x0, jnp.float32)
    fixed = jnp.asarray(b, jnp.float32)
    ra32 = jnp.asarray(ra, jnp.float32)
    rb32 = jnp.asarray(rb, jnp.float32)
    s, m, _ = moving.shape
    samples = jnp.arange(s, dtype=jnp.int32)
    inst_k = jnp.repeat(samples, n_backtrack)

    def evaluate(x: Array) -> tuple[Array, Array]:
        vsum, aux = term.energy(x[:, None])
        ce, _, _, _ = clash_terms(x, ra32, fixed, rb32, samples, with_grad=False)
        return 0.5 * (vsum[:, 0] + W_REFINE * ce), aux[:, 0]

    first_energy, aux_first = evaluate(moving)
    accepted = jnp.zeros((s,), dtype=jnp.int32)
    if bool(jnp.all(term.satisfied(aux_first))):
        return (
            moving.astype(out_dtype),
            accepted,
            {
                "first_energy": first_energy,
                "final_energy": first_energy,
                "aux_first": aux_first,
                "aux_final": aux_first,
                "early_out": True,
            },
        )

    for _ in range(iterations):
        vsum, grad_t, aux = term.energy_grad(moving)
        ce, depth, _, grad_c = clash_terms(moving, ra32, fixed, rb32, samples, with_grad=True)
        assert grad_c is not None
        grad = grad_c + grad_t
        energy = 0.5 * (vsum + W_REFINE * ce)
        satisfied = term.satisfied(aux)
        proposal = _propose_backtrack(moving, grad, d_norm=term.D, n_backtrack=n_backtrack)
        vsum_k, _ = term.energy(proposal)
        ce_k, depth_k, new_k, _ = clash_terms(
            proposal.reshape(s * n_backtrack, m, 3),
            ra32,
            fixed,
            rb32,
            inst_k,
            x_old=moving,
            with_grad=False,
        )
        assert new_k is not None
        ce_k = ce_k.reshape(s, n_backtrack)
        depth_k = depth_k.reshape(s, n_backtrack)
        new_k = new_k.reshape(s, n_backtrack)
        new_energy = 0.5 * (vsum_k + W_REFINE * ce_k)
        accept_k = (
            (~satisfied)[:, None] & ~new_k & (depth_k <= depth[:, None] + 1e-6) & (new_energy < energy[:, None] - 1e-7)
        )
        found = jnp.any(accept_k, axis=1)
        if not bool(jnp.any(found)):
            break
        first = jnp.argmax(accept_k.astype(jnp.int8), axis=1)
        chosen = proposal[samples, first]
        moving = jnp.where(found[:, None, None], chosen, moving)
        accepted = accepted + found.astype(jnp.int32)

    _, _, new_final, _ = clash_terms(moving, ra32, fixed, rb32, samples, x_old=jnp.asarray(x0, jnp.float32))
    assert new_final is not None
    if bool(jnp.any(new_final)):
        raise RuntimeError("rigid refinement introduced a severe interchain clash")
    final_energy, aux_final = evaluate(moving)
    return (
        moving.astype(out_dtype),
        accepted,
        {
            "first_energy": first_energy,
            "final_energy": final_energy,
            "aux_first": aux_first,
            "aux_final": aux_final,
            "early_out": False,
        },
    )


def search(
    a: Float[Array, "s m 3"],
    ra: Float[Array, " m"],
    b: Float[Array, "s n 3"],
    rb: Float[Array, " n"],
    term: PairTerm | GroupMinTerm,
    place: Callable[[int], Float[Array, "s m 3"]],
    n_candidates: int,
    satisfied: Bool[Array, " s"],
    *,
    batch: int = 16,
) -> dict[str, Any]:
    """Deterministic coarse pose search matching ``rigid_core._search_torch``."""
    a32 = jnp.asarray(a, jnp.float32)
    b32 = jnp.asarray(b, jnp.float32)
    ra32 = jnp.asarray(ra, jnp.float32)
    rb32 = jnp.asarray(rb, jnp.float32)
    s = a32.shape[0]
    samples = jnp.arange(s, dtype=jnp.int32)
    ce0, depth0, _, _ = clash_terms(a32, ra32, b32, rb32, samples, with_grad=False)
    entry_e = term.search_exact(a32) + W_SEARCH * ce0
    entry_sev = depth0 > 0.0
    best_e = jnp.where(entry_sev, jnp.inf, entry_e)
    best = jnp.full((s,), -1, dtype=jnp.int32)
    open_ = ~jnp.asarray(satisfied, bool)
    evaluated = np.zeros(s, dtype=np.int64)
    feasible = np.zeros(s, dtype=np.int64)

    if bool(jnp.any(open_)):
        for start in range(0, n_candidates, batch):
            stop = min(start + batch, n_candidates)
            x_batch = jnp.stack([jnp.asarray(place(p), jnp.float32) for p in range(start, stop)], axis=1)
            contact = term.search_exact(x_batch)  # [S, Bc]
            live = np.asarray(open_[:, None] & (contact < best_e[:, None]))
            energy = np.full(contact.shape, np.inf, dtype=np.float32)
            if live.any():
                s_idx, c_idx = np.nonzero(live)
                ce_l, depth_l, _, _ = clash_terms(
                    x_batch[s_idx, c_idx],
                    ra32,
                    b32,
                    rb32,
                    jnp.asarray(s_idx, jnp.int32),
                    with_grad=False,
                )
                ce_np = np.asarray(ce_l, np.float32)
                ok = np.asarray(depth_l) <= 0.0
                contact_np = np.asarray(contact, np.float32)
                energy[s_idx[ok], c_idx[ok]] = contact_np[s_idx[ok], c_idx[ok]] + W_SEARCH * ce_np[ok]
                evaluated += live.sum(axis=1)
                np.add.at(feasible, s_idx, ok.astype(np.int64))
            energy_j = jnp.asarray(energy)
            arg = jnp.argmin(energy_j, axis=1)
            low = energy_j[samples, arg]
            take = low < best_e
            best = jnp.where(take, jnp.int32(start) + arg.astype(jnp.int32), best)
            best_e = jnp.where(take, low, best_e)

    return {
        "best": best,
        "best_energy": best_e,
        "entry_energy": entry_e,
        "entry_severe": entry_sev,
        "stats": {"evaluated": evaluated.tolist(), "feasible": feasible.tolist()},
    }


# ======================================================================================
# Contact mode (rigid_contact)
# ======================================================================================
def contact_groups(
    coords: Float[Array, "s n_atom 3"],
    feats: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.asarray(feats["user_distance_restraint_index"], dtype=np.int64)
    mask = feats.get("user_rigid_movable_atom")
    if mask is not None and np.asarray(mask).size != 0:
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 1 or mask_arr.size != coords.shape[-2]:
            raise ValueError(
                f"user_rigid_movable_atom must be a 1-D mask over {coords.shape[-2]} atoms, got shape {mask_arr.shape}"
            )
        mask_b = mask_arr.astype(bool)
        if not mask_b.any() or mask_b.all():
            raise ValueError("movable_chains must name some but not all atoms.")
        moving_ids = np.flatnonzero(mask_b)
        fixed_ids = np.flatnonzero(~mask_b)
        left_moves = mask_b[idx[0]]
        right_moves = mask_b[idx[1]]
        if np.any(left_moves == right_moves):
            raise ValueError("Every contact must join one atom of the moving group to one fixed atom.")
        mov_atoms = np.where(left_moves, idx[0], idx[1])
        fix_atoms = np.where(left_moves, idx[1], idx[0])
        return fixed_ids, moving_ids, fix_atoms, mov_atoms

    atom_chain = np.asarray(feats["asym_id"])[np.asarray(feats["atom_to_token_idx"])]
    left = np.unique(atom_chain[idx[0]])
    right = np.unique(atom_chain[idx[1]])
    if left.size != 1 or right.size != 1 or left[0] == right[0]:
        raise ValueError("Rigid contact requires contacts between two distinct chains.")
    if np.unique(atom_chain).size != 2:
        raise ValueError("Rigid contact without movable_chains supports exactly two chains.")
    fixed_ids = np.flatnonzero(atom_chain == left[0])
    moving_ids = np.flatnonzero(atom_chain == right[0])
    return fixed_ids, moving_ids, idx[0], idx[1]


def intervention_schedule(num_steps: int, start: int = 190, every: int = 2) -> tuple[list[int], list[int]]:
    last = num_steps - 1
    start = min(start, last)
    coarse = sorted({start, last})
    refine_steps = sorted({i for i in range(start, num_steps) if i % every == 0} | {last})
    return coarse, refine_steps


def _heavy_radii(feats: Mapping[str, Any], label: str) -> Array:
    element = jnp.argmax(jnp.asarray(feats["ref_element"]), axis=-1)
    if bool(jnp.any(element == 0)):
        raise ValueError(f"{label} expects heavy-atom input; hydrogen or unknown element found.")
    return vdw_radii()[element]


def _contact_setup(coords: Array, feats: Mapping[str, Any]) -> dict[str, Any]:
    fixed_ids, moving_ids, fix_atoms, mov_atoms = contact_groups(coords, feats)
    n_atom = coords.shape[-2]
    fixed_lookup = np.full(n_atom, -1, dtype=np.int32)
    fixed_lookup[fixed_ids] = np.arange(len(fixed_ids), dtype=np.int32)
    moving_lookup = np.full(n_atom, -1, dtype=np.int32)
    moving_lookup[moving_ids] = np.arange(len(moving_ids), dtype=np.int32)
    radii = _heavy_radii(feats, "Rigid contact")
    fixed_j = jnp.asarray(coords[:, fixed_ids], jnp.float32)
    moving_j = jnp.asarray(coords[:, moving_ids], jnp.float32)
    term = PairTerm(
        fixed_j,
        jnp.asarray(moving_lookup[mov_atoms]),
        jnp.asarray(fixed_lookup[fix_atoms]),
        jnp.asarray(feats["user_distance_restraint_lower_bound"], jnp.float32),
        jnp.asarray(feats["user_distance_restraint_upper_bound"], jnp.float32),
    )
    return {
        "fixed_ids": fixed_ids,
        "moving_ids": moving_ids,
        "fix_atoms": fix_atoms,
        "mov_atoms": mov_atoms,
        "fixed": fixed_j,
        "moving": moving_j,
        "ra": radii[moving_ids],
        "rb": radii[fixed_ids],
        "term": term,
    }


def refine_rigid_contact(
    coords: Float[Array, "s n_atom 3"],
    feats: Mapping[str, Any],
    *,
    iterations: int = 40,
) -> Float[Array, "s n_atom 3"]:
    if coords.ndim != 3:
        raise ValueError("Rigid contact requires [sample, atom, xyz].")
    if np.asarray(feats["user_distance_restraint_index"]).size == 0:
        return coords
    setup = _contact_setup(coords, feats)
    new, _, _ = refine(
        setup["moving"],
        setup["ra"],
        setup["fixed"],
        setup["rb"],
        setup["term"],
        iterations=iterations,
    )
    return coords.at[:, setup["moving_ids"]].set(new.astype(coords.dtype))


def _contact_candidates(coords: Array, setup: dict[str, Any]) -> Callable[[int], Array]:
    s = coords.shape[0]
    fixed, moving = setup["fixed"], setup["moving"]
    source = jnp.asarray(coords[:, setup["mov_atoms"]], jnp.float32)
    target = jnp.asarray(coords[:, setup["fix_atoms"]], jnp.float32)
    sc = jnp.mean(source, axis=1, keepdims=True)
    tc = jnp.mean(target, axis=1, keepdims=True)
    cov = jnp.einsum("spi,spj->sij", source - sc, target - tc)
    u, _, vh = jnp.linalg.svd(cov)
    det = jnp.linalg.det(jnp.matmul(u, vh))
    diag = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (s, 3, 3)).at[:, 2, 2].set(det)
    fit = jnp.matmul(jnp.matmul(u, diag), vh)
    fitted = jnp.einsum("smi,sij->smj", moving - sc, fit)
    outward = jnp.squeeze(tc - jnp.mean(fixed, axis=1, keepdims=True), axis=1)
    outward = outward / jnp.maximum(jnp.linalg.norm(outward, axis=-1, keepdims=True), 1e-6)
    normals_list = [outward]
    for i in range(_CONTACT_NORMALS - 1):
        z = 1.0 - 2.0 * (i + 0.5) / (_CONTACT_NORMALS - 1)
        phi = i * math.pi * (3.0 - math.sqrt(5.0))
        rad = math.sqrt(1.0 - z * z)
        vec = jnp.asarray([rad * math.cos(phi), rad * math.sin(phi), z], dtype=jnp.float32)
        normals_list.append(jnp.broadcast_to(vec, (s, 3)))
    normals = jnp.stack(normals_list, axis=1)  # [S, 25, 3]
    radii = jnp.asarray(_CONTACT_RADII, dtype=jnp.float32)
    turns = jnp.asarray(_CONTACT_TURNS, dtype=jnp.float32)

    def place(p: int) -> Array:
        n_idx, k_idx, r_idx = p // 60, (p // 5) % 12, p % 5
        normal = normals[:, n_idx]
        rot = rodrigues(normal * turns[k_idx])
        return jnp.einsum("smc,sdc->smd", fitted, rot) + (tc + radii[r_idx] * normal[:, None])

    return place


def search_rigid_contact(
    coords: Float[Array, "s n_atom 3"],
    feats: Mapping[str, Any],
) -> Float[Array, "s n_atom 3"]:
    """Deterministic 1,500-pose coarse search around the supplied contact pairs."""
    setup = _contact_setup(coords, feats)
    term: PairTerm = setup["term"]
    entry_d = jnp.linalg.norm(
        jnp.asarray(coords[:, setup["mov_atoms"]], jnp.float32)
        - jnp.asarray(coords[:, setup["fix_atoms"]], jnp.float32),
        axis=-1,
    )
    satisfied = term.satisfied(entry_d)
    if bool(jnp.all(satisfied)):
        return coords
    place = _contact_candidates(coords, setup)
    out = search(
        setup["moving"],
        setup["ra"],
        setup["fixed"],
        setup["rb"],
        term,
        place,
        _CONTACT_CANDIDATES,
        satisfied,
    )
    best = out["best"]
    chosen = setup["moving"]
    best_np = np.asarray(best)
    for p in sorted({int(x) for x in best_np if x >= 0}):
        chosen = jnp.where((best == p)[:, None, None], place(p), chosen)
    return coords.at[:, setup["moving_ids"]].set(chosen.astype(coords.dtype))


# ======================================================================================
# Epitope mode (epitope_guidance)
# ======================================================================================
def epitope_active(feats: Mapping[str, Any]) -> bool:
    """True when ``feats`` carries an epitope guidance request."""
    return feats.get("user_epitope_atom_index") is not None


def _guard_epitope_coords(coords: Array) -> None:
    if coords.dtype != jnp.float32:
        raise ValueError(f"epitope guidance requires float32 coordinates, got {coords.dtype}")
    if not bool(jnp.all(jnp.isfinite(coords))):
        raise ValueError("non-finite coordinates reached epitope guidance")


def epitope_groups(
    coords: Float[Array, "s n_atom 3"],
    feats: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Atom-index bookkeeping shared by epitope search and refinement."""
    mask = feats.get("user_rigid_movable_atom")
    if mask is None or np.asarray(mask).ndim != 1 or np.asarray(mask).size != coords.shape[-2]:
        raise ValueError(f"epitope guidance needs user_rigid_movable_atom over all {coords.shape[-2]} atoms.")
    mask_b = np.asarray(mask, dtype=bool)
    if not mask_b.any() or mask_b.all():
        raise ValueError("movable_chains must name some but not all atoms.")
    moving_ids = np.flatnonzero(mask_b)
    fixed_ids = np.flatnonzero(~mask_b)
    n_atom = coords.shape[-2]
    fixed_lookup = np.full(n_atom, -1, dtype=np.int64)
    fixed_lookup[fixed_ids] = np.arange(len(fixed_ids), dtype=np.int64)
    moving_lookup = np.full(n_atom, -1, dtype=np.int64)
    moving_lookup[moving_ids] = np.arange(len(moving_ids), dtype=np.int64)
    epi = np.asarray(feats["user_epitope_atom_index"], dtype=np.int64)
    valid = epi >= 0
    epi_local = np.where(valid, fixed_lookup[np.maximum(epi, 0)], -1)
    if np.any(epi_local[valid] < 0):
        raise ValueError("an epitope atom lies in the movable group.")
    para_ids = np.flatnonzero(np.asarray(feats["user_epitope_paratope_atom"], dtype=bool))
    para_local = moving_lookup[para_ids]
    if para_local.size == 0 or np.any(para_local < 0):
        raise ValueError("the paratope must be a non-empty subset of the movable group.")
    k = int(np.asarray(feats["user_epitope_k"]).reshape(-1)[0])
    if not 1 <= k <= epi.shape[0]:
        raise ValueError(f"K={k} is outside 1..{epi.shape[0]}.")
    return fixed_ids, moving_ids, epi_local, valid, para_local, k


def _helper_axis_np(v: np.ndarray) -> np.ndarray:
    x = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=v.dtype), v.shape)
    y = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=v.dtype), v.shape)
    return np.where((np.abs(v[:, 0]) > 0.9)[:, None], y, x)


def _rotation_about_np(axis: np.ndarray, angle: float | np.ndarray) -> np.ndarray:
    """Double-precision Rodrigues rotation matrices ``[S, 3, 3]`` cast back to float32."""
    axis64 = axis.astype(np.float64)
    axis64 = axis64 / np.maximum(np.linalg.norm(axis64, axis=-1, keepdims=True), 1e-12)
    s = axis64.shape[0]
    ang = np.broadcast_to(np.asarray(angle, dtype=np.float64), (s,))
    skew = np.zeros((s, 3, 3), dtype=np.float64)
    skew[:, 0, 1], skew[:, 0, 2] = -axis64[:, 2], axis64[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = axis64[:, 2], -axis64[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = -axis64[:, 1], axis64[:, 0]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (s, 3, 3))
    rot = eye + np.sin(ang)[:, None, None] * skew + (1.0 - np.cos(ang))[:, None, None] * (skew @ skew)
    return rot.astype(np.float32)


def _rotation_aligning_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Double-precision rotation matrices ``[S, 3, 3]`` taking unit ``a`` to unit ``b``."""
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    a64 = a64 / np.maximum(np.linalg.norm(a64, axis=-1, keepdims=True), 1e-12)
    b64 = b64 / np.maximum(np.linalg.norm(b64, axis=-1, keepdims=True), 1e-12)
    v = np.cross(a64, b64)
    s_ = np.linalg.norm(v, axis=-1)
    c = np.sum(a64 * b64, axis=-1)
    theta = np.arctan2(s_, c)
    helper = _helper_axis_np(a64)
    perp = np.cross(a64, helper)
    perp = perp / np.maximum(np.linalg.norm(perp, axis=-1, keepdims=True), 1e-12)
    degenerate = s_ < 1e-9
    axis = np.where(degenerate[:, None], perp, v / np.maximum(s_, 1e-300)[:, None])
    theta = np.where(degenerate, np.where(c < 0.0, math.pi, 0.0), theta)
    return _rotation_about_np(axis, theta)


def approach_axes(
    fixed: Float[Array, "s n 3"],
    fixed_chain: np.ndarray,
    epi_local: np.ndarray,
    valid: np.ndarray,
    centroid: Float[Array, "s 3"],
) -> tuple[list[np.ndarray], str]:
    """Unit approach directions ``[A]`` of ``[S, 3]`` pointing away from the antigen at the epitope."""
    fixed_np = np.asarray(fixed, dtype=np.float32)
    centroid_np = np.asarray(centroid, dtype=np.float32)
    s = fixed_np.shape[0]
    axes: list[np.ndarray] = []
    chains = np.unique(fixed_chain[epi_local[valid]])
    if chains.size == 1:
        pool = fixed_np[:, fixed_chain == chains[0]]
        near = np.linalg.norm(pool - centroid_np[:, None], axis=-1) <= NORMAL_RADIUS
        ok = near.sum(axis=-1) >= 10
        w = near.astype(np.float32)
        cnt = np.maximum(w.sum(axis=-1, keepdims=True), 1.0)
        mean = (pool * w[..., None]).sum(axis=1) / cnt
        diff = (pool - mean[:, None]) * w[..., None]
        cov = np.einsum("sni,snj->sij", diff, diff) / cnt[..., None]
        evals, evecs = np.linalg.eigh(cov)
        normal = evecs[:, :, 0]
        outward = centroid_np - pool.mean(axis=1)
        sign = np.sign((normal * outward).sum(axis=-1))
        sign = np.where(sign == 0.0, 1.0, sign)
        normal = normal * sign[:, None]
        ok = ok & np.isfinite(normal).all(axis=-1) & (evals[:, 1] > 1e-6)
        outward_norm = np.linalg.norm(outward, axis=-1, keepdims=True)
        fallback = outward / np.maximum(outward_norm, 1e-12)
        bad_fb = ~np.isfinite(fallback).all(axis=-1) | (outward_norm[:, 0] < 1e-6)
        z_axis = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), fallback.shape)
        fallback = np.where(bad_fb[:, None], z_axis, fallback)
        base = np.where(
            ok[:, None],
            normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9),
            fallback,
        )
        helper = _helper_axis_np(base)
        e1 = np.cross(base, helper)
        e1 = e1 / np.maximum(np.linalg.norm(e1, axis=-1, keepdims=True), 1e-9)
        e2 = np.cross(base, e1)
        axes.append(base)
        theta = math.radians(TILT_DEGREES)
        for i in range(TILT_AZIMUTHS):
            phi = 2.0 * math.pi * i / TILT_AZIMUTHS
            axes.append(
                (math.cos(theta) * base + math.sin(theta) * (math.cos(phi) * e1 + math.sin(phi) * e2)).astype(
                    np.float32
                )
            )
        note = "normal+tilts+fibonacci" if bool(ok.all()) else "normal+tilts+fibonacci(fallback)"
    else:
        note = "fibonacci_only(cross_chain_epitope)"

    for i in range(FIBONACCI_AXES):
        z = 1.0 - 2.0 * (i + 0.5) / FIBONACCI_AXES
        phi = i * math.pi * (3.0 - math.sqrt(5.0))
        r = math.sqrt(1.0 - z * z)
        vec = np.array([r * math.cos(phi), r * math.sin(phi), z], dtype=np.float32)
        axes.append(np.broadcast_to(vec, (s, 3)).copy())
    return axes, note


def _epitope_setup(coords: Array, feats: Mapping[str, Any]) -> dict[str, Any]:
    _guard_epitope_coords(coords)
    fixed_ids, moving_ids, epi_local, valid, para_local, k = epitope_groups(coords, feats)
    radii = _heavy_radii(feats, "Epitope guidance")
    fixed = jnp.asarray(coords[:, fixed_ids], jnp.float32)
    moving = jnp.asarray(coords[:, moving_ids], jnp.float32)
    return {
        "fixed_ids": fixed_ids,
        "moving_ids": moving_ids,
        "epi_local": epi_local,
        "valid": valid,
        "para_local": para_local,
        "k": k,
        "fixed": fixed,
        "moving": moving,
        "ra": radii[moving_ids],
        "rb": radii[fixed_ids],
    }


def refine_epitope(
    coords: Float[Array, "s n_atom 3"],
    feats: Mapping[str, Any],
    *,
    iterations: int = 40,
) -> Float[Array, "s n_atom 3"]:
    if coords.ndim != 3:
        raise ValueError("epitope guidance requires [sample, atom, xyz].")
    setup = _epitope_setup(coords, feats)
    term = GroupMinTerm(setup["fixed"], jnp.asarray(setup["epi_local"]), jnp.asarray(setup["para_local"]), setup["k"])
    new, _, _ = refine(
        setup["moving"],
        setup["ra"],
        setup["fixed"],
        setup["rb"],
        term,
        iterations=iterations,
    )
    return coords.at[:, setup["moving_ids"]].set(new.astype(coords.dtype))


def _interface_patch(moving: Float[Array, "s m 3"], fixed: Float[Array, "s n 3"]) -> Float[Array, "s np 3"]:
    s, m = moving.shape[0], moving.shape[1]
    n = min(m, max(PATCH_MINIMUM, math.ceil(PATCH_FRACTION * m)))
    nearest = nearest_fixed_distance(moving, fixed)  # [S, M]
    _, top_idx = jax.lax.top_k(-nearest, n)
    rows = jnp.arange(s, dtype=jnp.int32)[:, None]
    return moving[rows, top_idx]


def _epitope_candidates(
    coords: Array,
    feats: Mapping[str, Any],
    setup: dict[str, Any],
) -> tuple[Callable[[int], Array], int, str]:
    fixed, moving = setup["fixed"], setup["moving"]
    epi_local, valid, para_local = setup["epi_local"], setup["valid"], setup["para_local"]
    samples = coords.shape[0]
    n_epi, m_epi = epi_local.shape
    fixed_epi = fixed[:, np.maximum(epi_local, 0).reshape(-1)].reshape(samples, n_epi, m_epi, 3)
    valid_j = jnp.asarray(valid, jnp.float32)
    resid_centers = jnp.sum(fixed_epi * valid_j[None, :, :, None], axis=2) / jnp.maximum(
        jnp.sum(valid_j, axis=1)[None, :, None], 1.0
    )
    centroid = jnp.mean(resid_centers, axis=1)
    auto_face = int(para_local.size) == int(moving.shape[1])
    para_pos = _interface_patch(moving, fixed) if auto_face else moving[:, para_local]
    face = jnp.mean(para_pos, axis=1) - jnp.mean(moving, axis=1)
    face = face / jnp.maximum(jnp.linalg.norm(face, axis=-1, keepdims=True), 1e-6)
    reach = jnp.sum(para_pos * face[:, None], axis=-1)
    n_tip = max(1, math.ceil(TIP_FRACTION * para_pos.shape[1]))
    _, tip_idx = jax.lax.top_k(reach, n_tip)
    rows = jnp.arange(samples, dtype=jnp.int32)[:, None]
    tip = jnp.mean(para_pos[rows, tip_idx], axis=1)

    asym = np.asarray(feats["asym_id"])[np.asarray(feats["atom_to_token_idx"])]
    axes, note = approach_axes(fixed, asym[setup["fixed_ids"]], epi_local, valid, centroid)
    face_np = np.asarray(face, dtype=np.float32)
    aligns = [jnp.asarray(_rotation_aligning_np(face_np, -u)) for u in axes]
    spins_per_axis = [
        [jnp.asarray(_rotation_about_np(u, 2.0 * math.pi * i / SPINS)) for i in range(SPINS)] for u in axes
    ]
    axes_j = [jnp.asarray(u) for u in axes]
    n_spin, n_stand = SPINS, len(STANDOFFS)
    cache: dict[int, Array] = {}

    def place(p: int) -> Array:
        a, rem = divmod(p, n_spin * n_stand)
        i, r = divmod(rem, n_stand)
        if a not in cache:
            cache.clear()
            cache[a] = jnp.einsum("smc,sdc->smd", moving - tip[:, None], aligns[a])
        rotated = jnp.einsum("smc,sdc->smd", cache[a], spins_per_axis[a][i])
        return rotated + (centroid + STANDOFFS[r] * axes_j[a])[:, None]

    return place, len(axes) * n_spin * n_stand, note


def search_epitope(
    coords: Float[Array, "s n_atom 3"],
    feats: Mapping[str, Any],
) -> Float[Array, "s n_atom 3"]:
    """Deterministic coarse pose search from epitope geometry alone."""
    setup = _epitope_setup(coords, feats)
    term = GroupMinTerm(setup["fixed"], jnp.asarray(setup["epi_local"]), jnp.asarray(setup["para_local"]), setup["k"])
    d0, _, _ = term.distances(setup["moving"])
    entry_ok = term.satisfied(d0)
    if bool(jnp.all(entry_ok)):
        return coords
    place, n_candidates, _ = _epitope_candidates(coords, feats, setup)
    out = search(
        setup["moving"],
        setup["ra"],
        setup["fixed"],
        setup["rb"],
        term,
        place,
        n_candidates,
        entry_ok,
    )
    best = out["best"]
    chosen = setup["moving"]
    best_np = np.asarray(best)
    for p in sorted({int(x) for x in best_np if x >= 0}):
        chosen = jnp.where((best == p)[:, None, None], place(p), chosen)
    return coords.at[:, setup["moving_ids"]].set(chosen.astype(coords.dtype))


# ======================================================================================
# RigidPlan (rigid_plan)
# ======================================================================================
def rigid_mode(
    feats: Mapping[str, Any],
    *,
    tfg_enabled: bool = True,
    contact: str = "auto",
) -> str:
    if contact != "auto":
        return contact
    if not tfg_enabled:
        return "off"
    if epitope_active(feats):
        return "on"
    pairs = feats.get("user_distance_restraint_index")
    if pairs is None or np.asarray(pairs).size == 0:
        return "off"
    movable = feats.get("user_rigid_movable_atom")
    if movable is not None and np.asarray(movable).size != 0:
        return "on"
    chains = np.asarray(feats["asym_id"])[np.asarray(feats["atom_to_token_idx"])]
    return "on" if np.unique(chains).size == 2 else "off"


def x0_step_active(step_i: int, rigid: RigidConfig) -> bool:
    return (
        rigid.early_pass
        and rigid.early_start <= step_i <= rigid.early_last
        and (step_i - rigid.early_start) % rigid.early_every == 0
    )


@dataclass
class RigidPlan:
    feats: Mapping[str, Any]
    mode: str
    epitope: bool
    rigid: RigidConfig
    coarse_steps: tuple[int, ...]
    refine_steps: tuple[int, ...]
    last_step: int
    early_calls: int = 0

    @classmethod
    def build(
        cls,
        feats: Mapping[str, Any],
        rigid: RigidConfig,
        *,
        tfg_enabled: bool,
        n_atom: int,
        num_steps: int,
    ) -> RigidPlan:
        mode = rigid_mode(feats, tfg_enabled=tfg_enabled, contact=rigid.contact)
        epitope = epitope_active(feats)
        if mode != "on" and epitope:
            raise ValueError(
                "constraint.epitope is applied only by rigid-body guidance; do not set rigid.contact to off or control."
            )
        if mode != "off" and not tfg_enabled:
            raise ValueError("Rigid-body guidance requires TFG to be enabled.")
        if mode == "on":
            pairs = feats.get("user_distance_restraint_index")
            if not epitope and (pairs is None or np.asarray(pairs).size == 0):
                raise ValueError("rigid.contact='on' needs either contact pairs or an epitope request.")
            probe = jnp.zeros((1, n_atom, 3), jnp.float32)
            if epitope:
                epitope_groups(probe, feats)
            else:
                contact_groups(probe, feats)
        coarse, refine_steps = (
            intervention_schedule(num_steps, rigid.late_start, rigid.late_every)
            if mode == "on" and rigid.late_pass
            else ((), ())
        )
        return cls(feats, mode, epitope, rigid, tuple(coarse), tuple(refine_steps), num_steps - 1)

    def _moves(self) -> tuple[Callable[..., Array], Callable[..., Array]]:
        if self.epitope:
            return refine_epitope, search_epitope
        return refine_rigid_contact, search_rigid_contact

    def early(self, x0: Float[Array, "s n_atom 3"], step_i: int) -> Float[Array, "s n_atom 3"]:
        """Early pass on the denoiser's clean estimate ``x0`` (refine -> search -> refine)."""
        if self.mode != "on" or not x0_step_active(step_i, self.rigid):
            return x0
        if x0.ndim != 3:
            raise ValueError("rigid guidance of x0 expects [sample, atom, xyz]")
        refine_fn, search_fn = self._moves()
        y = refine_fn(jnp.asarray(x0, jnp.float32), self.feats, iterations=40)
        y = search_fn(y, self.feats)
        y = refine_fn(y, self.feats, iterations=40)
        self.early_calls += 1
        return y.astype(x0.dtype)

    def late(self, x: Float[Array, "s n_atom 3"], step_i: int) -> Float[Array, "s n_atom 3"]:
        if self.mode != "on":
            return x
        refine_fn, search_fn = self._moves()
        if step_i in self.coarse_steps:
            x = search_fn(x, self.feats)
        if step_i in self.refine_steps:
            iterations = 120 if step_i == self.last_step else 40
            x = refine_fn(x, self.feats, iterations=iterations)
        return x
