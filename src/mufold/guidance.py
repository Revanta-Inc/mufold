"""Model-agnostic coordinate-space diffusion guidance potentials."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from biotite.structure import AtomArray
from jaxtyping import Array, Bool, Float, Int

from mufold.sampling import StepInfo

__all__ = [
    "AtomDistanceRestraint",
    "CoordinateGuidance",
    "CoordinatePotential",
    "InterchainClashPotential",
    "PatchContactRestraint",
]

_CLASH_BLOCK = 128


class CoordinatePotential(Protocol):
    def energy(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, ""]: ...


class AtomDistanceRestraint(eqx.Module):
    """Flat-bottom parabolic distance restraint on exact atom index pairs (no distogram ceiling)."""

    pairs: Int[Array, "p 2"]
    min_distance: Float[Array, " p"]
    max_distance: Float[Array, " p"]
    weight: float = eqx.field(static=True, default=1.0)

    def __init__(
        self,
        pairs: Any,
        *,
        min_distance: Any = 0.0,
        max_distance: Any,
        weight: float = 1.0,
    ) -> None:
        pair_arr = np.asarray(pairs, dtype=np.int32)
        if pair_arr.ndim != 2 or pair_arr.shape[1] != 2 or pair_arr.shape[0] == 0:
            raise ValueError("pairs must be a nonempty [P, 2] integer array")
        if (pair_arr < 0).any() or (pair_arr[:, 0] == pair_arr[:, 1]).any():
            raise ValueError("pairs must contain distinct nonnegative atom indices")
        shape = (pair_arr.shape[0],)
        lo = np.broadcast_to(np.asarray(min_distance, dtype=np.float32), shape)
        hi = np.broadcast_to(np.asarray(max_distance, dtype=np.float32), shape)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (lo >= 0).all() and (lo <= hi).all()):
            raise ValueError("distance bounds must be finite with 0 <= min_distance <= max_distance")
        if isinstance(weight, bool) or not math.isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and >= 0")
        self.pairs = jnp.asarray(pair_arr, jnp.int32)
        self.min_distance = jnp.asarray(lo, jnp.float32)
        self.max_distance = jnp.asarray(hi, jnp.float32)
        self.weight = float(weight)

    @classmethod
    def from_atoms(
        cls,
        atoms: AtomArray,
        restraints: Sequence[tuple[tuple[str, int, str], tuple[str, int, str], float, float]],
        *,
        weight: float = 1.0,
    ) -> AtomDistanceRestraint:
        """Resolve ``((chain1, res_id1, atom1), (chain2, res_id2, atom2), min_d, max_d)`` on an ``AtomArray``."""
        pairs, lowers, uppers = [], [], []
        for left, right, lo, hi in restraints:
            a1 = _resolve_atom(atoms, *left)
            a2 = _resolve_atom(atoms, *right)
            pairs.append((a1, a2))
            lowers.append(lo)
            uppers.append(hi)
        return cls(pairs, min_distance=lowers, max_distance=uppers, weight=weight)

    def energy(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, ""]:
        diff = coords[self.pairs[:, 0]] - coords[self.pairs[:, 1]]
        dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-12)
        viol = jnp.maximum(self.min_distance - dist, 0.0) + jnp.maximum(dist - self.max_distance, 0.0)
        return 0.5 * self.weight * jnp.sum(viol * viol)


class PatchContactRestraint(eqx.Module):
    """k-of-N group-minimum contact restraint (e.g. epitope/paratope docking)."""

    target_groups: Int[Array, "g m"]
    binder_atoms: Int[Array, " b"]
    k: int = eqx.field(static=True)
    cutoff: float = eqx.field(static=True, default=5.0)
    weight: float = eqx.field(static=True, default=1.0)

    def __init__(
        self,
        target_groups: Any,
        binder_atoms: Any,
        *,
        k: int,
        cutoff: float = 5.0,
        weight: float = 1.0,
    ) -> None:
        grp = np.asarray(target_groups, dtype=np.int32)
        bnd = np.asarray(binder_atoms, dtype=np.int32)
        if grp.ndim != 2 or grp.shape[0] == 0 or grp.shape[1] == 0 or not (grp >= 0).any(axis=1).all():
            raise ValueError("target_groups must be [G, M] with at least one valid atom index (>= 0) per group")
        if bnd.ndim != 1 or bnd.size == 0 or (bnd < 0).any():
            raise ValueError("binder_atoms must be a nonempty 1-D array of nonnegative atom indices")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= grp.shape[0]:
            raise ValueError(f"k must be an integer in 1..{grp.shape[0]}")
        if isinstance(cutoff, bool) or not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        if isinstance(weight, bool) or not math.isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and >= 0")
        self.target_groups = jnp.asarray(grp, jnp.int32)
        self.binder_atoms = jnp.asarray(bnd, jnp.int32)
        self.k = k
        self.cutoff = float(cutoff)
        self.weight = float(weight)

    def energy(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, ""]:
        valid = self.target_groups >= 0
        tgt = coords[jnp.maximum(self.target_groups, 0)]  # [G, M, 3]
        bnd = coords[self.binder_atoms]  # [B, 3]
        diff = tgt[:, :, None, :] - bnd[None, None, :, :]
        dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-12)
        dist = jnp.where(valid[:, :, None], dist, jnp.inf)
        group_min = jnp.min(dist, axis=(1, 2))
        closest_k = jnp.sort(group_min)[: self.k]
        viol = jnp.maximum(closest_k - self.cutoff, 0.0)
        return 0.5 * self.weight * jnp.sum(viol * viol)


class InterchainClashPotential(eqx.Module):
    """Tiled O(A) soft steric clash repulsion between distinct chains."""

    atom_chain: Int[Array, " a"]
    atom_mask: Bool[Array, " a"]
    min_distance: float = eqx.field(static=True, default=2.2)
    weight: float = eqx.field(static=True, default=10.0)

    def __init__(
        self,
        atom_chain: Any,
        atom_mask: Any | None = None,
        *,
        min_distance: float = 2.2,
        weight: float = 10.0,
    ) -> None:
        chain = np.asarray(atom_chain, dtype=np.int32)
        if chain.ndim != 1 or chain.size == 0:
            raise ValueError("atom_chain must be a nonempty 1-D integer array")
        mask = np.ones(chain.shape, dtype=bool) if atom_mask is None else np.asarray(atom_mask, dtype=bool)
        if mask.shape != chain.shape:
            raise ValueError("atom_mask must match atom_chain shape")
        if isinstance(min_distance, bool) or not math.isfinite(min_distance) or min_distance <= 0:
            raise ValueError("min_distance must be finite and positive")
        if isinstance(weight, bool) or not math.isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and >= 0")
        self.atom_chain = jnp.asarray(chain, jnp.int32)
        self.atom_mask = jnp.asarray(mask, jnp.bool_)
        self.min_distance = float(min_distance)
        self.weight = float(weight)

    def energy(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, ""]:
        n = coords.shape[0]
        pad = (-n) % _CLASH_BLOCK
        c_pad = jnp.pad(coords, ((0, pad), (0, 0))) if pad else coords
        ch_pad = jnp.pad(self.atom_chain, (0, pad), constant_values=-1) if pad else self.atom_chain
        m_pad = jnp.pad(self.atom_mask, (0, pad), constant_values=False) if pad else self.atom_mask
        nb = (n + pad) // _CLASH_BLOCK
        c_blk = c_pad.reshape(nb, _CLASH_BLOCK, 3)
        ch_blk = ch_pad.reshape(nb, _CLASH_BLOCK)
        m_blk = m_pad.reshape(nb, _CLASH_BLOCK)

        def block_step(acc: Array, blk: tuple[Array, Array, Array]) -> tuple[Array, None]:
            xb, chb, mb = blk
            diff = xb[:, None, :] - coords[None, :, :]
            dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-12)
            inter = (chb[:, None] != self.atom_chain[None, :]) & mb[:, None] & self.atom_mask[None, :]
            overlap = jnp.where(inter, jnp.maximum(self.min_distance - dist, 0.0), 0.0)
            return acc + 0.5 * jnp.sum(overlap * overlap), None

        total, _ = jax.lax.scan(block_step, jnp.float32(0.0), (c_blk, ch_blk, m_blk))
        return 0.5 * self.weight * total


class CoordinateGuidance(eqx.Module):
    """Gradient-based coordinate guidance compatible with ``mufold.sampling.integrate``."""

    potentials: tuple[CoordinatePotential, ...]
    step_size: float = eqx.field(static=True, default=0.1)
    inner_steps: int = eqx.field(static=True, default=5)
    start_frac: float = eqx.field(static=True, default=0.2)
    end_frac: float = eqx.field(static=True, default=1.0)
    max_shift: float = eqx.field(static=True, default=0.5)

    def __init__(
        self,
        potentials: Sequence[CoordinatePotential],
        *,
        step_size: float = 0.1,
        inner_steps: int = 5,
        start_frac: float = 0.2,
        end_frac: float = 1.0,
        max_shift: float = 0.5,
    ) -> None:
        if isinstance(step_size, bool) or not math.isfinite(step_size) or step_size < 0:
            raise ValueError("step_size must be finite and >= 0")
        if isinstance(inner_steps, bool) or not isinstance(inner_steps, int) or inner_steps < 0:
            raise ValueError("inner_steps must be an integer >= 0")
        if not (0.0 <= start_frac <= end_frac <= 1.0):
            raise ValueError("start_frac and end_frac must satisfy 0 <= start_frac <= end_frac <= 1")
        if isinstance(max_shift, bool) or not math.isfinite(max_shift) or max_shift <= 0:
            raise ValueError("max_shift must be finite and positive")
        self.potentials = tuple(potentials)
        self.step_size = float(step_size)
        self.inner_steps = inner_steps
        self.start_frac = float(start_frac)
        self.end_frac = float(end_frac)
        self.max_shift = float(max_shift)

    def total_energy(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, ""]:
        return sum((p.energy(coords) for p in self.potentials), jnp.float32(0.0))

    def _refine_one(self, coords: Float[Array, "n_atom 3"]) -> Float[Array, "n_atom 3"]:
        if not self.potentials or self.inner_steps == 0 or self.step_size == 0.0:
            return coords
        grad_fn = jax.grad(self.total_energy)

        def body(_: Array, x: Array) -> Array:
            delta = -self.step_size * grad_fn(x)
            norm = jnp.sqrt(jnp.sum(delta * delta, axis=-1, keepdims=True) + 1e-12)
            delta = delta * jnp.minimum(1.0, self.max_shift / norm)
            return x + delta

        return jax.lax.fori_loop(0, self.inner_steps, body, coords.astype(jnp.float32)).astype(coords.dtype)

    def refine(self, coords: Float[Array, "... n_atom 3"]) -> Float[Array, "... n_atom 3"]:
        if coords.ndim == 2:
            return self._refine_one(coords)
        flat = coords.reshape(-1, *coords.shape[-2:])
        return jax.vmap(self._refine_one)(flat).reshape(coords.shape)

    def __call__(self, state: Any, info: StepInfo, noisy: Array, denoised: Array) -> tuple[Array, Array, Any]:
        frac = (info.step + 1) / float(max(info.num_steps, 1))
        active = (frac >= self.start_frac) & (frac <= self.end_frac)
        refined = jax.lax.cond(active, lambda x: self.refine(x), lambda x: x, denoised)
        return noisy, refined, state


def _resolve_atom(atoms: AtomArray, chain: str, res_id: int, atom_name: str) -> int:
    hits = np.flatnonzero((atoms.chain_id == chain) & (atoms.res_id == res_id) & (atoms.atom_name == atom_name))
    if hits.size != 1:
        raise ValueError(f"expected 1 atom for ({chain!r}, {res_id}, {atom_name!r}), found {hits.size}")
    return int(hits[0])
