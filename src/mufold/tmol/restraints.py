"""Differentiable coordinate, distance, and dihedral restraints for relaxation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._kinematics import torsion
from .hbond import _norm
from .nonbonded import database

if TYPE_CHECKING:
    from .prepare import PreparedSystem

_BACKBONE_ATOMS = frozenset(("N", "CA", "C", "O"))


class CoordinateRestraint(eqx.Module):
    """Flat-bottom harmonic Cartesian restraint: ``sum(weight * max(|x - target| - tol, 0)^2)``."""

    indices: Array  # [M] int32
    targets: Array  # [M, 3] float
    weights: Array  # [M] float
    tolerance: Array  # [M] float

    def __call__(self, coordinates: Array) -> Array:
        if len(self.indices) == 0:
            return jnp.asarray(0.0, coordinates.dtype)
        diff = coordinates[self.indices] - self.targets.astype(coordinates.dtype)
        # Avoid sqrt(0) derivative when tolerance == 0 by handling quadratic branch directly.
        dist2 = jnp.sum(diff * diff, axis=-1)
        tol = self.tolerance.astype(coordinates.dtype)
        dist = _norm(diff)
        excess = jnp.maximum(dist - tol, 0.0)
        penalty = jnp.where(tol > 0.0, excess * excess, dist2)
        return jnp.sum(self.weights.astype(coordinates.dtype) * penalty)

    @classmethod
    def from_mask(
        cls,
        coordinates: Array | np.ndarray,
        mask: np.ndarray | Array,
        *,
        weight: float = 1.0,
        tolerance: float = 0.0,
    ) -> CoordinateRestraint:
        coords = jnp.asarray(coordinates)
        idx = np.flatnonzero(np.asarray(mask, bool)).astype(np.int32)
        n = len(idx)
        return cls(
            indices=jnp.asarray(idx, jnp.int32),
            targets=coords[idx],
            weights=jnp.full((n,), weight, coords.dtype),
            tolerance=jnp.full((n,), tolerance, coords.dtype),
        )

    @classmethod
    def _from_atom_filter(
        cls,
        system: PreparedSystem,
        predicate: Callable[[str, bool], bool],
        *,
        coordinates: Array | None = None,
        weight: float = 1.0,
        tolerance: float = 0.0,
    ) -> CoordinateRestraint:
        if system.topology is None:
            raise ValueError("PreparedSystem requires topology to select atoms by name")
        coords = system.coordinates if coordinates is None else jnp.asarray(coordinates)
        db = database()
        templates = db["residues"]
        is_h = np.asarray(db["type_params"]["is_hydrogen"], bool)
        mask = np.zeros(len(coords), bool)
        for name, mapping in zip(system.topology.residue_types, system.topology.atom_maps, strict=True):
            rec = templates[name]
            for atom_name, atom_type, global_idx in zip(rec["atom_names"], rec["atom_types"], mapping, strict=True):
                if predicate(str(atom_name), bool(is_h[atom_type])):
                    mask[int(global_idx)] = True
        return cls.from_mask(coords, mask, weight=weight, tolerance=tolerance)

    @classmethod
    def backbone(
        cls,
        system: PreparedSystem,
        *,
        coordinates: Array | None = None,
        weight: float = 1.0,
        tolerance: float = 0.0,
    ) -> CoordinateRestraint:
        """Restrain heavy backbone atoms (N, CA, C, O) to their reference positions."""
        return cls._from_atom_filter(
            system,
            lambda atom_name, _is_h: atom_name in _BACKBONE_ATOMS,
            coordinates=coordinates,
            weight=weight,
            tolerance=tolerance,
        )

    @classmethod
    def ca(
        cls,
        system: PreparedSystem,
        *,
        coordinates: Array | None = None,
        weight: float = 1.0,
        tolerance: float = 0.0,
    ) -> CoordinateRestraint:
        """Restrain alpha-carbon (CA) atoms to their reference positions."""
        return cls._from_atom_filter(
            system,
            lambda atom_name, _is_h: atom_name == "CA",
            coordinates=coordinates,
            weight=weight,
            tolerance=tolerance,
        )

    @classmethod
    def heavy(
        cls,
        system: PreparedSystem,
        *,
        coordinates: Array | None = None,
        weight: float = 1.0,
        tolerance: float = 0.0,
    ) -> CoordinateRestraint:
        """Restrain all non-hydrogen atoms to their reference positions."""
        return cls._from_atom_filter(
            system,
            lambda _atom_name, is_h: not is_h,
            coordinates=coordinates,
            weight=weight,
            tolerance=tolerance,
        )


class DistanceRestraint(eqx.Module):
    """Flat-bottom harmonic pairwise distance restraint."""

    atom_i: Array  # [K] int32
    atom_j: Array  # [K] int32
    target: Array  # [K] float
    weights: Array  # [K] float
    tolerance: Array  # [K] float
    upper_only: bool = eqx.field(static=True, default=False)

    def __call__(self, coordinates: Array) -> Array:
        if len(self.atom_i) == 0:
            return jnp.asarray(0.0, coordinates.dtype)
        dist = _norm(coordinates[self.atom_i] - coordinates[self.atom_j])
        target = self.target.astype(coordinates.dtype)
        tol = self.tolerance.astype(coordinates.dtype)
        dev = (dist - target) if self.upper_only else jnp.abs(dist - target)
        excess = jnp.maximum(dev - tol, 0.0)
        return jnp.sum(self.weights.astype(coordinates.dtype) * excess * excess)

    @classmethod
    def from_pairs(
        cls,
        pairs: Sequence[tuple[int, int]],
        target: Sequence[float] | float,
        *,
        weight: Sequence[float] | float = 1.0,
        tolerance: Sequence[float] | float = 0.0,
        upper_only: bool = False,
    ) -> DistanceRestraint:
        arr = np.asarray(pairs, np.int32).reshape(-1, 2)
        n = len(arr)
        return cls(
            atom_i=jnp.asarray(arr[:, 0], jnp.int32),
            atom_j=jnp.asarray(arr[:, 1], jnp.int32),
            target=jnp.broadcast_to(jnp.asarray(target, jnp.float32), (n,)),
            weights=jnp.broadcast_to(jnp.asarray(weight, jnp.float32), (n,)),
            tolerance=jnp.broadcast_to(jnp.asarray(tolerance, jnp.float32), (n,)),
            upper_only=upper_only,
        )


class DihedralRestraint(eqx.Module):
    """Smooth periodic torsion restraint: ``sum(weight * (1 - cos(phi - target)))``."""

    indices: Array  # [K, 4] int32
    target: Array  # [K] float (radians)
    weights: Array  # [K] float

    def __call__(self, coordinates: Array) -> Array:
        if len(self.indices) == 0:
            return jnp.asarray(0.0, coordinates.dtype)
        phi = torsion(coordinates[self.indices])
        return jnp.sum(
            self.weights.astype(coordinates.dtype) * (1.0 - jnp.cos(phi - self.target.astype(coordinates.dtype)))
        )

    @classmethod
    def from_quads(
        cls,
        quads: Sequence[tuple[int, int, int, int]],
        target: Sequence[float] | float,
        *,
        weight: Sequence[float] | float = 1.0,
    ) -> DihedralRestraint:
        arr = np.asarray(quads, np.int32).reshape(-1, 4)
        n = len(arr)
        return cls(
            indices=jnp.asarray(arr, jnp.int32),
            target=jnp.broadcast_to(jnp.asarray(target, jnp.float32), (n,)),
            weights=jnp.broadcast_to(jnp.asarray(weight, jnp.float32), (n,)),
        )


class _StaticRestraint(eqx.Module):
    """Wrap an arbitrary Python callable as a JAX-pytree-compatible restraint."""

    fn: Callable[[Array], Array] = eqx.field(static=True)

    def __call__(self, coordinates: Array) -> Array:
        return self.fn(coordinates)


def _as_modules(terms: Sequence[Callable[[Array], Array]]) -> tuple[Callable[[Array], Array], ...]:
    return tuple(term if isinstance(term, eqx.Module) else _StaticRestraint(term) for term in terms)


class RestraintSet(eqx.Module):
    """Composable collection of differentiable restraint/auxiliary energy terms."""

    terms: tuple[Callable[[Array], Array], ...] = eqx.field(converter=_as_modules, default=())

    def __call__(self, coordinates: Array) -> Array:
        total = jnp.asarray(0.0, coordinates.dtype)
        for term in self.terms:
            total = total + term(coordinates)
        return total

    def add(self, *terms: Callable[[Array], Array]) -> RestraintSet:
        return RestraintSet((*self.terms, *terms))


def _as_restraint_set(restraints: RestraintSet | Callable[[Array], Array] | None) -> RestraintSet | None:
    if restraints is None:
        return None
    terms = restraints if isinstance(restraints, RestraintSet) else RestraintSet((restraints,))
    return terms if terms.terms else None
