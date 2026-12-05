import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from biotite.structure import AtomArray
from jaxtyping import Array

from mufold.models.bioemu2._geometry import (
    DEFAULT_ANGLE_TOLERANCE_DEGREES,
    DEFAULT_BOND_TOLERANCE_ANGSTROM,
    uff_geometry,
    validate_tolerance,
)
from mufold.models.bioemu2._structure import Topology
from mufold.models.bioemu2.data import JobFeatures

# BioEmu2/Boltz VDW radii for the four elements in canonical protein templates.
_PROTEIN_VDW_RADII = {"C": 1.7, "N": 1.6, "O": 1.55, "S": 1.8}


@dataclass(frozen=True)
class ExponentialInterpolation:
    start: float
    end: float
    alpha: float

    def compute(self, t: Any) -> Any:
        fraction = jnp.expm1(self.alpha * t) / math.expm1(self.alpha) if self.alpha else t
        return self.start + (self.end - self.start) * fraction


@dataclass(frozen=True)
class PiecewiseStepFunction:
    thresholds: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "thresholds", tuple(self.thresholds))
        object.__setattr__(self, "values", tuple(self.values))
        if not self.thresholds or len(self.values) != len(self.thresholds) + 1:
            raise ValueError("need len(values) == len(thresholds) + 1 >= 2")
        if tuple(sorted(self.thresholds)) != self.thresholds:
            raise ValueError("schedule thresholds must be ordered")

    def compute(self, t: Any) -> Any:
        index = jnp.sum(jnp.asarray(t) > jnp.asarray(self.thresholds))
        return jnp.asarray(self.values)[index]


@dataclass(frozen=True)
class LinearInterpolation:
    start_t: float
    end_t: float
    start_val: float
    end_val: float

    def __post_init__(self) -> None:
        if not 0 <= self.end_t < self.start_t <= 1:
            raise ValueError("linear schedule needs 0 <= end_t < start_t <= 1")

    def compute(self, t: Any) -> Any:
        value = self.start_val - (self.start_val - self.end_val) * (self.start_t - t) / (self.start_t - self.end_t)
        return jnp.where((t > self.start_t) | (t < self.end_t), 0.0, value)


class Potential(eqx.Module):
    parameters: tuple = eqx.field(static=True)

    def __init__(self, parameters: Mapping[str, Any] | None = None) -> None:
        parameters = dict(parameters or {})
        interval = parameters.get("guidance_interval", 1)
        if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
            raise ValueError("guidance_interval must be a positive integer")
        self.parameters = tuple(parameters.items())

    def compute_parameters(self, t: Array | float) -> dict[str, Any]:
        return {name: value.compute(t) if hasattr(value, "compute") else value for name, value in self.parameters}

    def energy(self, coords: Array, t: Array | float) -> Array:
        """Scalar energy of one structure [A, 3]."""
        raise NotImplementedError

    def __call__(self, coords_angstrom: Array, *, t: Array | float) -> Array:
        return jax.vmap(lambda coords: self.energy(coords, t))(coords_angstrom)


@jax.custom_jvp
def _norm(vector: Array) -> Array:
    return jnp.sqrt(jnp.sum(vector * vector, axis=-1))


@_norm.defjvp
def _norm_jvp(primals: tuple, tangents: tuple) -> tuple:
    (vector,), (tangent,) = primals, tangents
    value = _norm(vector)
    derivative = jnp.sum(vector * tangent, axis=-1) / jnp.where(value > 0, value, 1.0)
    return value, derivative


class DistancePotential(Potential):
    index: Array
    lower: Array
    upper: Array

    def __init__(
        self,
        index: Any,
        *,
        lower: Any = -math.inf,
        upper: Any = math.inf,
        parameters: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(parameters)
        self.index = jnp.asarray(index, jnp.int32).reshape(2, -1)
        self.lower, self.upper = jnp.asarray(lower, jnp.float32), jnp.asarray(upper, jnp.float32)

    def energy(self, coords: Array, t: Array | float) -> Array:
        del t
        value = _norm(coords[self.index[0]] - coords[self.index[1]])
        return jnp.sum(jax.nn.relu(self.lower - value) + jax.nn.relu(value - self.upper))


def _graph(atoms: AtomArray) -> tuple[Topology, list, list, set]:
    topology = Topology(atoms)
    bonds = sorted({tuple(sorted((a.index, b.index))) for a, b in topology.bonds})
    neighbors = defaultdict(set)
    for i, j in bonds:
        neighbors[i].add(j)
        neighbors[j].add(i)
    angles = [
        (i, k, center) for center, adjacent in sorted(neighbors.items()) for i, k in combinations(sorted(adjacent), 2)
    ]
    excluded = set()
    for i in range(len(atoms)):
        found, frontier = {i}, {i}
        for _ in range(3):
            frontier = {j for node in frontier for j in neighbors[node]} - found
            found.update(frontier)
        excluded.update((i, j) for j in found if i < j)
    return topology, bonds, angles, excluded


def _bounds(atoms: AtomArray, tolerance: float, *, angle: bool) -> tuple[np.ndarray, np.ndarray]:
    validate_tolerance(tolerance, "angle tolerance" if angle else "bond tolerance")
    geometry = uff_geometry(atoms)
    if angle:
        center = np.deg2rad(geometry.angle_degrees)
        margin = np.float32(math.radians(tolerance))
        index = geometry.angles
        upper = np.minimum(math.pi, center + margin)
    else:
        center = geometry.bond_lengths
        margin = np.float32(tolerance)
        index = geometry.bonds
        upper = center + margin
    return index, np.stack((np.maximum(0, center - margin), upper), axis=-1)


class BondLengthPotential(DistancePotential):
    def __init__(
        self,
        atoms: AtomArray,
        *,
        tolerance_angstrom: float = DEFAULT_BOND_TOLERANCE_ANGSTROM,
        parameters: Mapping | None = None,
    ) -> None:
        index, bounds = _bounds(atoms, tolerance_angstrom, angle=False)
        super().__init__(index, lower=bounds[:, 0], upper=bounds[:, 1], parameters=parameters)


class BondAnglePotential(Potential):
    index: Array
    lower: Array
    upper: Array

    def __init__(
        self,
        atoms: AtomArray,
        *,
        tolerance_degrees: float = DEFAULT_ANGLE_TOLERANCE_DEGREES,
        parameters: Mapping | None = None,
    ) -> None:
        super().__init__(parameters)
        index, bounds = _bounds(atoms, tolerance_degrees, angle=True)
        self.index, self.lower, self.upper = map(jnp.asarray, (index, bounds[:, 0], bounds[:, 1]))

    def energy(self, coords: Array, t: Array | float) -> Array:
        del t
        i, k, center = self.index
        first, second = coords[i] - coords[center], coords[k] - coords[center]
        first = first / jnp.maximum(_norm(first)[:, None], 1e-6)
        second = second / jnp.maximum(_norm(second)[:, None], 1e-6)
        angle = jnp.arccos(jnp.clip(jnp.sum(first * second, axis=-1), -1 + 1e-6, 1 - 1e-6))
        return jnp.sum(jax.nn.relu(self.lower - angle) + jax.nn.relu(angle - self.upper))


class VDWOverlapPotential(Potential):
    chain: Array
    radii: Array
    allowed: Array
    excluded: Array
    interchain: bool = eqx.field(static=True)
    block_size: int = eqx.field(static=True)

    def __init__(self, atoms: AtomArray, *, interchain: bool, parameters: Mapping | None = None) -> None:
        super().__init__(parameters)
        topology, _, _, excluded = _graph(atoms)
        self.chain = jnp.asarray([a.residue.chain.index for a in topology.atoms], jnp.int32)
        self.radii = jnp.asarray([_PROTEIN_VDW_RADII[str(element).upper()] for element in atoms.element], jnp.float32)
        self.allowed = jnp.asarray(np.bincount(np.asarray(self.chain))[np.asarray(self.chain)] > 1)
        self.excluded = jnp.asarray([*sorted(i * len(atoms) + j for i, j in excluded), len(atoms) ** 2], jnp.int32)
        self.interchain, self.block_size = interchain, 128

    def energy(self, coords: Array, t: Array | float) -> Array:
        n = len(self.chain)
        buffer = self.compute_parameters(t)["buffer"]
        other = jnp.arange(n)

        def block(row: Array, total: Array) -> Array:
            indices = row * self.block_size + jnp.arange(self.block_size)
            first = jnp.minimum(indices, n - 1)
            keys = first[:, None] * n + other[None]
            position = jnp.searchsorted(self.excluded, keys)
            nonbonded = self.excluded[jnp.minimum(position, len(self.excluded) - 1)] != keys
            different = self.chain[first, None] != self.chain[None]
            permitted = different if self.interchain else ~different
            permitted &= (indices[:, None] < other[None]) & nonbonded
            if self.interchain:
                permitted &= self.allowed[first, None] & self.allowed[None]
            delta = coords[first, None] - coords[None, :n]
            distance = jnp.sqrt(jnp.sum(delta * delta, axis=-1) + 1e-12)
            lower = (self.radii[first, None] + self.radii[None]) * (1 - buffer)
            return total + jnp.sum(jnp.where(permitted, jax.nn.relu(lower - distance), 0.0))

        return jax.lax.fori_loop(0, (n + self.block_size - 1) // self.block_size, jax.checkpoint(block), jnp.float32(0))


class PolymerLocalClashPotential(Potential):
    index: Array

    def __init__(self, atoms: AtomArray, *, parameters: Mapping | None = None) -> None:
        super().__init__(parameters)
        topology, bonds, _, excluded = _graph(atoms)
        pairs = [
            pair
            for pair in sorted(excluded - set(bonds))
            if topology.atoms[pair[0]].residue.index != topology.atoms[pair[1]].residue.index
        ]
        self.index = jnp.asarray(np.asarray(pairs, np.int32).reshape(-1, 2).T)

    def energy(self, coords: Array, t: Array | float) -> Array:
        delta = coords[self.index[0]] - coords[self.index[1]]
        distance = jnp.sqrt(jnp.sum(delta * delta, axis=-1) + 1e-12)
        return jax.nn.relu(self.compute_parameters(t)["minimum_distance"] - distance).sum()


class SymmetricChainCOMPotential(Potential):
    chain: Array
    sizes: Array
    index: Array

    def __init__(self, prepared: JobFeatures, *, parameters: Mapping | None = None) -> None:
        super().__init__(parameters)
        owners = prepared.atom_token[prepared.atom_mask]
        chains = np.asarray(prepared.features["asym_id"])[owners]
        sizes = np.bincount(chains)
        entities = {
            int(chain): int(entity)
            for chain, entity in zip(prepared.features["asym_id"], prepared.features["entity_id"], strict=True)
        }
        pairs = [
            (i, j)
            for i, j in combinations(range(len(sizes)), 2)
            if sizes[i] > 1 and sizes[j] > 1 and entities[i] == entities[j]
        ]
        self.chain, self.sizes = jnp.asarray(chains, jnp.int32), jnp.asarray(sizes, jnp.float32)
        self.index = jnp.asarray(np.asarray(pairs, np.int32).reshape(-1, 2).T)

    def energy(self, coords: Array, t: Array | float) -> Array:
        centers = (
            jax.ops.segment_sum(coords[: len(self.chain)], self.chain, num_segments=len(self.sizes))
            / self.sizes[:, None]
        )
        distance = _norm(centers[self.index[0]] - centers[self.index[1]])
        return jax.nn.relu(self.compute_parameters(t)["buffer"] - distance).sum()


def get_default_potentials(prepared: JobFeatures) -> tuple[Potential, ...]:
    atoms = prepared.atom_array
    steric = {
        "guidance_interval": 5,
        "guidance_weight": PiecewiseStepFunction((0.4,), (0.125, 0.0)),
        "resampling_weight": PiecewiseStepFunction((0.6,), (0.01, 0.0)),
        "buffer": 0.225,
    }
    bonded = {"guidance_interval": 1, "guidance_weight": 0.05, "resampling_weight": 0.1}
    return (
        SymmetricChainCOMPotential(
            prepared,
            parameters={
                "guidance_interval": 4,
                "guidance_weight": 0.5,
                "resampling_weight": 0.5,
                "buffer": ExponentialInterpolation(1.0, 5.0, -2.0),
            },
        ),
        VDWOverlapPotential(atoms, interchain=True, parameters=steric),
        VDWOverlapPotential(atoms, interchain=False, parameters=steric),
        PolymerLocalClashPotential(
            atoms,
            parameters={
                "guidance_interval": 1,
                "guidance_weight": PiecewiseStepFunction((0.4,), (0.125, 0.0)),
                "resampling_weight": 0.1,
                "minimum_distance": 2.0,
            },
        ),
        BondLengthPotential(atoms, parameters=bonded),
        BondAnglePotential(atoms, parameters=bonded),
    )
