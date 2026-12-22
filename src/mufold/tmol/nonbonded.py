import json
from functools import cache
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._cystine import add_cystines, nonbonded_record
from ._neighbors import neighbor_pairs, pair_capacity
from ._parameters import REFERENCE_REVISION, parameter_bytes
from ._radial_parameters import RadialParameters
from .potentials import elec, lj_score, lk_isotropic_score

TERMS = ("fa_ljatr", "fa_ljrep", "fa_lk", "fa_elec")


@cache
def database() -> dict[str, Any]:
    data = json.loads(parameter_bytes("parameters.json.zst"))
    if data["revision"] != REFERENCE_REVISION or tuple(data["terms"]) != TERMS:
        raise ValueError("Tmol parameter database does not match the pinned scoring implementation")
    add_cystines(data["residues"], data["residues"], nonbonded_record)
    return data


def interface_masks(n_atoms: int, region_a: np.ndarray, region_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    masks = (np.asarray(region_a), np.asarray(region_b))
    if any(mask.shape != (n_atoms,) or mask.dtype != np.bool_ or not mask.any() for mask in masks):
        raise ValueError("interface regions must be nonempty boolean masks with one entry per atom")
    if (masks[0] & masks[1]).any():
        raise ValueError("interface regions must be disjoint")
    return masks


class Nonbonded(eqx.Module):
    type_params: dict[str, Array]
    lj_globals: dict[str, Array]
    elec_globals: dict[str, Array]
    charges: Array
    paths: Array
    elec_paths: Array
    weights: Array
    region_a: Array
    region_b: Array
    tile_i: Array
    tile_j: Array
    pair_i: Array
    pair_j: Array
    reference: Array
    reference_i: Array
    reference_j: Array
    reference_radius: Array
    n_atoms: int = eqx.field(static=True)
    tile_size: int = eqx.field(static=True)

    def __init__(
        self,
        atom_types: np.ndarray,
        charges: np.ndarray,
        paths: np.ndarray,
        elec_paths: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        tile_size: int = 32,
        coordinates: np.ndarray | None = None,
    ) -> None:
        data = database()
        types = np.asarray(atom_types)
        charges = np.asarray(charges, np.float32)
        paths, elec_paths = np.asarray(paths), np.asarray(elec_paths)
        if types.ndim != 1 or not len(types) or not np.issubdtype(types.dtype, np.integer):
            raise ValueError("atom_types must be a nonempty integer vector")
        n = len(types)
        if np.any((types < 0) | (types >= len(data["atom_types"]))):
            raise ValueError("atom_types must index the released protein parameter table")
        if charges.shape != (n,) or not np.isfinite(charges).all():
            raise ValueError("charges must be a finite vector with one value per atom")
        for name, value in (("paths", paths), ("elec_paths", elec_paths)):
            if value.shape != (n, n) or not np.issubdtype(value.dtype, np.integer):
                raise ValueError(f"{name} must be an integer [n_atoms,n_atoms] matrix")
            if np.any((value < 0) | (value > 5)) or not np.array_equal(value, value.T):
                raise ValueError(f"{name} must be symmetric with distances clipped to [0,5]")
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 1:
            raise ValueError("tile_size must be a positive integer")
        weights = np.asarray(data["weights"] if weights is None else weights, np.float32)
        if weights.shape != (4,) or not np.isfinite(weights).all():
            raise ValueError("weights must contain four finite values in TERMS order")
        self.n_atoms, self.tile_size = n, min(n, tile_size)
        count = (n + self.tile_size - 1) // self.tile_size
        padded = count * self.tile_size
        self.type_params = {}
        for name, values in data["type_params"].items():
            selected = np.asarray(values)[types]
            self.type_params[name] = jnp.asarray(np.pad(selected, (0, padded - n), mode="edge"))
        self.lj_globals = {name: jnp.asarray(value, jnp.float32) for name, value in data["lj_globals"].items()}
        self.elec_globals = {name: jnp.asarray(value, jnp.float32) for name, value in data["elec_globals"].items()}
        self.charges = jnp.asarray(np.pad(charges, (0, padded - n)))
        self.paths = jnp.asarray(np.pad(paths, ((0, padded - n), (0, padded - n))), jnp.int32)
        self.elec_paths = jnp.asarray(np.pad(elec_paths, ((0, padded - n), (0, padded - n))), jnp.int32)
        self.weights = jnp.asarray(weights)
        self.region_a = jnp.asarray(np.arange(padded) < n)
        self.region_b = self.region_a
        a, b = np.triu_indices(count)
        self.tile_i, self.tile_j = jnp.asarray(a * self.tile_size), jnp.asarray(b * self.tile_size)
        a, b = np.triu_indices(n, 1)
        eligible = (paths[a, b] >= 4) | (elec_paths[a, b] >= 4)
        self.pair_i, self.pair_j = jnp.asarray(a[eligible], jnp.int32), jnp.asarray(b[eligible], jnp.int32)
        reference = np.empty((0, 3), np.float32)
        ri, rj = np.empty(0, np.int32), np.empty(0, np.int32)
        radius = max(data["lj_globals"]["max_dis"], data["elec_globals"]["max_dis"]) + 4.0
        if coordinates is not None:
            coordinates = np.asarray(coordinates, np.float32)
            if coordinates.shape != (n, 3) or not np.isfinite(coordinates).all():
                raise ValueError("coordinates must be a finite [n_atoms,3] array")
            if n > 256:
                reference = coordinates.copy()
                ri, rj = a[eligible], b[eligible]
                near = np.sum((reference[ri] - reference[rj]) ** 2, -1) < radius**2
                ri, rj = ri[near], rj[near]
        self.reference = jnp.asarray(reference)
        self.reference_i, self.reference_j = jnp.asarray(ri, jnp.int32), jnp.asarray(rj, jnp.int32)
        self.reference_radius = jnp.asarray(radius, jnp.float32)

    def interface(self, region_a: np.ndarray, region_b: np.ndarray) -> "Nonbonded":
        """Return a scorer for interactions across disjoint, explicit atom masks."""
        masks = interface_masks(self.n_atoms, region_a, region_b)
        padding = len(self.charges) - self.n_atoms
        i, j = np.asarray(self.pair_i), np.asarray(self.pair_j)
        keep = (masks[0][i] & masks[1][j]) | (masks[1][i] & masks[0][j])
        return eqx.tree_at(
            lambda scorer: (scorer.region_a, scorer.region_b, scorer.pair_i, scorer.pair_j),
            self,
            (
                *tuple(jnp.asarray(np.pad(mask, (0, padding))) for mask in masks),
                jnp.asarray(i[keep]),
                jnp.asarray(j[keep]),
            ),
        )

    def sparse_values(
        self,
        coordinates: Array,
        pairs: tuple[Array, Array] | None = None,
        *,
        radial: RadialParameters | None = None,
        isotropic_pairs: tuple[Array, Array] | None = None,
    ) -> Array:
        i, j = (self.pair_i, self.pair_j) if pairs is None else pairs
        active = (i < j) & ((self.region_a[i] & self.region_b[j]) | (self.region_b[i] & self.region_a[j]))
        delta = jnp.where(
            active[:, None], coordinates[i] - coordinates[j], jnp.asarray([1.0, 0.0, 0.0], coordinates.dtype)
        )
        r = jnp.linalg.norm(delta, axis=-1)
        left = {name: value[i] for name, value in self.type_params.items()}
        right = {name: value[j] for name, value in self.type_params.items()}
        path, elec_path = self.paths[i, j], self.elec_paths[i, j]
        atr, rep = lj_score(r, path, left, right, self.lj_globals) if radial is None else radial.lj_score(r, path, i, j)
        lk = (
            jnp.zeros_like(r)
            if isotropic_pairs is not None
            else (
                lk_isotropic_score(r, path, left, right, self.lj_globals)
                if radial is None
                else radial.directed(r, path, i, j) + radial.directed(r, path, j, i)
            )
        )
        coulomb = elec(r, self.charges[i], self.charges[j], elec_path, self.elec_globals)
        result = jnp.sum(jnp.where(active[:, None], jnp.stack((atr, rep, lk, coulomb), -1), 0), axis=0)
        if isotropic_pairs is None:
            return result
        # Hydrogen-containing pairs have identically zero isotropic LK energy.
        i, j = isotropic_pairs
        active = (i < j) & ((self.region_a[i] & self.region_b[j]) | (self.region_b[i] & self.region_a[j]))
        delta = jnp.where(
            active[:, None], coordinates[i] - coordinates[j], jnp.asarray([1.0, 0.0, 0.0], coordinates.dtype)
        )
        r, path = jnp.linalg.norm(delta, axis=-1), self.paths[i, j]
        if radial is None:
            left = {name: value[i] for name, value in self.type_params.items()}
            right = {name: value[j] for name, value in self.type_params.items()}
            lk = lk_isotropic_score(r, path, left, right, self.lj_globals)
        else:
            lk = radial.directed(r, path, i, j) + radial.directed(r, path, j, i)
        return result.at[2].set(jnp.sum(jnp.where(active, lk, 0)))

    def values(self, coordinates: Array) -> Array:
        if coordinates.shape != (self.n_atoms, 3):
            raise ValueError(f"coordinates must have shape ({self.n_atoms},3)")
        capacity = pair_capacity(self.n_atoms, len(self.pair_i), 32)
        if self.n_atoms <= 256 or len(self.pair_i) <= capacity:
            return self.sparse_values(coordinates)
        i, j = self.pair_i, self.pair_j
        cutoff = jnp.maximum(self.lj_globals["max_dis"], self.elec_globals["max_dis"])
        i, j, fits = neighbor_pairs(
            coordinates,
            i,
            j,
            self.region_a,
            self.region_b,
            cutoff,
            capacity,
            self.reference,
            self.reference_i,
            self.reference_j,
            self.reference_radius,
        )
        return jax.lax.cond(
            fits, lambda: self.sparse_values(coordinates, (i, j)), lambda: self.tiled_values(coordinates)
        )

    def tiled_values(self, coordinates: Array) -> Array:
        """Unweighted scalar terms in ``TERMS`` order; pair tiles are reduced immediately."""
        if coordinates.shape != (self.n_atoms, 3):
            raise ValueError(f"coordinates must have shape ({self.n_atoms},3)")
        xyz = jnp.pad(coordinates, ((0, len(self.charges) - self.n_atoms), (0, 0)))
        tile = self.tile_size

        def block(index: Array, total: Array) -> Array:
            a, b = self.tile_i[index], self.tile_j[index]
            i = a + jnp.arange(tile)
            j = b + jnp.arange(tile)
            path = jax.lax.dynamic_slice(self.paths, (a, b), (tile, tile))
            elec_path = jax.lax.dynamic_slice(self.elec_paths, (a, b), (tile, tile))
            regions = (self.region_a[i, None] & self.region_b[j]) | (self.region_b[i, None] & self.region_a[j])
            active = (i[:, None] < j) & regions & ((path >= 4) | (elec_path >= 4))
            delta = xyz[i, None] - xyz[j]
            delta = jnp.where(active[..., None], delta, jnp.asarray([1.0, 0.0, 0.0], xyz.dtype))
            distance = jnp.linalg.norm(delta, axis=-1)
            left = {name: value[i, None] for name, value in self.type_params.items()}
            right = {name: value[j] for name, value in self.type_params.items()}
            atr, rep = lj_score(distance, path, left, right, self.lj_globals)
            lk = lk_isotropic_score(distance, path, left, right, self.lj_globals)
            coulomb = elec(distance, self.charges[i, None], self.charges[j], elec_path, self.elec_globals)
            terms = jnp.stack((atr, rep, lk, coulomb), -1)
            return total + jnp.where(active[..., None], terms, 0).sum((0, 1))

        return jax.lax.fori_loop(0, len(self.tile_i), block, jnp.zeros(4, coordinates.dtype))

    def terms(self, coordinates: Array) -> dict[str, Array]:
        """Named unweighted contributions, without hiding compensating term errors."""
        values = self.values(coordinates)
        return {name: values[i] for i, name in enumerate(TERMS)}

    def __call__(self, coordinates: Array) -> Array:
        return jnp.dot(self.weights, self.values(coordinates))
