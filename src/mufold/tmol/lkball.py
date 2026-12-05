from collections.abc import Callable
from functools import partial
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._neighbors import neighbor_pairs, pair_capacity
from ._radial_parameters import RadialParameters
from ._topology import ProteinTopology
from .completion import build_coordinate
from .hbond import hbond_database
from .nonbonded import Nonbonded
from .potentials import lk_directed_score

TERMS = ("lk_ball_iso", "lk_ball", "lk_bridge", "lk_bridge_uncpl")


# Resolved geometry from tmol/score/lk_ball at
# 33fd3e9eed8b497638d8a7bf32955dcde0c181fd. Preserve the native resolver's rounding.
_WATER_DISTANCE = 2.828000068664551
_WATER_ANGLES = (2.3474678993225098, 1.9076448678970337, 3.1415927410125732)
_WATER_TORSIONS = ((0.0, 3.1415927410125732), (2.094395160675049, 4.188790321350098), (0.0,))


@partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def _fraction(squared_distance: Array, valid: Array, low: Array | float, width: float, axes: tuple[int, ...]) -> Array:
    # Clamping each exponent at zero cannot affect an unclamped ramp: a
    # single nonnegative exponent already saturates the native sum at one.
    exp_sum = jnp.sum(jnp.where(valid, jnp.exp(jnp.minimum(low - squared_distance, 0)), 0), axis=axes)
    q = -jnp.log(jnp.clip(exp_sum, jnp.exp(-width), 1)) / width
    return (1 - q**2) ** 2


@_fraction.defjvp
def _fraction_jvp(width: float, axes: tuple[int, ...], primals: tuple, tangents: tuple) -> tuple[Array, Array]:
    distance, valid, low = primals
    distance_dot, _, low_dot = tangents
    exponent = low - distance
    terms = jnp.where(valid, jnp.exp(jnp.minimum(exponent, 0)), 0)
    total = jnp.sum(terms, axis=axes)
    clipped = jnp.clip(total, jnp.exp(-width), 1)
    q = -jnp.log(clipped) / width
    slope = jnp.where((total > jnp.exp(-width)) & (total < 1), 4 * q * (1 - q**2) / (width * clipped), 0)
    change = jnp.sum(jnp.where(valid & (exponent < 0), terms * (low_dot - distance_dot), 0), axis=axes)
    return _fraction(distance, valid, low, width, axes), slope * change


def pair_solvation(
    distance: Array,
    path: Array,
    left: dict[str, Array],
    right: dict[str, Array],
    xi: Array,
    xj: Array,
    wi: Array,
    wj: Array,
    vi: Array,
    vj: Array,
    globals_: dict[str, Array],
    *,
    directed: tuple[Array, Array] | None = None,
) -> tuple[Array, Array]:
    iso_i, iso_j = (
        (
            lk_directed_score(distance, path, left, right, globals_),
            lk_directed_score(distance, path, right, left, globals_),
        )
        if directed is None
        else directed
    )
    iso_i, iso_j = iso_i * jnp.any(vi, -1), iso_j * jnp.any(vj, -1)
    frac_i = (
        _fraction(
            jnp.sum((wi - xj[..., None, :]) ** 2, -1),
            vi,
            jnp.maximum((1.4 + right["lj_radius"]) ** 2 - 3.709, 0)[..., None],
            3.709,
            (-1,),
        )
        if vi.shape[-1]
        else jnp.zeros_like(distance)
    )
    frac_j = (
        _fraction(
            jnp.sum((wj - xi[..., None, :]) ** 2, -1),
            vj,
            jnp.maximum((1.4 + left["lj_radius"]) ** 2 - 3.709, 0)[..., None],
            3.709,
            (-1,),
        )
        if vj.shape[-1]
        else jnp.zeros_like(distance)
    )
    return iso_i + iso_j, iso_i * frac_i + iso_j * frac_j


def water_bridge(distance: Array, wi: Array, wj: Array, vi: Array, vj: Array, water_distance: Array) -> Array:
    overlap = _fraction(
        jnp.sum((wi[..., :, None, :] - wj[..., None, :, :]) ** 2, -1),
        vi[..., :, None] & vj[..., None, :],
        0.5,
        2.6,
        (-1, -2),
    )
    base_delta = distance**2 - (8 / 3) * water_distance**2
    return overlap * (1 - jnp.clip(base_delta / 7.28, -1, 1) ** 2) ** 2


class LKBall(eqx.Module):
    nonbonded: Nonbonded
    donor_indices: Array
    donor_slots: Array
    acceptor_indices: Array
    acceptor_slots: Array
    acceptor_ring: Array
    geometry: Array
    water_valid: Array
    water_distance: Array
    pair_i: Array
    pair_j: Array
    reference_i: Array
    reference_j: Array

    def __init__(self, topology: ProteinTopology, nonbonded: Nonbonded) -> None:
        n = len(nonbonded.charges)
        valid = np.zeros((n, 4), bool)
        donors, donor_slots, acceptors, acceptor_slots, ring, geometry = [], [], [], [], [], []
        for name, mapping in zip(topology.residue_types, topology.atom_maps, strict=True):
            record = hbond_database()["residues"][name]
            attached: dict[int, int] = {}
            for h, d, *_ in record["donors"]:
                slot = attached.get(d, 0)
                donors.append([int(mapping[d]), int(mapping[h])])
                donor_slots.append([int(mapping[d]), slot])
                valid[mapping[d], slot] = True
                attached[d] = slot + 1
            for a, b, b0, _, hybrid, *_ in record["acceptors"]:
                if b == b0:
                    continue
                for k, torsion in enumerate(_WATER_TORSIONS[hybrid - 1]):
                    slot = attached.get(a, 0) + k
                    if slot >= 4:
                        raise ValueError("native water slots exceed four")
                    acceptors.append(mapping[[a, b, b0]].tolist())
                    acceptor_slots.append([int(mapping[a]), slot])
                    ring.append(hybrid == 3)
                    geometry.append([torsion, _WATER_ANGLES[hybrid - 1], _WATER_DISTANCE])
                    valid[mapping[a], slot] = True
        self.nonbonded = nonbonded
        self.donor_indices = jnp.asarray(np.asarray(donors, np.int32).reshape(-1, 2))
        self.donor_slots = jnp.asarray(np.asarray(donor_slots, np.int32).reshape(-1, 2))
        self.acceptor_indices = jnp.asarray(np.asarray(acceptors, np.int32).reshape(-1, 3))
        self.acceptor_slots = jnp.asarray(np.asarray(acceptor_slots, np.int32).reshape(-1, 2))
        self.acceptor_ring = jnp.asarray(ring, bool)
        self.geometry = jnp.asarray(np.asarray(geometry, np.float32).reshape(-1, 3))
        self.water_valid = jnp.asarray(valid)
        self.water_distance = jnp.asarray(_WATER_DISTANCE, jnp.float32)
        i, j = np.asarray(nonbonded.pair_i), np.asarray(nonbonded.pair_j)
        heavy = ~np.asarray(nonbonded.type_params["is_hydrogen"])
        keep = heavy[i] & heavy[j] & (np.asarray(nonbonded.paths)[i, j] > 3) & (valid[i].any(-1) | valid[j].any(-1))
        self.pair_i, self.pair_j = jnp.asarray(i[keep]), jnp.asarray(j[keep])
        i, j = np.asarray(nonbonded.reference_i), np.asarray(nonbonded.reference_j)
        keep = heavy[i] & heavy[j] & (np.asarray(nonbonded.paths)[i, j] > 3) & (valid[i].any(-1) | valid[j].any(-1))
        self.reference_i, self.reference_j = jnp.asarray(i[keep]), jnp.asarray(j[keep])

    def interface(self, a: np.ndarray, b: np.ndarray) -> "LKBall":
        i, j = np.asarray(self.pair_i), np.asarray(self.pair_j)
        keep = (a[i] & b[j]) | (b[i] & a[j])
        return eqx.tree_at(
            lambda s: (s.nonbonded, s.pair_i, s.pair_j),
            self,
            (self.nonbonded.interface(a, b), jnp.asarray(i[keep]), jnp.asarray(j[keep])),
        )

    def waters(self, coordinates: Array) -> Array:
        water_coordinates = cast(Callable[[int], Array | None] | None, getattr(coordinates, "water_coordinates", None))
        if water_coordinates is not None:
            cached = water_coordinates(self.water_valid.shape[1])
            if cached is not None:
                return cached
        d, h = (coordinates[self.donor_indices[:, k]] for k in range(2))
        direction = h - d
        donor = d + self.water_distance * direction / jnp.linalg.norm(direction, axis=-1, keepdims=True)
        a, b, b0 = (coordinates[self.acceptor_indices[:, k]] for k in range(3))
        b = jnp.where(self.acceptor_ring[:, None], (b + b0) / 2, b)
        acceptor = build_coordinate(a, b, b0, self.geometry)
        waters = jnp.zeros((*self.water_valid.shape, 3), coordinates.dtype)
        waters = waters.at[self.donor_slots[:, 0], self.donor_slots[:, 1]].set(donor)
        return waters.at[self.acceptor_slots[:, 0], self.acceptor_slots[:, 1]].set(acceptor)

    def values(self, coordinates: Array) -> Array:
        nb = self.nonbonded
        capacity = pair_capacity(nb.n_atoms, len(self.pair_i), 8)
        if nb.n_atoms <= 256 or len(self.pair_i) <= capacity:
            return self.sparse_values(coordinates)
        i, j = self.pair_i, self.pair_j
        i, j, fits = neighbor_pairs(
            coordinates,
            i,
            j,
            nb.region_a,
            nb.region_b,
            nb.lj_globals["max_dis"],
            capacity,
            nb.reference,
            self.reference_i,
            self.reference_j,
            nb.reference_radius,
        )
        return jax.lax.cond(
            fits, lambda: self.sparse_values(coordinates, (i, j)), lambda: self.tiled_values(coordinates)
        )

    def sparse_values(
        self,
        coordinates: Array,
        pairs: tuple[Array, Array] | None = None,
        *,
        bridge_indices: tuple[Array, Array] | None = None,
        radial: RadialParameters | None = None,
        water_slots: tuple[int, int] | None = None,
    ) -> Array:
        nb = self.nonbonded
        i, j = (self.pair_i, self.pair_j) if pairs is None else pairs
        waters = self.waters(coordinates)
        regions = (i < j) & ((nb.region_a[i] & nb.region_b[j]) | (nb.region_b[i] & nb.region_a[j]))
        delta = jnp.where(
            regions[:, None], coordinates[i] - coordinates[j], jnp.asarray([1.0, 0.0, 0.0], coordinates.dtype)
        )
        r = jnp.linalg.norm(delta, axis=-1)
        active = regions & (r < nb.lj_globals["max_dis"])
        left = {name: value[i] for name, value in nb.type_params.items()}
        right = {name: value[j] for name, value in nb.type_params.items()}
        path = nb.paths[i, j]
        si, sj = (self.water_valid.shape[1],) * 2 if water_slots is None else water_slots
        wi, wj = waters[i][..., :si, :], waters[j][..., :sj, :]
        vi, vj = self.water_valid[i, :si], self.water_valid[j, :sj]
        directed = None if radial is None else (radial.directed(r, path, i, j), radial.directed(r, path, j, i))
        iso, aniso = pair_solvation(
            r, path, left, right, coordinates[i], coordinates[j], wi, wj, vi, vj, nb.lj_globals, directed=directed
        )
        isotropic = jnp.sum(jnp.where(active, iso, 0))
        anisotropic = jnp.sum(jnp.where(active, aniso, 0))
        if not si or not sj:
            return jnp.stack(
                (isotropic, anisotropic, jnp.zeros((), coordinates.dtype), jnp.zeros((), coordinates.dtype))
            )
        if bridge_indices is not None:
            indices, valid = bridge_indices
            wi, wj, vi, vj = wi[indices], wj[indices], vi[indices], vj[indices]
            r, iso, active = r[indices], iso[indices], active[indices] & valid
        bridge = water_bridge(r, wi, wj, vi, vj, self.water_distance)
        return jnp.stack(
            (isotropic, anisotropic, jnp.sum(jnp.where(active, iso * bridge, 0)), jnp.sum(jnp.where(active, bridge, 0)))
        )

    def tiled_values(self, coordinates: Array) -> Array:
        nb = self.nonbonded
        waters = self.waters(coordinates)
        xyz = jnp.pad(coordinates, ((0, len(nb.charges) - nb.n_atoms), (0, 0)))
        tile = nb.tile_size

        def block(index: Array, total: Array) -> Array:
            a, b = nb.tile_i[index], nb.tile_j[index]
            i, j = a + jnp.arange(tile), b + jnp.arange(tile)
            path = jax.lax.dynamic_slice(nb.paths, (a, b), (tile, tile))
            regions = (nb.region_a[i, None] & nb.region_b[j]) | (nb.region_b[i, None] & nb.region_a[j])
            active = (i[:, None] < j) & (path > 3) & regions
            delta = jnp.where(active[..., None], xyz[i, None] - xyz[j], jnp.asarray([1.0, 0.0, 0.0], xyz.dtype))
            r = jnp.linalg.norm(delta, axis=-1)
            active &= r < nb.lj_globals["max_dis"]
            left = {name: value[i, None] for name, value in nb.type_params.items()}
            right = {name: value[j] for name, value in nb.type_params.items()}
            active &= ~left["is_hydrogen"] & ~right["is_hydrogen"]
            wi, wj = waters[i, None], waters[j]
            vi, vj = self.water_valid[i, None], self.water_valid[j]
            iso, aniso = pair_solvation(r, path, left, right, xyz[i, None], xyz[j], wi, wj, vi, vj, nb.lj_globals)
            bridge = water_bridge(r, wi, wj, vi, vj, self.water_distance)
            terms = jnp.stack((iso, aniso, iso * bridge, bridge), -1)
            return total + jnp.sum(jnp.where(active[..., None], terms, 0), (0, 1))

        return jax.lax.fori_loop(0, len(nb.tile_i), jax.checkpoint(block), jnp.zeros(4, coordinates.dtype))
