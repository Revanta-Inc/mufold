from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from scipy.spatial import KDTree

from ._radial_parameters import RadialParameters
from .scoring import Beta2016, ScoreFunction

_SKIN = 0.5


def _padded_pair(i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    size = 1 << max(0, (len(i) - 1).bit_length())
    return np.pad(i, (0, size - len(i))), np.pad(j, (0, size - len(j)))


class CartesianNeighbors(eqx.Module):
    reference: Array
    nonbonded: tuple[Array, Array]
    hbond: tuple[Array, Array, Array]
    lkball: tuple[Array, Array]
    bridges: tuple[Array, Array]
    water_groups: tuple[tuple[Array, Array], ...] = ()
    slot_counts: tuple[tuple[int, int], ...] = eqx.field(static=True, default=())
    skin: float = eqx.field(static=True, default=_SKIN)
    isotropic: tuple[Array, Array] | None = None

    def safe(self, coordinates: Array) -> Array:
        displacement2 = jnp.max(jnp.sum((jax.lax.stop_gradient(coordinates) - self.reference) ** 2, -1))
        return 4 * displacement2 < (self.skin - 1e-3) ** 2

    def sparse_values(self, scorer: ScoreFunction, coordinates: Array, radial: RadialParameters | None = None) -> Array:
        pieces = [
            scorer.nonbonded.sparse_values(coordinates, self.nonbonded, radial=radial, isotropic_pairs=self.isotropic),
            (
                scorer.hbond.sparse_value(coordinates, self.hbond)
                if scorer.hbond.n_donors and scorer.hbond.n_acceptors
                else jnp.zeros((), coordinates.dtype)
            )[None],
            scorer.cartbonded.values(coordinates),
        ]
        if isinstance(scorer, Beta2016):
            lk = (
                sum(
                    (
                        scorer.lkball.sparse_values(coordinates, pairs, radial=radial, water_slots=slots)
                        for slots, pairs in zip(self.slot_counts, self.water_groups, strict=True)
                    ),
                    jnp.zeros(4, coordinates.dtype),
                )
                if self.slot_counts
                else scorer.lkball.sparse_values(coordinates, self.lkball, bridge_indices=self.bridges, radial=radial)
            )
            pieces.extend(
                (
                    lk,
                    scorer.statistical.values(coordinates),
                )
            )
        return jnp.concatenate(pieces)

    def values(self, scorer: ScoreFunction, coordinates: Array, radial: RadialParameters | None = None) -> Array:
        """Use the shell only while omitted pairs provably remain out of range."""
        return jax.lax.cond(
            self.safe(coordinates),
            lambda: self.sparse_values(scorer, coordinates, radial),
            lambda: scorer.values(coordinates),
        )


class CartesianNeighborBuilder:
    """Cache chemistry and grow shape buckets while rebuilding exact geometry."""

    def __init__(self, scorer: ScoreFunction) -> None:
        self.scorer = scorer
        self.radial = RadialParameters(scorer.nonbonded)
        nb = scorer.nonbonded
        device = nb.charges.device
        self.skin = _SKIN if isinstance(device, jax.Device) and device.platform == "cpu" else 4.0
        self.capacities: list[int] = []
        size = nb.n_atoms
        self.hydrogen = np.asarray(nb.type_params["is_hydrogen"])[:size]
        self.allowed = np.zeros((size, size), bool)
        self.allowed[np.asarray(nb.pair_i), np.asarray(nb.pair_j)] = True
        self.lk_allowed = np.zeros_like(self.allowed)
        self.polar = np.zeros(size, bool)
        self.slot_counts = ()
        if isinstance(scorer, Beta2016):
            self.lk_allowed[np.asarray(scorer.lkball.pair_i), np.asarray(scorer.lkball.pair_j)] = True
            self.polar = np.asarray(scorer.lkball.water_valid)[:size].any(-1)
            self.slots = np.max(np.where(np.asarray(scorer.lkball.water_valid), np.arange(1, 5), 0), -1)
            i, j = np.asarray(scorer.lkball.pair_i), np.asarray(scorer.lkball.pair_j)
            self.slot_counts = tuple(sorted(set(zip(map(int, self.slots[i]), map(int, self.slots[j]), strict=True))))
        hb = scorer.hbond
        self.di, self.ai, donors, acceptors = jax.device_get((hb.pair_donor, hb.pair_acceptor, hb.donors, hb.acceptors))
        self.h, self.a = donors[self.di, 0], acceptors[self.ai, 0]
        self.cutoff = max(float(nb.lj_globals["max_dis"]), float(nb.elec_globals["max_dis"]))
        self.ha_cutoff = float(hb.globals["max_ha_dis"])

    def __call__(self, coordinates: Array) -> CartesianNeighbors:
        xyz = np.asarray(coordinates)
        radius = (self.cutoff + self.skin) * (1 + 8 * np.finfo(np.float32).eps)
        pairs = KDTree(xyz).query_pairs(radius, output_type="ndarray")
        i, j = pairs[:, 0], pairs[:, 1]
        selected = self.allowed[i, j]
        nb = _padded_pair(i[selected].astype(np.int32), j[selected].astype(np.int32))
        selected &= ~(self.hydrogen[i] | self.hydrogen[j])
        isotropic = _padded_pair(i[selected].astype(np.int32), j[selected].astype(np.int32))
        selected = self.lk_allowed[i, j]
        li, lj = i[selected].astype(np.int32), j[selected].astype(np.int32)
        bridge = np.flatnonzero(self.polar[li] & self.polar[lj]).astype(np.int32)
        capacity = 1 << max(0, (len(bridge) - 1).bit_length())
        bridges = np.pad(bridge, (0, capacity - len(bridge))), np.arange(capacity) < len(bridge)
        near = np.sum((xyz[self.h] - xyz[self.a]) ** 2, -1) < (self.ha_cutoff + self.skin + 1e-4) ** 2
        di, ai = _padded_pair(self.di[near], self.ai[near])
        hb = di, ai, np.arange(len(di)) < int(near.sum())
        groups = []
        for si, sj in self.slot_counts:
            keep = (self.slots[li] == si) & (self.slots[lj] == sj)
            groups.append(_padded_pair(li[keep], lj[keep]))
        arrays: list[tuple[np.ndarray, ...]] = [nb, hb, _padded_pair(li, lj), bridges, isotropic, *groups]
        if not self.capacities:
            self.capacities = [16] * len(arrays)
        for k, group in enumerate(arrays):
            capacity = max(self.capacities[k], len(group[0]))
            self.capacities[k] = capacity
            arrays[k] = tuple(np.pad(x, (0, capacity - len(x))) for x in group)
        reference, padded = jax.device_put((xyz, tuple(arrays)), coordinates.device)
        nb, hb, lk, bridges, isotropic, *groups = padded
        return CartesianNeighbors(reference, nb, hb, lk, bridges, tuple(groups), self.slot_counts, self.skin, isotropic)
