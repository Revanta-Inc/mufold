from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._execution import model_key, system_on_device
from ._neighbors import pair_capacity
from ._packing_compact import CompactScore, compact_score
from ._packing_coupling import coupled_score
from ._rotamer_hbonds import RotamerHBondBuilder
from ._rotamer_radials import RotamerRadialBuilder
from ._rotamer_tables import RotamerTableBuilder, TableRequest
from ._rotamer_waters import RotamerWaterBuilder
from .cartbonded import CartBonded
from .hbond import HBond
from .lkball import LKBall
from .nonbonded import Nonbonded
from .prepare import PreparedSystem
from .rotamers import RotamerSet, _residue_builder, build_rotamers
from .scoring import Beta2016, ScoreFunction
from .statistical import Backbone


@dataclass(frozen=True)
class PackingOptions:
    seed: int = 0
    outer_iterations: int = 20
    inner_iterations_factor: int = 5
    score_batch_size: int = 256
    max_pair_entries: int = 2_000_000

    def __post_init__(self) -> None:
        for name, minimum in (
            ("seed", 0),
            ("outer_iterations", 2),
            ("inner_iterations_factor", 1),
            ("score_batch_size", 1),
            ("max_pair_entries", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**32:
            raise ValueError("packing seed must fit an unsigned 32-bit integer")


_DEFAULT_PACKING_OPTIONS = PackingOptions()


def _restricted_hbond(h: HBond, a: np.ndarray, b: np.ndarray) -> HBond:
    donors, acceptors = np.asarray(h.donors)[: h.n_donors], np.asarray(h.acceptors)[: h.n_acceptors]
    di, ai = np.flatnonzero((a | b)[donors[:, 0]]), np.flatnonzero((a | b)[acceptors[:, 0]])
    hi, aj = donors[di, 0], acceptors[ai, 0]
    cross = (a[hi, None] & b[aj]) | (b[hi, None] & a[aj])
    allowed = np.asarray(h.eligible)[np.ix_(di, ai)] & cross
    nd, na = len(di), len(ai)
    tile = min(32, max(1, nd, na))
    pd, pa = (-nd) % tile, (-na) % tile
    indices = np.nonzero(allowed)
    # Reuse the prepared physical database instead of reconstructing all
    # hydrogen-bond polynomials for every local packing interface.
    local = eqx.tree_at(
        lambda s: (s.donors, s.acceptors, s.eligible, s.pair_donor, s.pair_acceptor, s.region_a, s.region_b),
        h,
        (
            jnp.asarray(np.pad(donors[di], ((0, pd), (0, 0)))),
            jnp.asarray(np.pad(acceptors[ai], ((0, pa), (0, 0)))),
            jnp.asarray(np.pad(allowed, ((0, pd), (0, pa)))),
            jnp.asarray(indices[0], jnp.int32),
            jnp.asarray(indices[1], jnp.int32),
            jnp.asarray(a),
            jnp.asarray(b),
        ),
    )
    for name, value in (("n_donors", nd), ("n_acceptors", na), ("tile_size", tile)):
        object.__setattr__(local, name, value)
    return local


def _compact_cart(cart: CartBonded, minimum: int = 0) -> CartBonded:
    groups = []
    for indices, parameters, mask in zip(cart.indices, cart.parameters, cart.active, strict=True):
        active = np.asarray(mask)
        count = int(active.sum())
        capacity = max(minimum, 1 << (count - 1).bit_length()) if count else 0
        groups.append(
            (
                jnp.asarray(np.pad(np.asarray(indices)[active], ((0, capacity - count), (0, 0)))),
                jnp.asarray(np.pad(np.asarray(parameters)[active], ((0, capacity - count), (0, 0)))),
                jnp.asarray(np.arange(capacity) < count),
            )
        )
    return eqx.tree_at(
        lambda s: (s.indices, s.parameters, s.active), cart, tuple(tuple(x[k] for x in groups) for k in range(3))
    )


def _compact_backbone(backbone: Backbone) -> Backbone:
    keep = np.asarray(backbone.active)
    return eqx.tree_at(
        lambda s: (s.indices, s.valid_backbone, s.rama_ids, s.omega_ids, s.owners, s.active),
        backbone,
        tuple(
            jnp.asarray(np.asarray(x)[keep])
            for x in (
                backbone.indices,
                backbone.valid_backbone,
                backbone.rama_ids,
                backbone.omega_ids,
                backbone.owners,
                backbone.active,
            )
        ),
    )


@dataclass(frozen=True)
class InteractionGraph:
    baseline: float
    one_body: tuple[np.ndarray, ...]
    pairs: tuple[tuple[int, int, np.ndarray], ...]
    current_energy: float | None = None

    def energy(self, assignment: np.ndarray) -> float:
        assignment = np.asarray(assignment)
        if assignment.shape != (len(self.one_body),) or assignment.dtype.kind not in "iu":
            raise ValueError("assignment must contain one integer rotamer index per residue")
        if any(k < 0 or k >= len(e) for k, e in zip(assignment, self.one_body, strict=True)):
            raise ValueError("assignment contains an out-of-range rotamer index")
        return (
            self.baseline
            + sum(float(e[k]) for k, e in zip(assignment, self.one_body, strict=True))
            + sum(float(e[assignment[a], assignment[b]]) for a, b, e in self.pairs)
        )


class _PairScore(eqx.Module):
    nonbonded: Nonbonded
    hbond: HBond
    lkball: LKBall | None
    cartbonded: CartBonded
    backbone: Backbone | None
    weights: Array

    def __init__(self, scorer: ScoreFunction, a: np.ndarray, b: np.ndarray) -> None:
        nb = scorer.nonbonded.interface(a, b)
        ti, tj = np.asarray(nb.tile_i), np.asarray(nb.tile_j)
        active_tiles = np.asarray(
            [
                (
                    (a[x : x + nb.tile_size].any() and b[y : y + nb.tile_size].any())
                    or (b[x : x + nb.tile_size].any() and a[y : y + nb.tile_size].any())
                )
                for x, y in zip(ti, tj, strict=True)
            ]
        )
        nb = eqx.tree_at(
            lambda s: (s.tile_i, s.tile_j), nb, (jnp.asarray(ti[active_tiles]), jnp.asarray(tj[active_tiles]))
        )
        self.nonbonded = nb
        self.hbond = _restricted_hbond(scorer.hbond, a, b)
        self.lkball = (
            eqx.tree_at(lambda s: s.nonbonded, scorer.lkball.interface(a, b), nb)
            if isinstance(scorer, Beta2016)
            else None
        )
        self.cartbonded = _compact_cart(scorer.cartbonded.interface(a, b), 16 if nb.n_atoms > 256 else 0)
        self.backbone = (
            _compact_backbone(scorer.statistical.backbone.interface(a, b)) if isinstance(scorer, Beta2016) else None
        )
        self.weights = scorer.weights

    def __call__(self, coordinates: Array) -> Array:
        value = jnp.dot(self.weights[:4], self.nonbonded.values(coordinates)) + self.weights[4] * self.hbond(
            coordinates
        )
        if self.lkball is not None:
            value += jnp.dot(self.weights[10:14], self.lkball.values(coordinates))
        value += jnp.dot(self.weights[5:10], self.cartbonded.values(coordinates))
        if self.backbone is not None:
            value += jnp.dot(self.weights[14:16], self.backbone.values(coordinates))
        return value


def _intra_score(scorer: ScoreFunction, region: np.ndarray) -> ScoreFunction:
    """Native diagonal block energies, retaining their absolute energy origin."""
    nb = scorer.nonbonded
    selected = jnp.asarray(np.pad(region, (0, len(nb.charges) - nb.n_atoms)))
    i, j = np.asarray(nb.pair_i), np.asarray(nb.pair_j)
    keep = region[i] & region[j]
    nb = eqx.tree_at(
        lambda s: (s.region_a, s.region_b, s.pair_i, s.pair_j),
        nb,
        (selected, selected, jnp.asarray(i[keep]), jnp.asarray(j[keep])),
    )
    hb = _restricted_hbond(scorer.hbond, region, region)
    cart = scorer.cartbonded
    active = tuple(a & jnp.all(jnp.asarray(region)[i], axis=1) for i, a in zip(cart.indices, cart.active, strict=True))
    cart = eqx.tree_at(lambda s: s.active, cart, active)
    cart = _compact_cart(cart, 64 if nb.n_atoms > 256 else 0)
    result = eqx.tree_at(lambda s: (s.nonbonded, s.hbond, s.cartbonded), scorer, (nb, hb, cart))
    if isinstance(scorer, Beta2016):
        stat = scorer.statistical
        stat = eqx.tree_at(
            lambda s: (s.backbone.active, s.dunbrack.active, s.reference_active),
            stat,
            (
                jnp.zeros_like(stat.backbone.active),
                stat.dunbrack.active & jnp.asarray(region)[stat.dunbrack.owners],
                stat.reference_active & jnp.asarray(region)[stat.owners],
            ),
        )
        dun = stat.dunbrack
        keep = np.asarray(dun.active)
        dun = eqx.tree_at(
            lambda s: (s.indices, s.owners, s.metadata, s.active),
            dun,
            (
                jnp.asarray(np.asarray(dun.indices)[keep]),
                jnp.asarray(np.asarray(dun.owners)[keep]),
                {k: jnp.asarray(np.asarray(v)[keep]) for k, v in dun.metadata.items()},
                jnp.asarray(keep[keep]),
            ),
        )
        stat = eqx.tree_at(lambda s: s.dunbrack, stat, dun)
        stat = eqx.tree_at(lambda s: s.backbone, stat, _compact_backbone(stat.backbone))
        lk = scorer.lkball
        i, j = np.asarray(lk.pair_i), np.asarray(lk.pair_j)
        keep = region[i] & region[j]
        lk = eqx.tree_at(
            lambda s: (s.nonbonded, s.pair_i, s.pair_j), lk, (nb, jnp.asarray(i[keep]), jnp.asarray(j[keep]))
        )
        result = eqx.tree_at(lambda s: (s.lkball, s.statistical), result, (lk, stat))
    return result


class _OneBodyScore(eqx.Module):
    intra: ScoreFunction
    frozen: _PairScore
    weights: Array

    def __call__(self, coordinates: Array) -> Array:
        intra = eqx.tree_at(lambda s: s.weights, self.intra, self.weights)
        frozen = eqx.tree_at(lambda s: s.weights, self.frozen, self.weights)
        return intra(coordinates) + frozen(coordinates)


_scores = jax.jit(lambda scorer, xyz: scorer(xyz[0])[None] if len(xyz) == 1 else jax.vmap(scorer)(xyz))


@jax.jit
def _candidate_scores(
    scorer: ScoreFunction | _PairScore | _OneBodyScore,
    weights: Array,
    xyz: Array,
    left: Array,
    left_map: Array,
    right: Array,
    right_map: Array,
    indices: Array,
    right_count: Array,
) -> Array:
    scorer = eqx.tree_at(lambda s: s.weights, scorer, weights)
    candidates = jnp.broadcast_to(xyz, (len(indices), *xyz.shape))
    candidates = candidates.at[:, left_map].set(left[indices // right_count])
    candidates = candidates.at[:, right_map].set(right[indices % right_count])
    return jax.vmap(scorer)(candidates)


@jax.jit
def _assembled_scores(
    scorer: ScoreFunction | _PairScore | _OneBodyScore,
    weights: Array,
    xyz: Array,
    left: Array,
    left_map: Array,
    right: Array,
    right_map: Array,
    waters: Array | None = None,
) -> Array:
    scorer = eqx.tree_at(lambda s: s.weights, scorer, weights)
    if isinstance(scorer, CompactScore):
        original = xyz[scorer.atom_indices]
        local_waters = None if waters is None else waters[scorer.atom_indices]
        li, ri = scorer.atom_indices[:, None] == left_map, scorer.atom_indices[:, None] == right_map
        left_index, right_index = jnp.argmax(li, axis=1), jnp.argmax(ri, axis=1)
        left_valid, right_valid = jnp.any(li, axis=1), jnp.any(ri, axis=1)

        def local_score(l: Array, r: Array) -> Array:
            view = _CoordinateView(original, l, r, left_index, right_index, left_valid, right_valid, local_waters)
            return scorer(cast(Array, view))

        return jax.vmap(local_score)(left, right)
    components = (scorer.intra, scorer.frozen) if isinstance(scorer, _OneBodyScore) else (scorer,)
    sparse = all(
        len(c.nonbonded.pair_i) <= pair_capacity(c.nonbonded.n_atoms, len(c.nonbonded.pair_i), 32)
        and len(c.hbond.pair_donor) <= pair_capacity(c.hbond.n_atoms, len(c.hbond.pair_donor), 1)
        and (
            not isinstance(c, (Beta2016, _PairScore))
            or c.lkball is None
            or len(c.lkball.pair_i) <= pair_capacity(c.nonbonded.n_atoms, len(c.lkball.pair_i), 8)
        )
        for c in components
    )
    if sparse:
        li, ri = jnp.arange(len(xyz))[:, None] == left_map, jnp.arange(len(xyz))[:, None] == right_map
        left_index, right_index = jnp.argmax(li, axis=1), jnp.argmax(ri, axis=1)
        left_valid, right_valid = jnp.any(li, axis=1), jnp.any(ri, axis=1)

        def score(l: Array, r: Array) -> Array:
            view = _CoordinateView(xyz, l, r, left_index, right_index, left_valid, right_valid, waters)
            # Local scorers need only shape, dtype and indexed coordinates.
            # The view exists during tracing, never as a runtime JAX value.
            return scorer(cast(Array, view))

        return jax.vmap(score)(left, right)
    candidates = jnp.broadcast_to(jnp.pad(xyz, ((0, 1), (0, 0))), (len(left), len(xyz) + 1, 3))
    candidates = candidates.at[:, left_map].set(left[..., :3])
    candidates = candidates.at[:, right_map].set(right[..., :3])
    return jax.vmap(scorer)(candidates[:, : len(xyz)])


@dataclass(frozen=True)
class _CoordinateView:
    xyz: Array
    left: Array
    right: Array
    left_index: Array
    right_index: Array
    left_valid: Array
    right_valid: Array
    waters: Array | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.xyz.shape

    @property
    def dtype(self) -> np.dtype:
        return self.xyz.dtype

    def __getitem__(self, index: Any) -> Array:
        if isinstance(index, tuple):
            if all(i is None for i in index[1:]):
                return self[index[0]][(..., *index[1:], slice(None))]
            return self[jnp.arange(len(self.xyz))][index]
        original = self.xyz[index]
        left = jnp.where(self.left_valid[index][..., None], self.left[self.left_index[index], :3], original)
        return jnp.where(self.right_valid[index][..., None], self.right[self.right_index[index], :3], left)

    def water_coordinates(self, slots: int) -> "_WaterView | None":
        return None if self.waters is None else _WaterView(self, slots)


@dataclass
class _WaterView:
    coordinates: _CoordinateView
    slots: int

    def __getitem__(self, index: Any) -> Array:
        if isinstance(index, tuple):
            return self[index[0]][(..., *index[1:], slice(None), slice(None))]
        view = self.coordinates
        assert view.waters is not None
        original = view.waters[index, : self.slots]
        left = view.left[view.left_index[index], 3:].reshape(*original.shape[:-2], 4, 3)[..., : self.slots, :]
        right = view.right[view.right_index[index], 3:].reshape(*original.shape[:-2], 4, 3)[..., : self.slots, :]
        water = jnp.where(view.left_valid[index][..., None, None], left, original)
        return jnp.where(view.right_valid[index][..., None, None], right, water)


def _bucket_hbond(h: HBond) -> HBond:
    nd, na = h.n_donors, h.n_acceptors
    rows_d, rows_a = max(32, 1 << nd.bit_length()), max(32, 1 << na.bit_length())
    pairs = max(8, 1 << (len(h.pair_donor) - 1).bit_length()) if len(h.pair_donor) else 0
    local = eqx.tree_at(
        lambda s: (s.donors, s.acceptors, s.eligible, s.pair_donor, s.pair_acceptor),
        h,
        (
            jnp.asarray(np.pad(np.asarray(h.donors)[:nd], ((0, rows_d - nd), (0, 0)))),
            jnp.asarray(np.pad(np.asarray(h.acceptors)[:na], ((0, rows_a - na), (0, 0)))),
            jnp.asarray(np.pad(np.asarray(h.eligible)[:nd, :na], ((0, rows_d - nd), (0, rows_a - na)))),
            jnp.asarray(np.pad(np.asarray(h.pair_donor), (0, pairs - len(h.pair_donor)), constant_values=rows_d - 1)),
            jnp.asarray(
                np.pad(np.asarray(h.pair_acceptor), (0, pairs - len(h.pair_acceptor)), constant_values=rows_a - 1)
            ),
        ),
    )
    # This private copy includes ineligible dummy rows, so these static sizes
    # describe its padded arrays. The prepared public topology stays unchanged.
    object.__setattr__(local, "n_donors", rows_d)
    object.__setattr__(local, "n_acceptors", rows_a)
    object.__setattr__(local, "tile_size", 32)
    return local


def _bucket_waters(lk: LKBall) -> LKBall:
    """Build only water frames consumed by this local packing score."""
    i, j = np.asarray(lk.pair_i), np.asarray(lk.pair_j)
    used = np.zeros(len(lk.water_valid), bool)
    used[i[i < j]], used[j[i < j]] = True, True
    valid = np.asarray(lk.water_valid) & used[:, None]
    occupied = np.flatnonzero(valid.any(0))
    valid = valid[:, : int(occupied[-1]) + 1 if len(occupied) else 1]
    dummy = np.argwhere(~valid)[0]
    groups = []
    for slots, arrays in (
        (lk.donor_slots, (lk.donor_indices,)),
        (lk.acceptor_slots, (lk.acceptor_indices, lk.acceptor_ring, lk.geometry)),
    ):
        slots_host = np.asarray(slots)
        keep = used[slots_host[:, 0]]
        count = int(keep.sum())
        capacity = max(8, 1 << (count - 1).bit_length()) if count else 0
        values = []
        for value in arrays:
            host = np.asarray(value)
            values.append(jnp.asarray(np.concatenate((host[keep], np.repeat(host[:1], capacity - count, axis=0)))))
        padded_slots = np.concatenate((slots_host[keep], np.tile(dummy, (capacity - count, 1))))
        groups.append((jnp.asarray(padded_slots), values))
    return eqx.tree_at(
        lambda s: (
            s.donor_slots,
            s.donor_indices,
            s.acceptor_slots,
            s.acceptor_indices,
            s.acceptor_ring,
            s.geometry,
            s.water_valid,
        ),
        lk,
        (groups[0][0], *groups[0][1], groups[1][0], *groups[1][1], jnp.asarray(valid)),
    )


class _LocalLK(eqx.Module):
    """Skip water-water exponentials for pairs with an apolar endpoint."""

    base: LKBall
    bridge_indices: Array
    bridge_valid: Array

    @property
    def pair_i(self) -> Array:
        return self.base.pair_i

    def values(self, coordinates: Array) -> Array:
        return self.base.sparse_values(coordinates, bridge_indices=(self.bridge_indices, self.bridge_valid))


def _local_lk(lk: LKBall) -> LKBall:
    i, j = np.asarray(lk.pair_i), np.asarray(lk.pair_j)
    polar = np.asarray(lk.water_valid).any(-1)
    indices = np.flatnonzero((i < j) & polar[i] & polar[j])
    capacity = max(8, 1 << (len(indices) - 1).bit_length()) if len(indices) else 0
    # Only the private packing kernel uses this narrower scoring interface.
    return cast(
        LKBall,
        _LocalLK(
            lk,
            jnp.asarray(np.pad(indices, (0, capacity - len(indices)))),
            jnp.asarray(np.arange(capacity) < len(indices)),
        ),
    )


def _bucket_scorer(scorer: ScoreFunction | _PairScore | _OneBodyScore) -> ScoreFunction | _PairScore | _OneBodyScore:
    if isinstance(scorer, _OneBodyScore):
        return eqx.tree_at(
            lambda s: (s.intra, s.frozen), scorer, (_bucket_scorer(scorer.intra), _bucket_scorer(scorer.frozen))
        )
    nb = scorer.nonbonded
    count = max(32, 1 << (len(nb.pair_i) - 1).bit_length()) if len(nb.pair_i) else 0
    nb = eqx.tree_at(
        lambda s: (s.pair_i, s.pair_j),
        nb,
        tuple(jnp.asarray(np.pad(np.asarray(x), (0, count - len(x)))) for x in (nb.pair_i, nb.pair_j)),
    )
    lk = scorer.lkball if isinstance(scorer, (Beta2016, _PairScore)) else None
    if lk is not None:
        lk = _bucket_waters(lk)
        count = max(8, 1 << (len(lk.pair_i) - 1).bit_length()) if len(lk.pair_i) else 0
        lk = eqx.tree_at(
            lambda s: (s.pair_i, s.pair_j),
            lk,
            tuple(jnp.asarray(np.pad(np.asarray(x), (0, count - len(x)))) for x in (lk.pair_i, lk.pair_j)),
        )
    if len(nb.pair_i) <= pair_capacity(nb.n_atoms, len(nb.pair_i), 32) and (
        lk is None or len(lk.pair_i) <= pair_capacity(nb.n_atoms, len(lk.pair_i), 8)
    ):
        # Direct local lists cannot overflow; unused tile metadata should not
        # create a different JIT signature for otherwise identical residue pairs.
        nb = eqx.tree_at(lambda s: (s.tile_i, s.tile_j), nb, (jnp.empty(0, jnp.int32), jnp.empty(0, jnp.int32)))
    result = eqx.tree_at(lambda s: (s.nonbonded, s.hbond), scorer, (nb, _bucket_hbond(scorer.hbond)))
    if lk is not None:
        lk = eqx.tree_at(lambda s: s.nonbonded, lk, nb)
        if len(lk.pair_i) <= pair_capacity(nb.n_atoms, len(lk.pair_i), 8):
            lk = _local_lk(lk)
        result = eqx.tree_at(lambda s: s.lkball, result, lk)
    return result


def _cached_water_scorer(
    scorer: ScoreFunction | _PairScore | _OneBodyScore,
) -> ScoreFunction | _PairScore | _OneBodyScore:
    components = (scorer.intra, scorer.frozen) if isinstance(scorer, _OneBodyScore) else (scorer,)
    for component in components:
        nb, hb = component.nonbonded, component.hbond
        lk = component.lkball if isinstance(component, (Beta2016, _PairScore)) else None
        if (
            len(nb.pair_i) > pair_capacity(nb.n_atoms, len(nb.pair_i), 32)
            or len(hb.pair_donor) > pair_capacity(hb.n_atoms, len(hb.pair_donor), 1)
            or (lk is not None and len(lk.pair_i) > pair_capacity(nb.n_atoms, len(lk.pair_i), 8))
        ):
            return scorer
    if isinstance(scorer, _OneBodyScore):
        return eqx.tree_at(
            lambda s: (s.intra, s.frozen),
            scorer,
            (_cached_water_scorer(scorer.intra), _cached_water_scorer(scorer.frozen)),
        )
    if not isinstance(scorer, (Beta2016, _PairScore)) or scorer.lkball is None:
        return scorer
    lk = scorer.lkball
    base = getattr(lk, "base", lk)
    # Geometry is consumed by the stage's water builder. It must not split
    # otherwise compatible scoring jobs into separate executable layouts.
    base = eqx.tree_at(
        lambda s: (
            s.donor_indices,
            s.donor_slots,
            s.acceptor_indices,
            s.acceptor_slots,
            s.acceptor_ring,
            s.geometry,
            s.water_valid,
        ),
        base,
        (
            jnp.empty((0, 2), jnp.int32),
            jnp.empty((0, 2), jnp.int32),
            jnp.empty((0, 3), jnp.int32),
            jnp.empty((0, 2), jnp.int32),
            jnp.empty(0, bool),
            jnp.empty((0, 3), base.geometry.dtype),
            jnp.pad(base.water_valid, ((0, 0), (0, 4 - base.water_valid.shape[1]))),
        ),
    )
    lk = eqx.tree_at(lambda s: s.base, lk, base) if isinstance(lk, _LocalLK) else base
    return eqx.tree_at(lambda s: s.lkball, scorer, lk)


def _packing_bucket(
    scorer: ScoreFunction | _PairScore | _OneBodyScore, *, precomputed_waters: bool = False
) -> eqx.Module:
    model = _bucket_scorer(scorer)
    if precomputed_waters:
        model = _cached_water_scorer(model)
    return compact_score(model)


class _PackingPlan:
    """Weight-independent scorers reused across FastRelax stages and calls."""

    def __init__(
        self,
        scorer: ScoreFunction,
        maps: tuple[np.ndarray, ...],
        names: tuple[str, ...],
        physics_scorer: ScoreFunction | None = None,
    ) -> None:
        self.scorer, self.maps = scorer, maps
        self.physics_scorer = scorer if physics_scorer is None else physics_scorer
        self.device = scorer.weights.device
        self.pairs: dict[tuple[int, ...], _PairScore] = {}
        self.intra: dict[int, ScoreFunction] = {}
        self.candidate_kernels: dict[int, Callable] = {}
        self.weighted_kernels: dict[int, Callable] = {}
        self.one: dict[tuple[int, ...], ScoreFunction | _OneBodyScore] = {}
        self.coupled: dict[tuple[int, int], _PairScore] = {}
        self.dependent: dict[tuple[int, int, int], _PairScore] = {}
        self.variable = []
        for name, mapping in zip(names, maps, strict=True):
            builder = _residue_builder(name, scorer.weights.device)
            mask = np.zeros(scorer.nonbonded.n_atoms, bool)
            mask[mapping[np.asarray(builder.ids)[~np.asarray(builder.retained)]]] = True
            self.variable.append(mask)
        large = scorer.nonbonded.n_atoms > 256
        precomputed_waters = large and isinstance(scorer, Beta2016)
        self.tables = RotamerTableBuilder(
            maps,
            scorer.nonbonded.n_atoms,
            partial(_packing_bucket, precomputed_waters=precomputed_waters),
            _assembled_scores,
            _candidate_work,
        )
        self.tables.generic_device = self.device
        self.tables.physics_device = self.physics_scorer.weights.device
        if precomputed_waters:
            self.tables.water_builder = RotamerWaterBuilder(scorer.lkball, maps)
        if large:
            self.tables.hbond_builder = RotamerHBondBuilder(self.physics_scorer.hbond, maps)
            self.tables.radial_builder = RotamerRadialBuilder(self.physics_scorer, maps, host_reduce=True)

    def one_body(self, r: int, frozen: tuple[int, ...]) -> ScoreFunction | _OneBodyScore:
        key = (r, *frozen)
        if key not in self.one:
            intra = self.diagonal(r)
            self.one[key] = _OneBodyScore(intra, self.pair(r, frozen), self.scorer.weights) if frozen else intra
        return self.one[key]

    def candidates(self, scorer: ScoreFunction | _PairScore | _OneBodyScore) -> Callable:
        key = id(scorer)
        if key not in self.candidate_kernels:
            if self.scorer.nonbonded.n_atoms > 256:
                self.candidate_kernels[key] = partial(_assembled_scores, _bucket_scorer(scorer))
                return self.candidate_kernels[key]
            self.candidate_kernels[key] = jax.jit(
                lambda weights, xyz, left, left_map, right, right_map, indices, count: _candidate_scores(
                    scorer, weights, xyz, left, left_map, right, right_map, indices, count
                )
            )
        return self.candidate_kernels[key]

    def weighted(self, scorer: ScoreFunction | _PairScore) -> Callable:
        key = id(scorer)
        if key not in self.weighted_kernels:
            self.weighted_kernels[key] = jax.jit(lambda weights, xyz: _weighted_scores(scorer, weights, xyz))
        return self.weighted_kernels[key]

    def pair(self, a: int, others: tuple[int, ...]) -> _PairScore:
        key = (a, *others)
        if key not in self.pairs:
            left, right = np.zeros(self.scorer.nonbonded.n_atoms, bool), np.zeros(self.scorer.nonbonded.n_atoms, bool)
            left[self.maps[a]] = True
            for r in others:
                right[self.maps[r]] = True
            with jax.default_device(self.device):
                self.pairs[key] = _PairScore(self.scorer, left, right)
        return self.pairs[key]

    def diagonal(self, r: int) -> ScoreFunction:
        if r not in self.intra:
            region = np.zeros(self.scorer.nonbonded.n_atoms, bool)
            region[self.maps[r]] = True
            with jax.default_device(self.device):
                self.intra[r] = _intra_score(self.scorer, region)
        return self.intra[r]

    def coupling(self, a: int, b: int) -> _PairScore:
        if (a, b) not in self.coupled:
            with jax.default_device(self.device):
                model = coupled_score(self.pair(a, (b,)), self.variable[a], self.variable[b])
                model = eqx.tree_at(lambda s: s.cartbonded, model, _compact_cart(model.cartbonded, 16))
                if model.backbone is not None:
                    model = eqx.tree_at(lambda s: s.backbone, model, _compact_backbone(model.backbone))
            self.coupled[a, b] = model
        return self.coupled[a, b]

    def dependence(self, a: int, b: int, moving: int) -> _PairScore:
        key = a, b, moving
        if key not in self.dependent:
            with jax.default_device(self.device):
                model = coupled_score(
                    self.pair(a, (b,)), self.variable[moving], np.ones(self.scorer.nonbonded.n_atoms, bool)
                )
                model = eqx.tree_at(lambda s: s.cartbonded, model, _compact_cart(model.cartbonded, 16))
                if model.backbone is not None:
                    model = eqx.tree_at(lambda s: s.backbone, model, _compact_backbone(model.backbone))
            self.dependent[key] = model
        return self.dependent[key]


def _packing_plan(system: PreparedSystem, rotamers: RotamerSet) -> _PackingPlan:
    # Weight ramps preserve all physical parameter leaves. Include the treedef
    # and every other leaf identity so a changed topology/mask cannot reuse a
    # stale scorer. Plans retain those leaves, preventing recycled object IDs.
    device = system.scorer.weights.device
    rotamer_device = rotamers.coordinates[0].device
    hybrid = (
        isinstance(device, jax.Device)
        and device.platform == "mps"
        and isinstance(rotamer_device, jax.Device)
        and rotamer_device.platform == "cpu"
        and len(system.coordinates) > 256
    )
    key = model_key(system.scorer), hybrid
    cache = system._packing_cache
    if key not in cache:
        if len(cache) >= 4:
            cache.clear()
        if hybrid:
            cpu = jax.devices("cpu")[0]
            scorer = system_on_device(system, system.coordinates, cpu).scorer
            with jax.default_device(cpu):
                cache[key] = _PackingPlan(scorer, rotamers.atom_maps, system.residue_types, system.scorer)
        else:
            cache[key] = _PackingPlan(system.scorer, rotamers.atom_maps, system.residue_types)
    return cache[key]


@jax.jit
def _weighted_scores(scorer: ScoreFunction | _PairScore, weights: Array, xyz: Array) -> Array:
    return _scores(eqx.tree_at(lambda s: s.weights, scorer, weights), xyz)


def _candidate_work(scorer: ScoreFunction | _PairScore | _OneBodyScore) -> int:
    components = (scorer.intra, scorer.frozen) if isinstance(scorer, _OneBodyScore) else (scorer,)
    work = 1
    for component in components:
        lkball = component.lkball if isinstance(component, (Beta2016, _PairScore)) else None
        work += max(
            len(component.nonbonded.pair_i),
            8 * len(component.hbond.pair_donor),
            4 * len(lkball.pair_i) if lkball is not None else 0,
        )
    return work


def _candidate_table(
    scorer: ScoreFunction | _PairScore | _OneBodyScore,
    weights: Array,
    xyz: Array,
    left: Array,
    left_map: np.ndarray,
    right: Array,
    right_map: np.ndarray,
    batch_size: int,
    kernel: Callable | None = None,
) -> np.ndarray:
    # Local pair lists bound the expanded work independently of protein size.
    components = (scorer.intra, scorer.frozen) if isinstance(scorer, _OneBodyScore) else (scorer,)
    nb = components[0].nonbonded
    work = _candidate_work(scorer)
    capacity = max(1, 262_144 // work)
    batch_size = min(batch_size, 1 << (capacity.bit_length() - 1))
    values = []
    total = len(left) * len(right)
    if nb.n_atoms > 256 and kernel is not None:
        # Assemble small host-side chunks instead of specializing on the full
        # (backbone-dependent) rotamer counts. A dummy atom absorbs padding.
        left_host, right_host = np.asarray(left), np.asarray(right)
        width = max(32, 1 << (max(len(left_map), len(right_map), 1) - 1).bit_length())
        lm = np.pad(left_map, (0, width - len(left_map)), constant_values=nb.n_atoms)
        rm = np.pad(right_map, (0, width - len(right_map)), constant_values=nb.n_atoms)
        for start in range(0, total, batch_size):
            count = min(batch_size, total - start)
            indices = np.minimum(start + np.arange(batch_size), total - 1)
            lc = np.pad(left_host[indices // len(right)], ((0, 0), (0, width - len(left_map)), (0, 0)))
            rc = np.pad(right_host[indices % len(right)], ((0, 0), (0, width - len(right_map)), (0, 0)))
            part = kernel(weights, xyz, lc, lm, rc, rm)
            values.append(np.asarray(part)[:count])
        result = np.concatenate(values).astype(np.float64)
        if not np.isfinite(result).all():
            raise ValueError("rotamer scoring produced nonfinite energies")
        return result.reshape(len(left), len(right))
    for start in range(0, total, batch_size):
        count = min(batch_size, total - start)
        padded = min(batch_size, 1 << (count - 1).bit_length())
        indices = np.minimum(start + np.arange(padded, dtype=np.int32), total - 1)
        arguments = weights, xyz, left, left_map, right, right_map, indices, np.int32(len(right))
        part = _candidate_scores(scorer, *arguments) if kernel is None else kernel(*arguments)
        values.append(np.asarray(part)[:count])
    result = np.concatenate(values).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("rotamer scoring produced nonfinite energies")
    return result.reshape(len(left), len(right))


def impose_rotamers(coordinates: Array, rotamers: RotamerSet, assignment: np.ndarray) -> Array:
    xyz = jnp.asarray(coordinates)
    assignment = np.asarray(assignment)
    if (
        assignment.shape != rotamers.counts.shape
        or assignment.dtype.kind not in "iu"
        or np.any((assignment < 0) | (assignment >= rotamers.counts))
    ):
        raise ValueError("invalid rotamer assignment")
    for mapping, conformers, selected in zip(rotamers.atom_maps, rotamers.coordinates, assignment, strict=True):
        xyz = xyz.at[mapping].set(conformers[int(selected)])
    return xyz


def interaction_graph(
    system: PreparedSystem,
    rotamers: RotamerSet,
    *,
    coordinates: Array | None = None,
    options: PackingOptions = _DEFAULT_PACKING_OPTIONS,
) -> InteractionGraph:
    return _interaction_graph(system, rotamers, coordinates=coordinates, options=options)


def _interaction_graph(
    system: PreparedSystem,
    rotamers: RotamerSet,
    *,
    coordinates: Array | None = None,
    options: PackingOptions = _DEFAULT_PACKING_OPTIONS,
    current_energy: float | None = None,
) -> InteractionGraph:
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    if (
        system.topology is None
        or len(rotamers.coordinates) != len(system.residue_types)
        or len(rotamers.atom_maps) != len(system.residue_types)
    ):
        raise ValueError("rotamers must match the prepared protein topology")
    # Bounds and validation share one host copy instead of repeatedly fetching
    # each conformer array. All physics results stay on device until stage end.
    conformers_host = jax.device_get(rotamers.coordinates)
    coordinates_host = np.asarray(xyz)
    for mapping, expected, conformers in zip(
        rotamers.atom_maps, system.topology.atom_maps, conformers_host, strict=True
    ):
        if (
            not np.array_equal(mapping, expected)
            or conformers.ndim != 3
            or conformers.shape[1:] != (len(mapping), 3)
            or not len(conformers)
        ):
            raise ValueError("rotamer atom layout does not match the prepared topology")
        if not np.isfinite(conformers).all() or not np.array_equal(conformers[-1], coordinates_host[mapping]):
            raise ValueError("rotamers must be finite and include current coordinates as their last conformer")
    counts = rotamers.counts
    plan = _packing_plan(system, rotamers)
    weights = system.scorer.weights
    low = np.stack([c.min((0, 1)) for c in conformers_host]).astype(np.float64)
    high = np.stack([c.max((0, 1)) for c in conformers_host]).astype(np.float64)
    cutoff = max(
        float(system.scorer.nonbonded.lj_globals["max_dis"]),
        float(system.scorer.nonbonded.elec_globals["max_dis"]),
        float(system.scorer.hbond.globals["threshold_distance"]),
    )
    connected = np.zeros((len(counts), len(counts)), bool)
    for (a, _), (b, _) in system.topology.peers.items():
        connected[a, b] = connected[b, a] = True
    molten_ids = np.flatnonzero(counts > 1)
    ai, bi = np.triu_indices(len(molten_ids), 1)
    a, b = molten_ids[ai], molten_ids[bi]
    gap = np.maximum(np.maximum(low[a] - high[b], low[b] - high[a]), 0)
    radius = cutoff * (1 + 8 * np.finfo(np.float32).eps)
    keep = (np.sum(gap * gap, -1) < radius * radius) | connected[a, b]
    a, b = a[keep], b[keep]
    entries = int(np.sum(counts[a].astype(np.int64) * counts[b].astype(np.int64)))
    if entries > options.max_pair_entries:
        raise ValueError(f"packing needs {entries} pair entries, exceeding max_pair_entries={options.max_pair_entries}")
    selected_pairs = tuple(zip(a.tolist(), b.tolist(), strict=True))
    with jax.default_device(plan.device):
        baseline_value = (
            plan.weighted(plan.scorer)(
                jax.device_put(weights, plan.device), jax.device_put(coordinates_host[None], plan.device)
            )[0]
            if current_energy is None
            else jnp.asarray(current_energy, xyz.dtype)
        )
    one_body = []
    requests = []
    molten = []
    frozen = tuple(map(int, np.flatnonzero(counts == 1)))
    frozen_ids = np.asarray(frozen, np.int32)
    for r, (mapping, conformers) in enumerate(zip(rotamers.atom_maps, rotamers.coordinates, strict=True)):
        if len(conformers) == 1:
            one_body.append(np.zeros(1, np.float64))
            continue
        local_frozen = frozen
        if system.scorer.nonbonded.n_atoms > 256:
            gap = np.maximum(np.maximum(low[r] - high[frozen_ids], low[frozen_ids] - high[r]), 0)
            keep = connected[r, frozen_ids] | (np.sum(gap * gap, -1) < radius * radius)
            local_frozen = tuple(map(int, frozen_ids[keep]))
        scorer = plan.one_body(r, local_frozen)
        if system.scorer.nonbonded.n_atoms > 256:
            requests.append(TableRequest(scorer, r, len(counts)))
            molten.append(r)
            one_body.append(np.empty(0))
            continue
        energy = _candidate_table(
            scorer,
            weights,
            xyz,
            conformers,
            mapping,
            jnp.empty((1, 0, 3), xyz.dtype),
            np.empty(0, np.int32),
            options.score_batch_size,
            plan.candidates(scorer),
        )[:, 0]
        one_body.append(energy)
    if system.scorer.nonbonded.n_atoms > 256:
        # Canonical rotamers preserve backbone atoms. Public RotamerSet inputs
        # may move those atoms, in which case score the complete pair directly.
        factored = all(
            np.array_equal(c[:, fixed], np.broadcast_to(c[-1, fixed], c[:, fixed].shape))
            for r, (mapping, c) in enumerate(zip(rotamers.atom_maps, conformers_host, strict=True))
            for fixed in (~plan.variable[r][mapping],)
        )
        lower, upper = coordinates_host.astype(np.float64), coordinates_host.astype(np.float64)
        for mapping, conformers in zip(rotamers.atom_maps, conformers_host, strict=True):
            lower[mapping], upper[mapping] = conformers.min(axis=0), conformers.max(axis=0)
        for a, b in selected_pairs:
            scorer = plan.pair(a, (b,))
            if factored:
                cross = plan.coupling(a, b)
                requests.extend(
                    (
                        TableRequest(cross, a, b),
                        TableRequest(plan.dependence(a, b, a), a, b, right_current=True),
                        TableRequest(plan.dependence(a, b, b), a, b, left_current=True),
                        TableRequest(scorer, a, b, left_current=True, right_current=True),
                    )
                )
            else:
                requests.append(TableRequest(scorer, a, b))
        with jax.default_device(xyz.device):
            baseline, tables = plan.tables.evaluate(
                requests,
                conformers_host,
                weights,
                xyz,
                baseline_value,
                batch_size=options.score_batch_size,
                max_pair_entries=options.max_pair_entries * (3 if factored else 1),
                atom_bounds=(lower, upper),
            )
        for r, table in zip(molten, tables[: len(molten)], strict=True):
            one_body[r] = table[:, 0]
        if factored:
            pairs = []
            pair_tables = iter(tables[len(molten) :])
            for a, b in selected_pairs:
                cross, left, right = next(pair_tables), next(pair_tables), next(pair_tables)
                current = next(pair_tables)
                table = (
                    cross
                    - cross[:, -1:]
                    - cross[-1:, :]
                    + cross[-1, -1]
                    + left
                    - left[-1, 0]
                    + right
                    - right[0, -1]
                    + current[0, 0]
                )
                pairs.append((a, b, table))
            pairs = tuple(pairs)
        else:
            pairs = tuple((a, b, table) for (a, b), table in zip(selected_pairs, tables[len(molten) :], strict=True))
        background = baseline - sum(e[-1] for e in one_body) - sum(float(t[-1, -1]) for _, _, t in pairs)
        return InteractionGraph(background, tuple(one_body), pairs, baseline)
    pairs = []
    baseline = float(baseline_value)
    background = baseline - sum(e[-1] for e in one_body)
    for a, b in selected_pairs:
        table = _candidate_table(
            plan.pair(a, (b,)),
            weights,
            xyz,
            rotamers.coordinates[a],
            rotamers.atom_maps[a],
            rotamers.coordinates[b],
            rotamers.atom_maps[b],
            options.score_batch_size,
            plan.candidates(plan.pair(a, (b,))),
        )
        background -= float(table[-1, -1])
        pairs.append((a, b, table))
    return InteractionGraph(background, tuple(one_body), tuple(pairs), baseline)


def _metropolis(temperature: Array, uniform: Array, delta: Array, previous: Array, quench: Array) -> Array:
    # The native CPU accumulates deltas in double, then calls a float API.
    delta, previous, temperature, uniform = (
        jnp.asarray(x, jnp.float32) for x in (delta, previous, temperature, uniform)
    )
    normalized = jnp.where(previous > 1, delta / previous, delta)
    temperature = jnp.where(quench, 1, temperature)
    return (delta < 0) | (~quench & (uniform < jnp.exp(jnp.minimum(-normalized / temperature, 0))))


@jax.jit
def _anneal(
    one: Array,
    pairs: Array,
    offsets: Array,
    neighbors: Array,
    pair_offsets: Array,
    own_stride: Array,
    other_stride: Array,
    initial: Array,
    proposals: Array,
    uniforms: Array,
    rotamer_residue: Array,
    rotamer_local: Array,
) -> tuple[Array, Array]:
    def energy(assignment: Array) -> Array:
        e1 = jnp.sum(one[offsets + assignment])
        idx = pair_offsets + own_stride * assignment[:, None] + other_stride * assignment[neighbors]
        return e1 + 0.5 * jnp.sum(jnp.where(pair_offsets >= 0, pairs[jnp.maximum(idx, 0)], 0))

    best_energy = energy(initial)

    # Native CPU: twenty outer rounds, 5 * n_rotamers proposals per round,
    # geometric cooling from 100 toward .3 and a final shuffled quench.
    def outer(
        state: tuple[Array, Array, Array, Array, Array], entry: tuple[Array, Array, Array]
    ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
        current, current_energy, best, best_e, naccepts = state
        iteration, proposed, uniform = entry
        quench = iteration == proposals.shape[0] - 1
        current = jnp.where(quench, best, current)
        current_energy = jax.lax.cond(quench, lambda: energy(current), lambda: current_energy)
        temperature = (
            jnp.asarray(np.float32(100 - 0.3), jnp.float64) * jnp.exp(-iteration.astype(jnp.float64))
            + jnp.asarray(0.3, jnp.float32)
        ).astype(jnp.float32)

        def step(
            state: tuple[Array, Array, Array, Array, Array], move: tuple[Array, Array]
        ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
            current, current_energy, best, best_e, naccepts = state
            proposed, uniform = move
            r, candidate = rotamer_residue[proposed], rotamer_local[proposed]
            previous = current[r]
            others = current[neighbors[r]]
            old_idx = pair_offsets[r] + own_stride[r] * previous + other_stride[r] * others
            new_idx = pair_offsets[r] + own_stride[r] * candidate + other_stride[r] * others
            old_pairs = jnp.where(pair_offsets[r] >= 0, pairs[jnp.maximum(old_idx, 0)], 0)
            new_pairs = jnp.where(pair_offsets[r] >= 0, pairs[jnp.maximum(new_idx, 0)], 0)
            prev_e = one[offsets[r] + previous] + jnp.sum(old_pairs)
            delta = one[offsets[r] + candidate] - one[offsets[r] + previous] + jnp.sum(new_pairs - old_pairs)
            accept = _metropolis(temperature, uniform, delta, prev_e, quench)
            current = current.at[r].set(jnp.where(accept, candidate, previous))
            # Match native CPU's double-precision delta updates and periodic
            # full rebase, rather than traversing the entire graph per proposal.
            current_energy += jnp.where(accept, delta, 0)
            naccepts += accept.astype(jnp.int32)
            rebase = naccepts > 1000
            current_energy = jax.lax.cond(rebase, lambda: energy(current), lambda: current_energy)
            naccepts = jnp.where(rebase, 0, naccepts)
            improved = accept & (current_energy < best_e)
            return (
                current,
                current_energy,
                jnp.where(improved, current, best),
                jnp.where(improved, current_energy, best_e),
                naccepts,
            ), None

        state, _ = jax.lax.scan(step, (current, current_energy, best, best_e, naccepts), (proposed, uniform))
        return state, None

    state, _ = jax.lax.scan(
        outer,
        (initial, best_energy, initial, best_energy, jnp.zeros((), jnp.int32)),
        (jnp.arange(proposals.shape[0]), proposals, uniforms),
    )
    return state[2], energy(state[2])


@partial(jax.jit, static_argnames=("outer_iterations", "inner_factor"))
def _seeded_anneal(
    one: Array,
    pairs: Array,
    counts: Array,
    layout: Array,
    all_residues: Array,
    all_local: Array,
    seed: Array,
    *,
    outer_iterations: int,
    inner_factor: int,
) -> Array:
    key = jax.random.PRNGKey(seed)
    initial_key, proposal_key, uniform_key, quench_key = jax.random.split(key, 4)
    initial = jax.random.randint(initial_key, counts.shape, 0, counts, dtype=jnp.int32)
    inner = inner_factor * len(all_local)
    proposals = jax.random.randint(proposal_key, (outer_iterations, inner), 0, len(all_local), dtype=jnp.int32)
    quench = jnp.concatenate(
        [
            jax.random.permutation(jax.random.fold_in(quench_key, i), jnp.arange(len(all_local), dtype=jnp.int32))
            for i in range(inner_factor)
        ]
    )
    proposals = proposals.at[-1].set(quench)
    uniforms = jax.random.uniform(uniform_key, proposals.shape, dtype=jnp.float32)
    assignment, _ = _anneal(
        one,
        pairs,
        jnp.cumsum(counts) - counts,
        *(layout[:, :, k] for k in (0, 1, 2, 3)),
        initial,
        proposals,
        uniforms,
        all_residues,
        all_local,
    )
    return assignment


def _anneal_cpu(graph: InteractionGraph, options: PackingOptions) -> np.ndarray:
    counts = np.asarray([len(e) for e in graph.one_body], np.int32)
    molten = np.flatnonzero(counts > 1)
    if not len(molten):
        return counts - 1
    all_residues = np.repeat(molten, counts[molten]).astype(np.int32)
    all_local = np.concatenate([np.arange(counts[r]) for r in molten]).astype(np.int32)
    rows: list[list[tuple[int, int, int, int]]] = [[] for _ in counts]
    tables, offset = [], 0
    for a, b, table in graph.pairs:
        rows[a].append((b, offset, int(counts[b]), 1))
        rows[b].append((a, offset, 1, int(counts[b])))
        tables.append(table.ravel())
        offset += table.size
    degree = max(1, max(map(len, rows)))
    layout = np.zeros((len(counts), degree, 4), np.int32)
    layout[:, :, 1] = -1
    for r, row in enumerate(rows):
        if row:
            layout[r, : len(row)] = row
    # The native CPU accumulates local deltas in double precision.
    with jax.enable_x64():
        assignment = _seeded_anneal(
            jnp.asarray(np.concatenate(graph.one_body), jnp.float64),
            jnp.asarray(np.concatenate(tables) if tables else np.zeros(1), jnp.float64),
            jnp.asarray(counts),
            jnp.asarray(layout),
            jnp.asarray(all_residues),
            jnp.asarray(all_local),
            np.uint32(options.seed),
            outer_iterations=options.outer_iterations,
            inner_factor=options.inner_iterations_factor,
        )
    return np.asarray(assignment)


def anneal(graph: InteractionGraph, *, options: PackingOptions = _DEFAULT_PACKING_OPTIONS) -> np.ndarray:
    """Run the serial native CPU annealer without Metal's float64 downcast."""
    with jax.default_device(jax.devices("cpu")[0]):
        return _anneal_cpu(graph, options)


@dataclass(frozen=True)
class PackingResult:
    coordinates: Array
    energy: float
    initial_energy: float
    assignment: np.ndarray
    rotamer_counts: np.ndarray
    graph_energy: float
    execution_device: str = "unknown"
    rotamer_execution_device: str = "unknown"
    residual_execution_device: str = "unknown"


def pack_rotamers(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    packable: np.ndarray | None = None,
    options: PackingOptions = _DEFAULT_PACKING_OPTIONS,
) -> PackingResult:
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    rotamers = build_rotamers(system, coordinates=xyz, packable=packable)
    return _pack_rotamers(system, xyz, rotamers, options)


def _pack_rotamers(
    system: PreparedSystem,
    xyz: Array,
    rotamers: RotamerSet,
    options: PackingOptions,
    *,
    current_energy: float | None = None,
) -> PackingResult:
    graph = _interaction_graph(system, rotamers, coordinates=xyz, options=options, current_energy=current_energy)
    plan = _packing_plan(system, rotamers)
    assert graph.current_energy is not None
    initial_energy = graph.current_energy
    if not np.any(rotamers.counts > 1):
        return PackingResult(
            xyz,
            initial_energy,
            initial_energy,
            rotamers.counts - 1,
            rotamers.counts,
            initial_energy,
            str(system.scorer.weights.device),
            str(rotamers.coordinates[0].device),
            str(plan.device),
        )
    assignment = anneal(graph, options=options)
    packed = (
        _packing_plan(system, rotamers).tables.impose(xyz, assignment)
        if system.scorer.nonbonded.n_atoms > 256
        else impose_rotamers(xyz, rotamers, assignment)
    )
    with jax.default_device(plan.device):
        energy = float(
            plan.weighted(plan.scorer)(
                jax.device_put(system.scorer.weights, plan.device), jax.device_put(packed, plan.device)[None]
            )[0]
        )
    if not np.isfinite(energy):
        raise ValueError("packed coordinates produced a nonfinite energy")
    # Include-current is a valid complete assignment. Verify the actual scorer
    # before accepting, since table subtraction introduces float32 roundoff.
    if energy > initial_energy:
        assignment, packed, energy = rotamers.counts - 1, xyz, initial_energy
    return PackingResult(
        packed,
        energy,
        initial_energy,
        assignment,
        rotamers.counts,
        graph.energy(assignment),
        str(system.scorer.weights.device),
        str(rotamers.coordinates[0].device),
        str(plan.device),
    )
