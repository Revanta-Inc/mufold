from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from scipy.spatial import KDTree

from ._radial_parameters import RadialParameters
from ._rotamer_pair_contacts import PairContactBuilder
from .lkball import pair_solvation, water_bridge
from .potentials import elec, lj_score, lk_isotropic_score
from .scoring import Beta2016, ScoreFunction

if TYPE_CHECKING:
    from ._rotamer_tables import TableRequest
    from .packing import _PairScore

_CONTACT_BATCH_SIZE = 262_144
_MAX_QUERY_PAIRS = 1_048_576
_MAX_EMITTED_CONTACTS = 33_554_432
_MODES = (
    (True, False, 0, 0),
    (True, True, 0, 0),
    *((use_nb, True, i, j) for use_nb in (True, False) for i in range(1, 5) for j in range(i + 1)),
)
_MODE_CODES = {mode: index for index, mode in enumerate(_MODES, 1)}


@partial(jax.jit, static_argnames=("mode",))
def _contact_values(
    source: ScoreFunction,
    features: Array,
    contacts: Array,
    valid: Array,
    weights: Array,
    radial: RadialParameters | None = None,
    *,
    mode: tuple[bool, bool, int, int],
) -> Array:
    pi, pj, i, j = (contacts[:, k] for k in range(4))
    xi, xj = features[pi, :3], features[pj, :3]
    delta = jnp.where(valid[:, None], xi - xj, jnp.asarray([1, 0, 0], features.dtype))
    distance = jnp.linalg.norm(delta, axis=-1)
    nb = source.nonbonded
    left, right = ({k: v[index] for k, v in nb.type_params.items()} for index in (i, j))
    path = nb.paths[i, j]
    values = jnp.zeros(len(contacts), features.dtype)
    use_nb, use_iso, left_slots, right_slots = mode
    use_lk, use_bridge = left_slots > 0, right_slots > 0
    directed = (
        None
        if radial is None or not use_iso
        else (radial.directed(distance, path, i, j), radial.directed(distance, path, j, i))
    )
    if use_nb:
        atr, rep = (
            lj_score(distance, path, left, right, nb.lj_globals)
            if radial is None
            else radial.lj_score(distance, path, i, j)
        )
        lk = (
            (lk_isotropic_score(distance, path, left, right, nb.lj_globals) if use_iso else 0)
            if directed is None
            else directed[0] + directed[1]
        )
        charge = elec(distance, nb.charges[i], nb.charges[j], nb.elec_paths[i, j], nb.elec_globals)
        values += weights[0] * atr + weights[1] * rep + weights[2] * lk + weights[3] * charge
    if use_lk:
        assert isinstance(source, Beta2016)
        wi = features[pi, 3 : 3 + 3 * left_slots].reshape(len(contacts), left_slots, 3)
        wj = features[pj, 3 : 3 + 3 * right_slots].reshape(len(contacts), right_slots, 3)
        vi, vj = source.lkball.water_valid[i, :left_slots], source.lkball.water_valid[j, :right_slots]
        iso, aniso = pair_solvation(
            distance, path, left, right, xi, xj, wi, wj, vi, vj, nb.lj_globals, directed=directed
        )
        active = distance < nb.lj_globals["max_dis"]
        values += jnp.where(active, weights[10] * iso + weights[11] * aniso, 0)
        if use_bridge:
            bridge = water_bridge(distance, wi, wj, vi, vj, source.lkball.water_distance)
            values += jnp.where(active, (weights[12] * iso + weights[13]) * bridge, 0)
    return jnp.where(valid, values, 0)


@partial(jax.jit, static_argnames=("mode",))
def _contact_energies(
    source: ScoreFunction,
    features: Array,
    contacts: Array,
    valid: Array,
    weights: Array,
    output: Array,
    radial: RadialParameters | None = None,
    *,
    mode: tuple[bool, bool, int, int],
) -> Array:
    values = _contact_values(source, features, contacts, valid, weights, radial, mode=mode)
    return output.at[contacts[:, 4]].add(values)


@jax.jit
def _scatter_values(output: Array, entries: Array, values: Array) -> Array:
    return output.at[entries].add(values)


class RotamerRadialBuilder:
    """Emit only contacts that can contribute, preserving absolute table entries."""

    def __init__(self, source: ScoreFunction, maps: tuple[np.ndarray, ...], *, host_reduce: bool = False) -> None:
        self.source, self.maps = source, maps
        self.host_reduce = host_reduce
        self.stage_host_reduce = host_reduce
        self.pending_values: list[tuple[np.ndarray, Array]] = []
        self.owner = np.full(source.nonbonded.n_atoms, -1, np.int32)
        self.hydrogen = np.asarray(source.nonbonded.type_params["is_hydrogen"])
        self.local = np.full_like(self.owner, -1)
        for r, mapping in enumerate(maps):
            self.owner[mapping], self.local[mapping] = r, np.arange(len(mapping))
        self.polar = (
            np.asarray(source.lkball.water_valid).any(-1)
            if isinstance(source, Beta2016)
            else np.zeros(len(self.owner), bool)
        )
        self.water_slots = (
            np.max(np.where(np.asarray(source.lkball.water_valid), np.arange(1, 5), 0), -1)
            if isinstance(source, Beta2016)
            else np.zeros(len(self.owner), np.int32)
        )
        device = source.nonbonded.charges.device
        self.specialize_slots = isinstance(device, jax.Device) and device.platform == "mps"
        self.cutoff = max(
            float(source.nonbonded.lj_globals["max_dis"]), float(source.nonbonded.elec_globals["max_dis"])
        )
        self.models: dict[tuple, tuple[eqx.Module, eqx.Module, np.ndarray | None]] = {}
        self.last_contacts = 0
        self.last_launches = 0
        self.last_contact_kind = "conservative"
        self.radial = RadialParameters(source.nonbonded)
        self.pair_contacts = PairContactBuilder(maps)

    def reduce(self, energies: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Coalesce emitted COO lanes after the single stage-result transfer."""
        result = np.asarray(energies, np.float64).copy()
        if self.pending_values:
            entries = np.concatenate([indices for indices, _ in self.pending_values])
            result += np.bincount(entries, weights=values, minlength=len(result))
        self.pending_values = []
        # Match the native float32 energy tables, accumulating sparse lanes in
        # double precision before rounding each completed table entry once.
        return result.astype(np.float32).astype(np.float64)

    def _model(self, model: eqx.Module, left: int, right: int) -> tuple[eqx.Module, np.ndarray | None]:
        key = id(model), left, right
        if key not in self.models:
            component = cast("_PairScore", model)
            nb = component.nonbonded
            i, j, a, b = jax.device_get((nb.pair_i, nb.pair_j, nb.region_a, nb.region_b))
            keep = (i < j) & ((a[i] & b[j]) | (b[i] & a[j]))
            pairs = {(int(x), int(y)): [True, False] for x, y in zip(i[keep], j[keep], strict=True)}
            lk = component.lkball
            if lk is not None:
                i, j, a, b = jax.device_get((lk.pair_i, lk.pair_j, lk.nonbonded.region_a, lk.nonbonded.region_b))
                keep = (i < j) & ((a[i] & b[j]) | (b[i] & a[j]))
                for x, y in zip(i[keep], j[keep], strict=True):
                    pairs.setdefault((int(x), int(y)), [False, False])[1] = True
            lookup = np.zeros((len(self.maps[left]), len(self.maps[right])), np.uint8)
            for (i, j), (use_nb, use_lk) in pairs.items():
                if (
                    self.owner[i] not in (left, right)
                    or self.owner[j] not in (left, right)
                    or self.owner[i] == self.owner[j]
                ):
                    lookup = None
                    break
                si, sj = (
                    sorted((int(self.water_slots[i]), int(self.water_slots[j])), reverse=True) if use_lk else (0, 0)
                )
                if not self.specialize_slots:
                    si, sj = 4 * int(si > 0), 4 * int(sj > 0)
                mode = bool(use_nb), not (self.hydrogen[i] or self.hydrogen[j]), si, sj
                a, b = (i, j) if self.owner[i] == left else (j, i)
                lookup[self.local[a], self.local[b]] = _MODE_CODES[mode]
            stripped = component
            if lookup is not None:
                empty = jax.device_put(np.empty(0, np.int32), nb.charges.device)
                nb = eqx.tree_at(lambda s: (s.pair_i, s.pair_j), nb, (empty, empty))
                stripped = eqx.tree_at(lambda s: s.nonbonded, component, nb)
                if lk is not None:
                    lk = eqx.tree_at(
                        lambda s: (s.nonbonded, s.pair_i, s.pair_j),
                        lk,
                        (nb, empty, empty),
                    )
                    stripped = eqx.tree_at(lambda s: s.lkball, stripped, lk)
            if len(self.models) >= 4096:
                self.models.pop(next(iter(self.models)))
            self.models[key] = model, stripped, lookup
        _, stripped, lookup = self.models[key]
        return stripped, lookup

    def evaluate(
        self,
        requests: Sequence[TableRequest],
        replacements: dict[int, eqx.Module],
        conformers: Sequence[np.ndarray],
        rotamer_offsets: np.ndarray,
        table_offsets: np.ndarray,
        features: Array,
        total: int,
        weights: Array,
    ) -> tuple[Array, dict[int, eqx.Module]]:
        width = features.shape[1]
        flat = features.reshape(-1, features.shape[-1])
        capacity = 1 if self.host_reduce else 1 << max(0, (total - 1).bit_length())
        output = jnp.zeros(capacity, features.dtype)
        replacements = replacements.copy()
        self.last_contacts, self.last_launches = 0, 0
        self.pending_values = []
        self.stage_host_reduce = self.host_reduce
        emitted = 0
        pending: dict[tuple, list[np.ndarray]] = defaultdict(list)
        pending_sizes = defaultdict(int)
        chunk = _CONTACT_BATCH_SIZE
        trees: dict[tuple, tuple[np.ndarray, KDTree | None]] = {}
        bounds = [(x.min(0).astype(np.float64), x.max(0).astype(np.float64)) for x in conformers]

        def tree(r: int, current: bool, atoms: np.ndarray) -> tuple[np.ndarray, KDTree | None]:
            key = r, current, tuple(atoms)
            if key not in trees:
                coords = conformers[r][-1:] if current else conformers[r]
                points = np.ascontiguousarray(coords[:, atoms]).reshape(-1, 3)
                node = KDTree(points, leafsize=16) if len(points) <= _MAX_QUERY_PAIRS else None
                trees[key] = points, node
            return trees[key]

        def flush(mode: tuple, *, final: bool = False) -> None:
            nonlocal output, emitted
            if not pending_sizes[mode]:
                return
            contacts = np.concatenate(pending[mode])
            stop = len(contacts) if final else len(contacts) // chunk * chunk
            for start in range(0, stop, chunk):
                count = min(chunk, stop - start)
                capacity = min(chunk, max(256, 1 << (count - 1).bit_length()))
                padded = contacts[start : start + count]
                if count < capacity:
                    padded = np.pad(padded, ((0, capacity - count), (0, 0)))
                if self.stage_host_reduce and emitted + capacity > _MAX_EMITTED_CONTACTS:
                    # Dense or unusually large tables retain the bounded device
                    # accumulation path, with no intermediate energy transfer.
                    output = jnp.zeros(1 << max(0, (total - 1).bit_length()), features.dtype)
                    for entries, values in self.pending_values:
                        output = _scatter_values(output, entries, values)
                    self.pending_values = []
                    self.stage_host_reduce = False
                if self.stage_host_reduce:
                    values = _contact_values(
                        self.source, flat, padded, np.arange(capacity) < count, weights, self.radial, mode=mode
                    )
                    self.pending_values.append((padded[:, 4].copy(), values))
                    emitted += capacity
                else:
                    output = _contact_energies(
                        self.source, flat, padded, np.arange(capacity) < count, weights, output, self.radial, mode=mode
                    )
                self.last_launches += 1
            pending[mode] = [contacts[stop:].copy()] if stop < len(contacts) else []
            pending_sizes[mode] = len(contacts) - stop

        paired = set()
        self.last_contact_kind = "conservative"
        groups = defaultdict(list)
        for index, request in enumerate(requests):
            if request.right < len(self.maps):
                groups[request.left, request.right].append((index, request))
        batch_groups = []
        for group in groups.values():
            categories = {int(r.right_current) + 2 * int(r.left_current) for _, r in group}
            if len(group) != 4 or len(categories) != 4:
                continue
            specifications = []
            stripped_models = {}
            for index, request in group:
                stripped, lookup = self._model(replacements.get(index, request.scorer), request.left, request.right)
                if lookup is None:
                    break
                specifications.append((index, request, lookup))
                stripped_models[index] = stripped
            if len(specifications) == 4:
                replacements.update(stripped_models)
                paired.update(stripped_models)
                batch_groups.append(specifications)
        for code, contacts in self.pair_contacts.batches(
            batch_groups, conformers, rotamer_offsets, table_offsets, width, self.cutoff, _MAX_QUERY_PAIRS
        ):
            mode = _MODES[code - 1]
            if mode[2] > mode[3]:
                flip = self.water_slots[contacts[:, 2]] < self.water_slots[contacts[:, 3]]
                if flip.any():
                    if not contacts.flags.writeable:
                        contacts = contacts.copy()
                    contacts[flip, :4] = contacts[flip][:, [1, 0, 3, 2]]
            for start in range(0, len(contacts), chunk):
                part = contacts[start : start + chunk]
                pending[mode].append(part)
                pending_sizes[mode] += len(part)
                self.last_contacts += len(part)
                if pending_sizes[mode] >= chunk:
                    flush(mode)

        for index, request in enumerate(requests):
            if index in paired:
                continue
            if request.right >= len(self.maps):
                continue
            original = replacements.get(index, request.scorer)
            stripped, lookup = self._model(original, request.left, request.right)
            if lookup is None:
                continue
            replacements[index] = stripped
            if not lookup.any():
                continue
            left, right = conformers[request.left], conformers[request.right]
            lo, ro = int(rotamer_offsets[request.left]), int(rotamer_offsets[request.right])
            if request.left_current:
                lo += len(left) - 1
                left = left[-1:]
            if request.right_current:
                ro += len(right) - 1
                right = right[-1:]
            lower_l, upper_l = (left[-1].astype(np.float64),) * 2 if request.left_current else bounds[request.left]
            lower_r, upper_r = (right[-1].astype(np.float64),) * 2 if request.right_current else bounds[request.right]
            gap = np.maximum(np.maximum(lower_l[:, None] - upper_r, lower_r - upper_l[:, None]), 0)
            radius = self.cutoff * (1 + 8 * np.finfo(np.float32).eps)
            lookup = np.where(np.sum(gap * gap, -1) < radius * radius, lookup, 0)
            if not lookup.any():
                continue
            al, bl = np.flatnonzero(lookup.any(1)), np.flatnonzero(lookup.any(0))
            left_points, left_tree = tree(request.left, request.left_current, al)
            right_points, right_tree = tree(request.right, request.right_current, bl)
            # Bound even a completely dense query to at most one million raw
            # point pairs; no full quadratic point-distance matrix is formed.
            radius = self.cutoff * (1 + 8 * np.finfo(np.float32).eps)
            for right_start in range(0, len(right_points), _MAX_QUERY_PAIRS):
                right_part = right_points[right_start : right_start + _MAX_QUERY_PAIRS]
                right_query = right_tree if len(right_points) <= _MAX_QUERY_PAIRS else KDTree(right_part, leafsize=16)
                assert right_query is not None
                point_chunk = max(1, _MAX_QUERY_PAIRS // len(right_part))
                for start in range(0, len(left_points), point_chunk):
                    query = (
                        left_tree
                        if len(left_points) <= point_chunk
                        else KDTree(left_points[start : start + point_chunk], leafsize=16)
                    )
                    assert query is not None
                    found = query.sparse_distance_matrix(right_query, radius, output_type="ndarray")
                    lr, la = np.divmod(found["i"] + start, len(al))
                    rr, ra = np.divmod(found["j"] + right_start, len(bl))
                    la, ra = al[la], bl[ra]
                    modes = lookup[la, ra]
                    codes = np.flatnonzero(np.bincount(modes, minlength=len(_MODES) + 1))
                    for code in codes[codes > 0]:
                        mode = _MODES[code - 1]
                        selected = np.flatnonzero(modes == code)
                        for offset in range(0, len(selected), chunk):
                            chosen = selected[offset : offset + chunk]
                            ls, rs, als, bls = lr[chosen], rr[chosen], la[chosen], ra[chosen]
                            ai, aj = self.maps[request.left][als], self.maps[request.right][bls]
                            from_left = ai < aj
                            lp, rp = (lo + ls) * width + als, (ro + rs) * width + bls
                            contacts = np.empty((len(chosen), 5), np.int32)
                            contacts[:, 0], contacts[:, 1] = np.where(from_left, lp, rp), np.where(from_left, rp, lp)
                            contacts[:, 2], contacts[:, 3] = np.minimum(ai, aj), np.maximum(ai, aj)
                            contacts[:, 4] = table_offsets[index] + ls * len(right) + rs
                            if mode[2] > mode[3]:
                                flip = self.water_slots[contacts[:, 2]] < self.water_slots[contacts[:, 3]]
                                if flip.any():
                                    if not contacts.flags.writeable:
                                        contacts = contacts.copy()
                                    contacts[flip, :4] = contacts[flip][:, [1, 0, 3, 2]]
                            pending[mode].append(contacts)
                            pending_sizes[mode] += len(contacts)
                            self.last_contacts += len(contacts)
                            if pending_sizes[mode] >= chunk:
                                flush(mode)
        for mode in pending:
            flush(mode, final=True)
        return output, replacements
