from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._packing_spatial import SpatialPruner
from ._rotamer_hbonds import RotamerHBondBuilder
from ._rotamer_radials import RotamerRadialBuilder
from ._rotamer_waters import RotamerWaterBuilder


def _capacity(count: int) -> int:
    return 1 << max(0, (count - 1).bit_length())


def _shared(path: tuple) -> bool:
    names = [getattr(key, "name", getattr(key, "key", None)) for key in path]
    if "compact_model" in names:
        return any(
            name in {"lj_globals", "elec_globals", "pair_params", "polynomials", "globals", "tables"} for name in names
        )
    # These are physical parameter tables or the original prepared topology.
    # Local masks, indices and water frames vary between residue pairs.
    return any(
        name in {"type_params", "lj_globals", "elec_globals", "pair_params", "polynomials", "globals", "tables"}
        for name in names
    ) or names[-1] in {
        "charges",
        "paths",
        "elec_paths",
        "reference",
        "reference_i",
        "reference_j",
        "reference_radius",
        "water_distance",
        "weights",
    }


@dataclass(frozen=True)
class TableRequest:
    scorer: eqx.Module
    left: int
    right: int
    left_current: bool = False
    right_current: bool = False


class _ScorerBundle(eqx.Module):
    common: tuple[Array, ...]
    varying: tuple[Array, ...]
    shared: tuple[bool, ...] = eqx.field(static=True)
    structure: jax.tree_util.PyTreeDef = eqx.field(static=True)

    def scorer(self, index: Array) -> eqx.Module:
        common, varying = iter(self.common), iter(self.varying)
        leaves = [next(common) if shared else next(varying)[index] for shared in self.shared]
        return jax.tree_util.tree_unflatten(self.structure, leaves)


@partial(jax.jit, static_argnames=("score", "candidate_count"))
def _rotamer_table_scores(
    bundle: _ScorerBundle,
    weights: Array,
    xyz: Array,
    rotamers: Array,
    maps: Array,
    jobs: Array,
    waters: Array | None = None,
    *,
    score: Callable,
    candidate_count: int,
) -> Array:
    def evaluate(job: Array) -> Array:
        model, left, right, left_offset, right_offset, right_count, total, start, _ = job
        indices = jnp.minimum(start + jnp.arange(candidate_count), total - 1)
        return score(
            bundle.scorer(model),
            weights,
            xyz,
            rotamers[left_offset + indices // right_count],
            maps[left],
            rotamers[right_offset + indices % right_count],
            maps[right],
            waters,
        )

    return jax.vmap(evaluate)(jobs).reshape(-1)


@partial(jax.jit, static_argnames=("score", "candidate_count"))
def _rotamer_table_windows(
    bundle: _ScorerBundle,
    weights: Array,
    xyz: Array,
    rotamers: Array,
    maps: Array,
    windows: Array,
    count: Array,
    waters: Array | None = None,
    *,
    score: Callable,
    candidate_count: int,
) -> Array:
    """Run bounded candidate windows without returning to the Python dispatcher."""
    output = jnp.zeros((len(windows), windows.shape[1] * candidate_count), xyz.dtype)

    def step(index: Array, result: Array) -> Array:
        values = _rotamer_table_scores(
            bundle, weights, xyz, rotamers, maps, windows[index], waters, score=score, candidate_count=candidate_count
        )
        return result.at[index].set(values)

    return jax.lax.fori_loop(0, count, step, output).reshape(-1)


@jax.jit
def _gather_table_entries(parts: tuple[Array, ...], indices: Array) -> Array:
    # This small assembly graph may specialize on the number of chunks. The
    # expensive physics executables retain their fixed window/input capacities.
    return jnp.concatenate(parts)[indices]


def _fetch_tables(baseline: Array, energies: Array) -> tuple[np.ndarray, np.ndarray]:
    """The single energy-result transfer after all stage batches are enqueued."""
    return jax.device_get((baseline, energies))


@jax.jit
def _impose_tables(xyz: Array, coordinates: Array, maps: Array, offsets: Array, assignment: Array) -> Array:
    updates = coordinates[offsets[:-1] + assignment, :, :3]
    padded = jnp.pad(xyz, ((0, 1), (0, 0)))
    return padded.at[maps[:-1].reshape(-1)].set(updates.reshape(-1, 3))[: len(xyz)]


class RotamerTableBuilder:
    """Cache chemistry layouts; emit only requested one-/two-body entries."""

    def __init__(
        self, maps: tuple[np.ndarray, ...], n_atoms: int, bucket: Callable, score: Callable, work: Callable
    ) -> None:
        self.maps, self.n_atoms, self.bucket, self.score = maps, n_atoms, bucket, score
        self.work = work
        self.models: dict[int, tuple[eqx.Module, eqx.Module, tuple]] = {}
        self.bundles: dict[tuple[int, ...], tuple[tuple[eqx.Module, ...], _ScorerBundle]] = {}
        self.last_launches = 0
        self.last_tables = 0
        self.last_max_candidates = 0
        self.last_batches = 0
        self.last_bundle_builds = 0
        self.last_zero_tables = 0
        self.last_entries = 0
        self.last_candidate_slots = 0
        self.pruner = SpatialPruner()
        self.last_coordinates: tuple[Array, Array, Array] | None = None
        self.water_builder: RotamerWaterBuilder | None = None
        self.hbond_builder: RotamerHBondBuilder | None = None
        self.radial_builder: RotamerRadialBuilder | None = None
        self.generic_device: jax.Device | None = None
        self.physics_device: jax.Device | None = None

    def impose(self, xyz: Array, assignment: np.ndarray) -> Array:
        if self.last_coordinates is None:
            raise RuntimeError("rotamer tables must be built before imposing an assignment")
        return _impose_tables(xyz, *self.last_coordinates, assignment)

    def _model(self, scorer: eqx.Module) -> tuple[eqx.Module, tuple]:
        key = id(scorer)
        if key not in self.models:
            if len(self.models) >= 4096:
                self.models.pop(next(iter(self.models)))
            model = self.bucket(scorer)
            leaves, structure = jax.tree_util.tree_flatten(model)
            signature = structure, tuple((x.shape, x.dtype) for x in leaves)
            self.models[key] = scorer, model, signature
        _, model, signature = self.models[key]
        return model, signature

    def _bundle(self, models: list[eqx.Module]) -> _ScorerBundle:
        key = tuple(map(id, models))
        if key not in self.bundles:
            self.last_bundle_builds += 1
            paths, structure = jax.tree_util.tree_flatten_with_path(models[0])
            shared = tuple(_shared(path) for path, _ in paths)
            leaves = [jax.tree_util.tree_leaves(model) for model in models]
            common = tuple(value for (_, value), same in zip(paths, shared, strict=True) if same)
            # Fetch only small local topology leaves. Large physical databases
            # and quadratic prepared topology remain shared device arrays.
            varying = jax.device_get(
                tuple(tuple(x for x, same in zip(row, shared, strict=True) if not same) for row in leaves)
            )
            capacity = _capacity(max(len(self.maps), len(models), 16))
            stacked = tuple(
                np.stack([row[k] for row in varying] + [varying[0][k]] * (capacity - len(models)))
                for k in range(len(varying[0]))
            )
            if len(self.bundles) >= 1024:
                self.bundles.pop(next(iter(self.bundles)))
            # Retain the keyed models even when the bounded model cache evicts
            # them, so recycled object IDs cannot select stale chemistry.
            self.bundles[key] = tuple(models), _ScorerBundle(common, tuple(jax.device_put(stacked)), shared, structure)
        return self.bundles[key][1]

    def evaluate(
        self,
        requests: Sequence[TableRequest],
        conformers: Sequence[np.ndarray],
        weights: Array,
        xyz: Array,
        baseline: Array,
        *,
        batch_size: int,
        max_pair_entries: int,
        atom_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[float, tuple[np.ndarray, ...]]:
        self.last_launches, self.last_tables = 0, len(requests)
        self.last_max_candidates = 0
        self.last_batches = 0
        self.last_bundle_builds = 0
        self.last_zero_tables = 0
        self.last_entries = 0
        self.last_candidate_slots = 0
        if not requests:
            return float(jax.device_get(baseline)), ()
        width = max(32, _capacity(max(map(len, self.maps))))
        counts = np.asarray([len(c) for c in conformers] + [1], np.int32)
        rotamer_capacity = _capacity(max(1 + int(counts[:-1].sum()), 128 * len(self.maps)))
        offsets = np.r_[1, 1 + np.cumsum(counts[:-1])].astype(np.int32)
        offsets[-1] = 0  # The dummy right residue of a one-body table.
        dtype = np.result_type(xyz.dtype, *(c.dtype for c in conformers))
        coordinates = np.zeros((rotamer_capacity, width, 3), dtype)
        maps = np.full((len(self.maps) + 1, width), self.n_atoms, np.int32)
        for r, (mapping, coords) in enumerate(zip(self.maps, conformers, strict=True)):
            maps[r, : len(mapping)] = mapping
            coordinates[offsets[r] : offsets[r] + counts[r], : len(mapping)] = coords
        physics_device = xyz.device if self.physics_device is None else self.physics_device
        generic_device = xyz.device if self.generic_device is None else self.generic_device
        rotamers_device, maps_device = jax.device_put((coordinates, maps), generic_device)
        waters = None
        if self.water_builder is not None:
            with jax.default_device(generic_device):
                waters, rotamers_device = self.water_builder(
                    rotamers_device, offsets, counts, jax.device_put(xyz, generic_device)
                )
        physics_rotamers = jax.device_put(rotamers_device, physics_device)
        self.last_coordinates = (
            physics_rotamers,
            jax.device_put(maps, physics_device),
            jax.device_put(offsets, physics_device),
        )
        table_shapes = [
            (1 if r.left_current else int(counts[r.left]), 1 if r.right_current else int(counts[r.right]))
            for r in requests
        ]
        table_sizes = [left * right for left, right in table_shapes]
        table_offsets = np.r_[0, np.cumsum(table_sizes)]
        total = int(table_offsets[-1])
        self.last_entries = total
        hbond_energies, radial_energies, replacements = None, None, {}
        if self.hbond_builder is not None:
            hbond_energies, replacements = self.hbond_builder.evaluate(
                requests, conformers, table_offsets, total, weights, dtype
            )
            self.last_launches += self.hbond_builder.last_launches
        if self.radial_builder is not None:
            radial_energies, replacements = self.radial_builder.evaluate(
                requests, replacements, conformers, offsets, table_offsets, physics_rotamers, total, weights
            )
            self.last_launches += self.radial_builder.last_launches
        pair_entries = sum(
            size for size, request in zip(table_sizes, requests, strict=True) if request.right < len(self.maps)
        )
        if pair_entries > max_pair_entries:
            raise ValueError("packing pair entries exceed max_pair_entries")
        xyz, weights = jax.device_put((xyz, weights), generic_device)
        with jax.default_device(generic_device):
            parts, part_offset = [jnp.zeros(1, xyz.dtype)], 1
            gather = np.empty(total, np.int32)
            groups: dict[tuple, list[tuple[int, eqx.Module]]] = defaultdict(list)
            work_estimates = []
            for index, request in enumerate(requests):
                scorer = replacements.get(index, request.scorer)
                zero = self.pruner.is_zero(scorer)
                if not zero and atom_bounds is not None:
                    scorer = self.pruner(scorer, *atom_bounds)
                    zero = self.pruner.is_zero(scorer)
                work_estimates.append(1 if zero else self.work(scorer))
                if zero:
                    self.last_zero_tables += 1
                    gather[table_offsets[index] : table_offsets[index + 1]] = 0
                    continue
                model, signature = self._model(scorer)
                groups[signature].append((index, model))
            for group in groups.values():
                bundle = self._bundle([model for _, model in group])
                work = _capacity(max(work_estimates[index] for index, _ in group))
                work_limit = 262_144
                candidates = min(batch_size, 32, max(1, work_limit // work))
                candidates = min(candidates, _capacity(max(table_sizes[index] for index, _ in group)))
                candidates = 1 << (candidates.bit_length() - 1)
                parallel = min(16, max(1, batch_size // candidates), max(1, work_limit // (work * candidates)))
                parallel = 1 << (parallel.bit_length() - 1)
                self.last_max_candidates = max(self.last_max_candidates, parallel * candidates)
                jobs = []
                for model_index, (index, _) in enumerate(group):
                    request = requests[index]
                    for start in range(0, table_sizes[index], candidates):
                        jobs.append(
                            (
                                model_index,
                                request.left,
                                request.right,
                                offsets[request.left] + (counts[request.left] - 1 if request.left_current else 0),
                                offsets[request.right] + (counts[request.right] - 1 if request.right_current else 0),
                                table_shapes[index][1],
                                table_sizes[index],
                                start,
                                table_offsets[index],
                            )
                        )
                jobs.sort(key=lambda job: (job[7], job[0]))
                parallel = min(parallel, _capacity(len(jobs)))
                windows = []
                window_capacity = 64
                for start in range(0, len(jobs), parallel):
                    window = jobs[start : start + parallel]
                    for row, job in enumerate(window):
                        count = min(candidates, job[6] - job[7])
                        offset = job[8] + job[7]
                        gather[offset : offset + count] = part_offset + row * candidates + np.arange(count)
                    # Padding uses finite real coordinates. Only the gather map's
                    # valid entries contribute to the final sparse table vector.
                    window += [jobs[0]] * (parallel - len(window))
                    windows.append(window)
                    part_offset += parallel * candidates
                    self.last_batches += 1
                    self.last_candidate_slots += parallel * candidates
                    if len(windows) == window_capacity or start + parallel >= len(jobs):
                        count = len(windows)
                        windows += [windows[0]] * (window_capacity - count)
                        part = _rotamer_table_windows(
                            bundle,
                            weights,
                            xyz,
                            rotamers_device,
                            maps_device,
                            np.asarray(windows, np.int32),
                            np.int32(count),
                            waters,
                            score=self.score,
                            candidate_count=candidates,
                        )
                        parts.append(part)
                        part_offset += (window_capacity - count) * parallel * candidates
                        self.last_launches += 1
                        windows = []
            output = _gather_table_entries(tuple(parts), jnp.asarray(gather))
        generic_output = None
        if generic_device != physics_device:
            generic_output = output
            with jax.default_device(physics_device):
                output = jnp.zeros(total, xyz.dtype) if hbond_energies is None else hbond_energies[:total]
        elif hbond_energies is not None:
            output += hbond_energies[:total]
        host_reduce = self.radial_builder is not None and self.radial_builder.stage_host_reduce
        if radial_energies is not None and not host_reduce:
            output += radial_energies[:total]
        if self.radial_builder is not None and host_reduce:
            payload = jnp.concatenate((output, *(value for _, value in self.radial_builder.pending_values)))
            baseline_host, packed = _fetch_tables(baseline, payload)
            dense = packed[:total]
            if generic_output is not None:
                dense = dense + np.asarray(generic_output)
            energies = self.radial_builder.reduce(dense, packed[total:])
        else:
            baseline_host, energies = _fetch_tables(baseline, output)
            if generic_output is not None:
                energies = energies + np.asarray(generic_output)
        energies = np.asarray(energies[:total], np.float64)
        if not np.isfinite(energies).all():
            raise ValueError("rotamer scoring produced nonfinite energies")
        tables = tuple(
            energies[table_offsets[k] : table_offsets[k + 1]].reshape(table_shapes[k]) for k, r in enumerate(requests)
        )
        return float(baseline_host), tables
