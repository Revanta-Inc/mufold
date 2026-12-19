import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from tensorferry import Pending

from mufold.atom_array import AtomArrayStack, connect_via_residue_names, filter_amino_acids
from mufold.job import Assembly as MuFoldAssembly
from mufold.models.bioemu2._structure import Frames, atom_stack, frame_arrays
from mufold.models.bioemu2.data import Assembly, JobFeatures
from mufold.models.bioemu2.model import BioEmu2
from mufold.models.bioemu2.physicality import (
    PhysicalityFilterMode,
    PhysicalityReport,
    _select_expected_extra_bonds,
    check_allatom_physicality,
)
from mufold.models.bioemu2.potentials import Potential
from mufold.models.bioemu2.predict import EmbeddedSystem, _inputs, _model_bundle, _sample_executable, embed
from mufold.models.bioemu2.sampler import SamplerConfig, sampler_from_preset
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold.nn.stages import partition_params
from mufold.padding import PadTo
from mufold.soft import SoftInputs

logger = logging.getLogger(__name__)


def _positive_integer(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _lag(lag_time_ns: float) -> float:
    if not np.isfinite(lag_time_ns) or lag_time_ns <= 0:
        raise ValueError("lag_time_ns must be finite and positive")
    ps = float(lag_time_ns) * 1000
    if not float(np.finfo(np.float32).tiny) <= ps <= float(np.finfo(np.float32).max):
        raise ValueError("lag_time_ns cannot be represented as a positive float32 picosecond lag")
    return ps


@dataclass(frozen=True, slots=True)
class Trajectory:
    """A time-ordered AtomArrayStack, frame times in picoseconds, and an optional report."""

    atoms: AtomArrayStack
    time_ps: np.ndarray
    physicality: PhysicalityReport | None = None

    def __len__(self) -> int:
        return self.atoms.stack_depth()

    @property
    def coordinates(self) -> np.ndarray:
        return self.atoms.coord


def join_trajectory_steps(step_frames: Sequence[Frames], *, lag_time_ns: float) -> list[Trajectory]:
    """Transpose [step][trajectory] into separate trajectories, including time-zero frames."""
    ps = _lag(lag_time_ns)
    if not step_frames:
        raise ValueError("step_frames must contain at least one frame")
    atoms, first = frame_arrays(step_frames[0])
    coordinates = [first]
    for frames in step_frames[1:]:
        _, current = frame_arrays(frames, reference=atoms)
        if len(current) != len(first):
            raise ValueError(f"every step must contain {len(first)} frames")
        coordinates.append(current)
    times = ps * np.arange(len(step_frames), dtype=np.float64)
    if not np.isfinite(times).all():
        raise ValueError("trajectory frame times overflow picoseconds")
    joined = np.stack(coordinates, axis=1)
    return [Trajectory(atom_stack(atoms, frames), times.copy()) for frames in joined]


def _report_trajectory_physicality(trajectories: list[Trajectory]) -> list[Trajectory]:
    atoms = trajectories[0].atoms[0]
    selected = np.flatnonzero(filter_amino_acids(atoms))
    if not len(selected):
        logger.info("Trajectory physicality report skipped because the system has no protein atoms")
        return [
            replace(
                t,
                physicality=PhysicalityReport(
                    np.ones(len(t), bool), [None] * len(t), PhysicalityFilterMode.HIGH_QUALITY, checked=False
                ),
            )
            for t in trajectories
        ]
    standard = {(min(int(i), int(j)), max(int(i), int(j))) for i, j, _ in connect_via_residue_names(atoms).as_array()}
    declared = (
        set()
        if atoms.bonds is None
        else {(min(int(i), int(j)), max(int(i), int(j))) for i, j, _ in atoms.bonds.as_array()}
    )
    extra = _select_expected_extra_bonds(declared - standard, selected, len(atoms))
    counts, reasons = Counter(), Counter()
    physical, total = 0, 0
    reported = []
    for trajectory in trajectories:
        passed, stats, failures = check_allatom_physicality(
            trajectory.atoms[:, selected],
            mode=PhysicalityFilterMode.HIGH_QUALITY,
            expected_extra_bonds=extra,
        )
        physical += int(passed.sum())
        total += len(passed)
        counts.update({name: int(values.sum()) for name, values in stats.items() if values.any()})
        reasons.update(reason for reason in failures if reason is not None)
        report = PhysicalityReport(passed, failures, PhysicalityFilterMode.HIGH_QUALITY, stats=stats)
        reported.append(replace(trajectory, physicality=report))
    message = (
        f"Trajectory physicality report: {physical}/{total} frames passed high_quality thresholds "
        "with UFF bond windows; "
        f"violation totals: {dict(counts)}"
    )
    if physical == total:
        logger.info(message)
    else:
        logger.warning("%s; first failure reasons: %s. All frames are retained.", message, dict(reasons))
    return reported


def propagate_with_embeddings(
    model: BioEmu2 | Pending[BioEmu2],
    embeddings: EmbeddedSystem,
    *,
    x0: Frames,
    lag_time_ns: float,
    num_samples: int | None = None,
    batch_size: int | None = None,
    key: jax.Array | int = 0,
    sampling_steps: int = 200,
    sampler: SamplerConfig | str = "edm",
    sampler_precision: Precision | None = None,
    potentials: Sequence[Potential] | None = None,
) -> AtomArrayStack:
    _lag(lag_time_ns)
    shape = model.shape if isinstance(model, Pending) else model
    if shape.config != embeddings.config:
        raise ValueError("embeddings and propagation model must have the same configuration")
    if embeddings.mode != "equilibrium" or not shape.config.use_dynamics_conditioning:
        raise ValueError("propagation needs equilibrium embeddings and a dynamics-conditioned checkpoint")
    atoms, coordinates = frame_arrays(x0, reference=embeddings.prepared.atom_array)
    if not np.isfinite(coordinates).all():
        raise ValueError("starting coordinates must be finite")
    if num_samples is not None:
        _positive_integer(num_samples, "num_samples")
        if len(coordinates) != 1:
            raise ValueError("num_samples requires a single starting frame")
        coordinates = np.repeat(coordinates, num_samples, axis=0)
    if batch_size is not None:
        _positive_integer(batch_size, "batch_size")
    batch_size = min(batch_size or len(coordinates), len(coordinates))
    settings = sampler if isinstance(sampler, SamplerConfig) else sampler_from_preset(sampler)
    if settings.resampling:
        group = settings.resampling_group_size or len(coordinates)
        if group < len(coordinates) and batch_size < len(coordinates) and batch_size % group:
            raise ValueError("batch_size must be a multiple of resampling_group_size")
        for start in range(0, len(coordinates), group):
            block = coordinates[start : start + group]
            if not np.array_equal(block, np.broadcast_to(block[:1], block.shape)):
                raise ValueError("resampling requires identical starting frames within every group")
    padded_prepared = embeddings.padded_prepared
    _, _, _, rng, options, _, _, _ = _inputs(
        shape,
        padded_prepared,
        key=key,
        mode="equilibrium",
        sampling_steps=sampling_steps,
        sampler=settings,
        sampler_precision=sampler_precision,
        starting_coordinates=coordinates[0],
        lag_time_ns=lag_time_ns,
        potentials=None if potentials is None else tuple(potentials),
        kernel="xla",  # The reusable trunk has already run with its requested kernel.
    )
    options["propagate"] = True
    loaded = None
    endpoints = []
    for index, start in enumerate(range(0, len(coordinates), batch_size)):
        chunk = coordinates[start : start + batch_size]
        padded = np.zeros((len(chunk), padded_prepared.n_allocated_atom, 3), np.float32)
        padded[:, padded_prepared.atom_mask] = chunk
        centered = np.zeros_like(padded)
        centered[:, padded_prepared.atom_mask] = chunk - chunk.mean(axis=1, keepdims=True)
        features = embeddings.features | {
            "coords": jnp.asarray(padded),
            "coords_cond": jnp.asarray(centered),
            "dt": jnp.asarray(_lag(lag_time_ns), jnp.float32),
            "is_dynamics_conditioned": jnp.asarray(True),
        }
        chunk_key = jax.random.fold_in(rng, index)
        chunk_options = options | {"num_samples": len(chunk)}
        executable = _sample_executable(shape, features, embeddings.trunk, chunk_key, chunk_options)
        if loaded is None:
            loaded = model.result() if isinstance(model, Pending) else model
        params, _ = partition_params(_model_bundle(loaded, options))
        result = executable(params, features, embeddings.trunk, chunk_key)
        result = np.asarray(hpf_jax.to_numpy(result))[:, padded_prepared.atom_mask]
        if not np.isfinite(result).all():
            raise ValueError("propagation produced non-finite endpoint coordinates")
        endpoints.append(result)
    return atom_stack(atoms, np.concatenate(endpoints))


def propagate(
    model: BioEmu2 | Pending[BioEmu2],
    job: Assembly | MuFoldAssembly | JobFeatures,
    *,
    x0: Frames,
    lag_time_ns: float,
    recycling_steps: int | None = None,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
    **options: Any,
) -> AtomArrayStack:
    _lag(lag_time_ns)
    embeddings = embed(
        model,
        job,
        recycling_steps=recycling_steps,
        kernel=kernel,
        precision=precision,
        mode="equilibrium",
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )
    return propagate_with_embeddings(model, embeddings, x0=x0, lag_time_ns=lag_time_ns, **options)


def simulate_trajectory_with_embeddings(
    model: BioEmu2 | Pending[BioEmu2],
    embeddings: EmbeddedSystem,
    *,
    x0: Frames,
    lag_time_ns: float,
    num_trajectory_steps: int,
    key: jax.Array | int = 0,
    sampler: SamplerConfig | str = "edm",
    display_propagation_progress: bool = False,
    **options: Any,
) -> list[Trajectory]:
    _positive_integer(num_trajectory_steps, "num_trajectory_steps")
    _lag(lag_time_ns)
    settings = sampler if isinstance(sampler, SamplerConfig) else sampler_from_preset(sampler)
    if settings.resampling:
        raise ValueError("multi-step trajectory simulation does not support samplers with resampling enabled")
    atoms, coordinates = frame_arrays(x0, reference=embeddings.prepared.atom_array)
    if not np.isfinite(coordinates).all():
        raise ValueError("starting coordinates must be finite")
    frames = [atom_stack(atoms, coordinates)]
    num_samples = options.pop("num_samples", None)
    if num_samples is not None:
        _positive_integer(num_samples, "num_samples")
        if len(coordinates) != 1:
            raise ValueError("num_samples requires a single starting frame")
        coordinates = np.repeat(coordinates, num_samples, axis=0)
        frames = [atom_stack(atoms, coordinates)]
    rng = jax.random.key(key) if isinstance(key, int) else key
    # Prepare default terms once for the full rollout.
    if settings.algorithm != "edm" and options.get("potentials") is None:
        from mufold.models.bioemu2.potentials import get_default_potentials

        options = options | {"potentials": get_default_potentials(embeddings.prepared)}
    for step in range(num_trajectory_steps):
        frames.append(
            propagate_with_embeddings(
                model,
                embeddings,
                x0=frames[-1],
                lag_time_ns=lag_time_ns,
                key=jax.random.fold_in(rng, step),
                sampler=settings,
                **options,
            )
        )
        if display_propagation_progress:
            logger.info("Propagating %d/%d", step + 1, num_trajectory_steps)
    return _report_trajectory_physicality(join_trajectory_steps(frames, lag_time_ns=lag_time_ns))


def simulate_trajectory(
    model: BioEmu2 | Pending[BioEmu2],
    job: Assembly | JobFeatures,
    *,
    x0: Frames,
    lag_time_ns: float,
    num_trajectory_steps: int,
    recycling_steps: int | None = None,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    sampler: SamplerConfig | str = "edm",
    **options: Any,
) -> list[Trajectory]:
    """Embed once, then simulate independent trajectories from one or more AtomArray frames."""
    _positive_integer(num_trajectory_steps, "num_trajectory_steps")
    _lag(lag_time_ns)
    settings = sampler if isinstance(sampler, SamplerConfig) else sampler_from_preset(sampler)
    if settings.resampling:
        raise ValueError("multi-step trajectory simulation does not support samplers with resampling enabled")
    embeddings = embed(
        model, job, recycling_steps=recycling_steps, kernel=kernel, precision=precision, mode="equilibrium"
    )
    return simulate_trajectory_with_embeddings(
        model,
        embeddings,
        x0=x0,
        lag_time_ns=lag_time_ns,
        num_trajectory_steps=num_trajectory_steps,
        sampler=settings,
        **options,
    )
