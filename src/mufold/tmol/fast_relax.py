from dataclasses import dataclass, field, replace
from math import isfinite

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._execution import ExecutionDevice, system_on_device
from ._execution import execution_device as select_execution_device
from .minimization import MinimizationOptions, MinimizationResult, relax
from .packing import PackingOptions, PackingResult, _pack_rotamers, _scores
from .prepare import PreparedSystem
from .rotamers import _residue_builder, build_rotamers
from .scoring import Beta2016

# Jack Maguire's MonomerRelax2019 fractions, from the pinned native workflow.
DEFAULT_RELAX_SCHEDULE = ((0.040, 0.051), (0.265, 0.280), (0.559, 0.581), (1.0, 1.0))


@dataclass(frozen=True)
class FastRelaxOptions:
    repeats: int = 2
    schedule: tuple[tuple[float, float], ...] = DEFAULT_RELAX_SCHEDULE
    packing: PackingOptions = field(default_factory=PackingOptions)
    minimization: MinimizationOptions = field(default_factory=MinimizationOptions)

    def __post_init__(self) -> None:
        if type(self.repeats) is not int or self.repeats < 1:
            raise ValueError("FastRelax repeats must be a positive integer")
        if not self.schedule or any(
            len(stage) != 2 or any(not isfinite(x) or x < 0 for x in stage) for stage in self.schedule
        ):
            raise ValueError("FastRelax schedule requires finite nonnegative pack/minimize fractions")
        if self.schedule[-1][1] != 1:
            raise ValueError("the final FastRelax stage must restore the full repulsive weight")
        if not isinstance(self.packing, PackingOptions) or not isinstance(self.minimization, MinimizationOptions):
            raise TypeError("FastRelax requires PackingOptions and MinimizationOptions")


@dataclass(frozen=True)
class FastRelaxStage:
    repeat: int
    stage: int
    pack_fraction: float
    minimize_fraction: float
    packing: PackingResult
    minimization: MinimizationResult
    full_energy: float


@dataclass(frozen=True)
class FastRelaxResult:
    coordinates: Array
    energy: float
    initial_energy: float
    stages: tuple[FastRelaxStage, ...]
    repeat_energies: np.ndarray
    accepted_repeats: np.ndarray
    execution_device: str = "unknown"


_DEFAULT_FAST_RELAX_OPTIONS = FastRelaxOptions()


_weight_terms = jax.jit(lambda weights, terms: jnp.dot(weights, terms))


def fast_relax(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    movable: np.ndarray | None = None,
    packable: np.ndarray | None = None,
    options: FastRelaxOptions = _DEFAULT_FAST_RELAX_OPTIONS,
    execution_device: ExecutionDevice = "auto",
) -> FastRelaxResult:
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    device = select_execution_device(xyz, execution_device)
    with jax.default_device(device):
        local = (
            system
            if system.scorer.nonbonded.charges.device == device and system.scorer.weights.device == device
            else system_on_device(system, xyz, device)
        )
        result = _fast_relax(
            local,
            coordinates=jax.device_put(xyz, device),
            movable=movable,
            packable=packable,
            options=options,
            hybrid=execution_device in ("auto", "hybrid") and device.platform == "mps",
        )
    if device == xyz.device:
        return result
    xyz_out, stage_arrays = jax.device_put(
        (
            result.coordinates,
            tuple(
                (
                    s.packing.coordinates,
                    s.minimization.coordinates,
                    s.minimization.gradient,
                    s.minimization.coordinate_history,
                )
                for s in result.stages
            ),
        ),
        xyz.device,
    )
    stages = tuple(
        replace(
            stage,
            packing=replace(stage.packing, coordinates=arrays[0]),
            minimization=replace(
                stage.minimization, coordinates=arrays[1], gradient=arrays[2], coordinate_history=arrays[3]
            ),
        )
        for stage, arrays in zip(result.stages, stage_arrays, strict=True)
    )
    return replace(result, coordinates=xyz_out, stages=stages)


def _fast_relax(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    movable: np.ndarray | None = None,
    packable: np.ndarray | None = None,
    options: FastRelaxOptions = _DEFAULT_FAST_RELAX_OPTIONS,
    hybrid: bool = False,
) -> FastRelaxResult:
    """Run fixed-identity Cartesian FastRelax without changing input arrays."""
    if not isinstance(system.scorer, Beta2016) or system.topology is None:
        raise ValueError("FastRelax requires prepare(..., score_function='beta2016')")
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    if xyz.shape != system.coordinates.shape or not np.isfinite(xyz).all():
        raise ValueError("FastRelax coordinates must match the prepared system and be finite")
    movable = np.ones(len(xyz), bool) if movable is None else np.asarray(movable)
    if movable.shape != (len(xyz),) or movable.dtype != bool:
        raise ValueError("movable must be a boolean mask with one entry per atom")
    topology = system.topology
    n_residues = len(topology.residue_types)
    packable = np.ones(n_residues, bool) if packable is None else np.asarray(packable).copy()
    if packable.shape != (n_residues,) or packable.dtype != bool:
        raise ValueError("packable must be a boolean mask with one entry per residue")
    reference_device = jax.devices("cpu")[0] if hybrid else xyz.device
    for r, (name, mapping) in enumerate(zip(topology.residue_types, topology.atom_maps, strict=True)):
        builder = _residue_builder(name, reference_device)
        variable = np.asarray(builder.ids)[~np.asarray(builder.retained)]
        packable[r] &= movable[mapping[variable]].all()
    best_coordinates = xyz
    reference_scorer = system_on_device(system, xyz, reference_device).scorer if hybrid else system.scorer

    def full_score(coordinates: Array) -> float:
        with jax.default_device(reference_device):
            return float(_scores(reference_scorer, jax.device_put(coordinates, reference_device)[None])[0])

    initial_energy = full_score(xyz)
    if not np.isfinite(initial_energy):
        raise ValueError("FastRelax initial score is nonfinite")
    best_energy = initial_energy
    best_terms = None
    history, accepted, repeat_energies = [], [], [initial_energy]
    weights = system.scorer.weights
    for repeat in range(options.repeats):
        xyz = best_coordinates
        current_terms = best_terms
        for stage, (pack_fraction, minimize_fraction) in enumerate(options.schedule):
            pack_scorer = eqx.tree_at(lambda s: s.weights, system.scorer, weights.at[1].set(weights[1] * pack_fraction))
            pack_system = replace(system, scorer=pack_scorer, coordinates=xyz)
            seed = (options.packing.seed + repeat * len(options.schedule) + stage) % 2**32
            packing_options = replace(options.packing, seed=seed)
            current_energy = None
            if current_terms is not None:
                with jax.default_device(reference_device):
                    current_energy = float(
                        _weight_terms(jax.device_put(pack_scorer.weights, reference_device), current_terms)
                    )
            if hybrid:
                cpu = jax.devices("cpu")[0]
                cpu_system = system_on_device(pack_system, xyz, cpu)
                with jax.default_device(cpu):
                    rotamers = build_rotamers(cpu_system, packable=packable)
            else:
                rotamers = build_rotamers(pack_system, packable=packable)
            packed = _pack_rotamers(pack_system, xyz, rotamers, packing_options, current_energy=current_energy)
            min_scorer = eqx.tree_at(
                lambda s: s.weights, system.scorer, weights.at[1].set(weights[1] * minimize_fraction)
            )
            minimized = relax(
                replace(system, scorer=min_scorer, coordinates=packed.coordinates),
                movable=movable,
                options=options.minimization,
                execution_device="cpu" if hybrid else "input",
            )
            xyz = minimized.coordinates
            current_terms = minimized.score_terms
            if current_terms is None or stage == len(options.schedule) - 1:
                full_energy = full_score(xyz)
            else:
                with jax.default_device(reference_device):
                    full_energy = float(_weight_terms(jax.device_put(weights, reference_device), current_terms))
            if not np.isfinite(full_energy):
                raise ValueError("FastRelax stage produced a nonfinite full score")
            history.append(
                FastRelaxStage(repeat, stage, pack_fraction, minimize_fraction, packed, minimized, full_energy)
            )
        improved = full_energy < best_energy
        accepted.append(improved)
        if improved:
            best_coordinates, best_energy = xyz, full_energy
            best_terms = current_terms
        repeat_energies.append(best_energy)
    return FastRelaxResult(
        best_coordinates,
        best_energy,
        initial_energy,
        tuple(history),
        np.asarray(repeat_energies),
        np.asarray(accepted),
        (
            f"packing={xyz.device}, residual={history[-1].packing.residual_execution_device}, "
            f"rotamers={history[-1].packing.rotamer_execution_device}, "
            f"minimization={history[-1].minimization.execution_device}"
        )
        if hybrid
        else str(xyz.device),
    )
