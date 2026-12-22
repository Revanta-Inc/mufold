"""Fixed-identity Cartesian FastRelax using unified block-pair packing and on-device L-BFGS."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .blocks import BlockScorer
from .kinematics import KinematicMoveMap, kinematic_relax
from .minimization import MinimizationOptions, MinimizationResult, relax
from .packing import PackingOptions, PackingResult, _pack_rotamers, _scores
from .prepare import PreparedSystem
from .restraints import RestraintSet, _as_restraint_set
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


def fast_relax(
    system: PreparedSystem,
    *,
    coordinates: Array | None = None,
    movable: np.ndarray | None = None,
    packable: np.ndarray | None = None,
    restraints: RestraintSet | Callable[[Array], Array] | None = None,
    coordinate_space: Literal["cartesian", "torsion"] = "cartesian",
    move_map: KinematicMoveMap | None = None,
    options: FastRelaxOptions = _DEFAULT_FAST_RELAX_OPTIONS,
    execution_device: Literal["auto", "input", "cpu"] = "auto",
) -> FastRelaxResult:
    """Run fixed-identity Cartesian or torsion-space FastRelax without mutating input arrays."""
    if execution_device not in ("auto", "input", "cpu"):
        raise ValueError("execution_device must be 'auto', 'input', or 'cpu'")
    if coordinate_space not in ("cartesian", "torsion"):
        raise ValueError("coordinate_space must be 'cartesian' or 'torsion'")
    if not isinstance(system.scorer, Beta2016) or system.topology is None:
        raise ValueError("FastRelax requires prepare(..., score_function='beta2016')")
    xyz = jnp.asarray(system.coordinates if coordinates is None else coordinates)
    if xyz.shape != system.coordinates.shape or not np.isfinite(xyz).all():
        raise ValueError("FastRelax coordinates must match the prepared system and be finite")
    movable_mask = np.ones(len(xyz), bool) if movable is None else np.asarray(movable)
    if movable_mask.shape != (len(xyz),) or movable_mask.dtype != bool:
        raise ValueError("movable must be a boolean mask with one entry per atom")
    if coordinate_space == "torsion" and movable is not None:
        raise ValueError("movable is a Cartesian mask; with coordinate_space='torsion' use move_map and packable")
    if coordinate_space == "cartesian" and move_map is not None:
        raise ValueError("move_map needs coordinate_space='torsion'; Cartesian FastRelax takes movable")
    topology = system.topology
    n_residues = len(topology.residue_types)
    packable_mask = np.ones(n_residues, bool) if packable is None else np.asarray(packable).copy()
    if packable_mask.shape != (n_residues,) or packable_mask.dtype != bool:
        raise ValueError("packable must be a boolean mask with one entry per residue")

    input_device = xyz.device
    target_device = jax.devices("cpu")[0] if execution_device == "cpu" else input_device
    blocks = system.blocks if system.blocks is not None else BlockScorer.from_system(topology, system.scorer)
    if execution_device == "cpu":
        blocks = blocks.without_kernels()

    with jax.default_device(target_device):
        xyz_dev = jax.device_put(xyz, target_device)
        local = replace(
            system,
            scorer=jax.device_put(system.scorer, target_device),
            coordinates=xyz_dev,
            blocks=jax.device_put(blocks, target_device),
        )
        for r, (name, mapping) in enumerate(zip(topology.residue_types, topology.atom_maps, strict=True)):
            builder = _residue_builder(name, target_device)
            variable = np.asarray(builder.ids)[~np.asarray(builder.retained)]
            packable_mask[r] &= movable_mask[mapping[variable]].all()

        assert local.blocks is not None
        base_blocks = local.blocks
        weights = local.scorer.weights
        weights_host = np.asarray(weights, np.float64)
        rest_fn = _as_restraint_set(restraints)
        rest_dev = None if rest_fn is None else jax.device_put(rest_fn, target_device)

        def full_score(coords: Array) -> float:
            val = float(_scores(base_blocks, coords[None])[0])
            if rest_dev is not None:
                val += float(rest_dev(coords))
            return val

        initial_energy = full_score(xyz_dev)
        if not np.isfinite(initial_energy):
            raise ValueError("FastRelax initial score is nonfinite")
        best_coordinates = xyz_dev
        best_energy = initial_energy
        best_terms: np.ndarray | None = None
        history: list[FastRelaxStage] = []
        accepted: list[bool] = []
        repeat_energies: list[float] = [initial_energy]

        for repeat in range(options.repeats):
            cur_xyz = best_coordinates
            current_terms = best_terms
            for stage, (pack_fraction, minimize_fraction) in enumerate(options.schedule):
                pack_weights = weights.at[1].set(weights[1] * pack_fraction)
                pack_scorer = eqx.tree_at(lambda s: s.weights, local.scorer, pack_weights)
                pack_system = replace(local, scorer=pack_scorer, coordinates=cur_xyz)
                seed = (options.packing.seed + repeat * len(options.schedule) + stage) % 2**32
                packing_options = replace(options.packing, seed=seed)
                current_energy = (
                    float(np.dot(np.asarray(pack_weights, np.float64), current_terms))
                    if current_terms is not None
                    else None
                )
                rotamers = build_rotamers(pack_system, packable=packable_mask)
                packed = _pack_rotamers(pack_system, cur_xyz, rotamers, packing_options, current_energy=current_energy)

                min_weights = weights.at[1].set(weights[1] * minimize_fraction)
                min_scorer = eqx.tree_at(lambda s: s.weights, local.scorer, min_weights)
                min_system = replace(local, scorer=min_scorer, coordinates=packed.coordinates)
                if coordinate_space == "torsion":
                    minimized = kinematic_relax(
                        min_system,
                        move_map=move_map,
                        restraints=rest_dev,
                        options=options.minimization,
                        execution_device="input",
                    )
                else:
                    minimized = relax(
                        min_system,
                        movable=movable_mask,
                        restraints=rest_dev,
                        options=options.minimization,
                        execution_device="input",
                    )
                cur_xyz = minimized.coordinates
                current_terms = minimized.score_terms
                if rest_dev is not None or current_terms is None or stage == len(options.schedule) - 1:
                    full_energy = full_score(cur_xyz)
                else:
                    full_energy = float(np.dot(weights_host, current_terms))
                if not np.isfinite(full_energy):
                    raise ValueError("FastRelax stage produced a nonfinite full score")
                history.append(
                    FastRelaxStage(repeat, stage, pack_fraction, minimize_fraction, packed, minimized, full_energy)
                )
            improved = full_energy < best_energy
            accepted.append(improved)
            if improved:
                best_coordinates, best_energy = cur_xyz, full_energy
                best_terms = current_terms
            repeat_energies.append(best_energy)

        result = FastRelaxResult(
            best_coordinates,
            best_energy,
            initial_energy,
            tuple(history),
            np.asarray(repeat_energies),
            np.asarray(accepted),
            str(target_device),
        )

    if target_device == input_device:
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
        input_device,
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
