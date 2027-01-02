"""Gaussian Bayesian optimization for discrete protein sequence design."""

from .basis import AABasis, build_aa_basis
from .optimizer import BOConfig, BOResult, bayesian_optimize, stop_on_convergence
from .portfolio import ParetoPoint, hypervolume_2d, pareto_front_indices
from .telemetry import StructureTelemetryAdapter, TelemetryBatch, adapt_objective

__all__ = [
    "AABasis",
    "BOConfig",
    "BOResult",
    "ParetoPoint",
    "StructureTelemetryAdapter",
    "TelemetryBatch",
    "adapt_objective",
    "bayesian_optimize",
    "build_aa_basis",
    "hypervolume_2d",
    "pareto_front_indices",
    "stop_on_convergence",
]
