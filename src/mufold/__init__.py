from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .alphabet import AMINO_ACIDS, AMINO_ACIDS_WITH_X
    from .api import predict
    from .ccd import Component
    from .job import (
        DNA,
        MSA,
        RNA,
        Assembly,
        AssemblyComponent,
        AtomRef,
        Bond,
        Entry,
        Job,
        Ligand,
        Modification,
        Polymer,
        Protein,
        Template,
    )
    from .msa_server import fetch_msas
    from .padding import PadTo
    from .prediction import ConfidenceOutputs
    from .schema import (
        JobInput,
        PredictionJob,
        PredictionJobInput,
        PredictionOptions,
        PredictionOutputOptions,
        TrajectoryFileStart,
        TrajectoryJob,
        TrajectoryJobInput,
        TrajectoryOptions,
        TrajectoryOutputOptions,
        TrajectorySampleStart,
    )
    from .soft import RoundedResidue, SoftInputs, SoftSequence

__all__ = [
    "AMINO_ACIDS",
    "AMINO_ACIDS_WITH_X",
    "DNA",
    "MSA",
    "RNA",
    "Assembly",
    "AssemblyComponent",
    "AtomRef",
    "Bond",
    "Component",
    "ConfidenceOutputs",
    "Entry",
    "Job",
    "JobInput",
    "Ligand",
    "Modification",
    "PadTo",
    "Polymer",
    "PredictionJob",
    "PredictionJobInput",
    "PredictionOptions",
    "PredictionOutputOptions",
    "Protein",
    "RoundedResidue",
    "SoftInputs",
    "SoftSequence",
    "Template",
    "TrajectoryFileStart",
    "TrajectoryJob",
    "TrajectoryJobInput",
    "TrajectoryOptions",
    "TrajectoryOutputOptions",
    "TrajectorySampleStart",
    "fetch_msas",
    "predict",
]

_MODULES = {
    "AMINO_ACIDS": ".alphabet",
    "AMINO_ACIDS_WITH_X": ".alphabet",
    "Assembly": ".job",
    "AssemblyComponent": ".job",
    "AtomRef": ".job",
    "Bond": ".job",
    "Component": ".ccd",
    "ConfidenceOutputs": ".prediction",
    "DNA": ".job",
    "Entry": ".job",
    "Job": ".job",
    "JobInput": ".schema",
    "Ligand": ".job",
    "MSA": ".job",
    "Modification": ".job",
    "PadTo": ".padding",
    "Polymer": ".job",
    "PredictionJob": ".schema",
    "PredictionJobInput": ".schema",
    "PredictionOptions": ".schema",
    "PredictionOutputOptions": ".schema",
    "Protein": ".job",
    "RNA": ".job",
    "RoundedResidue": ".soft",
    "SoftInputs": ".soft",
    "SoftSequence": ".soft",
    "Template": ".job",
    "TrajectoryFileStart": ".schema",
    "TrajectoryJob": ".schema",
    "TrajectoryJobInput": ".schema",
    "TrajectoryOptions": ".schema",
    "TrajectoryOutputOptions": ".schema",
    "TrajectorySampleStart": ".schema",
    "fetch_msas": ".msa_server",
    "predict": ".api",
}


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
