from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("mufold")
except PackageNotFoundError:
    __version__ = "0.0.0"

if TYPE_CHECKING:
    from .alphabet import AMINO_ACIDS, AMINO_ACIDS_WITH_X
    from .atom_array import AtomArray
    from .ccd import Component
    from .job import DNA, RNA, Assembly, Bond, Entry, Ligand, Modification, Polymer, Protein, Template
    from .msa_server import fetch_msas
    from .padding import PadTo
    from .prediction import ConfidenceOutputs
    from .soft import RoundedResidue, SoftInputs, SoftSequence

__all__ = [
    "AMINO_ACIDS",
    "AMINO_ACIDS_WITH_X",
    "DNA",
    "RNA",
    "Assembly",
    "AtomArray",
    "Bond",
    "Component",
    "ConfidenceOutputs",
    "Entry",
    "Ligand",
    "Modification",
    "PadTo",
    "Polymer",
    "Protein",
    "RoundedResidue",
    "SoftInputs",
    "SoftSequence",
    "Template",
    "__version__",
    "fetch_msas",
]

_MODULES = {
    "AMINO_ACIDS": ".alphabet",
    "AMINO_ACIDS_WITH_X": ".alphabet",
    "Assembly": ".job",
    "AtomArray": ".atom_array",
    "Bond": ".job",
    "Component": ".ccd",
    "ConfidenceOutputs": ".prediction",
    "DNA": ".job",
    "Entry": ".job",
    "Ligand": ".job",
    "Modification": ".job",
    "PadTo": ".padding",
    "Polymer": ".job",
    "Protein": ".job",
    "RNA": ".job",
    "RoundedResidue": ".soft",
    "SoftInputs": ".soft",
    "SoftSequence": ".soft",
    "Template": ".job",
    "fetch_msas": ".msa_server",
}


def __getattr__(name: str) -> Any:
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
