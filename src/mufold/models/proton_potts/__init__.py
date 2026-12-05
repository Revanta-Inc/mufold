from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mufold.models.proton_potts.alphabet import TOKENS, decode, encode
    from mufold.models.proton_potts.bias import ProtonPottsMutationBias
    from mufold.models.proton_potts.design import PHDesignCriteria, PHDesignOutput, PHDesignSet, PottsMPNNPHEngine
    from mufold.models.proton_potts.input import ProtonInput, from_atom_array, from_cif
    from mufold.models.proton_potts.labeler import LabelCall, ProtonLabeler, load_labeler
    from mufold.models.proton_potts.loss import AcidOnLoss
    from mufold.models.proton_potts.model import (
        PottsContext,
        ProtonPottsMPNN,
        candidate_energies,
        energy,
        expected_energy,
        load_model,
        mutation_deltas,
    )
    from mufold.models.proton_potts.potts import PlacementPin, gibbs_sample

_MODULES = {
    "alphabet": ("TOKENS", "decode", "encode"),
    "bias": ("ProtonPottsMutationBias",),
    "design": ("PHDesignCriteria", "PHDesignOutput", "PHDesignSet", "PottsMPNNPHEngine"),
    "input": ("ProtonInput", "from_atom_array", "from_cif"),
    "labeler": ("LabelCall", "ProtonLabeler", "load_labeler"),
    "loss": ("AcidOnLoss",),
    "model": (
        "PottsContext",
        "ProtonPottsMPNN",
        "candidate_energies",
        "energy",
        "expected_energy",
        "load_model",
        "mutation_deltas",
    ),
    "potts": ("PlacementPin", "gibbs_sample"),
}


def __getattr__(name: str) -> Any:
    # Keep offline conversion independent of GPU initialization in mufold.models.mpnn.
    for module, names in _MODULES.items():
        if name in names:
            value = getattr(import_module(f"mufold.models.proton_potts.{module}"), name)
            globals()[name] = value
            return value
    raise AttributeError(name)


__all__ = [
    "TOKENS",
    "AcidOnLoss",
    "LabelCall",
    "PHDesignCriteria",
    "PHDesignOutput",
    "PHDesignSet",
    "PlacementPin",
    "PottsContext",
    "PottsMPNNPHEngine",
    "ProtonInput",
    "ProtonLabeler",
    "ProtonPottsMPNN",
    "ProtonPottsMutationBias",
    "candidate_energies",
    "decode",
    "encode",
    "energy",
    "expected_energy",
    "from_atom_array",
    "from_cif",
    "gibbs_sample",
    "load_labeler",
    "load_model",
    "mutation_deltas",
]
