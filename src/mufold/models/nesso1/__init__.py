import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mufold.models.nesso1.data import Assembly, Ligand, Protein, features_for_job
    from mufold.models.nesso1.predict import (
        Model,
        Prediction,
        affinity_of_sequence,
        load_model,
        load_model_async,
        predict,
    )

__all__ = [
    "Assembly",
    "Ligand",
    "Model",
    "Prediction",
    "Protein",
    "affinity_of_sequence",
    "features_for_job",
    "load_model",
    "load_model_async",
    "predict",
]

_EXPORTS = {
    "Assembly": ("mufold.models.nesso1.data", "Assembly"),
    "Ligand": ("mufold.models.nesso1.data", "Ligand"),
    "Model": ("mufold.models.nesso1.predict", "Model"),
    "Prediction": ("mufold.models.nesso1.predict", "Prediction"),
    "Protein": ("mufold.models.nesso1.data", "Protein"),
    "affinity_of_sequence": ("mufold.models.nesso1.predict", "affinity_of_sequence"),
    "features_for_job": ("mufold.models.nesso1.data", "features_for_job"),
    "load_model": ("mufold.models.nesso1.predict", "load_model"),
    "load_model_async": ("mufold.models.nesso1.predict", "load_model_async"),
    "predict": ("mufold.models.nesso1.predict", "predict"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
