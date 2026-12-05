import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mufold.models.alphafold2.inference import JobFeatures, Prediction, features_for_job, load_model, predict

__all__ = [
    "JobFeatures",
    "Prediction",
    "features_for_job",
    "load_model",
    "predict",
]

_EXPORTS = {
    "JobFeatures": ("mufold.models.alphafold2.inference", "JobFeatures"),
    "Prediction": ("mufold.models.alphafold2.inference", "Prediction"),
    "features_for_job": ("mufold.models.alphafold2.inference", "features_for_job"),
    "load_model": ("mufold.models.alphafold2.inference", "load_model"),
    "predict": ("mufold.models.alphafold2.inference", "predict"),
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
