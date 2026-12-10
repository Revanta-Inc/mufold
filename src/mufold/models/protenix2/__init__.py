import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mufold.models.protenix2.data import features_for_job
    from mufold.models.protenix2.inference import (
        FoldOptions,
        PadTo,
        Prediction,
        load_model,
        precompile,
        predict,
        steered_predict,
    )

__all__ = [
    "FoldOptions",
    "PadTo",
    "Prediction",
    "features_for_job",
    "load_model",
    "precompile",
    "predict",
    "steered_predict",
]

_EXPORTS = {
    "FoldOptions": ("mufold.models.protenix2.inference", "FoldOptions"),
    "PadTo": ("mufold.models.protenix2.inference", "PadTo"),
    "Prediction": ("mufold.models.protenix2.inference", "Prediction"),
    "features_for_job": ("mufold.models.protenix2.data", "features_for_job"),
    "load_model": ("mufold.models.protenix2.inference", "load_model"),
    "precompile": ("mufold.models.protenix2.inference", "precompile"),
    "predict": ("mufold.models.protenix2.inference", "predict"),
    "steered_predict": ("mufold.models.protenix2.inference", "steered_predict"),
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
