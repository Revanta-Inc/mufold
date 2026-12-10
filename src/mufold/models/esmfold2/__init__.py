import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mufold.models.esmfold2.data import features_for_job
    from mufold.models.esmfold2.inference import (
        FoldOptions,
        PadTo,
        Prediction,
        embed,
        load_model,
        precompile,
        predict,
        steered_predict,
    )

__version__ = "0.1.0.dev0"

__all__ = [
    "FoldOptions",
    "PadTo",
    "Prediction",
    "__version__",
    "embed",
    "features_for_job",
    "load_model",
    "precompile",
    "predict",
    "steered_predict",
]

_EXPORTS = {
    "FoldOptions": ("mufold.models.esmfold2.inference", "FoldOptions"),
    "PadTo": ("mufold.models.esmfold2.inference", "PadTo"),
    "Prediction": ("mufold.models.esmfold2.inference", "Prediction"),
    "embed": ("mufold.models.esmfold2.inference", "embed"),
    "features_for_job": ("mufold.models.esmfold2.data", "features_for_job"),
    "load_model": ("mufold.models.esmfold2.inference", "load_model"),
    "precompile": ("mufold.models.esmfold2.inference", "precompile"),
    "predict": ("mufold.models.esmfold2.inference", "predict"),
    "steered_predict": ("mufold.models.esmfold2.inference", "steered_predict"),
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
