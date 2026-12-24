import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mufold.models.promera2.catalog import CATALOG, DEFAULT_ESMC, DEFAULT_WEIGHTS
    from mufold.models.promera2.data import features_for_job
    from mufold.models.promera2.inference import (
        FoldOptions,
        PadTo,
        Prediction,
        embed,
        load_model,
        precompile,
        predict,
        steered_predict,
    )

__all__ = [
    "CATALOG",
    "DEFAULT_ESMC",
    "DEFAULT_WEIGHTS",
    "FoldOptions",
    "PadTo",
    "Prediction",
    "embed",
    "features_for_job",
    "load_model",
    "precompile",
    "predict",
    "steered_predict",
]

_EXPORTS = {
    "CATALOG": ("mufold.models.promera2.catalog", "CATALOG"),
    "DEFAULT_ESMC": ("mufold.models.promera2.catalog", "DEFAULT_ESMC"),
    "DEFAULT_WEIGHTS": ("mufold.models.promera2.catalog", "DEFAULT_WEIGHTS"),
    "FoldOptions": ("mufold.models.promera2.inference", "FoldOptions"),
    "PadTo": ("mufold.models.promera2.inference", "PadTo"),
    "Prediction": ("mufold.models.promera2.inference", "Prediction"),
    "embed": ("mufold.models.promera2.inference", "embed"),
    "features_for_job": ("mufold.models.promera2.data", "features_for_job"),
    "load_model": ("mufold.models.promera2.inference", "load_model"),
    "precompile": ("mufold.models.promera2.inference", "precompile"),
    "predict": ("mufold.models.promera2.inference", "predict"),
    "steered_predict": ("mufold.models.promera2.inference", "steered_predict"),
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
