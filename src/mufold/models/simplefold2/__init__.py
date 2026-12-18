import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mufold.models.simplefold2.data.featurize import JobFeatures, features_for_job, pad_features
    from mufold.models.simplefold2.inference import (
        FoldOptions,
        PadTo,
        Prediction,
        SamplerConfig,
        embed,
        load_confidence_model,
        load_e1,
        load_model,
        precompile,
        predict,
    )

__all__ = [
    "FoldOptions",
    "JobFeatures",
    "PadTo",
    "Prediction",
    "SamplerConfig",
    "embed",
    "features_for_job",
    "load_confidence_model",
    "load_e1",
    "load_model",
    "pad_features",
    "precompile",
    "predict",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "FoldOptions": ("mufold.models.simplefold2.inference", "FoldOptions"),
    "JobFeatures": ("mufold.models.simplefold2.data.featurize", "JobFeatures"),
    "PadTo": ("mufold.models.simplefold2.inference", "PadTo"),
    "Prediction": ("mufold.models.simplefold2.inference", "Prediction"),
    "SamplerConfig": ("mufold.models.simplefold2.inference", "SamplerConfig"),
    "embed": ("mufold.models.simplefold2.inference", "embed"),
    "features_for_job": ("mufold.models.simplefold2.data.featurize", "features_for_job"),
    "load_confidence_model": ("mufold.models.simplefold2.inference", "load_confidence_model"),
    "load_e1": ("mufold.models.simplefold2.inference", "load_e1"),
    "load_model": ("mufold.models.simplefold2.inference", "load_model"),
    "pad_features": ("mufold.models.simplefold2.data.featurize", "pad_features"),
    "precompile": ("mufold.models.simplefold2.inference", "precompile"),
    "predict": ("mufold.models.simplefold2.inference", "predict"),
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
