import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mufold.models.opendde.catalog import CATALOG
    from mufold.models.opendde.config import ModelConfig, opendde_v1, opendde_v2
    from mufold.models.opendde.data import (
        DistanceConstraint,
        PairDistanceConstraint,
        SiteDistanceConstraint,
        TokenSelector,
        features_for_job,
    )
    from mufold.models.opendde.inference import (
        FoldOptions,
        PadTo,
        Prediction,
        load_model,
        precompile,
        predict,
        steered_predict,
    )

__version__ = "0.1.0.dev0"

__all__ = [
    "CATALOG",
    "DistanceConstraint",
    "FoldOptions",
    "ModelConfig",
    "PadTo",
    "PairDistanceConstraint",
    "Prediction",
    "SiteDistanceConstraint",
    "TokenSelector",
    "__version__",
    "features_for_job",
    "load_model",
    "opendde_v1",
    "opendde_v2",
    "precompile",
    "predict",
    "steered_predict",
]

_EXPORTS = {
    "CATALOG": ("mufold.models.opendde.catalog", "CATALOG"),
    "DistanceConstraint": ("mufold.models.opendde.data", "DistanceConstraint"),
    "FoldOptions": ("mufold.models.opendde.inference", "FoldOptions"),
    "ModelConfig": ("mufold.models.opendde.config", "ModelConfig"),
    "PadTo": ("mufold.models.opendde.inference", "PadTo"),
    "PairDistanceConstraint": ("mufold.models.opendde.data", "PairDistanceConstraint"),
    "Prediction": ("mufold.models.opendde.inference", "Prediction"),
    "SiteDistanceConstraint": ("mufold.models.opendde.data", "SiteDistanceConstraint"),
    "TokenSelector": ("mufold.models.opendde.data", "TokenSelector"),
    "features_for_job": ("mufold.models.opendde.data", "features_for_job"),
    "load_model": ("mufold.models.opendde.inference", "load_model"),
    "opendde_v1": ("mufold.models.opendde.config", "opendde_v1"),
    "opendde_v2": ("mufold.models.opendde.config", "opendde_v2"),
    "precompile": ("mufold.models.opendde.inference", "precompile"),
    "predict": ("mufold.models.opendde.inference", "predict"),
    "steered_predict": ("mufold.models.opendde.inference", "steered_predict"),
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
