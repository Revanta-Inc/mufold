from pathlib import Path
from typing import Unpack

import equinox as eqx
import jax
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.convert import load_prepare, load_weights_async
from mufold.design.structure import OutputLoss
from mufold.job import Assembly
from mufold.models.mol1.catalog import CATALOG, DEFAULT_WEIGHTS
from mufold.models.mol1.config import mol1_base
from mufold.models.mol1.data import JobFeatures, features_for_job
from mufold.models.mol1.model import Mol
from mufold.models.protenix2.config import ModelConfig
from mufold.models.protenix2.inference import FoldOptions as FoldOptions
from mufold.models.protenix2.inference import Prediction as Prediction
from mufold.models.protenix2.inference import SamplerConfig as SamplerConfig
from mufold.models.protenix2.inference import _run_precompile, _run_predict, _run_steered_predict
from mufold.models.protenix2.inference import compilation_cache as compilation_cache
from mufold.models.protenix2.inference import prepare as prepare
from mufold.nn.precision import Precision
from mufold.options import RandomKey
from mufold.padding import PadTo as PadTo
from mufold.steering import DEFAULT_STEERING_CONFIG, SteeringConfig, SteeringReport
from mufold.weights import resolve_catalog_checkpoint

__all__ = [
    "FoldOptions",
    "PadTo",
    "Prediction",
    "SamplerConfig",
    "compilation_cache",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]

_DEFAULTS: FoldOptions = {"mc_dropout": False}


def load_model(
    weights: str | Path | None = DEFAULT_WEIGHTS,
    *,
    config: ModelConfig | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Mol]:
    entry, source = resolve_catalog_checkpoint(weights, family="mol1", catalog=CATALOG, default=DEFAULT_WEIGHTS)
    if entry is not None:
        config = config or entry.config()
    shape = eqx.filter_eval_shape(Mol, config or mol1_base(), key=jax.random.key(0))
    prep = load_prepare(prepare, stacked=stacked, precision=precision)
    return load_weights_async(shape, source, prepare=prep, cache=cache)


def predict(
    model: Mol | Pending[Mol],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> Prediction:
    return _run_predict(model, job, key=key, options=_DEFAULTS | options, featurize=features_for_job)


def steered_predict(
    model: Mol | Pending[Mol],
    job: Assembly | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    **options: Unpack[FoldOptions],
) -> tuple[Prediction, SteeringReport]:
    return _run_steered_predict(
        model, job, objective=objective, key=key, config=config, options=_DEFAULTS | options, featurize=features_for_job
    )


def precompile(
    model: Mol | Pending[Mol],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile everything :func:`predict` will need for `job`, without running it."""
    _run_precompile(model, job, key=key, options=_DEFAULTS | options, featurize=features_for_job)
