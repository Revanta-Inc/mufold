"""Model registry and loading shared by the prediction API and CLI."""

from contextlib import nullcontext
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tensorferry import Pending
    from tensorferry.cache import CacheLike

    from mufold.api import PreparedPrediction
    from mufold.nn.kernels import TriangleKernel
    from mufold.nn.precision import Precision
    from mufold.prediction import StructurePrediction

DEFAULT_MODEL = "boltz2"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    spec: str
    family: str
    weight_name: str | None = None
    supports_msa: bool = True
    description: str = ""


_SPECS = (
    ModelSpec("boltz2", "boltz2", None, True, "Boltz-2 structure and confidence"),
    ModelSpec("opendde", "opendde", "opendde-v1", True, "OpenDDE v1"),
    ModelSpec("opendde:abag", "opendde", "opendde-v1-abag", True, "OpenDDE v1 (antibody-antigen)"),
    ModelSpec("opendde2", "opendde", "opendde-v2", True, "OpenDDE v2"),
    ModelSpec("opendde2:co", "opendde", "opendde-v2-co", True, "OpenDDE v2 (co-folding)"),
    ModelSpec("mol1", "mol1", "mol-1-base", True, "Mol-1"),
    ModelSpec("promera", "promera", None, True, "Promera structure prediction"),
    ModelSpec("esmfold2", "esmfold2", "esmfold2", True, "ESMFold2.1"),
    ModelSpec("esmfold2:fast", "esmfold2", "esmfold2_fast", False, "ESMFold2.1 Fast"),
    ModelSpec("esmfold2:experimental", "esmfold2", "esmfold2_experimental", True, "ESMFold2 Experimental"),
    ModelSpec(
        "esmfold2:experimental-fast",
        "esmfold2",
        "esmfold2_experimental_fast",
        False,
        "ESMFold2 Experimental Fast",
    ),
    ModelSpec(
        "esmfold2:experimental-cutoff2025",
        "esmfold2",
        "esmfold2_experimental_cutoff2025",
        True,
        "ESMFold2 Experimental Cutoff2025",
    ),
    ModelSpec(
        "esmfold2:experimental-fast-cutoff2025",
        "esmfold2",
        "esmfold2_experimental_fast_cutoff2025",
        False,
        "ESMFold2 Experimental Fast Cutoff2025",
    ),
    ModelSpec("bioemu2", "bioemu2", description="BioEmu-2 protein ensembles without confidence scores"),
)
MODELS: dict[str, ModelSpec] = {m.spec: m for m in _SPECS}


@dataclass(frozen=True, slots=True)
class LoadedModel:
    spec: ModelSpec
    pending: "Pending[Any]"
    aux_pendings: "tuple[Pending[Any], ...]" = ()

    @property
    def all_pendings(self) -> "tuple[Pending[Any], ...]":
        return (self.pending, *self.aux_pendings)

    def cancel(self) -> None:
        for p in self.all_pendings:
            p.cancel()

    def close(self) -> None:
        for p in self.all_pendings:
            p.close()

    def __enter__(self) -> "LoadedModel":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def resolve_model(name: str) -> ModelSpec:
    key = name.strip().lower()
    if key in MODELS:
        return MODELS[key]
    raise ValueError(f"unknown model {name!r}; expected one of: {', '.join(MODELS)}")


def start_load(
    spec: ModelSpec,
    *,
    weights: str | Path | None = None,
    cache: "CacheLike" = None,
    precision: "Precision | None" = None,
) -> LoadedModel:
    module = import_module(f"mufold.models.{spec.family}")
    if spec.family == "esmfold2":
        import jax.numpy as jnp

        from mufold.models.esmc.loading import load_model as load_esmc
        from mufold.models.esmfold2.catalog import CATALOG, DEFAULT_ESMC
        from mufold.weights import path as weights_path

        token = spec.weight_name or "esmfold2"
        esmc_name = CATALOG[token].esmc if token in CATALOG else DEFAULT_ESMC
        esmc = load_esmc(weights_path("esmc", esmc_name), dtype=jnp.bfloat16, stacked=True, cache=cache)
        return LoadedModel(
            spec,
            module.load_model(token if weights is None else weights, esmc=None, precision=precision, cache=cache),
            (esmc,),
        )
    return LoadedModel(
        spec,
        module.load_model(spec.weight_name if weights is None else weights, precision=precision, cache=cache),
    )


def run_predict(
    loaded: LoadedModel,
    prepared: "PreparedPrediction",
    *,
    kernel: "TriangleKernel" = "auto",
    precision: "Precision | None" = None,
    unload_esmc: bool = False,
) -> "StructurePrediction":
    """Run a prepared prediction, optionally releasing ESM-C after embedding."""
    module = import_module(f"mufold.models.{loaded.spec.family}")
    options: dict[str, Any] = {
        name: value
        for name, value in (
            ("recycling_steps", prepared.recycling_steps),
            ("sampling_steps", prepared.sampling_steps),
            ("num_samples", prepared.num_samples),
            ("soft_inputs", prepared.soft_inputs),
        )
        if value is not None
    }
    if loaded.spec.family == "esmfold2" and loaded.aux_pendings:
        esmc = loaded.aux_pendings[0]
        with esmc if unload_esmc else nullcontext(esmc) as lm:
            options["lm_hidden_states"] = module.embed(
                lm, prepared.job, precision=precision, soft_inputs=prepared.soft_inputs
            )
    return module.predict(
        loaded.pending, prepared.job, key=prepared.seed, kernel=kernel, precision=precision, **options
    )
