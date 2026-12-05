from collections.abc import Callable
from dataclasses import dataclass

from mufold.models.esmfold2.config import (
    ModelConfig,
    esmfold2,
    esmfold2_0,
    esmfold2_0_fast,
    esmfold2_experimental,
    esmfold2_experimental_critic,
    esmfold2_experimental_fast,
    esmfold2_fast,
)
from mufold.weights import Checkpoint as BaseCheckpoint

__all__ = ["CATALOG", "DEFAULT_ESMC", "Checkpoint"]

DEFAULT_ESMC = "esmc-6b-bf16"  # a directory under ``esmc/`` of the weights root


@dataclass(frozen=True, slots=True)
class Checkpoint(BaseCheckpoint[ModelConfig]):
    repo: str
    esmc: str = DEFAULT_ESMC


def _entry(
    name: str,
    repo: str,
    config: Callable[[], ModelConfig],
    esmc: str = DEFAULT_ESMC,
    *,
    file: str | None = None,
) -> Checkpoint:
    return Checkpoint(name, file or f"{name}.safetensors.index.json", config, repo, esmc)


def _critic(step: str) -> Checkpoint:
    steps = int(step.removesuffix("k")) * 1000
    return _entry(
        f"esmfold2_experimental_fast_base300m_step{step}",
        f"biohub/ESMFold2-Experimental-Fast-base300M-step{step}",
        lambda: esmfold2_experimental_critic(f"biohub/ESMC-300M-{steps}", 960, 30),
        f"esmc-300m-{steps}-bf16",
    )


CATALOG: dict[str, Checkpoint] = {
    entry.name: entry
    for entry in (
        _entry("esmfold2", "biohub/ESMFold2.1", esmfold2, file="esmfold2_1.safetensors.index.json"),
        _entry("esmfold2_fast", "biohub/ESMFold2.1-Fast", esmfold2_fast, file="esmfold2_1_fast.safetensors.index.json"),
        _entry("esmfold2_0", "biohub/ESMFold2", esmfold2_0, file="esmfold2.safetensors.index.json"),
        _entry("esmfold2_0_fast", "biohub/ESMFold2-Fast", esmfold2_0_fast, file="esmfold2_fast.safetensors.index.json"),
        _entry("esmfold2_experimental", "biohub/ESMFold2-Experimental", esmfold2_experimental),
        _entry("esmfold2_experimental_cutoff2025", "biohub/ESMFold2-Experimental-Cutoff2025", esmfold2_experimental),
        _entry("esmfold2_experimental_fast", "biohub/ESMFold2-Experimental-Fast", esmfold2_experimental_fast),
        _entry(
            "esmfold2_experimental_fast_cutoff2025",
            "biohub/ESMFold2-Experimental-Fast-Cutoff2025",
            esmfold2_experimental_fast,
        ),
        _critic("250k"),
        _critic("500k"),
    )
}
