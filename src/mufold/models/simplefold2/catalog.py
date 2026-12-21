from collections.abc import Callable
from dataclasses import dataclass

from mufold.models.simplefold2.config import (
    ModelConfig,
    simplefold2_3b,
    simplefold2_3b_pdbonly,
    simplefold2_155m,
    simplefold2_410m,
    simplefold2_850m,
)
from mufold.weights import Checkpoint as BaseCheckpoint

__all__ = [
    "CATALOG",
    "CONFIDENCE_CHECKPOINT",
    "CONFIDENCE_HEAD_FILE",
    "DEFAULT_E1",
    "DEFAULT_ESMC",
    "DEFAULT_MODEL",
    "Checkpoint",
]

DEFAULT_MODEL = "simplefold2_3b"
DEFAULT_ESMC = "esmc-6b-bf16"
DEFAULT_E1 = "e1-600m"
CONFIDENCE_CHECKPOINT = "simplefold2_confidence_bf16"
CONFIDENCE_HEAD_FILE = "confidence.safetensors.index.json"


@dataclass(frozen=True, slots=True)
class Checkpoint(BaseCheckpoint[ModelConfig]):
    esmc: str = DEFAULT_ESMC
    e1: str = DEFAULT_E1


def _entry(name: str, config: Callable[[], ModelConfig]) -> Checkpoint:
    return Checkpoint(name=name, file=f"{name}_bf16/model.safetensors.index.json", config=config)


CATALOG: dict[str, Checkpoint] = {
    entry.name: entry
    for entry in (
        _entry("simplefold2_3b", simplefold2_3b),
        _entry("simplefold2_3b_pdbonly", simplefold2_3b_pdbonly),
        _entry("simplefold2_850m", simplefold2_850m),
        _entry("simplefold2_410m", simplefold2_410m),
        _entry("simplefold2_155m", simplefold2_155m),
    )
}
