from mufold.models.mol1.config import ModelConfig, mol1_base
from mufold.weights import Checkpoint

__all__ = ["CATALOG", "DEFAULT_WEIGHTS"]

DEFAULT_WEIGHTS = "mol-1-base"
CATALOG: dict[str, Checkpoint[ModelConfig]] = {
    DEFAULT_WEIGHTS: Checkpoint(DEFAULT_WEIGHTS, "mol-1-base.safetensors.index.json", mol1_base),
}
