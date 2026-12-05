from mufold.models.protenix2.config import ModelConfig, protenix_v2
from mufold.weights import Checkpoint

__all__ = ["CATALOG", "DEFAULT_WEIGHTS", "Checkpoint"]

DEFAULT_WEIGHTS = "protenix-v2"


CATALOG: dict[str, Checkpoint[ModelConfig]] = {
    entry.name: entry for entry in (Checkpoint("protenix-v2", "protenix-v2.safetensors.index.json", protenix_v2),)
}
