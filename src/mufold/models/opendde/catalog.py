from mufold.models.opendde.config import ModelConfig, opendde_v1, opendde_v2
from mufold.weights import Checkpoint

__all__ = ["CATALOG", "DEFAULT_WEIGHTS", "Checkpoint"]

DEFAULT_WEIGHTS = "opendde-v1"

CATALOG: dict[str, Checkpoint[ModelConfig]] = {
    entry.name: entry
    for entry in (
        Checkpoint("opendde-v1", "opendde.safetensors.index.json", opendde_v1),
        Checkpoint("opendde-v1-abag", "opendde_abag.safetensors.index.json", opendde_v1),
        Checkpoint("opendde-v2", "opendde_v2.safetensors.index.json", opendde_v2),
        Checkpoint("opendde-v2-co", "opendde_v2_co.safetensors.index.json", opendde_v2),
    )
}
