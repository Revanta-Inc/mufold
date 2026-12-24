from dataclasses import dataclass

from mufold.models.promera2.config import Promera2Config, promera2_config
from mufold.weights import Checkpoint as BaseCheckpoint

__all__ = ["CATALOG", "DEFAULT_ESMC", "DEFAULT_WEIGHTS", "HF_REPO", "Checkpoint"]

DEFAULT_WEIGHTS = "promera2_score_a52k"
DEFAULT_ESMC = "esmc-6b-bf16"  # directory under ``esmc/`` of the weights root
HF_REPO = "bjing-div/promera-2"


@dataclass(frozen=True, slots=True)
class Checkpoint(BaseCheckpoint[Promera2Config]):
    repo: str
    upstream_file: str
    esmc: str = DEFAULT_ESMC


def _entry(name: str, upstream_file: str) -> Checkpoint:
    return Checkpoint(
        name=name,
        file=f"{name}.safetensors.index.json",
        config=promera2_config,
        repo=HF_REPO,
        upstream_file=upstream_file,
        esmc=DEFAULT_ESMC,
    )


CATALOG: dict[str, Checkpoint] = {
    entry.name: entry
    for entry in (
        _entry("promera2_score_a52k", "heroes/22frwugt-52000.safetensors"),
        _entry("promera2_score_a40k", "heroes/22frwugt-40000.safetensors"),
        _entry("promera2_score_b40k", "heroes/0wtpbort-40000.safetensors"),
        _entry("promera2_score_c40k", "heroes/7qmu4gfj-40000.safetensors"),
        _entry("promera2_design_50k", "generation/22frwugt-50000.safetensors"),
        _entry("promera2_design_54k", "generation/22frwugt-54000.safetensors"),
    )
}
