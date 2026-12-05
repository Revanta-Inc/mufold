from dataclasses import dataclass

from mufold.models.protenix2.config import ModelConfig as ProtenixConfig
from mufold.models.protenix2.config import StageConfig as StageConfig

__all__ = ["ModelConfig", "StageConfig", "mol1_base"]


@dataclass(frozen=True, slots=True)
class ModelConfig(ProtenixConfig):
    name: str = "mol-1-base"
    c_z: int = 448
    c_m: int = 192
    c_z_pairmixer: int | None = 448
    c_z_pairformer: int | None = 320
    n_pairmixer_blocks: int = 8
    n_cycle: int = 20
    fp32_single: bool = True
    mc_dropout_apply_rate: float = 0.0
    mc_dropout_rate: float = 0.0


def mol1_base() -> ModelConfig:
    return ModelConfig()
