from dataclasses import dataclass, field

from mufold.models.promera.config import Dims, MSAConfig, PairformerConfig
from mufold.models.promera.config import ScoreModelConfig as PromeraScoreModelConfig

__all__ = ["ESMCConfig", "Promera2Config", "RoPEConfig", "ScoreModelConfig", "pair_only", "promera2_config"]


@dataclass(frozen=True)
class ESMCConfig:
    lm_dim: int = 2560
    num_layers: int = 80


@dataclass(frozen=True)
class RoPEConfig:
    spatial_pairs_per_axis: int
    spatial_base_frequency: float
    spatial_frequency_scale: float


@dataclass(frozen=True)
class ScoreModelConfig(PromeraScoreModelConfig):
    token_transformer_depth: int = 12
    atom_rope: RoPEConfig = RoPEConfig(6, 100.0, 100.53096491487338)
    token_rope: RoPEConfig = RoPEConfig(8, 625.0, 25.132741228718345)


def pair_only(num_blocks: int) -> PairformerConfig:
    return PairformerConfig(num_blocks, no_update_s=True, triangle_attention=False, packed_transition=True)


@dataclass(frozen=True)
class Promera2Config:
    dims: Dims = field(default_factory=lambda: Dims(atom_s=144, token_z=256))
    num_bins: int = 64
    msas_per_trunk_iter: int = 1024
    esmc: ESMCConfig = field(default_factory=ESMCConfig)
    msa: MSAConfig = field(default_factory=lambda: MSAConfig(triangle_attention=False))
    pairformer: PairformerConfig = field(default_factory=lambda: pair_only(48))
    score_model: ScoreModelConfig = field(default_factory=ScoreModelConfig)
    confidence_pairformer: PairformerConfig = field(default_factory=lambda: pair_only(4))
    num_dist_bins: int = 64
    max_dist: float = 22.0


def promera2_config() -> Promera2Config:
    return Promera2Config()
