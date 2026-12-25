from dataclasses import dataclass, field

from mufold.models.promera.config import NUM_TOKENS, DiffusionConfig

__all__ = [
    "NUM_TOKENS",
    "ConfidenceConfig",
    "DiffusionConfig",
    "Dims",
    "ESMCConfig",
    "InferenceConfig",
    "MSAConfig",
    "PairformerConfig",
    "Promera2Config",
    "RoPEConfig",
    "ScoreModelConfig",
    "promera2_config",
]


@dataclass(frozen=True)
class Dims:
    atom_s: int = 144
    atom_z: int = 16
    token_s: int = 384
    token_z: int = 256
    atom_feature_dim: int = 389
    atoms_per_window_queries: int = 32
    atoms_per_window_keys: int = 128

    @property
    def s_input_dim(self) -> int:
        return self.token_s + 2 * NUM_TOKENS + 2


@dataclass(frozen=True)
class ESMCConfig:
    model_name: str = "biohub/ESMC-6B"
    lm_dim: int = 2560
    num_layers: int = 80


@dataclass(frozen=True)
class MSAConfig:
    msa_s: int = 64
    msa_blocks: int = 4


@dataclass(frozen=True)
class PairformerConfig:
    num_blocks: int = 48


@dataclass(frozen=True)
class RoPEConfig:
    spatial_pairs_per_axis: int
    spatial_base_frequency: float
    spatial_frequency_scale: float


@dataclass(frozen=True)
class ScoreModelConfig:
    sigma_data: float = 16.0
    dim_fourier: int = 256
    atom_encoder_depth: int = 3
    atom_encoder_heads: int = 4
    atom_rope: RoPEConfig = field(
        default_factory=lambda: RoPEConfig(
            spatial_pairs_per_axis=6,
            spatial_base_frequency=100.0,
            spatial_frequency_scale=100.53096491487338,
        )
    )
    token_rope: RoPEConfig = field(
        default_factory=lambda: RoPEConfig(
            spatial_pairs_per_axis=8,
            spatial_base_frequency=625.0,
            spatial_frequency_scale=25.132741228718345,
        )
    )
    token_transformer_depth: int = 12
    token_transformer_heads: int = 16
    atom_decoder_depth: int = 3
    atom_decoder_heads: int = 4
    conditioning_transition_layers: int = 2


@dataclass(frozen=True)
class ConfidenceConfig:
    num_dist_bins: int = 64
    max_dist: float = 22.0
    num_blocks: int = 4


@dataclass(frozen=True)
class Promera2Config:
    dims: Dims = field(default_factory=Dims)
    num_bins: int = 64
    min_dist: float = 2.0
    max_dist: float = 22.0
    msas_per_trunk_iter: int = 1024
    esmc: ESMCConfig = field(default_factory=ESMCConfig)
    msa: MSAConfig = field(default_factory=MSAConfig)
    pairformer: PairformerConfig = field(default_factory=PairformerConfig)
    score_model: ScoreModelConfig = field(default_factory=ScoreModelConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)


@dataclass(frozen=True)
class InferenceConfig:
    recycling_steps: int = 3  # 3 recycles -> 4 trunk iterations (matching cofolding.yaml recycling_steps=4)
    diffusion_samples: int = 5
    diffusion_steps: int = 200
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)


def promera2_config() -> Promera2Config:
    return Promera2Config()
