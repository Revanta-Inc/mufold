from dataclasses import dataclass, field

# Token order is padding, gap, standard amino acids, UNK, RNA, DNA, other.
NUM_TOKENS = 34


@dataclass(frozen=True)
class Dims:
    atom_s: int = 128
    atom_z: int = 16
    token_s: int = 384
    token_z: int = 128
    atom_feature_dim: int = 389
    atoms_per_window_queries: int = 32
    atoms_per_window_keys: int = 128

    @property
    def s_input_dim(self) -> int:
        return self.token_s + 2 * NUM_TOKENS + 2


@dataclass(frozen=True)
class PairformerConfig:
    num_blocks: int = 48
    num_heads: int = 16
    pairwise_head_width: int = 32
    pairwise_num_heads: int = 4
    no_update_s: bool = False
    triangle_attention: bool = True
    packed_transition: bool = False  # the checkpoint stores `fc12`, not `fc1` and `fc2`


@dataclass(frozen=True)
class MSAConfig:
    msa_s: int = 64
    msa_blocks: int = 4
    pairwise_head_width: int = 32
    pairwise_num_heads: int = 4
    triangle_attention: bool = True


@dataclass(frozen=True)
class ScoreModelConfig:
    sigma_data: float = 16.0
    dim_fourier: int = 256
    atom_encoder_depth: int = 3
    atom_encoder_heads: int = 4
    token_transformer_depth: int = 24
    token_transformer_heads: int = 16
    atom_decoder_depth: int = 3
    atom_decoder_heads: int = 4
    conditioning_transition_layers: int = 2


@dataclass(frozen=True)
class PromeraConfig:
    dims: Dims = field(default_factory=Dims)
    num_bins: int = 64
    msas_per_trunk_iter: int = 1024
    input_embedder_atom_encoder_depth: int = 0
    input_embedder_atom_encoder_heads: int = 4
    msa: MSAConfig = field(default_factory=MSAConfig)
    pairformer: PairformerConfig = field(default_factory=PairformerConfig)
    score_model: ScoreModelConfig = field(default_factory=ScoreModelConfig)
    confidence_pairformer: PairformerConfig = field(default_factory=lambda: PairformerConfig(num_blocks=4))
    contact_pairformer: PairformerConfig = field(
        default_factory=lambda: PairformerConfig(num_blocks=4, no_update_s=True)
    )
    num_dist_bins: int = 64
    max_dist: float = 22.0


@dataclass(frozen=True)
class DiffusionConfig:
    sigma_min: float = 0.0004
    sigma_max: float = 160.0
    sigma_data: float = 16.0
    rho: float = 7.0
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5


@dataclass(frozen=True)
class InferenceConfig:
    recycling_steps: int = 3
    diffusion_samples: int = 5
    diffusion_steps: int = 200
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)


def promera_2606() -> PromeraConfig:
    return PromeraConfig()
