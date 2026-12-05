from dataclasses import dataclass, field

__all__ = [
    "AFFINITY_INFERENCE",
    "AffinityConfig",
    "Boltz2Config",
    "ConfidenceConfig",
    "DiffusionConfig",
    "Dims",
    "EmbedderConfig",
    "InferenceConfig",
    "MSAConfig",
    "PairformerConfig",
    "ScoreModelConfig",
    "SteeringConfig",
    "TemplateConfig",
    "boltz2_affinity",
    "boltz2_conf",
]


@dataclass(frozen=True)
class Dims:
    atom_s: int = 128
    atom_z: int = 16
    token_s: int = 384
    token_z: int = 128
    # ref_pos 3 + charge 1 + element one-hot 128 + atom-name chars 4 x 64.
    atom_feature_dim: int = 388
    atoms_per_window_queries: int = 32
    atoms_per_window_keys: int = 128
    num_bins: int = 64


@dataclass(frozen=True)
class EmbedderConfig:
    atom_encoder_depth: int = 3
    atom_encoder_heads: int = 4
    add_mol_type_feat: bool = True
    add_method_conditioning: bool = True
    add_modified_flag: bool = True
    add_cyclic_flag: bool = True


@dataclass(frozen=True)
class PairformerConfig:
    num_blocks: int = 64
    num_heads: int = 16
    pairwise_head_width: int = 32
    pairwise_num_heads: int = 4
    # PairformerArgsV2: AttentionPairBiasV2 with a pre-norm on s.
    v2: bool = True


@dataclass(frozen=True)
class MSAConfig:
    msa_s: int = 64
    msa_blocks: int = 4
    pairwise_head_width: int = 32
    pairwise_num_heads: int = 4
    use_paired_feature: bool = True


@dataclass(frozen=True)
class TemplateConfig:
    template_dim: int = 64
    template_blocks: int = 2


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
class ConfidenceConfig:
    pairformer: PairformerConfig = field(default_factory=lambda: PairformerConfig(num_blocks=8))
    num_dist_bins: int = 64
    max_dist: float = 22.0
    num_plddt_bins: int = 50
    num_pde_bins: int = 64
    num_pae_bins: int = 64
    add_s_to_z_prod: bool = True
    add_s_input_to_s: bool = True
    add_z_input_to_z: bool = True
    use_separate_heads: bool = True
    token_level_confidence: bool = True


@dataclass(frozen=True)
class AffinityConfig:
    """`affinity_model_args{1,2}` of `boltz2_aff.ckpt`; only the pairformer depth differs."""

    pairformer_blocks: tuple[int, int] = (8, 4)
    num_dist_bins: int = 64
    max_dist: float = 22.0
    # affinity_mw_correction is False in the checkpoint; --affinity_mw_correction enables it.
    mw_correction: bool = False


@dataclass(frozen=True)
class Boltz2Config:
    dims: Dims = field(default_factory=Dims)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    msa: MSAConfig = field(default_factory=MSAConfig)
    pairformer: PairformerConfig = field(default_factory=PairformerConfig)
    template: TemplateConfig = field(default_factory=TemplateConfig)
    use_templates: bool = True
    score_model: ScoreModelConfig = field(default_factory=ScoreModelConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    predict_bfactor: bool = True
    affinity: AffinityConfig | None = None
    # RelativePositionEncoder / confidence: fix_sym_check and cyclic_pos_enc are on.
    fix_sym_check: bool = True
    cyclic_pos_enc: bool = True
    bond_type_feature: bool = True
    conditioning_cutoff_min: float = 4.0
    conditioning_cutoff_max: float = 20.0
    min_dist: float = 2.0
    max_dist: float = 22.0


@dataclass(frozen=True)
class DiffusionConfig:
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    rho: float = 7.0
    step_scale: float = 1.5
    sigma_min: float = 0.0001
    sigma_max: float = 160.0
    sigma_data: float = 16.0
    coordinate_augmentation: bool = True
    alignment_reverse_diff: bool = True


@dataclass(frozen=True)
class SteeringConfig:
    fk_steering: bool = False
    num_particles: int = 3
    fk_lambda: float = 4.0
    fk_resampling_interval: int = 3
    physical_guidance_update: bool = False
    contact_guidance_update: bool = True
    num_gd_steps: int = 20


@dataclass(frozen=True)
class InferenceConfig:
    """``boltz predict`` CLI defaults for the structure pass."""

    recycling_steps: int = 3
    sampling_steps: int = 200
    diffusion_samples: int = 1
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)


def boltz2_conf() -> Boltz2Config:
    return Boltz2Config()


def boltz2_affinity() -> Boltz2Config:
    return Boltz2Config(use_templates=False, predict_bfactor=False, affinity=AffinityConfig())


# The affinity pass (main.py ~1335-1409): recycling hard-coded to 5, steering off,
# diffusion re-run from noise on the cropped complex (--sampling_steps_affinity 200,
# --diffusion_samples_affinity 5), same diffusion parameters as the structure pass.
AFFINITY_INFERENCE = InferenceConfig(
    recycling_steps=5,
    sampling_steps=200,
    diffusion_samples=5,
    steering=SteeringConfig(fk_steering=False, physical_guidance_update=False, contact_guidance_update=False),
)
