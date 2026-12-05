from dataclasses import dataclass, field, replace

__all__ = ["ModelConfig", "StageConfig", "opendde_v1", "opendde_v2"]


@dataclass(frozen=True, slots=True)
class StageConfig:
    n_blocks: int
    n_heads: int


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str = "opendde_v1"

    # Representation widths.
    c_s: int = 384
    c_z: int = 384
    constraint_embedder: bool = False
    c_s_inputs: int = 449  # c_token + restype(32) + profile(32) + deletion_mean(1)
    c_atom: int = 128
    c_atompair: int = 16
    c_token: int = 384

    # Trunk.
    n_blocks: int = 48
    n_heads: int = 16
    hidden_scale_up: bool = True
    n_cycle: int = 10

    # MSA and templates.
    c_m: int = 128
    msa_n_blocks: int = 4
    msa_depth: int = 1280
    template_c: int = 64
    template_n_blocks: int = 2

    # Structural tokens.
    n_roles: int = 7
    refiner_n_blocks: int = 4
    refiner_n_heads: int = 8
    refiner_intermediate_factor: int = 2

    # Diffusion.
    sigma_data: float = 16.0
    diffusion_c_token: int = 768
    c_z_pair_diffusion: int = 128
    atom_encoder: StageConfig = field(default_factory=lambda: StageConfig(3, 4))
    diffusion_transformer: StageConfig = field(default_factory=lambda: StageConfig(24, 16))
    atom_decoder: StageConfig = field(default_factory=lambda: StageConfig(3, 4))

    # Heads.
    no_bins: int = 96
    max_atoms_per_token: int = 24
    confidence_n_blocks: int = 4

    # Local atom attention windows.
    n_queries: int = 32
    n_keys: int = 128

    def evolve(self, **changes: object) -> "ModelConfig":
        """A copy with `changes` applied; useful for building small test models."""
        return replace(self, **changes)  # ty: ignore[invalid-argument-type]


def opendde_v1() -> ModelConfig:
    return ModelConfig()


def opendde_v2() -> ModelConfig:
    """The released 512-channel v2 configuration with distance-constraint conditioning (1,021M parameters)."""
    return ModelConfig(
        name="opendde_v2",
        c_s=512,
        c_z=512,
        c_z_pair_diffusion=256,
        constraint_embedder=True,
    )
