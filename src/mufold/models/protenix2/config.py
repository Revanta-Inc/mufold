from dataclasses import dataclass, field, replace
from typing import Self

__all__ = ["ModelConfig", "StageConfig", "protenix_v2"]


@dataclass(frozen=True, slots=True)
class StageConfig:
    n_blocks: int
    n_heads: int


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Widths, depths and inference defaults of one released Protenix model."""

    name: str = "protenix-v2"

    # Representation widths.
    c_s: int = 384
    c_z: int = 256
    c_s_inputs: int = 449  # c_token + restype(32) + profile(32) + deletion_mean(1)
    c_atom: int = 128
    c_atompair: int = 16
    c_token: int = 384

    # Trunk. `hidden_scale_up` widens every pairformer's triangle layers to c_z,
    # with c_z / 32 heads -- in the template stack (c = 64) that narrows them.
    n_blocks: int = 48
    n_heads: int = 16
    hidden_scale_up: bool = True
    n_cycle: int = 10
    # Large single streams can lose confidence information under bf16 rounding.
    fp32_single: bool = False
    n_pairmixer_blocks: int = 0
    c_z_pairmixer: int | None = None
    c_z_pairformer: int | None = None

    # MSA and templates.
    c_m: int = 128
    msa_n_blocks: int = 4
    msa_c_hidden: int = 32
    template_c: int = 64
    template_n_blocks: int = 2

    input_encoder: StageConfig = field(default_factory=lambda: StageConfig(3, 4))

    # Diffusion.
    sigma_data: float = 16.0
    diffusion_c_token: int = 768
    atom_encoder: StageConfig = field(default_factory=lambda: StageConfig(3, 4))
    diffusion_transformer: StageConfig = field(default_factory=lambda: StageConfig(24, 16))
    atom_decoder: StageConfig = field(default_factory=lambda: StageConfig(3, 4))

    # Heads. The distogram's 64 bins span 2.3125-21.6875 A (`loss.distogram`).
    no_bins: int = 64
    distogram_min_bin: float = 2.3125
    distogram_max_bin: float = 21.6875
    max_atoms_per_token: int = 24
    confidence_n_blocks: int = 4

    # Local atom attention windows.
    n_queries: int = 32
    n_keys: int = 128

    # Sample MSA rows per call and apply pair-update dropout per run.
    mc_dropout_apply_rate: float = 0.4
    mc_dropout_rate: float = 0.4
    msa_min_rows: int = 1
    msa_max_rows: int = 16384

    def evolve(self, **changes: object) -> Self:
        """A copy with `changes` applied; useful for building small test models."""
        return replace(self, **changes)  # ty: ignore[invalid-argument-type]


def protenix_v2() -> ModelConfig:
    """The released ``protenix-v2`` checkpoint's configuration (464,442,431 parameters)."""
    return ModelConfig()
