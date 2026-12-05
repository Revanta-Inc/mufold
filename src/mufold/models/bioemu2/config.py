from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class BioEmu2Config:
    atom_s: int = 128
    atom_z: int = 16
    token_s: int = 384
    token_z: int = 256
    a_s: int = 768
    a_z: int | None = None
    msa_s: int = 128
    msa_blocks: int = 4
    num_blocks: int = 48
    s_input_dim: int = 455
    atoms_per_window_queries: int = 32
    atoms_per_window_keys: int = 128
    atom_attention_heads: int = 4
    token_attention_heads: int = 16
    dim_fourier: int = 256
    diffusion_transformer_depth: int = 16
    conditioning_transition_layers: int = 2
    num_bins_distogram: int = 64
    num_token_types: int = 33
    num_msa_tokens: int = 33
    num_pocket_classes: int = 4
    use_lns: bool = False
    use_dynamics_conditioning: bool = True
    downscale_condition_contrib: bool = True
    dt_embed_num_timescales: int = 32
    use_contact_conditioning: bool = True
    use_method_conditioning: bool = True
    embed_method_into_pairs: bool = True
    use_paired_feature: bool = True
    use_unconditional_branch: bool = True
    r_max: int = 32
    s_max: int = 2
    sigma_min: float = 0.0004
    sigma_max: float = 160.0
    sigma_data: float = 16.0

    def __post_init__(self) -> None:
        if self.s_input_dim != self.token_s + self.num_token_types + self.num_msa_tokens + 1 + self.num_pocket_classes:
            raise ValueError("s_input_dim must equal token_s + token/MSA/pocket input widths")
        w, h = self.atoms_per_window_queries, self.atoms_per_window_keys
        if w < 2 or w % 2 or h < w or h % w:
            raise ValueError("atom query windows must be even; key windows must be a positive multiple")
        if self.atom_s % self.atom_attention_heads or self.atom_s % 4 or self.a_s % self.token_attention_heads:
            raise ValueError("attention widths must be divisible by their head counts")
        if min(self.msa_blocks, self.num_blocks, self.diffusion_transformer_depth) < 1:
            raise ValueError("trunk and diffusion stacks must be nonempty")
        if not 0 < self.sigma_min < self.sigma_max or self.sigma_data <= 0:
            raise ValueError("invalid EDM schedule")
        if self.downscale_condition_contrib and not self.use_dynamics_conditioning:
            raise ValueError("downscale_condition_contrib requires dynamics conditioning")
        if self.embed_method_into_pairs and not self.use_method_conditioning:
            raise ValueError("pair method embeddings require method conditioning")

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> "BioEmu2Config":
        config = config.get("score_model", config)
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in config.items() if k in names}
        for section in ("sequence_embedder", "edm_schedule", "relpos_cfg"):
            values.update({k: v for k, v in config.get(section, {}).items() if k in names})
        if values.get("a_s") is None:
            values["a_s"] = values.get("token_s", 384)
        return cls(**values)


PREVIEW_CONFIG = BioEmu2Config()


def tiny_config() -> BioEmu2Config:
    return BioEmu2Config(
        atom_s=8,
        atom_z=4,
        token_s=12,
        token_z=8,
        a_s=12,
        msa_s=6,
        msa_blocks=1,
        num_blocks=2,
        s_input_dim=83,
        atoms_per_window_queries=4,
        atoms_per_window_keys=12,
        atom_attention_heads=2,
        token_attention_heads=3,
        dim_fourier=8,
        diffusion_transformer_depth=2,
        conditioning_transition_layers=1,
        dt_embed_num_timescales=4,
        num_bins_distogram=5,
        use_lns=True,
    )
