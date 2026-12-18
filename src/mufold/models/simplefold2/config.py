from dataclasses import dataclass, replace

__all__ = [
    "ConfidenceHeadConfig",
    "E1Config",
    "FourierConfig",
    "ModelConfig",
    "PLMConfig",
    "RoPEConfig",
    "SamplerConfig",
    "TrunkConfig",
    "e1_600m",
    "simplefold2_3b",
    "simplefold2_3b_pdbonly",
    "simplefold2_155m",
    "simplefold2_410m",
    "simplefold2_850m",
    "simplefold2_confidence",
]

# Maps PLM specifier -> (embedding_dim, num_layers).
PLM_DIMS: dict[str, tuple[int, int]] = {
    "E1-600m_msa": (1280, 31),
    "esmc_6b": (2560, 81),
    "esmc_6b_fullseq": (2560, 81),
}


def parse_protein_lm(specifier: str) -> tuple[str, ...]:
    """Split a PLM specifier such as ``'fuse:E1-600m_msa/esmc_6b_fullseq'`` into sub-model names."""
    names = (
        tuple(s.strip() for s in specifier.removeprefix("fuse:").split("/"))
        if specifier.startswith("fuse:")
        else (specifier,)
    )
    if unknown := [n for n in names if n not in PLM_DIMS]:
        raise ValueError(f"unknown protein language model(s) {unknown}; known: {sorted(PLM_DIMS)}")
    return names


@dataclass(frozen=True, slots=True)
class RoPEConfig:
    embed_dim: int
    num_heads: int
    num_axes: int = 4
    base: tuple[float, ...] = (2000.0, 10.0, 10.0, 10.0)


@dataclass(frozen=True, slots=True)
class FourierConfig:
    in_dim: int
    num_freqs: int = 128
    max_period: float = 20.0
    include_input: bool = False
    embed_mlp: bool = True
    embed_dim: int | None = None


@dataclass(frozen=True, slots=True)
class TrunkConfig:
    depth: int
    hidden_size: int
    num_heads: int
    mlp_ratio: float = 4.0
    qkv_bias: bool = False
    proj_bias: bool = False
    ffn_bias: bool = False
    qk_norm: bool = True
    is_dit: bool = True
    rope: RoPEConfig | None = None
    mask_n_queries: int | None = None
    mask_n_keys: int | None = None
    multiple_of: int = 256


@dataclass(frozen=True, slots=True)
class PLMConfig:
    protein_lm: str = "fuse:E1-600m_msa/esmc_6b_fullseq"
    esmc_max_full_seq_len: int = 2046
    esmc_max_total_seq_len: int = 4096
    n_msa: int = 8
    max_msa_seqlen: int = 8192
    max_msa_context_tokens: int = 1_000_000
    e1_max_query_len: int = 8192


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    """AF3 Algorithm 18 sampler driven by SimpleFold2's flow-matching velocity."""

    num_steps: int = 200
    num_samples: int = 1
    s_max: float = 160.0
    s_min: float = 4e-4
    rho: float = 7.0
    sigma_data: float = 16.0
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5
    use_self_cond: bool = True
    self_cond_t_min: float = 0.0
    self_cond_t_max: float | None = None
    center_of_mass: bool = True


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str
    hidden_size: int
    num_heads: int
    atom_hidden_size_enc: int
    atom_hidden_size_dec: int
    atom_num_heads: int
    encoding_trunk: TrunkConfig
    flow_trunk: TrunkConfig
    atom_encoder: TrunkConfig
    atom_decoder: TrunkConfig
    coord_embedder: FourierConfig
    index_embedder: FourierConfig
    time_embedder: FourierConfig
    output_channels: int = 3
    bond_dim: int = 256
    protein_lm: str = "fuse:E1-600m_msa/esmc_6b_fullseq"
    plm_dims: tuple[int, ...] | None = None
    plm_num_layers: tuple[int, ...] | None = None
    plm_is_fused: bool | None = None
    use_length_condition: bool = True
    use_self_conditioning: bool = True
    use_chirality: bool = True
    chirality_include_non_ligand: bool = False
    scale: float = 16.0
    ref_scale: float = 5.0
    plm: PLMConfig = PLMConfig()
    sampler: SamplerConfig = SamplerConfig()

    @property
    def resolved_plm_dims(self) -> tuple[int, ...]:
        return (
            self.plm_dims
            if self.plm_dims is not None
            else tuple(PLM_DIMS[n][0] for n in parse_protein_lm(self.protein_lm))
        )

    @property
    def resolved_plm_num_layers(self) -> tuple[int, ...]:
        return (
            self.plm_num_layers
            if self.plm_num_layers is not None
            else tuple(PLM_DIMS[n][1] for n in parse_protein_lm(self.protein_lm))
        )

    @property
    def resolved_plm_is_fused(self) -> bool:
        return self.plm_is_fused if self.plm_is_fused is not None else self.protein_lm.startswith("fuse:")


@dataclass(frozen=True, slots=True)
class ConfidenceHeadConfig:
    hidden_size: int = 2048
    pair_rank: int = 64
    depth: int = 4
    num_heads: int = 32
    mlp_ratio: float = 4.0
    ffn_bias: bool = False
    qkv_bias: bool = False
    proj_bias: bool = False
    qk_norm: bool = True
    multiple_of: int = 256
    rope: RoPEConfig = RoPEConfig(embed_dim=2048, num_heads=32, num_axes=4, base=(2000.0, 10.0, 10.0, 10.0))
    pair_transition_n: int = 2
    num_plddt_bins: int = 50
    num_pae_bins: int = 64
    num_pde_bins: int = 64
    num_distogram_bins: int = 64
    distance_bin_start: float = 3.25
    distance_bin_end: float = 52.0
    distance_bin_step: float = 1.25
    max_atoms_per_token: int = 24
    clamp_s_trunk: float = 512.0


@dataclass(frozen=True, slots=True)
class E1Config:
    vocab_size: int = 34
    hidden_size: int = 1280
    intermediate_size: int = 3840
    num_hidden_layers: int = 30
    num_attention_heads: int = 20
    num_key_value_heads: int = 20
    max_num_sequences: int = 512
    max_num_positions_within_seq: int = 8192
    max_num_positions_global: int = 65536
    rope_theta_within_seq: float = 10000.0
    rope_theta_global: float = 500000.0
    global_attention_every_n_layers: int = 3
    rms_norm_eps: float = 1e-5
    clip_qkv: float | None = 8.0
    gated_mlp: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2


def e1_600m() -> E1Config:
    return E1Config()


def _make_config(
    name: str,
    *,
    hidden_size: int,
    num_heads: int,
    enc_depth: int,
    flow_depth: int,
    atom_hidden_size: int,
    atom_num_heads: int,
    atom_enc_depth: int,
    atom_dec_depth: int,
) -> ModelConfig:
    token_rope = RoPEConfig(embed_dim=hidden_size, num_heads=num_heads, num_axes=4, base=(2000.0, 10.0, 10.0, 10.0))
    atom_rope = RoPEConfig(embed_dim=hidden_size, num_heads=num_heads, num_axes=4, base=(2000.0, 20.0, 20.0, 20.0))
    return ModelConfig(
        name=name,
        hidden_size=hidden_size,
        num_heads=num_heads,
        atom_hidden_size_enc=atom_hidden_size,
        atom_hidden_size_dec=atom_hidden_size,
        atom_num_heads=atom_num_heads,
        encoding_trunk=TrunkConfig(enc_depth, hidden_size, num_heads, is_dit=False, rope=token_rope),
        flow_trunk=TrunkConfig(flow_depth, hidden_size, num_heads, is_dit=True, rope=token_rope),
        atom_encoder=TrunkConfig(
            atom_enc_depth,
            atom_hidden_size,
            atom_num_heads,
            is_dit=True,
            rope=atom_rope,
            mask_n_queries=32,
            mask_n_keys=128,
        ),
        atom_decoder=TrunkConfig(
            atom_dec_depth,
            atom_hidden_size,
            atom_num_heads,
            qkv_bias=True,
            ffn_bias=True,
            is_dit=True,
            rope=atom_rope,
            mask_n_queries=32,
            mask_n_keys=128,
        ),
        coord_embedder=FourierConfig(in_dim=3, num_freqs=128, max_period=20.0),
        index_embedder=FourierConfig(in_dim=1, num_freqs=128, max_period=2000.0),
        time_embedder=FourierConfig(in_dim=1, num_freqs=128, max_period=10.0, embed_mlp=False, embed_dim=hidden_size),
    )


def simplefold2_3b() -> ModelConfig:
    return _make_config(
        "SimpleFold2-3B",
        hidden_size=2048,
        num_heads=32,
        enc_depth=20,
        flow_depth=28,
        atom_hidden_size=768,
        atom_num_heads=12,
        atom_enc_depth=2,
        atom_dec_depth=6,
    )


def simplefold2_3b_pdbonly() -> ModelConfig:
    return replace(simplefold2_3b(), name="SimpleFold2-3B-PDB-only")


def simplefold2_850m() -> ModelConfig:
    return _make_config(
        "SimpleFold2-850M",
        hidden_size=1280,
        num_heads=20,
        enc_depth=16,
        flow_depth=16,
        atom_hidden_size=512,
        atom_num_heads=8,
        atom_enc_depth=2,
        atom_dec_depth=4,
    )


def simplefold2_410m() -> ModelConfig:
    return _make_config(
        "SimpleFold2-410M",
        hidden_size=1024,
        num_heads=16,
        enc_depth=12,
        flow_depth=12,
        atom_hidden_size=384,
        atom_num_heads=6,
        atom_enc_depth=2,
        atom_dec_depth=3,
    )


def simplefold2_155m() -> ModelConfig:
    return _make_config(
        "SimpleFold2-155M",
        hidden_size=768,
        num_heads=12,
        enc_depth=8,
        flow_depth=8,
        atom_hidden_size=256,
        atom_num_heads=4,
        atom_enc_depth=2,
        atom_dec_depth=2,
    )


def simplefold2_confidence() -> tuple[ModelConfig, ConfidenceHeadConfig]:
    return replace(simplefold2_3b(), name="SimpleFold2-Confidence"), ConfidenceHeadConfig()
