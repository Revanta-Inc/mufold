from dataclasses import dataclass, field, replace
from typing import Any

__all__ = [
    "AffinityConfig",
    "Dims",
    "EmbedderConfig",
    "EsmConfig",
    "InferenceConfig",
    "NessoConfig",
    "PairformerConfig",
    "nesso1",
]


@dataclass(frozen=True)
class Dims:
    """Widths shared by every module."""

    atom_s: int = 128
    atom_z: int = 16
    token_s: int = 384
    token_z: int = 128
    # Atom channels are position, element one-hot, and name characters, followed by charge, chirality, and
    # hybridization when enabled.
    atom_feature_dim: int = 390
    atoms_per_window_queries: int = 32
    atoms_per_window_keys: int = 128
    num_dist_bins: int = 64
    max_dist: float = 22.0


@dataclass(frozen=True)
class EmbedderConfig:
    atom_encoder_depth: int = 3
    atom_encoder_heads: int = 4
    add_additional_atom_features: bool = True
    pocket_conditioning: bool = False
    # Off in the release; each would add a term to the single representation.
    add_cyclic_flag: bool = False
    add_mol_type_feat: bool = False
    use_no_atom_char: bool = False


@dataclass(frozen=True)
class EsmConfig:
    esm_embed_dim: int = 1280
    esm_num_layers: int = 34
    # False in the release: only ESM-2's final hidden layer is used, so the
    # ``esm_layer_weights`` parameter does not exist in the checkpoint.
    use_esm_all_layers: bool = False


@dataclass(frozen=True)
class PairformerConfig:
    num_blocks: int = 48
    pairwise_head_width: int = 32
    pairwise_num_heads: int = 4
    post_layer_norm: bool = False


@dataclass(frozen=True)
class AffinityConfig:
    num_blocks: int = 8
    pairwise_head_width: int = 32
    pairwise_num_heads: int = 4
    esm_embed_dim: int = 1280
    # ``transformer_args["token_s"]``: the hidden width of the output MLPs.
    heads_token_s: int = 384
    classification_head: bool = True


@dataclass(frozen=True)
class InferenceConfig:
    """`predict_args` as `nesso predict` sets them (its CLI defaults)."""

    recycling_steps: int = 5
    pose_protein_cutoff: float = 15.0
    affinity_protein_cutoff: float = 15.0
    refine_protein_inference: bool = True
    refine_protein_cutoff: float = 22.0
    refine_protein_tokens_budget: int = 256


@dataclass(frozen=True)
class NessoConfig:
    dims: Dims = field(default_factory=Dims)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    esm: EsmConfig = field(default_factory=EsmConfig)
    pairformer: PairformerConfig = field(default_factory=PairformerConfig)
    affinity: AffinityConfig = field(default_factory=AffinityConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    affinity_prediction: bool = True

    def replace(self, **updates: Any) -> "NessoConfig":
        return replace(self, **updates)


def nesso1() -> NessoConfig:
    return NessoConfig()
