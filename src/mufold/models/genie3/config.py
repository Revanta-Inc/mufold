from dataclasses import dataclass, field

from mufold.models.genie3.features import ATOM_SYMBOLS, ATOM_TYPES, N_RESTYPE

__all__ = ["DiffusionConfig", "Genie3Config", "SamplerConfig", "genie3_v1"]

# Widths of the one-hot blocks `V1SingleFeatureNet` concatenates, taken from the
# tables that build them: a hard-coded copy here would silently disagree with
# `features.py` the moment either table changed, and `c_s_input` would size
# `linear` for a feature vector of a different width.
N_ATOM_TYPE = len(ATOM_TYPES)
N_ATOM_SYMBOL = len(ATOM_SYMBOLS)


@dataclass(frozen=True)
class Genie3Config:
    c_s: int = 384
    c_z: int = 128
    n_timestep: int = 1000
    max_n_res: int = 256  # Positional sinusoid scale from training, not a sequence-length limit.
    max_n_chain: int = 4

    # Single-feature embedder
    c_pos_emb: int = 256
    c_chain_emb: int = 64
    c_timestep_emb: int = 512

    # Pair-feature embedder
    max_relative_index: int = 32
    max_relative_chain: int = 2
    template_dist_bin_min: float = 0.0
    template_dist_bin_max: float = 32.0
    template_dist_no_bins: int = 65
    cond_template_dist_bin_min: float = 0.0
    cond_template_dist_bin_max: float = 32.0
    cond_template_dist_no_bins: int = 65

    # Latent (pair) transformer
    n_pair_transform_layer: int = 5
    n_global_token: int = 10
    pair_transition_n: int = 4
    ipa_c_hidden: int = 16
    ipa_no_heads: int = 12
    ipa_no_qk_points: int = 4
    ipa_no_v_points: int = 8
    n_structure_transition_layer: int = 1

    # Structure decoder
    n_structure_layer: int = 8
    n_structure_block: int = 1

    @property
    def c_s_input(self) -> int:
        """Width of the single embedder's input, before its projection."""
        return (
            2 * self.c_pos_emb  # token_index, residue_index
            + self.c_chain_emb  # asym_id
            + self.c_timestep_emb  # diffusion timestep
            + N_RESTYPE
            + N_ATOM_TYPE
            + N_ATOM_SYMBOL
            + 9  # nine scalar masks
        )


@dataclass(frozen=True)
class DiffusionConfig:
    n_timestep: int = 1000
    schedule: str = "cosine"


@dataclass(frozen=True)
class SamplerConfig:
    direction_scale: float = 0.8
    eta: float = 1.0
    n_sample_step: int = 100
    noise_scale: float = 1.0
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)


def genie3_v1() -> Genie3Config:
    return Genie3Config()
