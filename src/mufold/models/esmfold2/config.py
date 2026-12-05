import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Literal, Self

__all__ = [
    "AtomEncoderConfig",
    "ConfidenceHeadConfig",
    "DiffusionAtomEncoderConfig",
    "DiffusionModuleConfig",
    "LmEncoderConfig",
    "ModelConfig",
    "MsaEncoderConfig",
    "StructureHeadConfig",
    "esmfold2",
    "esmfold2_0",
    "esmfold2_0_fast",
    "esmfold2_experimental",
    "esmfold2_experimental_critic",
    "esmfold2_experimental_fast",
    "esmfold2_fast",
]


@dataclass(frozen=True, slots=True)
class MsaEncoderConfig:
    enabled: bool = False
    # True: the encoder's output replaces the pair stream; False: it is added.
    overwrite: bool = True
    hidden_size: int = 128
    outer_hidden_size: int = 32
    num_hidden_layers: int = 4
    num_attention_heads: int = 8
    head_width: int = 32
    # Inference-time diversity: row subsampling above ``max_depth``, column masking.
    max_depth: int | None = 1024
    column_mask_rate: float = 0.1


@dataclass(frozen=True, slots=True)
class LmEncoderConfig:
    enabled: bool = True
    num_hidden_layers: int = 4
    lm_dropout: float = 0.25
    per_loop_lm_dropout: bool = True


@dataclass(frozen=True, slots=True)
class AtomEncoderConfig:
    hidden_size: int = 128
    output_dim: int = 768
    # Pre-halving token width; wins over ``output_dim`` when a checkpoint states it.
    token_hidden_size: int | None = None
    num_hidden_layers: int = 3
    num_attention_heads: int = 4
    expansion_ratio: int = 2
    spatial_rope_base_frequency: float = 20.0
    n_spatial_rope_pairs_per_axis: int = 2
    n_uid_rope_pairs: int = 10
    uid_rope_base_frequency: float = 10000.0

    @property
    def token_width(self) -> int:
        return self.token_hidden_size if self.token_hidden_size is not None else self.output_dim


@dataclass(frozen=True, slots=True)
class DiffusionAtomEncoderConfig:
    hidden_size: int = 128
    num_hidden_layers: int = 3
    num_attention_heads: int = 4


@dataclass(frozen=True, slots=True)
class DiffusionModuleConfig:
    sigma_data: float = 16.0
    token_hidden_size: int = 768
    fourier_dim: int = 256
    token_num_blocks: int = 12
    token_num_heads: int = 16
    transition_multiplier: int = 2
    atom_encoder: DiffusionAtomEncoderConfig = field(default_factory=DiffusionAtomEncoderConfig)
    c_z: int = 256
    c_s_inputs: int = 451
    relpos_r_max: int = 32
    relpos_s_max: int = 2


@dataclass(frozen=True, slots=True)
class StructureHeadConfig:
    diffusion_module: DiffusionModuleConfig = field(default_factory=DiffusionModuleConfig)
    distogram_bins: int = 64
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5
    inference_s_max: float = 160.0
    inference_s_min: float = 4e-4
    inference_p: float = 7.0
    inference_num_steps: int = 14


@dataclass(frozen=True, slots=True)
class ConfidenceHeadConfig:
    enabled: bool = True
    num_hidden_layers: int = 4
    num_plddt_bins: int = 50
    num_pde_bins: int = 64
    num_pae_bins: int = 64
    # Distance-bin embedding of the predicted structure: ``distogram_bins`` bins on [min, max].
    min_dist: float = 3.25
    max_dist: float = 50.75
    distogram_bins: int = 39


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str = "esmfold2"
    type: Literal["release", "experimental"] = "release"
    hidden_size: int = 384
    pairwise_hidden_size: int = 256
    single_inputs_size: int = 451
    sliding_window: int = 128
    folding_trunk_num_hidden_layers: int = 48
    parcae_num_coda_layers: int = 2
    n_relative_residx_bins: int = 32
    n_relative_chain_bins: int = 2
    num_loops: int = 20
    num_diffusion_samples: int = 32
    disable_msa_features: bool = False
    lm_dropout: float = 0.0
    # Not read by the model: ``lm_inputs(lm_mask_pct=...)`` takes it as an argument.
    lm_mask_pct: float = 0.0
    lm_d_model: int = 2560
    lm_num_layers: int = 80
    # Hub repository of the ESM-C backbone (the cached checkpoints do not bundle it). Informational:
    # ``load_model`` takes the ESM-C from the catalog entry or its ``esmc`` argument.
    esmc_id: str = "biohub/ESMC-6B"
    atom_encoder: AtomEncoderConfig = field(default_factory=lambda: AtomEncoderConfig(token_hidden_size=768))
    structure_head: StructureHeadConfig = field(default_factory=StructureHeadConfig)
    confidence_head: ConfidenceHeadConfig = field(default_factory=ConfidenceHeadConfig)
    msa_encoder: MsaEncoderConfig = field(default_factory=lambda: MsaEncoderConfig(enabled=True, head_width=16))
    lm_encoder: LmEncoderConfig = field(default_factory=LmEncoderConfig)

    def evolve(self, **changes: Any) -> Self:
        return replace(self, **changes)

    @classmethod
    def from_json(cls, source: str | Path | Mapping[str, Any], *, name: str | None = None) -> Self:
        raw = dict(source) if isinstance(source, Mapping) else json.loads(Path(source).read_text())
        raw.pop("model_type", None)
        tree = _resolve_legacy_keys(raw)
        kind = tree.get("type", "release")
        if kind not in ("release", "experimental"):
            raise ValueError(f"config type must be 'release' or 'experimental', got {kind!r}")
        # A named configuration section defaults to enabled when its flag is absent.
        for section in ("msa_encoder", "lm_encoder"):
            if isinstance(tree.get(section), dict):
                tree[section].setdefault("enabled", True)
        if kind != "release":  # the LM-side pair encoder is release-only; the experimental model never builds one
            tree["lm_encoder"] = {"enabled": False}
        # Missing fields in older configuration files use their original defaults.
        return _build(cls, {**tree, "name": name or f"esmfold2_{kind}"}, _REFERENCE_DEFAULTS)


def _build[T](cls: type[T], values: Any, defaults: Mapping[str, Any] | None = None) -> T:
    """`cls(**values)` with sections built recursively; keys the class does not declare are ignored."""
    if isinstance(values, cls):
        return values
    defaults = defaults or {}
    given: Mapping[str, Any] = {**defaults, **(values or {})}
    kwargs: dict[str, Any] = {}
    for f in fields(cls):  # ty: ignore[invalid-argument-type]
        if is_dataclass(f.type):
            kwargs[f.name] = _build(f.type, given.get(f.name), defaults.get(f.name))  # ty: ignore[invalid-argument-type]
        elif f.name in given:
            kwargs[f.name] = given[f.name]
    return cls(**kwargs)


# Defaults for missing fields in older configuration files.
_REFERENCE_DEFAULTS: dict[str, Any] = {
    "folding_trunk_num_hidden_layers": 24,
    "num_diffusion_samples": 8,
    "structure_head": {
        "distogram_bins": 128,
        "gamma_0": 0.605,
        "gamma_min": 1.107,
        "noise_scale": 0.0,
        "step_scale": 1.0,
        "inference_p": 8.0,
        "inference_num_steps": 68,
    },
    "confidence_head": {"min_dist": 2.0, "max_dist": 52.0, "distogram_bins": 128},
}


# Map older configuration paths to their current names.
_DM = "structure_head.diffusion_module"
_LEGACY_PATHS = {
    "d_single": "hidden_size",
    "d_pair": "pairwise_hidden_size",
    "inputs.d_inputs": "single_inputs_size",
    "inputs.atom_encoder.swa_window_size": "sliding_window",
    "inputs.atom_encoder.d_atom": "atom_encoder.hidden_size",
    "inputs.atom_encoder.d_token": "atom_encoder.output_dim",
    "inputs.atom_encoder.n_blocks": "atom_encoder.num_hidden_layers",
    "inputs.atom_encoder.n_heads": "atom_encoder.num_attention_heads",
    "inputs.atom_encoder.expansion_ratio": "atom_encoder.expansion_ratio",
    "inputs.atom_encoder.spatial_rope_base_frequency": "atom_encoder.spatial_rope_base_frequency",
    "inputs.atom_encoder.n_spatial_rope_pairs_per_axis": "atom_encoder.n_spatial_rope_pairs_per_axis",
    "inputs.atom_encoder.n_uid_rope_pairs": "atom_encoder.n_uid_rope_pairs",
    "inputs.atom_encoder.uid_rope_base_frequency": "atom_encoder.uid_rope_base_frequency",
    "folding_trunk.n_layers": "folding_trunk_num_hidden_layers",
    "parcae.coda_n_layers": "parcae_num_coda_layers",
    "msa_encoder_overwrite": "msa_encoder.overwrite",
    "msa_encoder.d_msa": "msa_encoder.hidden_size",
    "msa_encoder.d_hidden": "msa_encoder.outer_hidden_size",
    "msa_encoder.n_layers": "msa_encoder.num_hidden_layers",
    "msa_encoder.n_heads_msa": "msa_encoder.num_attention_heads",
    "msa_encoder.msa_head_width": "msa_encoder.head_width",
    "lm_encoder.n_layers": "lm_encoder.num_hidden_layers",
    "confidence_head.folding_trunk.n_layers": "confidence_head.num_hidden_layers",
    "structure_head.diffusion_module.c_atom": f"{_DM}.atom_encoder.hidden_size",
    "structure_head.diffusion_module.atom_num_blocks": f"{_DM}.atom_encoder.num_hidden_layers",
    "structure_head.diffusion_module.atom_num_heads": f"{_DM}.atom_encoder.num_attention_heads",
    "structure_head.diffusion_module.c_token": f"{_DM}.token_hidden_size",
}

_MISSING = object()


def _pop_path(tree: dict[str, Any], path: str) -> Any:
    *parents, leaf = path.split(".")
    node: Any = tree
    for part in parents:
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node.pop(leaf) if isinstance(node, dict) and leaf in node else _MISSING


def _set_path(tree: dict[str, Any], path: str, value: Any) -> None:
    *parents, leaf = path.split(".")
    node = tree
    for part in parents:
        node = node.setdefault(part, {})
    node.setdefault(leaf, value)


def _resolve_legacy_keys(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Map a pre-alignment ``config.json`` onto the current field names (a deep copy)."""
    if "num_recycles" in raw:
        raise ValueError("config.json uses 'num_recycles'; ESMFold2 calls this 'num_loops'")
    tree = copy.deepcopy(dict(raw))
    for old, new in _LEGACY_PATHS.items():
        value = _pop_path(tree, old)
        if value is not _MISSING:
            _set_path(tree, new, value)
    return tree


def esmfold2() -> ModelConfig:
    """``biohub/ESMFold2.1``: 48 trunk blocks, MSA encoder with head width 16."""
    return ModelConfig(name="esmfold2", structure_head=StructureHeadConfig(inference_num_steps=68))


def esmfold2_fast() -> ModelConfig:
    """``biohub/ESMFold2.1-Fast``: 24 trunk blocks, no MSA encoder, MSA features zeroed."""
    return ModelConfig(
        name="esmfold2_fast",
        folding_trunk_num_hidden_layers=24,
        disable_msa_features=True,
        structure_head=StructureHeadConfig(inference_num_steps=68),
        msa_encoder=MsaEncoderConfig(),
    )


def esmfold2_0() -> ModelConfig:
    """``biohub/ESMFold2`` (2.0): 48 trunk blocks, MSA encoder with head width 16."""
    return ModelConfig(name="esmfold2_0")


def esmfold2_0_fast() -> ModelConfig:
    """``biohub/ESMFold2-Fast`` (2.0): 24 trunk blocks, no MSA encoder, MSA features zeroed."""
    return ModelConfig(
        name="esmfold2_0_fast",
        folding_trunk_num_hidden_layers=24,
        disable_msa_features=True,
        msa_encoder=MsaEncoderConfig(),
    )


def esmfold2_experimental() -> ModelConfig:
    return ModelConfig(
        name="esmfold2_experimental",
        type="experimental",
        num_loops=3,
        num_diffusion_samples=8,
        atom_encoder=AtomEncoderConfig(output_dim=768),
        structure_head=StructureHeadConfig(distogram_bins=128),
        confidence_head=ConfidenceHeadConfig(min_dist=2.0, max_dist=52.0, distogram_bins=128),
        msa_encoder=MsaEncoderConfig(enabled=True, head_width=32),
        lm_encoder=LmEncoderConfig(enabled=False),
    )


def esmfold2_experimental_fast() -> ModelConfig:
    """`biohub/ESMFold2-Experimental-Fast`: 24 pair blocks, no MSA encoder, MSA features zeroed."""
    return esmfold2_experimental().evolve(
        name="esmfold2_experimental_fast",
        folding_trunk_num_hidden_layers=24,
        disable_msa_features=True,
        msa_encoder=MsaEncoderConfig(enabled=False, head_width=32),
    )


def esmfold2_experimental_critic(esmc_id: str, lm_d_model: int, lm_num_layers: int) -> ModelConfig:
    """`biohub/ESMFold2-Experimental-Fast-base<size>-step<k>`: the scaling critics, on a smaller ESM-C."""
    fast = esmfold2_experimental_fast()
    head = fast.structure_head
    return fast.evolve(
        name="esmfold2_experimental_critic",
        esmc_id=esmc_id,
        lm_d_model=lm_d_model,
        lm_num_layers=lm_num_layers,
        num_diffusion_samples=16,
        confidence_head=ConfidenceHeadConfig(enabled=False, min_dist=2.0, max_dist=52.0, distogram_bins=128),
        structure_head=replace(
            head,
            gamma_0=0.605,
            gamma_min=1.107,
            noise_scale=0.901,
            step_scale=1.638,
            inference_p=8.0,
            inference_num_steps=15,
        ),
    )
