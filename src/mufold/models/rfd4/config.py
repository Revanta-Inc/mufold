import json
import math
from dataclasses import dataclass, fields, replace
from importlib.resources import files
from typing import Any, Literal


@dataclass(frozen=True)
class NetworkConfig:
    nlayers: int = 14
    token_dim: int = 768
    nheads: int = 12
    pair_repr_dim: int = 384
    dim_cond: int = 256
    latent_dim: int = 32
    n_residue_types: int = 147
    norm_type: str = "layer_norm"
    token_type_emb_dim: int = 32
    cath_emb_dim: int = 32
    t_emb_dim: int = 256
    charge_emb_dim: int = 16
    element_emb_dim: int = 16
    seq_sep_dim: int = 64
    xt_pair_dist_dim: int = 30
    xt_pair_dist_min: float = 0.1
    xt_pair_dist_max: float = 3.0
    feats_seq: tuple[str, ...] = ()
    feats_cond_seq: tuple[str, ...] = ()
    feats_pair_repr: tuple[str, ...] = ()
    feats_pair_cond: tuple[str, ...] = ()
    update_pair_repr: bool = False
    update_pair_repr_every_n: int = 2
    use_tri_mult: bool = False
    tri_mult_c: int = 256
    tri_mult_bias: bool = True
    pair_write: str = "sum"
    use_attn_pair_bias: bool = True
    use_qkln: bool = True
    recycle_enabled: bool = False
    recycle_conditioning_dim: int = 1
    sequence_readout_enabled: bool = False
    bb_ca_parameterization: str = "v"
    local_latents_parameterization: str = "v"
    abs_coors: bool = False
    noise_align_chirality: bool = False
    noise_align_chirality_translate: bool = False
    noise_align_internal_coords: bool = False
    noise_align_internal_coords_translate: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NetworkConfig":
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in names}
        for name in ("feats_seq", "feats_cond_seq", "feats_pair_repr", "feats_pair_cond"):
            values[name] = tuple(data.get(name) or ())
        values["latent_dim"] = data.get("latent_dim", data.get("latent_z_dim", 32))
        recycle = data.get("recycle") or {}
        values["recycle_enabled"] = recycle.get("enabled", False)
        depth = {"last": 1, "last2": 2}.get(recycle.get("grad"), recycle.get("training_max_recycles", 1))
        values["recycle_conditioning_dim"] = recycle.get("conditioning_dim", depth)
        values["sequence_readout_enabled"] = (data.get("sequence_readout") or {}).get("enabled", False)
        for mode, parameterization in (data.get("output_parameterization") or {}).items():
            values[f"{mode}_parameterization"] = parameterization
        return cls(**values)


@dataclass(frozen=True)
class RFD4Config:
    nn: NetworkConfig
    encoder: NetworkConfig
    decoder: NetworkConfig
    zero_com_noise: bool = True
    stochastic_centering_scale: float = 0.2

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RFD4Config":
        data = data.get("config", data)
        ae = data.get("autoencoder") or data["autoencoder_config"]["nn_ae"]
        ca_noise = data["product_flowmatcher"]["bb_ca"]
        if ca_noise.get("stochastic_centering_mode") != "x_0" or ca_noise.get("stochastic_centering_group_keys") != [
            "molecule_iid"
        ]:
            raise ValueError("This generator requires the release's per-molecule x_0 centering configuration")
        return cls(
            NetworkConfig.from_dict(data["nn"]),
            NetworkConfig.from_dict(ae["encoder"]),
            NetworkConfig.from_dict(ae["decoder"]),
            ca_noise["zero_com_noise"],
            ca_noise["stochastic_centering_scale"],
        )


def rfd4_release() -> RFD4Config:
    return RFD4Config.from_dict(json.loads(files("mufold.models.rfd4").joinpath("release.json").read_text()))


@dataclass(frozen=True)
class ModalitySampler:
    schedule: Literal["log", "power", "uniform"] = "log"
    power: float = 2.0
    gt_mode: Literal["1/t", "tan", "1-t/t", "ode"] = "1/t"
    sampling_mode: Literal["vf_tsr", "sc", "vf"] = "vf_tsr"
    tsr_k: float = 16.0
    tsr_sigma: float = 3.0
    sc_scale_noise: float = 1.0
    t_lim_ode: float = 0.95
    t_lim_ode_below: float = 0.02
    center_every_step: bool = False


@dataclass(frozen=True)
class SamplerConfig:
    num_steps: int = 60
    tail_steps: int = 10
    tail_step_multiplier: int = 2
    bb_ca: ModalitySampler = ModalitySampler()
    local_latents: ModalitySampler = ModalitySampler(schedule="power", gt_mode="tan", tsr_k=4.0, tsr_sigma=12.0)
    recycle_schedule: tuple[tuple[int, int], ...] = ((5, 6), (10, 5), (5, 4), (10, 3), (20, 2), (10, 1))
    recycling_steps: int | None = None
    condition_on_recycle_remaining: bool = True
    condition_decoder_on_sequence_prediction: bool = True
    inverse_folding: bool = False
    partial_trajectory_fraction_steps: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.inverse_folding, bool):
            raise ValueError("inverse_folding must be a bool")
        fraction = self.partial_trajectory_fraction_steps
        if fraction is not None:
            if isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 < fraction <= 1:
                raise ValueError("partial_trajectory_fraction_steps must be finite and in (0, 1]")
            if self.inverse_folding:
                raise ValueError("partial diffusion and inverse_folding are mutually exclusive")
        if isinstance(self.num_steps, bool) or not isinstance(self.num_steps, int) or self.num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        if fraction is not None and self.sampling_steps < 1:
            raise ValueError("partial_trajectory_fraction_steps rounds to zero denoising steps")
        if self.tail_steps < 0 or self.tail_step_multiplier < 1:
            raise ValueError("tail_steps must be nonnegative and tail_step_multiplier positive")
        if self.tail_steps and (
            self.tail_step_multiplier < 2 or self.num_steps < self.tail_steps * self.tail_step_multiplier
        ):
            raise ValueError("num_steps must cover tail_steps * tail_step_multiplier (at least 2)")
        if self.recycling_steps is not None:
            if (
                isinstance(self.recycling_steps, bool)
                or not isinstance(self.recycling_steps, int)
                or self.recycling_steps < 0
            ):
                raise ValueError("recycling_steps must be a nonnegative integer")
        elif sum(width for width, _ in self.recycle_schedule) != self.num_steps:
            raise ValueError("recycle_schedule must cover num_steps; use recycling_steps for a constant depth")
        if any(width < 1 or depth < 1 for width, depth in self.recycle_schedule):
            raise ValueError("recycle_schedule widths and depths must be positive")
        for cfg in (self.bb_ca, self.local_latents):
            if cfg.schedule not in ("log", "power", "uniform") or cfg.power <= 0:
                raise ValueError("unsupported schedule or nonpositive power")
            if cfg.sampling_mode not in ("vf_tsr", "sc", "vf") or cfg.gt_mode not in ("1/t", "tan", "1-t/t", "ode"):
                raise ValueError("unsupported sampling or noise mode")
            if cfg.tsr_k <= 0 or cfg.tsr_sigma <= 0 or cfg.sc_scale_noise < 0:
                raise ValueError("TSR parameters must be positive and noise scale nonnegative")

    def depths(self) -> tuple[int, ...]:
        if self.recycling_steps is not None:
            return (self.recycling_steps + 1,) * self.num_steps
        return tuple(depth for width, depth in self.recycle_schedule for _ in range(width))

    @property
    def sampling_steps(self) -> int:
        fraction = self.partial_trajectory_fraction_steps
        return self.num_steps if fraction is None else round(fraction * self.num_steps)

    def deterministic(self) -> "SamplerConfig":
        return replace(
            self, bb_ca=replace(self.bb_ca, gt_mode="ode"), local_latents=replace(self.local_latents, gt_mode="ode")
        )
