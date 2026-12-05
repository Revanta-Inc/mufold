from collections.abc import Mapping
from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from mufold.models.rfd4.config import SamplerConfig

type TokenValue = float | np.ndarray | Array


@dataclass(frozen=True)
class TokenSampling:
    """Each token follows the seed’s forward marginal until start_t, rounded down to a schedule boundary. Release times
    must be in [0, 1).
    """

    start_t: TokenValue | None = None
    tsr_k: TokenValue | None = None
    tsr_sigma: TokenValue | None = None


@dataclass(frozen=True)
class SpatialSampling:
    """Independent spatial controls for coordinates and sequence/side-chain latents."""

    bb_ca: TokenSampling = TokenSampling()
    local_latents: TokenSampling = TokenSampling()

    def __post_init__(self) -> None:
        if not isinstance(self.bb_ca, TokenSampling) or not isinstance(self.local_latents, TokenSampling):
            raise TypeError("spatial modalities must be TokenSampling instances")

    @property
    def requires_seed(self) -> bool:
        return self.bb_ca.start_t is not None or self.local_latents.start_t is not None


class ResolvedSampling(eqx.Module):
    release_steps: Array
    tsr_k: Array
    tsr_sigma: Array
    requires_seed: bool = eqx.field(static=True)
    holds_tokens: bool = eqx.field(static=True)

    def temperatures(self, modality: int) -> dict[str, Array]:
        return {"tsr_k": self.tsr_k[:, modality, None], "tsr_sigma": self.tsr_sigma[:, modality, None]}

    def without_corruption(self) -> "ResolvedSampling":
        return ResolvedSampling(jnp.zeros_like(self.release_steps), self.tsr_k, self.tsr_sigma, False, False)


def _values(value: TokenValue | None, default: float, present: np.ndarray, name: str) -> np.ndarray:
    n = len(present)
    if value is None:
        return np.full(n, default, np.float32)
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or array.ndim > 1:
        raise ValueError(f"{name} must be a numeric scalar or token vector")
    if array.ndim == 1 and (len(array) > n or present[len(array) :].any()):
        raise ValueError(f"{name} must cover every input token and may omit only trailing padding")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite and representable in float32")
    result = np.full(n, default, np.float32)
    if array.ndim == 0:
        result[:] = array
    else:
        result[: len(array)] = array
    return result


def resolve_sampling(
    spatial: SpatialSampling,
    features: Mapping[str, np.ndarray],
    cfg: SamplerConfig,
    times: np.ndarray,
) -> ResolvedSampling:
    if not isinstance(spatial, SpatialSampling):
        raise TypeError("spatial must be a SpatialSampling instance")
    if spatial.requires_seed and cfg.inverse_folding:
        raise ValueError("spatial release times cannot be combined with inverse_folding")
    present = features["padding_mask"]
    emit = present & ~features["is_in_context_conditioning"]
    masks = (emit, emit & features["supports_local_latent"])
    releases, ks, sigmas = [], [], []
    for i, (name, control, modality, mask) in enumerate(
        zip(
            ("bb_ca", "local_latents"),
            (spatial.bb_ca, spatial.local_latents),
            (cfg.bb_ca, cfg.local_latents),
            masks,
            strict=True,
        )
    ):
        start = _values(control.start_t, float(times[0, i]), present, f"{name}.start_t")
        if np.any((start < 0) | (start >= 1)):
            raise ValueError(f"{name}.start_t must be in [0, 1)")
        if cfg.sampling_steps < cfg.num_steps and control.start_t is not None and np.any(start[mask] < times[0, i]):
            raise ValueError(f"{name}.start_t precedes the retained schedule; increase the partial fraction or omit it")
        release = np.searchsorted(times[:, i], start, side="right") - 1
        releases.append(np.where(mask, np.clip(release, 0, len(times) - 2), 0))
        for field, default, values in (("tsr_k", modality.tsr_k, ks), ("tsr_sigma", modality.tsr_sigma, sigmas)):
            override = getattr(control, field)
            if override is not None and modality.sampling_mode != "vf_tsr":
                raise ValueError(f"{name}.{field} requires vf_tsr sampling")
            array = _values(override, default, present, f"{name}.{field}")
            if np.any(array <= 0):
                raise ValueError(f"{name}.{field} must be positive")
            values.append(np.where(mask, array, default))
    release_steps = np.stack(releases, -1).astype(np.int32)
    return ResolvedSampling(
        jnp.asarray(release_steps),
        jnp.asarray(np.stack(ks, -1)),
        jnp.asarray(np.stack(sigmas, -1)),
        spatial.requires_seed,
        bool(release_steps.any()),
    )
