from collections.abc import Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.nn import Initializer, LayerNorm, Linear

__all__ = [
    "DistogramHead",
    "ExperimentallyResolvedHead",
    "MaskedMsaHead",
    "PredictedAlignedErrorHead",
    "PredictedLDDTHead",
]


def _final_init(zero_init: bool) -> Initializer:
    return "zeros" if zero_init else "linear"


class DistogramHead(eqx.Module):
    half_logits: Linear
    first_break: float = eqx.field(static=True)
    last_break: float = eqx.field(static=True)
    num_bins: int = eqx.field(static=True)

    def __init__(self, config: Config, pair_channel: int, *, key: PRNGKeyArray, zero_init: bool = True) -> None:
        self.half_logits = Linear(pair_channel, config.num_bins, key=key, initializer=_final_init(zero_init))
        self.first_break = config.first_break
        self.last_break = config.last_break
        self.num_bins = config.num_bins

    def __call__(self, representations: Mapping[str, Array]) -> dict[str, Array]:
        """``logits`` ``[n, n, num_bins]`` from ``pair``, and ``bin_edges`` ``[num_bins - 1]``."""
        half_logits = self.half_logits(representations["pair"])
        logits = half_logits + jnp.swapaxes(half_logits, -2, -3)
        breaks = jnp.linspace(self.first_break, self.last_break, self.num_bins - 1)
        return {"logits": logits, "bin_edges": breaks}


class MaskedMsaHead(eqx.Module):
    """BERT-style reconstruction of the masked MSA (Suppl. 1.9.9)."""

    logits: Linear

    def __init__(
        self,
        config: Config,
        msa_channel: int,
        *,
        key: PRNGKeyArray,
        multimer_mode: bool = False,
        zero_init: bool = True,
    ) -> None:
        num_output = len(residue_constants.restypes_with_x_and_gap) if multimer_mode else config.num_output
        self.logits = Linear(msa_channel, num_output, key=key, initializer=_final_init(zero_init))

    def __call__(self, representations: Mapping[str, Array]) -> dict[str, Array]:
        """``logits`` ``[s, n, num_output]`` from ``msa``."""
        return {"logits": self.logits(representations["msa"])}


class PredictedLDDTHead(eqx.Module):
    """Binned per-residue lDDT-Ca, the pLDDT confidence (Suppl. Alg. 29)."""

    input_layer_norm: LayerNorm
    act_0: Linear
    act_1: Linear
    logits: Linear

    def __init__(self, config: Config, single_channel: int, *, key: PRNGKeyArray, zero_init: bool = True) -> None:
        k0, k1, k2 = jax.random.split(key, 3)
        c = config.num_channels
        self.input_layer_norm = LayerNorm(single_channel)
        self.act_0 = Linear(single_channel, c, key=k0, initializer="relu")
        self.act_1 = Linear(c, c, key=k1, initializer="relu")
        self.logits = Linear(c, config.num_bins, key=k2, initializer=_final_init(zero_init))

    def __call__(self, representations: Mapping[str, Array]) -> dict[str, Array]:
        """``logits`` ``[n, num_bins]`` from ``structure_module``."""
        act = self.input_layer_norm(representations["structure_module"])
        act = jax.nn.relu(self.act_0(act))
        act = jax.nn.relu(self.act_1(act))
        return {"logits": self.logits(act)}


class PredictedAlignedErrorHead(eqx.Module):
    """Binned aligned error of residue j in residue i's frame, for PAE and pTM (Suppl. 1.9.7)."""

    logits: Linear
    max_error_bin: float = eqx.field(static=True)
    num_bins: int = eqx.field(static=True)

    def __init__(self, config: Config, pair_channel: int, *, key: PRNGKeyArray, zero_init: bool = True) -> None:
        self.logits = Linear(pair_channel, config.num_bins, key=key, initializer=_final_init(zero_init))
        self.max_error_bin = config.max_error_bin
        self.num_bins = config.num_bins

    def __call__(self, representations: Mapping[str, Array]) -> dict[str, Array]:
        """``logits`` ``[n, n, num_bins]`` from ``pair``, and ``breaks`` ``[num_bins - 1]``."""
        logits = self.logits(representations["pair"])
        breaks = jnp.linspace(0.0, self.max_error_bin, self.num_bins - 1)
        return {"logits": logits, "breaks": breaks}


class ExperimentallyResolvedHead(eqx.Module):
    logits: Linear

    def __init__(self, config: Config, single_channel: int, *, key: PRNGKeyArray, zero_init: bool = True) -> None:
        del config  # nothing configures the forward pass
        self.logits = Linear(single_channel, 37, key=key, initializer=_final_init(zero_init))

    def __call__(self, representations: Mapping[str, Float[Array, "..."]]) -> dict[str, Array]:
        """``logits`` ``[n, 37]`` from ``single``; a sigmoid gives probabilities."""
        return {"logits": self.logits(representations["single"])}
