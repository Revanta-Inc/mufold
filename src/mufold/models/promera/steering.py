from typing import Any

import equinox as eqx
import jax

from mufold.distributions import DistanceDistribution
from mufold.models.promera.model import PromeraModel
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import RecyclingState
from mufold.steering import TrunkState


def embed_from_trunk(
    trunk: dict[str, Any], precision: Precision, *, has_distogram_emb: bool = False
) -> dict[str, jax.Array]:
    """Extract constant trunk embeddings from the widened anchor pass, restoring their autocast dtypes."""
    comp = precision_dtype(precision)
    return {
        "s_inputs": trunk["s_inputs"],
        "s_init": trunk["s_init"] if comp is None else trunk["s_init"].astype(comp),
        "z_init": trunk["z_init"] if comp is None or has_distogram_emb else trunk["z_init"].astype(comp),
        "relpos": trunk["relpos"] if comp is None else trunk["relpos"].astype(comp),
    }


class SteeringAdapter(eqx.Module):
    model: PromeraModel
    features: dict
    distribution: DistanceDistribution
    kernel: TriangleKernel = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded: bool = eqx.field(static=True)
    embedded: dict[str, jax.Array] | None = None

    @property
    def deterministic(self) -> bool:
        return self.features["msa"].shape[0] <= self.model.msas_per_trunk_iter

    def state(self, output: dict[str, Any]) -> TrunkState:
        return TrunkState(
            output,
            RecyclingState(output["s"], output["z"]),
            eqx.tree_at(lambda d: d.values, self.distribution, output["pdistogram"]),
        )

    def advance(self, carry: RecyclingState, *, key: jax.Array) -> TrunkState:
        with autocast(precision_dtype(self.precision)):
            out = self.model.pairformer_forward(
                self.features,
                1,
                key=key,
                kernel=self.kernel,
                initial_state=carry,
                stop_recycling_gradient=False,
                remat=True,
                padded=self.padded,
                embedded=self.embedded,
                compute_distogram=self.precision == "fp32",
            )
        if self.precision != "fp32":
            out = out | {"pdistogram": self.model.distogram_module(out["z"])}
        return self.state(out)
