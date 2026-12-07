from typing import Any

import equinox as eqx
import jax

from mufold.distributions import DistanceDistribution
from mufold.models.promera.model import PromeraModel
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import RecyclingState
from mufold.steering import TrunkState


class SteeringAdapter(eqx.Module):
    model: PromeraModel
    features: dict
    distribution: DistanceDistribution
    kernel: TriangleKernel = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded: bool = eqx.field(static=True)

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
            )
        if self.precision != "fp32":
            out = out | {"pdistogram": self.model.distogram_module(out["z"])}
        return self.state(out)
