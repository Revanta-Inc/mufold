import equinox as eqx
import jax

from mufold.distributions import DistanceDistribution
from mufold.models.boltz2.model.boltz2 import Boltz2, TrunkOutput
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import RecyclingState
from mufold.steering import TrunkState


class SteeringAdapter(eqx.Module):
    model: Boltz2
    features: dict
    distribution: DistanceDistribution
    kernel: TriangleKernel = eqx.field(static=True)
    templates: bool = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded: bool = eqx.field(static=True)

    @property
    def deterministic(self) -> bool:
        return True

    def state(self, output: TrunkOutput) -> TrunkState:
        return TrunkState(
            output,
            output.recycling_state,
            eqx.tree_at(lambda d: d.values, self.distribution, output.pdistogram[:, :, 0]),
        )

    def advance(self, carry: RecyclingState, *, key: jax.Array) -> TrunkState:
        with autocast(precision_dtype(self.precision)):
            out = self.model.trunk(
                self.features,
                recycling_steps=0,
                templates=self.templates,
                kernel=self.kernel,
                initial_state=carry,
                stop_recycling_gradient=False,
                remat=True,
                padded=self.padded,
            )
        if self.precision != "fp32":
            out = out._replace(pdistogram=self.model.distogram_module(out.z))
        return self.state(out)
