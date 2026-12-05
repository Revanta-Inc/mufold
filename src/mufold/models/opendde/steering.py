from typing import Any

import equinox as eqx
import jax

from mufold.distributions import DistanceDistribution
from mufold.models.opendde.model.opendde import OpenDDE, TrunkOutputs
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import RecyclingState
from mufold.steering import TrunkState


class SteeringAdapter(eqx.Module):
    model: OpenDDE
    batch: dict
    msa: dict | None
    templates: Any
    distribution: DistanceDistribution
    trimul_kernel: TriangleKernel = eqx.field(static=True)
    triatt_kernel: TriangleKernel = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)

    def state(self, output: TrunkOutputs, logits: jax.Array) -> TrunkState:
        return TrunkState(
            output,
            output.recycling_state,
            eqx.tree_at(lambda d: d.values, self.distribution, logits),
        )

    def advance(self, carry: RecyclingState, *, key: jax.Array) -> TrunkState:
        features, multiplicity = (None, None) if self.templates is None else self.templates
        with autocast(precision_dtype(self.precision)):
            out = self.model.embed_trunk(
                self.batch,
                n_token=carry.z.shape[0],
                n_cycle=1,
                initial_state=carry,
                template_features=features,
                template_multiplicity=multiplicity,
                msa=self.msa,
                trimul_kernel=self.trimul_kernel,
                triatt_kernel=self.triatt_kernel,
                stop_recycling_gradient=False,
                remat=True,
                fp32_residuals=self.precision != "fp32",
            )
        return self.state(out, self.model.distogram_head(out.z))
