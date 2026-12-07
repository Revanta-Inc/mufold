import equinox as eqx
import jax

from mufold.distributions import DistanceDistribution
from mufold.models.protenix2.model.protenix import Protenix, TrunkOutputs, draw_trunk
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import RecyclingState
from mufold.steering import TrunkState


class SteeringAdapter(eqx.Module):
    model: Protenix
    batch: dict
    distribution: DistanceDistribution
    trimul_kernel: TriangleKernel = eqx.field(static=True)
    triatt_kernel: TriangleKernel = eqx.field(static=True)
    mc_dropout: bool | None = eqx.field(static=True)
    msa_sampling: bool = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded: bool = eqx.field(static=True)

    @property
    def deterministic(self) -> bool:
        return self.mc_dropout is False and not self.msa_sampling

    def state(self, output: TrunkOutputs, logits: jax.Array) -> TrunkState:
        return TrunkState(
            output,
            output.recycling_state,
            eqx.tree_at(lambda d: d.values, self.distribution, logits),
        )

    def advance(self, carry: RecyclingState, *, key: jax.Array) -> TrunkState:
        draws = draw_trunk(
            key,
            self.model.config,
            self.batch["msa_row_mask"],
            n_cycle=1,
            mc_dropout=self.mc_dropout,
            msa_sampling=self.msa_sampling,
        )
        with autocast(precision_dtype(self.precision)):
            out = self.model.embed_trunk(
                self.batch,
                draws,
                n_cycle=1,
                initial_state=carry,
                trimul_kernel=self.trimul_kernel,
                triatt_kernel=self.triatt_kernel,
                stop_recycling_gradient=False,
                remat=True,
                fp32_residuals=self.precision != "fp32",
                padded=self.padded,
            )
        return self.state(out, self.model.distogram(out))
