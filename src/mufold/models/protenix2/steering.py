import equinox as eqx
import jax
from highpairformer import jax as _mlx

from mufold.distributions import DistanceDistribution
from mufold.models.protenix2.model.protenix import Protenix, TrunkOutputs, draw_trunk
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import RecyclingState
from mufold.steering import EMBED_COMPILER_OPTIONS, TrunkState


@_mlx.filter_jit(compiler_options=EMBED_COMPILER_OPTIONS)
def embed_inputs(model: Protenix, batch: dict) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Precompute constant input-embedder and initial-pair tensors once before steering."""
    with autocast(None):
        s_inputs, s_init = model.embed_inputs(batch)
        z_init = model.initial_pair(s_init, batch)
    return s_inputs, s_init, z_init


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
    embedded: tuple[jax.Array, jax.Array, jax.Array] | None = None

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
                embedded=self.embedded,
            )
        return self.state(out, self.model.distogram(out))
