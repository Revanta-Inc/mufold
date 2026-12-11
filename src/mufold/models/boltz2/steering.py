import equinox as eqx
import jax
from highpairformer import jax as hpf_jax

from mufold.distributions import DistanceDistribution
from mufold.models.boltz2.model.boltz2 import Boltz2, TrunkOutput, distogram_logits
from mufold.models.boltz2.model.trunk import trunk_inputs
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.precision import Precision, autocast, large_n_above, precision_dtype
from mufold.nn.recycling import EmbeddedInputs, RecyclingState
from mufold.steering import EMBED_COMPILER_OPTIONS, TrunkState


@hpf_jax.filter_jit(compiler_options=EMBED_COMPILER_OPTIONS)
def embed_inputs(
    model: Boltz2,
    features: dict,
    precision: Precision,
    *,
    s_inputs: jax.Array | None = None,
    return_relpos: bool | None = None,
) -> EmbeddedInputs:
    """Precompute constant trunk-init tensors once before steering (reusing anchor `s_inputs` when available)."""
    with autocast(precision_dtype(precision)):
        if s_inputs is None:
            s_inputs = model.input_embedder(features)
        n = int(s_inputs.shape[0])
        keep_relpos = n <= large_n_above() if return_relpos is None else return_relpos
        return trunk_inputs(
            model,
            s_inputs,
            features,
            return_relpos=keep_relpos,
            retain_z_init=n <= large_n_above(2.0),
        )


class SteeringAdapter(eqx.Module):
    model: Boltz2
    features: dict
    distribution: DistanceDistribution
    kernel: TriangleKernelSpec = eqx.field(static=True)
    templates: bool = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded: bool = eqx.field(static=True)
    embedded: EmbeddedInputs | None = None

    @property
    def deterministic(self) -> bool:
        return True

    def state(self, output: TrunkOutput) -> TrunkState:
        return TrunkState(
            output,
            output.recycling_state,
            eqx.tree_at(lambda d: d.logits, self.distribution, output.pdistogram),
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
                embedded=self.embedded,
                compute_distogram=self.precision == "fp32",
            )
        if self.precision != "fp32":
            out = out._replace(pdistogram=distogram_logits(self.model, out.z))
        return self.state(out)
