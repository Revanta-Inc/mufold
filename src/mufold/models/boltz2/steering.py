import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as _mlx

from mufold.distributions import DistanceDistribution
from mufold.models.boltz2.model.boltz2 import Boltz2, TrunkOutput
from mufold.models.boltz2.model.trunk import trunk_inputs
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import RecyclingState
from mufold.steering import EMBED_COMPILER_OPTIONS, TrunkState


@_mlx.filter_jit(compiler_options=EMBED_COMPILER_OPTIONS)
def embed_inputs(
    model: Boltz2, features: dict, precision: Precision, *, s_inputs: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Precompute constant trunk-init tensors once before steering (reusing anchor `s_inputs` when available)."""
    with autocast(precision_dtype(precision)):
        if s_inputs is None:
            s_inputs = model.input_embedder(features)
        s_init, z_init, relpos = trunk_inputs(model, s_inputs, features)
    msa_mask = features["msa_mask"].astype(jnp.float32)
    msa_num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask, msa_mask), 1)
    return s_inputs, s_init, z_init, relpos, msa_num_mask


class SteeringAdapter(eqx.Module):
    model: Boltz2
    features: dict
    distribution: DistanceDistribution
    kernel: TriangleKernel = eqx.field(static=True)
    templates: bool = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded: bool = eqx.field(static=True)
    embedded: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None = None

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
        emb = None if self.embedded is None else self.embedded[:4]
        msa_num_mask = None if self.embedded is None else self.embedded[4]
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
                embedded=emb,
                msa_num_mask=msa_num_mask,
                compute_distogram=self.precision == "fp32",
            )
        if self.precision != "fp32":
            out = out._replace(pdistogram=self.model.distogram_module(out.z))
        return self.state(out)
