import equinox as eqx
import jax
from highpairformer import jax as _mlx

from mufold.distributions import DistanceDistribution
from mufold.models.esmfold2.model.common import ESMFold2Common
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold.nn.recycling import EmbeddedInputs, RecyclingState
from mufold.steering import EMBED_COMPILER_OPTIONS, TrunkState


class SteeringAdapter(eqx.Module):
    model: ESMFold2Common
    features: dict
    inputs: EmbeddedInputs
    hidden_states: jax.Array
    distribution: DistanceDistribution
    trimul_kernel: TriangleKernel = eqx.field(static=True)
    lm_dropout: float | None = eqx.field(static=True)
    msa_max_depth: int | None = eqx.field(static=True)
    msa_column_mask_rate: float | None = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded_msa: bool = eqx.field(static=True)

    def run(self, carry: RecyclingState | None, key: jax.Array, passes: int) -> TrunkState:
        assert self.inputs.token_mask is not None
        draws = self.model.draw_trunk(
            key,
            self.inputs.token_mask.shape[0],
            msa_depth=self.features["msa"].shape[0] if "msa" in self.features else None,
            msa_valid_rows=self.features["msa_attention_mask"].any(axis=-1)
            if self.padded_msa and "msa_attention_mask" in self.features
            else None,
            num_loops=passes - 1,
            lm_dropout=self.lm_dropout,
            msa_max_depth=self.msa_max_depth,
            msa_column_mask_rate=self.msa_column_mask_rate,
        )
        z, recycled = self.model.trunk_with_state(
            self.features,
            self.inputs,
            self.hidden_states,
            draws,
            num_loops=passes - 1,
            lm_dropout=self.lm_dropout,
            kernel=self.trimul_kernel,
            remat=True,
            stop_recycling_gradient=False,
            precision=self.precision,
            fp32_residuals=self.precision != "fp32",
            initial_state=carry,
        )
        return TrunkState(z, recycled, eqx.tree_at(lambda d: d.logits, self.distribution, self.model.distogram(z)))

    def advance(self, carry: RecyclingState, *, key: jax.Array) -> TrunkState:
        return self.run(carry, key, 1)


@_mlx.filter_jit
def initial_state(adapter: SteeringAdapter, key: jax.Array, passes: int) -> TrunkState:
    return adapter.run(None, key, passes)


@_mlx.filter_jit(compiler_options=EMBED_COMPILER_OPTIONS)
def embed(model: ESMFold2Common, features: dict) -> EmbeddedInputs:
    return model.embed_inputs(features)
