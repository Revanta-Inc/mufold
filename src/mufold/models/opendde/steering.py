from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from highpairformer import jax as _mlx

from mufold.distributions import DistanceDistribution
from mufold.models.opendde.model.opendde import OpenDDE, TrunkOutputs
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import RecyclingState
from mufold.steering import EMBED_COMPILER_OPTIONS, TrunkState


@_mlx.filter_jit(compiler_options=EMBED_COMPILER_OPTIONS)
def embed_inputs(model: OpenDDE, batch: dict, n_token: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Precompute constant input-embedder and initial-pair tensors once before steering."""
    with autocast(None):
        s_inputs, s_init = model.embed_inputs(batch, n_token)
        z_init = model.initial_pair(s_init, batch)
    return s_inputs, s_init, z_init


class SteeringAdapter(eqx.Module):
    model: OpenDDE
    batch: dict
    msa: dict | None
    templates: Any
    distribution: DistanceDistribution
    trimul_kernel: TriangleKernel = eqx.field(static=True)
    triatt_kernel: TriangleKernel = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    msa_sampling: bool = eqx.field(static=True, default=True)
    msa_depth: int | None = eqx.field(static=True, default=None)
    embedded: tuple[jax.Array, jax.Array, jax.Array] | None = None

    @property
    def deterministic(self) -> bool:
        depth = self.model.config.msa_depth if self.msa_depth is None else self.msa_depth
        return not (self.msa_sampling and self.msa is not None and depth > 0 and self.msa["msa"].shape[0] > depth)

    def state(self, output: TrunkOutputs, logits: jax.Array) -> TrunkState:
        return TrunkState(
            output,
            output.recycling_state,
            eqx.tree_at(lambda d: d.values, self.distribution, logits),
        )

    def advance(self, carry: RecyclingState, *, key: jax.Array) -> TrunkState:
        features, multiplicity = (None, None) if self.templates is None else self.templates
        msa_key = jax.random.fold_in(key, 1) if self.msa_sampling else None
        with autocast(precision_dtype(self.precision)):
            out = self.model.embed_trunk(
                self.batch,
                n_token=carry.z.shape[0],
                n_cycle=1,
                initial_state=carry,
                template_features=features,
                template_multiplicity=multiplicity,
                msa=self.msa,
                msa_key=msa_key,
                msa_depth=self.msa_depth,
                trimul_kernel=self.trimul_kernel,
                triatt_kernel=self.triatt_kernel,
                stop_recycling_gradient=False,
                remat=True,
                fp32_residuals=self.precision != "fp32",
                embedded=self.embedded,
            )
        return self.state(out, self.model.distogram_head(out.z.astype(jnp.float32)))
