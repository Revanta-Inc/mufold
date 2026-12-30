from typing import Any

import equinox as eqx
import jax

from mufold.distributions import DistanceDistribution
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import EmbeddedInputs, RecyclingState
from mufold.steering import TrunkState


def embed_from_trunk(trunk: Any, precision: Precision, *, has_distogram_emb: bool = False) -> EmbeddedInputs:
    """Extract constant trunk embeddings from the widened anchor pass, restoring their autocast dtypes."""
    comp = precision_dtype(precision)
    return EmbeddedInputs(
        s_inputs=trunk.s_inputs,
        s_init=trunk.s_init if comp is None or trunk.s_init is None else trunk.s_init.astype(comp),
        z_init=trunk.z_init if comp is None or has_distogram_emb else trunk.z_init.astype(comp),
        relpos=trunk.relpos if comp is None else trunk.relpos.astype(comp),
    )


class SteeringAdapter(eqx.Module):
    """Adapts a Promera or Promera-2 trunk."""

    model: Any
    features: dict
    distribution: DistanceDistribution
    kernel: TriangleKernelSpec = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded: bool = eqx.field(static=True)
    embedded: EmbeddedInputs | None = None

    @property
    def deterministic(self) -> bool:
        return self.features["msa"].shape[0] <= self.model.msas_per_trunk_iter

    def state(self, output: Any) -> TrunkState:
        assert output.distogram_logits is not None
        return TrunkState(
            output,
            output.recycling_state,
            eqx.tree_at(lambda d: d.logits, self.distribution, output.distogram_logits),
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
            out = eqx.tree_at(
                lambda t: t.distogram_logits,
                out,
                self.model.distogram_module(out.z),
                is_leaf=lambda x: x is None,
            )
        return self.state(out)
