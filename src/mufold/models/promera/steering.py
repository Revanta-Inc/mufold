from typing import Protocol

import equinox as eqx
import jax
from jaxtyping import Array, PRNGKeyArray

from mufold.distributions import DistanceDistribution
from mufold.models.promera.model.trunk import DistogramModule
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.precision import Precision, autocast, precision_dtype
from mufold.nn.recycling import EmbeddedInputs, RecyclingState
from mufold.steering import TrunkState


class SteerableTrunkOutput(Protocol):
    s_inputs: Array
    z_init: Array
    relpos: Array
    z: Array
    distogram_logits: Array | None

    @property
    def s_init(self) -> Array | None: ...

    @property
    def recycling_state(self) -> RecyclingState[Array]: ...


class SteerableModel(Protocol):
    msas_per_trunk_iter: int
    distogram_module: DistogramModule

    def pairformer_forward(
        self,
        feats: dict[str, Array],
        recycling_steps: int,
        *,
        key: PRNGKeyArray,
        kernel: TriangleKernelSpec = ...,
        initial_state: RecyclingState | None = ...,
        stop_recycling_gradient: bool = ...,
        remat: bool = ...,
        padded: bool = ...,
        embedded: EmbeddedInputs | None = ...,
        compute_distogram: bool = ...,
    ) -> SteerableTrunkOutput: ...


def embed_from_trunk(
    trunk: SteerableTrunkOutput, precision: Precision, *, has_distogram_emb: bool = False
) -> EmbeddedInputs:
    """Extract constant trunk embeddings from the widened anchor pass, restoring their autocast dtypes."""
    comp = precision_dtype(precision)
    s_init = trunk.s_init
    return EmbeddedInputs(
        s_inputs=trunk.s_inputs,
        s_init=None if s_init is None else (s_init if comp is None else s_init.astype(comp)),
        z_init=trunk.z_init if comp is None or has_distogram_emb else trunk.z_init.astype(comp),
        relpos=trunk.relpos if comp is None else trunk.relpos.astype(comp),
    )


class SteeringAdapter(eqx.Module):
    model: SteerableModel
    features: dict[str, Array]
    distribution: DistanceDistribution
    kernel: TriangleKernelSpec = eqx.field(static=True)
    precision: Precision = eqx.field(static=True)
    padded: bool = eqx.field(static=True)
    embedded: EmbeddedInputs | None = None

    @property
    def deterministic(self) -> bool:
        return self.features["msa"].shape[0] <= self.model.msas_per_trunk_iter

    def state(self, output: SteerableTrunkOutput) -> TrunkState:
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
