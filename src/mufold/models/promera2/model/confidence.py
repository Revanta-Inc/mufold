from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.models.promera.config import Dims, PairformerConfig
from mufold.models.promera.model.confidence import _rep_atom_distances, aggregated_metric
from mufold.models.promera.model.trunk import PairformerModule
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear, linear
from mufold.nn.precision import autocast

if TYPE_CHECKING:
    from mufold.models.promera2.model.promera2 import TrunkOutputs

__all__ = ["PAEConfidenceModule"]


class PAEConfidenceModule(eqx.Module):
    """PAE head on the pair representation, conditioned on sampled coordinates when built with `distogram`."""

    pairformer_stack: PairformerModule
    to_pae_logits: Linear
    boundaries: Array | None
    dist_bin_pairwise_embed: Embedding | None

    def __init__(
        self,
        dims: Dims,
        cfg: PairformerConfig,
        *,
        distogram: bool = False,
        num_dist_bins: int = 64,
        max_dist: float = 22.0,
        key: PRNGKeyArray,
    ) -> None:
        k_pf, k_pae, k_emb = jax.random.split(key, 3)
        self.pairformer_stack = PairformerModule(dims, cfg, key=k_pf)
        self.to_pae_logits = linear(dims.token_z, 64, k_pae, init="zeros")
        self.boundaries = jnp.linspace(2.0, max_dist, num_dist_bins - 1) if distogram else None
        self.dist_bin_pairwise_embed = Embedding(num_dist_bins, dims.token_z, key=k_emb) if distogram else None

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.to_pae_logits,)

    def __call__(
        self,
        feats: dict[str, Array],
        trunk: "TrunkOutputs",
        x_pred: Array | None = None,
        *,
        kernel: TriangleKernelSpec = "auto",
        remat: bool = False,
        padded: bool = True,
        prepared_stack: tuple[Any, Any, Any, Any] | None = None,
    ) -> dict[str, Array]:
        z = trunk.z
        mask = feats["token_pad_mask"].astype(jnp.float32)
        pair_mask = mask[:, None] * mask[None, :] if padded else None
        if self.dist_bin_pairwise_embed is not None:
            if x_pred is None:
                raise ValueError("the sample-conditioned confidence head needs sampled coordinates")
            assert self.boundaries is not None
            distances = _rep_atom_distances(feats, x_pred.astype(jnp.float32))
            geometry = self.dist_bin_pairwise_embed(jnp.sum(distances[..., None] > self.boundaries, axis=-1))
            if pair_mask is not None:
                geometry = geometry * pair_mask[..., None]
            z = z + geometry.astype(z.dtype)
        _, z = self.pairformer_stack(
            None, z, mask, pair_mask, kernel=kernel, remat=remat, prepared_stack=prepared_stack
        )
        with autocast(None):
            logits = self.to_pae_logits(z.astype(jnp.float32))
            return {"pae_logits": logits, "pae": aggregated_metric(logits, end=32.0)}
