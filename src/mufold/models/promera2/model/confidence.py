from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.models.promera.model.confidence import aggregated_metric
from mufold.models.promera2.config import ConfidenceConfig
from mufold.models.promera2.model.trunk import PairformerModule
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear, linear
from mufold.nn.precision import autocast

if TYPE_CHECKING:
    from mufold.models.promera2.model.promera2 import TrunkOutputs

__all__ = ["PAEConfidenceModule", "aggregated_metric"]

type Feats = dict[str, Array]


def _rep_atom_distances(feats: Feats, x_pred: Array) -> Array:
    rep = x_pred.astype(jnp.float32)[feats["token_to_rep_atom"]]
    diff = rep[:, None] - rep[None, :]
    return jnp.sqrt(jnp.maximum(jnp.sum(diff * diff, axis=-1), 0.0))


class PAEConfidenceModule(eqx.Module):
    """PAE head on the pair representation (trunk-only or sample-conditioned)."""

    pairformer_stack: PairformerModule
    to_pae_logits: Linear
    boundaries: Array | None
    dist_bin_pairwise_embed: Embedding | None
    sample_conditioned: bool = eqx.field(static=True)

    def __init__(
        self,
        token_z: int,
        cfg: ConfidenceConfig,
        *,
        sample_conditioned: bool,
        key: PRNGKeyArray,
    ) -> None:
        k_pf, k_pae, k_emb = jax.random.split(key, 3)
        self.sample_conditioned = sample_conditioned
        self.pairformer_stack = PairformerModule(token_z, cfg.num_blocks, key=k_pf)
        self.to_pae_logits = linear(token_z, 64, k_pae, init="zeros")
        if sample_conditioned:
            self.boundaries = jnp.linspace(2.0, cfg.max_dist, cfg.num_dist_bins - 1, dtype=jnp.float32)
            self.dist_bin_pairwise_embed = Embedding(cfg.num_dist_bins, token_z, key=k_emb)
        else:
            self.boundaries = None
            self.dist_bin_pairwise_embed = None

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.to_pae_logits,)

    def __call__(
        self,
        feats: Feats,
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
        if self.sample_conditioned:
            if x_pred is None:
                raise ValueError("sample-conditioned PAEConfidenceModule requires sampled coordinates")
            assert self.boundaries is not None
            assert self.dist_bin_pairwise_embed is not None
            with autocast(None):
                d = _rep_atom_distances(feats, x_pred)
                bins = jnp.sum(d[..., None] > self.boundaries, axis=-1)
            geometry = self.dist_bin_pairwise_embed(bins)
            if pair_mask is not None:
                geometry = geometry * pair_mask[..., None]
            z = z + geometry.astype(z.dtype)
        z = self.pairformer_stack(z, pair_mask, kernel=kernel, remat=remat, prepared_stack=prepared_stack)
        with autocast(None):
            logits = self.to_pae_logits(z.astype(jnp.float32))
            pae = aggregated_metric(logits, end=32.0)
        return {"pae_logits": logits, "pae": pae}
