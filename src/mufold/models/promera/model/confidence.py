from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from mufold.models.promera.config import Dims, PairformerConfig
from mufold.models.promera.model.trunk import PairformerModule
from mufold.models.promera.nn import linear
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm

if TYPE_CHECKING:
    from mufold.models.promera.model.promera import TrunkOutputs

__all__ = ["ConfidenceHeads", "ConfidenceModule", "ContactModule", "aggregated_metric"]

type Feats = dict[str, Array]


def aggregated_metric(logits: Array, end: float = 1.0) -> Array:
    num_bins = logits.shape[-1]
    bin_width = end / num_bins
    bounds = (jnp.arange(num_bins, dtype=jnp.float32) + 0.5) * bin_width
    return jnp.sum(jax.nn.softmax(logits.astype(jnp.float32), axis=-1) * bounds, axis=-1)


def _rep_atom_distances(feats: Feats, x_pred: Array) -> Array:
    rep = x_pred[feats["token_to_rep_atom"]]
    return jnp.sqrt(jnp.maximum(jnp.sum((rep[:, None] - rep[None, :]) ** 2, axis=-1), 0.0))


class ConfidenceHeads(eqx.Module):
    to_pde_logits: Linear
    to_plddt_logits: Linear
    to_pae_logits: Linear

    def __init__(self, token_s: int, token_z: int, *, key: PRNGKeyArray) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.to_pde_logits = linear(token_z, 64, k1, init="zeros")
        self.to_plddt_logits = linear(token_s, 50, k2, init="zeros")
        self.to_pae_logits = linear(token_z, 64, k3, init="zeros")

    def __call__(self, s: Array, z: Array) -> dict[str, Array]:
        plddt_logits = self.to_plddt_logits(s)
        pde_logits = self.to_pde_logits(z + jnp.swapaxes(z, 0, 1))
        pae_logits = self.to_pae_logits(z)
        return {
            "pde_logits": pde_logits,
            "plddt_logits": plddt_logits,
            "pae_logits": pae_logits,
            "pde": aggregated_metric(pde_logits, end=32),
            "plddt": aggregated_metric(plddt_logits),
            "pae": aggregated_metric(pae_logits, end=32),
        }


class ConfidenceModule(eqx.Module):
    boundaries: Array | None
    dist_bin_pairwise_embed: Embedding | None
    s_to_z: Linear
    s_to_z_transpose: Linear
    s_norm: LayerNorm
    pairformer_stack: PairformerModule
    confidence_heads: ConfidenceHeads
    inp_only: bool = eqx.field(static=True)

    def __init__(
        self,
        dims: Dims,
        cfg: PairformerConfig,
        *,
        distogram: bool = False,
        inp_only: bool = False,
        num_dist_bins: int = 64,
        max_dist: float = 22.0,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 5)
        self.inp_only = inp_only
        if distogram:
            self.boundaries = jnp.linspace(2, max_dist, num_dist_bins - 1)
            self.dist_bin_pairwise_embed = Embedding(num_dist_bins, dims.token_z, key=keys[0])
        else:
            self.boundaries = None
            self.dist_bin_pairwise_embed = None
        self.s_to_z = linear(dims.s_input_dim, dims.token_z, keys[1], init="zeros")
        self.s_to_z_transpose = linear(dims.s_input_dim, dims.token_z, keys[2], init="zeros")
        self.s_norm = LayerNorm(dims.token_s)
        self.pairformer_stack = PairformerModule(dims, cfg, key=keys[3])
        self.confidence_heads = ConfidenceHeads(dims.token_s, dims.token_z, key=keys[4])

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
        s_inputs = trunk.s_inputs
        s, z = (trunk.s_init, trunk.z_init) if self.inp_only else (trunk.s, trunk.z)
        s = self.s_norm(s)
        z = z + self.s_to_z(s_inputs)[:, None, :] + self.s_to_z_transpose(s_inputs)[None, :, :]
        if x_pred is not None and self.dist_bin_pairwise_embed is not None:
            assert self.boundaries is not None
            d = _rep_atom_distances(feats, x_pred)
            distogram = jnp.sum(d[..., None] > self.boundaries, axis=-1)
            z = z + self.dist_bin_pairwise_embed(distogram)
        mask = feats["token_pad_mask"].astype(jnp.float32)
        pair_mask = mask[:, None] * mask[None, :] if padded else None
        s, z = self.pairformer_stack(s, z, mask, pair_mask, kernel=kernel, remat=remat, prepared_stack=prepared_stack)
        return self.confidence_heads(s, z)


class ContactModule(eqx.Module):
    """Classifies the sampled structure's contacts as true or false (iCS)."""

    s_to_z: Linear
    s_to_z_transpose: Linear
    s_norm: LayerNorm
    boundaries: Array
    dist_bin_pairwise_embed: Embedding
    pairformer_stack: PairformerModule
    to_contact_logits: Linear

    def __init__(
        self,
        dims: Dims,
        cfg: PairformerConfig,
        *,
        num_dist_bins: int = 64,
        max_dist: float = 22.0,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 5)
        self.s_to_z = linear(dims.s_input_dim, dims.token_z, keys[0], init="zeros")
        self.s_to_z_transpose = linear(dims.s_input_dim, dims.token_z, keys[1], init="zeros")
        self.s_norm = LayerNorm(dims.token_s)
        self.boundaries = jnp.linspace(2, max_dist, num_dist_bins - 1)
        self.dist_bin_pairwise_embed = Embedding(num_dist_bins, dims.token_z, key=keys[2])
        self.pairformer_stack = PairformerModule(dims, cfg, key=keys[3])
        self.to_contact_logits = linear(dims.token_z, 1, keys[4], init="zeros")

    def __call__(
        self,
        feats: Feats,
        trunk: "TrunkOutputs",
        x_pred: Array,
        *,
        kernel: TriangleKernelSpec = "auto",
        prepared_stack: tuple[Any, Any, Any, Any] | None = None,
    ) -> dict[str, Array]:
        s_inputs = trunk.s_inputs
        s = self.s_norm(trunk.s)
        z = trunk.z
        z = z + self.s_to_z(s_inputs)[:, None, :] + self.s_to_z_transpose(s_inputs)[None, :, :]
        pred_dist = _rep_atom_distances(feats, x_pred)
        z = z + self.dist_bin_pairwise_embed(jnp.sum(pred_dist[..., None] > self.boundaries, -1))
        mask = feats["token_pad_mask"].astype(jnp.float32)
        s, z = self.pairformer_stack(
            s, z, mask, mask[:, None] * mask[None, :], kernel=kernel, prepared_stack=prepared_stack
        )
        contact_logits = self.to_contact_logits(z + jnp.swapaxes(z, 0, 1))[..., 0]
        return {"contact_logits": contact_logits, "pred_dist": pred_dist}
