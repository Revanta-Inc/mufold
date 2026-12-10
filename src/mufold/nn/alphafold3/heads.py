from collections.abc import Collection
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.nn.alphafold3.pairformer import PairformerStack
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast

__all__ = ["ConfidenceHead", "ConfidencePredictions", "DistogramHead", "bin_one_hot"]


def bin_one_hot(
    x: Float[Array, "..."],
    lower_bins: Float[Array, " b"],
    upper_bins: Float[Array, " b"],
) -> Float[Array, "... b"]:
    """Indicator of which half-open distance bin each value falls into."""
    return ((x[..., None] > lower_bins) & (x[..., None] < upper_bins)).astype(jnp.float32)


class DistogramHead(eqx.Module):
    """Symmetric per-pair distance logits over `no_bins` bins."""

    fp32_weights: ClassVar[bool] = True
    linear: Linear

    def __init__(self, *, key: PRNGKeyArray, c_z: int = 128, no_bins: int = 64) -> None:
        self.linear = Linear(c_z, no_bins, key=key, initializer="zeros")

    def __call__(self, z: Float[Array, "... n n c_z"]) -> Float[Array, "... n n no_bins"]:
        logits = self.linear(z)
        # Distances are symmetric, so the head symmetrizes its own output.
        return logits + jnp.swapaxes(logits, -2, -3)


class ConfidencePredictions(eqx.Module):
    plddt: Float[Array, "... n_atom b_plddt"] | None
    pae: Float[Array, "... n n b_pae"] | None
    pde: Float[Array, "... n n b_pde"] | None
    resolved: Float[Array, "... n_atom 2"] | None


class ConfidenceHead(eqx.Module):
    linear_no_bias_s1: Linear
    linear_no_bias_s2: Linear
    lower_bins: Float[Array, " b"]
    upper_bins: Float[Array, " b"]
    linear_no_bias_d: Linear
    linear_no_bias_d_wo_onehot: Linear
    pairformer_stack: PairformerStack
    linear_no_bias_pae: Linear
    linear_no_bias_pde: Linear
    plddt_weight: Float[Array, "a c_s b_plddt"]
    resolved_weight: Float[Array, "a c_s 2"]
    input_strunk_ln: LayerNorm
    pae_ln: LayerNorm
    pde_ln: LayerNorm
    plddt_ln: LayerNorm
    resolved_ln: LayerNorm

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        n_blocks: int = 4,
        c_s: int = 384,
        c_z: int = 128,
        c_s_inputs: int = 449,
        b_pae: int = 64,
        b_pde: int = 64,
        b_plddt: int = 50,
        b_resolved: int = 2,
        max_atoms_per_token: int = 20,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
        hidden_scale_up: bool = False,
    ) -> None:
        keys = jax.random.split(key, 7)
        self.linear_no_bias_s1 = Linear(c_s_inputs, c_z, key=keys[0], use_bias=False)
        self.linear_no_bias_s2 = Linear(c_s_inputs, c_z, key=keys[1], use_bias=False)

        lower = jnp.arange(distance_bin_start, distance_bin_end, distance_bin_step)
        # The last bin is open-ended: everything beyond the final edge lands there.
        self.lower_bins = lower
        self.upper_bins = jnp.concatenate([lower[1:], jnp.array([1e6])])

        n_bins = lower.shape[0]
        self.linear_no_bias_d = Linear(n_bins, c_z, key=keys[2], use_bias=False)
        self.linear_no_bias_d_wo_onehot = Linear(1, c_z, key=keys[3], use_bias=False)
        self.pairformer_stack = PairformerStack(
            key=keys[4], n_blocks=n_blocks, c_z=c_z, c_s=c_s, hidden_scale_up=hidden_scale_up
        )
        self.linear_no_bias_pae = Linear(c_z, b_pae, key=keys[5], use_bias=False)
        self.linear_no_bias_pde = Linear(c_z, b_pde, key=keys[6], use_bias=False)

        # Each atom uses the projection for its position within the token.
        self.plddt_weight = jnp.zeros((max_atoms_per_token, c_s, b_plddt))
        self.resolved_weight = jnp.zeros((max_atoms_per_token, c_s, b_resolved))

        self.input_strunk_ln = LayerNorm(c_s)
        self.pae_ln = LayerNorm(c_z)
        self.pde_ln = LayerNorm(c_z)
        self.plddt_ln = LayerNorm(c_s)
        self.resolved_ln = LayerNorm(c_s)

    def condition(
        self,
        s_inputs: Float[Array, "... n c_s_inputs"],
        s_trunk: Float[Array, "... n c_s"],
        z_trunk: Float[Array, "... n n c_z"],
    ) -> tuple[Float[Array, "... n c_s"], Float[Array, "... n n c_z"]]:
        # Clamp the trunk embedding to the confidence head’s trained range before normalization.
        s = self.input_strunk_ln(jnp.clip(s_trunk, -512, 512))
        z = z_trunk + (
            self.linear_no_bias_s1(s_inputs)[..., None, :, :] + self.linear_no_bias_s2(s_inputs)[..., None, :]
        )
        return s, z

    def __call__(
        self,
        s_inputs: Float[Array, "... n c_s_inputs"],
        s_trunk: Float[Array, "... n c_s"],
        z_trunk: Float[Array, "... n n c_z"],
        rep_coords: Float[Array, "... n 3"],
        atom_to_token_idx: Int[Array, " n_atom"],
        atom_to_tokatom_idx: Int[Array, " n_atom"],
        pair_mask: Float[Array, "... n n"] | None = None,
        *,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        compute: Collection[str] | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
    ) -> ConfidencePredictions:
        s, z = self.condition(s_inputs, s_trunk, z_trunk)
        return self.score(
            s,
            z,
            rep_coords,
            atom_to_token_idx,
            atom_to_tokatom_idx,
            pair_mask,
            extra_attn_bias=extra_attn_bias,
            compute=compute,
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
        )

    def score(
        self,
        s_trunk: Float[Array, "... n c_s"],
        z_pair: Float[Array, "... n n c_z"],
        rep_coords: Float[Array, "... n 3"],
        atom_to_token_idx: Int[Array, " n_atom"],
        atom_to_tokatom_idx: Int[Array, " n_atom"],
        pair_mask: Float[Array, "... n n"] | None = None,
        *,
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        compute: Collection[str] | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        remat: bool = False,
    ) -> ConfidencePredictions:
        wanted = {"plddt", "pae", "pde", "resolved"} if compute is None else set(compute)

        coords = rep_coords.astype(jnp.float32)
        d2 = jnp.square(coords[..., :, None, :] - coords[..., None, :, :]).sum(-1)
        # Exact zero distances have zero coordinate derivative. Avoid the
        # undefined derivative of sqrt(0) on every diagonal entry.
        distance = jnp.where(d2 > 0, jnp.sqrt(jnp.maximum(d2, 1e-20)), 0)
        z_pair = z_pair + self.linear_no_bias_d(bin_one_hot(distance, self.lower_bins, self.upper_bins))
        z_pair = z_pair + self.linear_no_bias_d_wo_onehot(distance[..., None])

        s_single, z_pair = self.pairformer_stack(
            s_trunk,
            z_pair,
            pair_mask,
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
            extra_attn_bias=extra_attn_bias,
            remat=remat,
        )
        assert s_single is not None  # the confidence stack always carries `s`
        z_pair = z_pair.astype(jnp.float32)
        s_single = s_single.astype(jnp.float32)

        # All four heads read float32 inputs, including under bfloat16 autocast.
        with autocast(None):
            return self._project(s_single, z_pair, atom_to_token_idx, atom_to_tokatom_idx, wanted)

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.linear_no_bias_pae, self.linear_no_bias_pde)

    def _project(
        self,
        s_single: Float[Array, "... n c_s"],
        z_pair: Float[Array, "... n n c_z"],
        atom_to_token_idx: Int[Array, " n_atom"],
        atom_to_tokatom_idx: Int[Array, " n_atom"],
        wanted: set[str],
    ) -> ConfidencePredictions:
        pae = self.linear_no_bias_pae(self.pae_ln(z_pair)) if "pae" in wanted else None
        pde = self.linear_no_bias_pde(self.pde_ln(z_pair + jnp.swapaxes(z_pair, -2, -3))) if "pde" in wanted else None

        plddt = resolved = None
        if wanted & {"plddt", "resolved"}:
            # Project at token level ([..., n_tok, max_atoms, b]) and gather per atom to avoid
            # materializing [n_atom, c_s, 50] (~1.5-2.2 GiB) via weight indexing.
            if "plddt" in wanted:
                tok_plddt = jnp.einsum("...tc,acb->...tab", self.plddt_ln(s_single), self.plddt_weight)
                plddt = tok_plddt[..., atom_to_token_idx, atom_to_tokatom_idx, :]
            if "resolved" in wanted:
                tok_resolved = jnp.einsum("...tc,acb->...tab", self.resolved_ln(s_single), self.resolved_weight)
                resolved = tok_resolved[..., atom_to_token_idx, atom_to_tokatom_idx, :]
        return ConfidencePredictions(plddt=plddt, pae=pae, pde=pde, resolved=resolved)
