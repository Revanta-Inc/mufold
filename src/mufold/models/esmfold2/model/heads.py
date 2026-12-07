import abc
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, DTypeLike, Float, Int, PRNGKeyArray

from mufold.models.esmfold2.model.pair import FoldingTrunk
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import autocast, compute_dtype

__all__ = [
    "MAX_ATOMS_PER_TOKEN",
    "PAE_RANGE",
    "PLDDT_RANGE",
    "ConfidenceHead",
    "ExperimentalConfidenceHead",
    "RowAttentionPooling",
    "bin_centers",
    "categorical_mean",
    "distogram_bin_centers",
    "distogram_boundaries",
    "intra_token_index",
]

# Rows of ``plddt_weight`` and ``resolved_weight``: one per atom slot within a token.
MAX_ATOMS_PER_TOKEN = 23
# The range the logits' bins span: pLDDT is 0-1 here, PAE and PDE are in Angstrom.
PLDDT_RANGE = (0.0, 1.0)
PAE_RANGE = (0.0, 32.0)


def distogram_boundaries(kind: Literal["release", "experimental"], n_bins: int) -> np.ndarray:
    if kind == "release":
        return np.linspace(2.0, 22.0, n_bins + 1)[1:-1].astype(np.float32)
    return np.linspace(2.0, 52.0, n_bins - 1).astype(np.float32)


def distogram_bin_centers(kind: Literal["release", "experimental"], n_bins: int) -> np.ndarray:
    if kind == "release":
        edges = np.linspace(2.0, 22.0, n_bins + 1)
    else:
        edges = np.concatenate([[1.0], np.linspace(2.0, 52.0, n_bins - 1), [57.0]])
    return ((edges[:-1] + edges[1:]) / 2).astype(np.float32)


def bin_centers(n_bins: int, start: float, end: float) -> Float[np.ndarray, " bins"]:
    edges = np.linspace(start, end, n_bins + 1, dtype=np.float32)
    return (edges[:-1] + edges[1:]) / 2


def categorical_mean(logits: Float[Array, "... bins"], start: float, end: float) -> Float[Array, "..."]:
    return jax.nn.softmax(logits.astype(jnp.float32), axis=-1) @ bin_centers(logits.shape[-1], start, end)


def intra_token_index(atom_to_token: Int[np.ndarray, " atoms"]) -> Int[np.ndarray, " atoms"]:
    atom_to_token = np.asarray(atom_to_token)
    same_as_prev = np.concatenate([[False], atom_to_token[1:] == atom_to_token[:-1]])
    running = np.cumsum(np.ones_like(atom_to_token))
    group_start = np.maximum.accumulate(np.where(same_as_prev, 0, running))
    return running - group_start


class RowAttentionPooling(eqx.Module):
    attn_proj: Linear
    out_proj: Linear

    def __init__(self, d_pair: int, d_single: int, *, key: PRNGKeyArray) -> None:
        k_attn, k_out = jax.random.split(key)
        self.attn_proj = Linear(d_pair, 1, key=k_attn, use_bias=False)
        self.out_proj = Linear(d_pair, d_single, key=k_out, use_bias=False)

    def __call__(self, z: Float[Array, "n n c"], mask: Float[Array, " n"]) -> Float[Array, "n d_single"]:
        scores = self.attn_proj(z)[..., 0]
        scores = scores + jnp.where(mask.astype(bool)[None, :], 0.0, -1e9).astype(scores.dtype)
        weights = jax.nn.softmax(scores, axis=-1)
        return self.out_proj(jnp.einsum("nm,nmd->nd", weights, z))


def _slot_logits(
    x: Float[Array, "atoms c"], weight: Float[Array, "slots c bins"], intra_token_idx: Int[Array, " atoms"]
) -> Float[Array, "atoms bins"]:
    """`einsum("ac,acb->ab", x, weight[slot])` without gathering the weights per atom."""
    slot = jnp.minimum(intra_token_idx, weight.shape[0] - 1)
    per_slot = jnp.einsum("ac,kcb->akb", x, weight)
    return jnp.take_along_axis(per_slot, slot[:, None, None], axis=1)[:, 0]


def _pair_mask(token_attention_mask: Array) -> Float[Array, "n n"]:
    mask = token_attention_mask.astype(jnp.float32)
    return mask[:, None] * mask[None, :]


class _ConfidenceHeadBase(eqx.Module):
    boundaries: Float[Array, " bins_minus_1"]
    dist_bin_pairwise_embed: Embedding
    s_to_z: Linear
    s_to_z_transpose: Linear
    s_to_z_prod_in1: Linear
    s_to_z_prod_in2: Linear
    s_to_z_prod_out: Linear
    s_inputs_norm: LayerNorm
    z_norm: LayerNorm
    row_attention_pooling: RowAttentionPooling
    folding_trunk: FoldingTrunk
    plddt_ln: LayerNorm
    plddt_weight: Float[Array, "slots d_single plddt_bins"]
    pae_head: Linear

    def __init__(
        self,
        d_inputs: int,
        d_single: int,
        d_pair: int,
        *,
        n_layers: int,
        distogram_bins: int,
        min_dist: float,
        max_dist: float,
        num_plddt_bins: int,
        num_pae_bins: int,
        key: PRNGKeyArray,
    ) -> None:
        k_embed, k_z, k_zt, k_in1, k_in2, k_out, k_pool, k_trunk, k_pae = jax.random.split(key, 9)
        self.boundaries = jnp.linspace(min_dist, max_dist, distogram_bins - 1, dtype=jnp.float32)
        self.dist_bin_pairwise_embed = Embedding(distogram_bins, d_pair, key=k_embed)
        self.s_to_z = Linear(d_inputs, d_pair, key=k_z, use_bias=False)
        self.s_to_z_transpose = Linear(d_inputs, d_pair, key=k_zt, use_bias=False)
        self.s_to_z_prod_in1 = Linear(d_inputs, d_pair, key=k_in1, use_bias=False)
        self.s_to_z_prod_in2 = Linear(d_inputs, d_pair, key=k_in2, use_bias=False)
        self.s_to_z_prod_out = Linear(d_pair, d_pair, key=k_out, use_bias=False)
        self.s_inputs_norm = LayerNorm(d_inputs)
        self.z_norm = LayerNorm(d_pair)
        self.row_attention_pooling = RowAttentionPooling(d_pair, d_single, key=k_pool)
        self.folding_trunk = FoldingTrunk(n_layers, d_pair, 4, key=k_trunk)
        self.plddt_ln = LayerNorm(d_single)
        self.plddt_weight = jnp.zeros((MAX_ATOMS_PER_TOKEN, d_single, num_plddt_bins), jnp.float32)
        self.pae_head = Linear(d_pair, num_pae_bins, key=k_pae, use_bias=False)

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (
            self.s_to_z,
            self.s_to_z_transpose,
            self.s_to_z_prod_in1,
            self.s_to_z_prod_in2,
            self.s_to_z_prod_out,
            self.row_attention_pooling,
            self.pae_head,
        )

    def initial_pair(
        self,
        s_inputs: Float[Array, "n d_inputs"],
        z: Float[Array, "n n c"],
        relative_position_encoding: Float[Array, "n n c"] | None = None,
        token_bonds_encoding: Float[Array, "n n c"] | None = None,
        *,
        row_chunk: int | None = None,
    ) -> Float[Array, "n n c"]:
        """The sample-independent pair features: the normed trunk pair plus the single inputs' pair terms."""
        s = self.s_inputs_norm(s_inputs)
        sz1 = self.s_to_z(s)
        sz2 = self.s_to_z_transpose(s)
        p1 = self.s_to_z_prod_in1(s)
        p2 = self.s_to_z_prod_in2(s)

        def slab(
            z_sl: Array,
            sz1_sl: Array,
            p1_sl: Array,
            rel_sl: Array | None,
            bonds_sl: Array | None,
        ) -> Array:
            pair = self.z_norm(z_sl)
            if rel_sl is not None:
                pair = pair + rel_sl
            if bonds_sl is not None:
                pair = pair + bonds_sl
            pair = pair + sz1_sl[:, None, :]
            pair = pair + sz2[None, :, :]
            return pair + self.s_to_z_prod_out(p1_sl[:, None, :] * p2[None, :, :])

        n, c = z.shape[0], z.shape[-1]
        if row_chunk is None:
            per_row = n * c * max(z.dtype.itemsize, 4)
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return slab(z, sz1, p1, relative_position_encoding, token_bonds_encoding)

        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

        def body(i0: Array) -> Array:
            return slab(
                jax.lax.dynamic_slice_in_dim(z, i0, row_chunk, axis=0),
                jax.lax.dynamic_slice_in_dim(sz1, i0, row_chunk, axis=0),
                jax.lax.dynamic_slice_in_dim(p1, i0, row_chunk, axis=0),
                None
                if relative_position_encoding is None
                else jax.lax.dynamic_slice_in_dim(relative_position_encoding, i0, row_chunk, axis=0),
                None
                if token_bonds_encoding is None
                else jax.lax.dynamic_slice_in_dim(token_bonds_encoding, i0, row_chunk, axis=0),
            )

        out = jax.lax.map(jax.checkpoint(body, prevent_cse=False), starts).reshape(full, n, c)
        if full != n:
            tail = slab(
                z[full:],
                sz1[full:],
                p1[full:],
                None if relative_position_encoding is None else relative_position_encoding[full:],
                None if token_bonds_encoding is None else token_bonds_encoding[full:],
            )
            out = jnp.concatenate((out, tail), axis=0)
        return out

    def _distance_embedding_slab(self, rep_i: Array, rep_j: Array, dtype: DTypeLike) -> Array:
        distances = jnp.sqrt(jnp.sum(jnp.square(rep_i[:, None, :] - rep_j[None, :, :]), axis=-1))
        bins = jnp.searchsorted(self.boundaries, distances, side="left")
        return self.dist_bin_pairwise_embed.weight.astype(dtype)[bins]

    def distance_embedding(
        self, x_pred: Float[Array, "atoms 3"], distogram_atom_idx: Int[Array, " n"]
    ) -> Float[Array, "n n c"]:
        rep = x_pred[distogram_atom_idx]
        w = self.dist_bin_pairwise_embed.weight
        return self._distance_embedding_slab(rep, rep, compute_dtype() or w.dtype)

    def _add_distance_embedding(
        self,
        pair: Float[Array, "n n c"],
        x_pred: Float[Array, "atoms 3"],
        distogram_atom_idx: Int[Array, " n"],
        *,
        row_chunk: int | None = None,
    ) -> Float[Array, "n n c"]:
        rep = x_pred[distogram_atom_idx]
        n, c = pair.shape[0], pair.shape[-1]
        dtype = pair.dtype
        if row_chunk is None:
            per_row = n * c * max(pair.dtype.itemsize, 4)
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return pair + self._distance_embedding_slab(rep, rep, dtype)

        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

        def body(i0: Array) -> Array:
            p_sl = jax.lax.dynamic_slice_in_dim(pair, i0, row_chunk, axis=0)
            r_sl = jax.lax.dynamic_slice_in_dim(rep, i0, row_chunk, axis=0)
            return p_sl + self._distance_embedding_slab(r_sl, rep, dtype)

        out = jax.lax.map(jax.checkpoint(body, prevent_cse=False), starts).reshape(full, n, c)
        if full != n:
            tail = pair[full:] + self._distance_embedding_slab(rep[full:], rep, dtype)
            out = jnp.concatenate((out, tail), axis=0)
        return out

    def plddt_logits(
        self, single_at_atoms: Float[Array, "atoms d_single"], intra_token_idx: Int[Array, " atoms"]
    ) -> Float[Array, "atoms plddt_bins"]:
        return _slot_logits(self.plddt_ln(single_at_atoms), self.plddt_weight, intra_token_idx)

    @abc.abstractmethod
    def _other_outputs(self, pair: Array, single_at_atoms: Array, intra_token_idx: Array) -> dict[str, Array]:
        """What the variant adds to the pLDDT outputs: PAE, and for the release head PDE and resolved logits."""

    def __call__(
        self,
        s_inputs: Float[Array, "n d_inputs"],
        z: Float[Array, "n n c"],
        x_pred: Float[Array, "atoms 3"],
        distogram_atom_idx: Int[Array, " n"],
        token_attention_mask: Array,
        atom_to_token: Int[Array, " atoms"],
        intra_token_idx: Int[Array, " atoms"],
        relative_position_encoding: Float[Array, "n n c"] | None = None,
        token_bonds_encoding: Float[Array, "n n c"] | None = None,
        *,
        initial_pair: Float[Array, "n n c"] | None = None,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
        trunk_dtype: DTypeLike | None = None,
    ) -> dict[str, Array]:
        pair = (
            self.initial_pair(s_inputs, z, relative_position_encoding, token_bonds_encoding)
            if initial_pair is None
            else initial_pair
        )
        pair = self._add_distance_embedding(pair, x_pred, distogram_atom_idx)
        with autocast(trunk_dtype):
            delta = self.folding_trunk(pair, _pair_mask(token_attention_mask), kernel=kernel, remat=remat)
        pair = pair + delta.astype(pair.dtype)  # the trunk's output already contains `pair`
        single_at_atoms = self.row_attention_pooling(pair, token_attention_mask)[atom_to_token]
        plddt_logits = self.plddt_logits(single_at_atoms, intra_token_idx)
        return {
            "plddt_logits": plddt_logits,
            "plddt_per_atom": categorical_mean(plddt_logits, *PLDDT_RANGE),
            **self._other_outputs(pair, single_at_atoms, intra_token_idx),
        }


class ConfidenceHead(_ConfidenceHeadBase):
    pae_ln: LayerNorm
    pde_ln: LayerNorm
    pde_head: Linear
    resolved_ln: LayerNorm
    resolved_weight: Float[Array, "slots d_single 2"]

    def __init__(
        self,
        d_inputs: int = 451,
        d_single: int = 384,
        d_pair: int = 256,
        *,
        n_layers: int = 4,
        distogram_bins: int = 39,
        min_dist: float = 3.25,
        max_dist: float = 50.75,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        key: PRNGKeyArray,
    ) -> None:
        k_base, k_pde = jax.random.split(key)
        super().__init__(
            d_inputs,
            d_single,
            d_pair,
            n_layers=n_layers,
            distogram_bins=distogram_bins,
            min_dist=min_dist,
            max_dist=max_dist,
            num_plddt_bins=num_plddt_bins,
            num_pae_bins=num_pae_bins,
            key=k_base,
        )
        self.pae_ln = LayerNorm(d_pair)
        self.pde_ln = LayerNorm(d_pair)
        self.pde_head = Linear(d_pair, num_pde_bins, key=k_pde, use_bias=False)
        self.resolved_ln = LayerNorm(d_single)
        self.resolved_weight = jnp.zeros((MAX_ATOMS_PER_TOKEN, d_single, 2), jnp.float32)

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (*super()._fp32_subtrees(), self.pde_head)

    def _other_outputs(self, pair: Array, single_at_atoms: Array, intra_token_idx: Array) -> dict[str, Array]:
        pae_logits = self.pae_head(self.pae_ln(pair))
        pde_logits = self.pde_head(self.pde_ln(pair))
        return {
            "pae_logits": pae_logits,
            "pae": categorical_mean(pae_logits, *PAE_RANGE),
            "pde_logits": pde_logits,
            "pde": categorical_mean(pde_logits, *PAE_RANGE),
            "resolved_logits": _slot_logits(self.resolved_ln(single_at_atoms), self.resolved_weight, intra_token_idx),
        }


class ExperimentalConfidenceHead(_ConfidenceHeadBase):
    def __init__(
        self,
        d_inputs: int = 451,
        d_single: int = 384,
        d_pair: int = 256,
        *,
        n_layers: int = 4,
        distogram_bins: int = 128,
        min_dist: float = 2.0,
        max_dist: float = 52.0,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        key: PRNGKeyArray,
    ) -> None:
        super().__init__(
            d_inputs,
            d_single,
            d_pair,
            n_layers=n_layers,
            distogram_bins=distogram_bins,
            min_dist=min_dist,
            max_dist=max_dist,
            num_plddt_bins=num_plddt_bins,
            num_pae_bins=num_pae_bins,
            key=key,
        )

    def _other_outputs(self, pair: Array, single_at_atoms: Array, intra_token_idx: Array) -> dict[str, Array]:
        pae_logits = self.pae_head(pair)
        return {"pae_logits": pae_logits, "pae": categorical_mean(pae_logits, *PAE_RANGE)}
