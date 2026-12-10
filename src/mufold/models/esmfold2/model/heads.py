import abc
from collections.abc import Callable
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, DTypeLike, Float, Int, PRNGKeyArray

from mufold.models.esmfold2.model._host_stash import (
    alloc_host_stash,
    load_host_slab,
    release_host_state,
    stash_pair_to_host,
)
from mufold.models.esmfold2.model.pair import FoldingTrunk
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernel, is_differentiating, mlx_available
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, autocast, compute_dtype, env_threshold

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

    def __call__(
        self, z: Float[Array, "n n c"], mask: Float[Array, " n"], *, row_chunk: int | None = None
    ) -> Float[Array, "n d_single"]:
        n, _, c = z.shape
        mask_bias = jnp.where(mask.astype(bool)[None, :], 0.0, -1e9).astype(jnp.float32)

        def slab(z_sl: Array) -> Array:
            z32 = z_sl.astype(jnp.float32)
            scores = self.attn_proj(z32)[..., 0]
            scores = scores + mask_bias.astype(scores.dtype)
            weights = jax.nn.softmax(scores, axis=-1)
            return self.out_proj(jnp.einsum("rm,rmd->rd", weights, z32))

        if row_chunk is None:
            per_row = n * c * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return slab(z)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: slab(jax.lax.dynamic_slice_in_dim(z, i0, row_chunk, axis=0)),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, -1)
        if full != n:
            out = jnp.concatenate((out, slab(z[full:])), axis=0)
        return out


def _tm_per_bin(n_bins: int, token_attention_mask: Array) -> Float[Array, " bins"]:
    bin_width = np.float32(PAE_RANGE[1] / n_bins)
    centers = jnp.asarray((np.arange(n_bins, dtype=np.float32) + np.float32(0.5)) * bin_width)
    n_res = jnp.sum(token_attention_mask.astype(jnp.float32))
    d0 = jnp.float32(1.24) * jnp.power(
        jnp.maximum(n_res, jnp.float32(19.0)) - jnp.float32(15.0), jnp.float32(1.0 / 3.0)
    ) - jnp.float32(1.8)
    return jnp.float32(1.0) / (jnp.float32(1.0) + jnp.square(centers / d0))


def _add_stashed_pair_inplace(delta: Array, tok: Array, row_chunk: int = 256) -> Array:
    n, _, c = delta.shape
    rc = min(n, row_chunk)

    if n <= rc:
        out = load_host_slab(tok, 0, n, n, c, delta.dtype, "pair") + delta
    else:
        full = (n // rc) * rc

        def step(d_acc: Array, i0: Array) -> tuple[Array, None]:
            d_sl = jax.lax.dynamic_slice_in_dim(d_acc, i0, rc, axis=0)
            upd = load_host_slab(tok, i0, rc, n, c, delta.dtype, "pair") + d_sl
            return jax.lax.dynamic_update_slice_in_dim(d_acc, upd, i0, axis=0), None

        out, _ = jax.lax.scan(step, delta, jnp.arange(0, full, rc, dtype=jnp.int32))
        if full != n:
            upd_tail = load_host_slab(tok, full, n - full, n, c, delta.dtype, "pair") + out[full:]
            out = jax.lax.dynamic_update_slice_in_dim(out, upd_tail, full, axis=0)

    return release_host_state(out, tok)


def _project_pair_head(
    pair: Float[Array, "n n c"],
    ln: LayerNorm | None,
    head: Linear,
    *,
    mean_centers: Float[Array, " bins"],
    tm_per_bin: Float[Array, " bins"] | None = None,
    keep_logits: bool = True,
    row_chunk: int | None = None,
) -> tuple[Float[Array, "n n bins"] | None, Float[Array, "n n"], Float[Array, "n n"] | None]:
    """Row-chunked pair head projection + streaming softmax expectation (and optional TM expectation)."""
    n, _, c = pair.shape
    n_bins = head.out_features
    compact_logits = (
        keep_logits and pair.dtype == jnp.bfloat16 and n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)
    )

    def slab(p_sl: Array) -> tuple[Array | None, Array, Array | None]:
        x = p_sl.astype(jnp.float32)
        if ln is not None:
            x = ln(x)
        logits_sl = head(x).astype(jnp.float32)
        probs_sl = jax.nn.softmax(logits_sl, axis=-1)
        mean_sl = probs_sl @ mean_centers
        tm_sl = None if tm_per_bin is None else (probs_sl @ tm_per_bin)
        kept = (logits_sl.astype(jnp.bfloat16) if compact_logits else logits_sl) if keep_logits else None
        return kept, mean_sl, tm_sl

    if row_chunk is None:
        per_row = n * (c + 2 * n_bins) * 4
        budget = (256 << 20) if pair.dtype == jnp.bfloat16 else (64 << 20)
        raw = max(1, budget // max(1, per_row))
        row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
    if n <= row_chunk:
        return slab(pair)
    full = (n // row_chunk) * row_chunk
    starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
    body = jax.checkpoint(
        lambda i0: slab(jax.lax.dynamic_slice_in_dim(pair, i0, row_chunk, axis=0)),
        prevent_cse=False,
    )
    logits_slabs, mean_slabs, tm_slabs = jax.lax.map(body, starts)
    logits = None if logits_slabs is None else logits_slabs.reshape(full, n, n_bins)
    mean = mean_slabs.reshape(full, n)
    tm = None if tm_slabs is None else tm_slabs.reshape(full, n)
    if full != n:
        t_logits, t_mean, t_tm = slab(pair[full:])
        if logits is not None and t_logits is not None:
            logits = jnp.concatenate((logits, t_logits), axis=0)
        mean = jnp.concatenate((mean, t_mean), axis=0)
        if tm is not None and t_tm is not None:
            tm = jnp.concatenate((tm, t_tm), axis=0)
    return logits, mean, tm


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
        rel_pos_slice: Callable[[Array | int, int], Array] | None = None,
        bonds_slice: Callable[[Array | int, int], Array] | None = None,
        x_pred: Float[Array, "atoms 3"] | None = None,
        distogram_atom_idx: Int[Array, " n"] | None = None,
        out_dtype: DTypeLike | None = None,
        row_chunk: int | None = None,
    ) -> Float[Array, "n n c"]:
        """The sample-independent pair features: the normed trunk pair plus the single inputs' pair terms."""
        s = self.s_inputs_norm(s_inputs)
        sz1 = self.s_to_z(s)
        sz2 = self.s_to_z_transpose(s)
        p1 = self.s_to_z_prod_in1(s)
        p2 = self.s_to_z_prod_in2(s)
        rep = x_pred[distogram_atom_idx] if (x_pred is not None and distogram_atom_idx is not None) else None
        target_dtype = jnp.dtype(out_dtype) if out_dtype is not None else jnp.float32

        def slab(
            i0: Array | int,
            size: int,
            z_sl: Array,
            sz1_sl: Array,
            p1_sl: Array,
            rel_sl: Array | None,
            bonds_sl: Array | None,
            rep_sl: Array | None,
        ) -> Array:
            pair = self.z_norm(z_sl.astype(jnp.float32))
            if rel_sl is not None:
                pair = pair + rel_sl.astype(jnp.float32)
            elif rel_pos_slice is not None:
                pair = pair + rel_pos_slice(i0, size).astype(jnp.float32)
            if bonds_sl is not None:
                pair = pair + bonds_sl.astype(jnp.float32)
            elif bonds_slice is not None:
                pair = pair + bonds_slice(i0, size).astype(jnp.float32)
            pair = pair + sz1_sl[:, None, :]
            pair = pair + sz2[None, :, :]
            pair = pair + self.s_to_z_prod_out(p1_sl[:, None, :] * p2[None, :, :])
            if rep_sl is not None:
                assert rep is not None
                pair = pair + self._distance_embedding_slab(rep_sl, rep, jnp.float32)
            return pair.astype(target_dtype)

        n, c = z.shape[0], z.shape[-1]
        in_place = z.dtype == jnp.bfloat16 and target_dtype == jnp.bfloat16
        if row_chunk is None:
            per_row = n * (2 * c) * 4
            budget = (512 << 20) if in_place else (64 << 20)
            raw = max(1, budget // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return slab(0, n, z, sz1, p1, relative_position_encoding, token_bonds_encoding, rep)

        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

        def slab_at(z_src: Array, i0: Array) -> Array:
            return slab(
                i0,
                row_chunk,
                jax.lax.dynamic_slice_in_dim(z_src, i0, row_chunk, axis=0),
                jax.lax.dynamic_slice_in_dim(sz1, i0, row_chunk, axis=0),
                jax.lax.dynamic_slice_in_dim(p1, i0, row_chunk, axis=0),
                None
                if relative_position_encoding is None
                else jax.lax.dynamic_slice_in_dim(relative_position_encoding, i0, row_chunk, axis=0),
                None
                if token_bonds_encoding is None
                else jax.lax.dynamic_slice_in_dim(token_bonds_encoding, i0, row_chunk, axis=0),
                None if rep is None else jax.lax.dynamic_slice_in_dim(rep, i0, row_chunk, axis=0),
            )

        if in_place:

            def step(z_acc: Array, i0: Array) -> tuple[Array, None]:
                return jax.lax.dynamic_update_slice_in_dim(z_acc, slab_at(z_acc, i0), i0, axis=0), None

            out, _ = jax.lax.scan(step, z, starts)
            if full != n:
                tail = slab(
                    full,
                    n - full,
                    out[full:],
                    sz1[full:],
                    p1[full:],
                    None if relative_position_encoding is None else relative_position_encoding[full:],
                    None if token_bonds_encoding is None else token_bonds_encoding[full:],
                    None if rep is None else rep[full:],
                )
                out = jax.lax.dynamic_update_slice_in_dim(out, tail, full, axis=0)
            return out

        out = jax.lax.map(jax.checkpoint(lambda i0: slab_at(z, i0), prevent_cse=False), starts).reshape(full, n, c)
        if full != n:
            tail = slab(
                full,
                n - full,
                z[full:],
                sz1[full:],
                p1[full:],
                None if relative_position_encoding is None else relative_position_encoding[full:],
                None if token_bonds_encoding is None else token_bonds_encoding[full:],
                None if rep is None else rep[full:],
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
        if dtype == jnp.bfloat16:

            def dist_step(p_acc: Array, i0: Array) -> tuple[Array, None]:
                p_sl = jax.lax.dynamic_slice_in_dim(p_acc, i0, row_chunk, axis=0)
                r_sl = jax.lax.dynamic_slice_in_dim(rep, i0, row_chunk, axis=0)
                upd = p_sl + self._distance_embedding_slab(r_sl, rep, dtype)
                return jax.lax.dynamic_update_slice_in_dim(p_acc, upd, i0, axis=0), None

            out, _ = jax.lax.scan(dist_step, pair, starts)
            if full != n:
                tail = out[full:] + self._distance_embedding_slab(rep[full:], rep, dtype)
                out = jax.lax.dynamic_update_slice_in_dim(out, tail, full, axis=0)
            return out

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
    def _other_outputs(
        self,
        pair: Array,
        single_at_atoms: Array,
        intra_token_idx: Array,
        *,
        token_attention_mask: Array | None = None,
        keep_logits: bool = True,
    ) -> dict[str, Array]:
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
        rel_pos_slice: Callable[[Array | int, int], Array] | None = None,
        bonds_slice: Callable[[Array | int, int], Array] | None = None,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
        trunk_dtype: DTypeLike | None = None,
        keep_logits: bool = True,
        compute_tm_expected: bool = False,
    ) -> dict[str, Array]:
        n = int(z.shape[0])
        use_bf16_pair = trunk_dtype == jnp.bfloat16 and n > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)
        if initial_pair is None:
            pair = self.initial_pair(
                s_inputs,
                z,
                relative_position_encoding,
                token_bonds_encoding,
                rel_pos_slice=rel_pos_slice,
                bonds_slice=bonds_slice,
                x_pred=x_pred,
                distogram_atom_idx=distogram_atom_idx,
                out_dtype=jnp.bfloat16 if use_bf16_pair else jnp.float32,
            )
        else:
            pair = self._add_distance_embedding(initial_pair, x_pred, distogram_atom_idx)
        pmask = _pair_mask(token_attention_mask)
        if (
            use_bf16_pair
            and not is_differentiating()
            and not mlx_available()
            and n > env_threshold("MUFOLD_HOST_PARCAE_CARRY_ABOVE", 6144)
        ):
            stash_id = alloc_host_stash(pair[0, 0, 0])
            tok = stash_pair_to_host(pair, stash_id, "pair")
            tok, pmask = jax.lax.optimization_barrier((tok, pmask))
            with autocast(trunk_dtype):
                delta = self.folding_trunk(pair, pmask, kernel=kernel, remat=remat)
            pair = _add_stashed_pair_inplace(delta, tok)
        else:
            with autocast(trunk_dtype):
                delta = self.folding_trunk(pair, pmask, kernel=kernel, remat=remat)
            pair = pair + delta.astype(pair.dtype)  # the trunk's output already contains `pair`
        single_at_atoms = self.row_attention_pooling(pair, token_attention_mask)[atom_to_token]
        plddt_logits = self.plddt_logits(single_at_atoms, intra_token_idx)
        out: dict[str, Array] = {
            "plddt_per_atom": categorical_mean(plddt_logits, *PLDDT_RANGE),
            **self._other_outputs(
                pair,
                single_at_atoms,
                intra_token_idx,
                token_attention_mask=token_attention_mask if compute_tm_expected else None,
                keep_logits=keep_logits,
            ),
        }
        if keep_logits:
            out["plddt_logits"] = plddt_logits
        return out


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

    def _other_outputs(
        self,
        pair: Array,
        single_at_atoms: Array,
        intra_token_idx: Array,
        *,
        token_attention_mask: Array | None = None,
        keep_logits: bool = True,
    ) -> dict[str, Array]:
        pae_centers = jnp.asarray(bin_centers(self.pae_head.out_features, *PAE_RANGE))
        tm_bins = (
            None if token_attention_mask is None else _tm_per_bin(self.pae_head.out_features, token_attention_mask)
        )
        pae_logits, pae, tm_expected = _project_pair_head(
            pair,
            self.pae_ln,
            self.pae_head,
            mean_centers=pae_centers,
            tm_per_bin=tm_bins,
            keep_logits=keep_logits,
        )
        pde_centers = jnp.asarray(bin_centers(self.pde_head.out_features, *PAE_RANGE))
        pde_logits, pde, _ = _project_pair_head(
            pair,
            self.pde_ln,
            self.pde_head,
            mean_centers=pde_centers,
            keep_logits=keep_logits,
        )
        out: dict[str, Array] = {"pae": pae, "pde": pde}
        if pae_logits is not None:
            out["pae_logits"] = pae_logits
        if pde_logits is not None:
            out["pde_logits"] = pde_logits
        if tm_expected is not None:
            out["tm_expected"] = tm_expected
        if keep_logits:
            out["resolved_logits"] = _slot_logits(
                self.resolved_ln(single_at_atoms), self.resolved_weight, intra_token_idx
            )
        return out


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

    def _other_outputs(
        self,
        pair: Array,
        single_at_atoms: Array,
        intra_token_idx: Array,
        *,
        token_attention_mask: Array | None = None,
        keep_logits: bool = True,
    ) -> dict[str, Array]:
        pae_centers = jnp.asarray(bin_centers(self.pae_head.out_features, *PAE_RANGE))
        tm_bins = (
            None if token_attention_mask is None else _tm_per_bin(self.pae_head.out_features, token_attention_mask)
        )
        pae_logits, pae, tm_expected = _project_pair_head(
            pair,
            None,
            self.pae_head,
            mean_centers=pae_centers,
            tm_per_bin=tm_bins,
            keep_logits=keep_logits,
        )
        out: dict[str, Array] = {"pae": pae}
        if pae_logits is not None:
            out["pae_logits"] = pae_logits
        if tm_expected is not None:
            out["tm_expected"] = tm_expected
        return out
