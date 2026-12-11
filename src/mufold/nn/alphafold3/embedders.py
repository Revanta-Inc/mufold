from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.nn.alphafold3.atom import AtomAttentionEncoder
from mufold.nn.chunk import map_rows, row_chunk_size, update_rows_inplace
from mufold.nn.embedding import wrap_cyclic_offset
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype, large_n_above

__all__ = [
    "FourierEmbedding",
    "InputFeatureEmbedder",
    "RelativePositionEncoding",
    "initial_pair",
    "recycle_pair",
    "relative_position_features",
]

# Per-token features concatenated onto the atom-derived embedding, in order.
TOKEN_FEATURE_WIDTHS = {"restype": 32, "profile": 32, "deletion_mean": 1}


def relative_position_features(
    asym_id: Int[Array, "... n"],
    residue_index: Int[Array, "... n"],
    entity_id: Int[Array, "... n"],
    token_index: Int[Array, "... n"],
    sym_id: Int[Array, "... n"],
    *,
    cyclic_period: Int[Array, "... n"] | None = None,
    r_max: int = 32,
    s_max: int = 2,
) -> Float[Array, "... n n d"]:
    def outer_eq(x: Array) -> Array:
        return (x[..., :, None] == x[..., None, :]).astype(jnp.int32)

    def binned(diff: Array, half_width: int, in_range: Array) -> Array:
        offset = jnp.clip(diff + half_width, 0, 2 * half_width)
        return offset * in_range + (1 - in_range) * (2 * half_width + 1)

    same_chain = outer_eq(asym_id)
    same_residue = outer_eq(residue_index)
    same_entity = outer_eq(entity_id)

    res_diff = residue_index[..., :, None] - residue_index[..., None, :]
    if cyclic_period is not None:
        res_diff = wrap_cyclic_offset(res_diff, cyclic_period)
    tok_diff = token_index[..., :, None] - token_index[..., None, :]
    sym_diff = sym_id[..., :, None] - sym_id[..., None, :]

    a_rel_pos = jax.nn.one_hot(binned(res_diff, r_max, same_chain), 2 * (r_max + 1))
    a_rel_token = jax.nn.one_hot(binned(tok_diff, r_max, same_chain * same_residue), 2 * (r_max + 1))
    a_rel_chain = jax.nn.one_hot(binned(sym_diff, s_max, same_entity), 2 * (s_max + 1))
    return jnp.concatenate([a_rel_pos, a_rel_token, same_entity[..., None], a_rel_chain], axis=-1).astype(jnp.float32)


class RelativePositionEncoding(eqx.Module):
    linear_no_bias: Linear
    r_max: int = eqx.field(static=True)
    s_max: int = eqx.field(static=True)

    def __init__(self, *, key: PRNGKeyArray, r_max: int = 32, s_max: int = 2, c_z: int = 128) -> None:
        self.linear_no_bias = Linear(4 * r_max + 2 * s_max + 7, c_z, key=key, use_bias=False)
        self.r_max = r_max
        self.s_max = s_max

    def features(self, batch: dict[str, Any]) -> Float[Array, "... n n d"]:
        """Build the one-hot block this module consumes, from a feature dict."""
        return relative_position_features(
            batch["asym_id"],
            batch["residue_index"],
            batch["entity_id"],
            batch["token_index"],
            batch["sym_id"],
            cyclic_period=batch.get("cyclic_period"),
            r_max=self.r_max,
            s_max=self.s_max,
        )

    def from_ids(
        self,
        asym_id: Int[Array, "... n"],
        residue_index: Int[Array, "... n"],
        entity_id: Int[Array, "... n"],
        token_index: Int[Array, "... n"],
        sym_id: Int[Array, "... n"],
        *,
        cyclic_period: Int[Array, "... n"] | None = None,
        row_asym_id: Int[Array, "... m"] | None = None,
        row_residue_index: Int[Array, "... m"] | None = None,
        row_entity_id: Int[Array, "... m"] | None = None,
        row_token_index: Int[Array, "... m"] | None = None,
        row_sym_id: Int[Array, "... m"] | None = None,
        row_cyclic_period: Int[Array, "... m"] | None = None,
    ) -> Float[Array, "... m n c_z"]:
        """Project relative positions directly via weight-table gather (never materializes ``[..., m, n, 139]``)."""
        r, s = self.r_max, self.s_max
        r_asym = asym_id if row_asym_id is None else row_asym_id
        r_res = residue_index if row_residue_index is None else row_residue_index
        r_ent = entity_id if row_entity_id is None else row_entity_id
        r_tok = token_index if row_token_index is None else row_token_index
        r_sym = sym_id if row_sym_id is None else row_sym_id
        r_cyc = cyclic_period if row_cyclic_period is None else row_cyclic_period

        same_chain = r_asym[..., :, None] == asym_id[..., None, :]
        same_residue = r_res[..., :, None] == residue_index[..., None, :]
        same_entity = r_ent[..., :, None] == entity_id[..., None, :]

        res_diff = r_res[..., :, None] - residue_index[..., None, :]
        if r_cyc is not None:
            res_diff = wrap_cyclic_offset(res_diff, r_cyc)

        d_pos = jnp.where(
            same_chain,
            jnp.clip(res_diff + r, 0, 2 * r),
            2 * r + 1,
        )
        d_tok = jnp.where(
            same_chain & same_residue,
            jnp.clip(r_tok[..., :, None] - token_index[..., None, :] + r, 0, 2 * r),
            2 * r + 1,
        )
        d_chain = jnp.where(
            same_entity,
            jnp.clip(r_sym[..., :, None] - sym_id[..., None, :] + s, 0, 2 * s),
            2 * s + 1,
        )
        n_pos = 2 * (r + 1)
        lin = self.linear_no_bias
        dtype = lin.precision or compute_dtype() or lin.weight.dtype
        table = lin.weight.T.astype(dtype).astype(jnp.float32)
        out = table[d_pos] + table[n_pos + d_tok]
        out = out + same_entity[..., None].astype(jnp.float32) * table[2 * n_pos]
        out = out + table[2 * n_pos + 1 + d_chain]
        return out.astype(jnp.float32 if lin.precision is not None else dtype)

    def from_batch(self, batch: dict[str, Any]) -> Float[Array, "... n n c_z"]:
        return self.from_ids(
            batch["asym_id"],
            batch["residue_index"],
            batch["entity_id"],
            batch["token_index"],
            batch["sym_id"],
            cyclic_period=batch.get("cyclic_period"),
        )

    def __call__(self, relp: Float[Array, "... n n d"]) -> Float[Array, "... n n c_z"]:
        return self.linear_no_bias(relp)


class FourierEmbedding(eqx.Module):
    w: Float[Array, " c"]
    b: Float[Array, " c"]

    def __init__(self, c: int, *, key: PRNGKeyArray) -> None:
        key_w, key_b = jax.random.split(key)
        self.w = jax.random.normal(key_w, (c,))
        self.b = jax.random.normal(key_b, (c,))

    def __call__(self, noise_level: Float[Array, "... n_sample"]) -> Float[Array, "... n_sample c"]:
        return jnp.cos(2 * jnp.pi * (noise_level[..., None] * self.w + self.b))


class InputFeatureEmbedder(eqx.Module):
    atom_attention_encoder: AtomAttentionEncoder

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        c_atom: int = 128,
        c_atompair: int = 16,
        c_token: int = 384,
        n_blocks: int = 3,
        n_heads: int = 4,
        n_queries: int = 32,
        n_keys: int = 128,
    ) -> None:
        self.atom_attention_encoder = AtomAttentionEncoder(
            key=key,
            has_coords=False,
            c_atom=c_atom,
            c_atompair=c_atompair,
            c_token=c_token,
            n_blocks=n_blocks,
            n_heads=n_heads,
            n_queries=n_queries,
            n_keys=n_keys,
        )

    def __call__(self, batch: dict[str, Any], n_token: int) -> Float[Array, "... n_token c_s_inputs"]:
        """Returns `[..., n_token, c_token + 65]` -- 449 wide at the released config."""
        a, *_ = self.atom_attention_encoder(
            batch["ref_pos"],
            batch["ref_charge"],
            batch["ref_mask"],
            batch["ref_element"],
            batch["ref_atom_name_chars"],
            batch["d_lm"],
            batch["v_lm"],
            batch["atom_to_token_idx"],
            n_token=n_token,
            atom_mask=batch.get("atom_mask"),
        )
        # `restype` is [..., n_token, 32], so its leading shape already
        # carries the token axis the other per-token features reshape onto.
        batch_shape = batch["restype"].shape[:-1]
        extras = [batch[name].reshape(*batch_shape, width) for name, width in TOKEN_FEATURE_WIDTHS.items()]
        return jnp.concatenate([a, *extras], axis=-1)


def initial_pair(
    s_init: Float[Array, "... n c_s"],
    batch: dict[str, Any],
    zinit1: Linear,
    zinit2: Linear,
    relp: RelativePositionEncoding,
    token_bond: Linear,
    *,
    extra: tuple[Callable[[Array], Array], Array] | None = None,
    row_chunk: int | None = None,
) -> Float[Array, "... n n c_z"]:
    """AF3 Algorithm 1 lines 3-5, row-chunked above ``large_n_above()``."""
    z1, z2 = zinit1(s_init), zinit2(s_init)
    n, c_z = int(s_init.shape[-2]), int(z1.shape[-1])
    if not (s_init.ndim == 2 and "relp" not in batch and (row_chunk is not None or n > large_n_above())):
        relp_emb = relp(batch["relp"]) if "relp" in batch else relp.from_batch(batch)
        z = z1[..., None, :] + z2[..., None, :, :] + relp_emb + token_bond(batch["token_bonds"][..., None])
        return z if extra is None else z + extra[0](extra[1])

    a, r, e, t, s = (batch[k] for k in ("asym_id", "residue_index", "entity_id", "token_index", "sym_id"))
    cyc, bonds = batch.get("cyclic_period"), batch["token_bonds"]

    def slab(i0: Array | int, size: int) -> Array:
        def sl(x: Array) -> Array:
            return jax.lax.dynamic_slice_in_dim(x, i0, size, axis=0)

        rel_sl = relp.from_ids(
            a,
            r,
            e,
            t,
            s,
            cyclic_period=cyc,
            row_asym_id=sl(a),
            row_residue_index=sl(r),
            row_entity_id=sl(e),
            row_token_index=sl(t),
            row_sym_id=sl(s),
            row_cyclic_period=None if cyc is None else sl(cyc),
        )
        z_sl = sl(z1)[:, None, :] + z2[None, :, :] + rel_sl + token_bond(sl(bonds)[..., None])
        return z_sl if extra is None else z_sl + extra[0](sl(extra[1]))

    return map_rows(n, slab, chunk_size=row_chunk_size(n, n * 2 * c_z * 4, budget=64 << 20, chunk_size=row_chunk))


def recycle_pair(
    z_init: Array,
    z: Array,
    z_norm: LayerNorm,
    z_cycle: Linear,
    *,
    dropout_key: PRNGKeyArray | None = None,
    dropout_mask: Array | None = None,
    mc_dropout: Array | bool | None = None,
    dropout_rate: float = 0.0,
    row_chunk: int | None = None,
) -> Array:
    """Compute ``z_init + z_cycle(z_norm(z))`` (with optional MC dropout), row-chunked at large N.

    Chunked MC dropout draws per-slab keys via ``jax.random.fold_in(dropout_key, i0)`` above ``large_n_above()``.
    """

    def drop(u: Array, mask: Array | None, key: PRNGKeyArray | None) -> Array:
        if mc_dropout is None or dropout_rate == 0.0:
            return u
        if mask is None:
            if key is None:
                return u
            mask = jax.random.bernoulli(key, 1 - dropout_rate, u.shape)
        return jnp.where(mc_dropout, jnp.where(mask, u / (1 - dropout_rate), 0.0).astype(u.dtype), u)

    n, m_cols, c_z = int(z.shape[-3]), int(z.shape[-2]), int(z.shape[-1])
    in_place = z.dtype == jnp.bfloat16 and z.ndim == 3 and z_init.dtype == jnp.bfloat16
    if row_chunk is None and not (in_place and n > large_n_above()):
        return z_init + drop(z_cycle(z_norm(z)), dropout_mask, dropout_key)
    rc = row_chunk_size(n, m_cols * c_z * 4, budget=64 << 20, chunk_size=row_chunk)

    def add_slab(zs: Array, i0: Array | int, size: int) -> Array:
        zi = jax.lax.dynamic_slice_in_dim(z_init, i0, size, axis=-3)
        m = None if dropout_mask is None else jax.lax.dynamic_slice_in_dim(dropout_mask, i0, size, axis=-3)
        k = jax.random.fold_in(dropout_key, i0) if (dropout_mask is None and dropout_key is not None) else None
        out = zi + drop(z_cycle(z_norm(zs)), m, k)
        return out.astype(z.dtype) if in_place else out

    if in_place:
        return update_rows_inplace(z, add_slab, chunk_size=rc, axis=0)
    return map_rows(
        n, lambda i0, sz: add_slab(jax.lax.dynamic_slice_in_dim(z, i0, sz, axis=-3), i0, sz), chunk_size=rc, axis=-3
    )
