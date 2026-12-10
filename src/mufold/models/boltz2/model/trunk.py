from collections.abc import Callable
from typing import Any, ClassVar, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.boltz2.data import const
from mufold.models.boltz2.model._templates import TemplateV2Module, has_templates, torch_linspace
from mufold.models.boltz2.model.pairformer import (
    PairformerModule,
    PairformerNoSeqLayer,
    _plan_pair_layer,
    _prepare_pair_layer,
)
from mufold.nn.conditioning import FourierEmbedding
from mufold.nn.embedding import Embedding
from mufold.nn.kernels import TriangleKernelSpec, cuda_dt_op, cuda_infer, split_triangle_kernels
from mufold.nn.linear import Linear, linear
from mufold.nn.msa import OuterProductMean, PairWeightedAveraging, msa_row_update
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, bf16_pair_carry, cast, compute_dtype, env_threshold
from mufold.nn.recycling import EmbeddedInputs, RecyclingState, initial_carry, recycle
from mufold.nn.scan import Stacked, scan_blocks, stack_blocks
from mufold.nn.transition import Transition

__all__ = [
    "NUM_BOND_TYPES",
    "NUM_TOKENS",
    "RECOMPUTE_Z_INIT_ABOVE",
    "BFactorModule",
    "ContactConditioning",
    "DistogramModule",
    "MSALayer",
    "MSAModule",
    "RelativePositionEncoder",
    "TemplateV2Module",
    "TrunkModel",
    "add_pair_inputs",
    "has_templates",
    "token_bonds_linear",
    "token_bonds_type_embedding",
    "torch_linspace",
    "trunk_forward",
    "trunk_inputs",
]

type Feats = dict[str, Array]

NUM_TOKENS = const.num_tokens  # 33
# UNSPECIFIED, UNSELECTED, POCKET>BINDER, BINDER>POCKET, CONTACT.
NUM_CONTACT_CLASSES = len(const.contact_conditioning_info)
# The bond types plus 0 = no bond.
NUM_BOND_TYPES = len(const.bond_types) + 1
RECOMPUTE_Z_INIT_ABOVE: int = 4096


def _one_hot_table(weight: Array) -> tuple[Array, jnp.dtype]:
    """`weight.T` for replacing `one_hot(idx) @ weight.T` by `table[idx]`."""
    (w,) = cast(weight)
    return w.T.astype(jnp.float32), w.dtype


class RelativePositionEncoder(eqx.Module):
    linear_layer: Linear
    r_max: int = eqx.field(static=True)
    s_max: int = eqx.field(static=True)
    fix_sym_check: bool = eqx.field(static=True)
    cyclic_pos_enc: bool = eqx.field(static=True)

    def __init__(
        self,
        token_z: int,
        r_max: int = 32,
        s_max: int = 2,
        *,
        fix_sym_check: bool = True,
        cyclic_pos_enc: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        self.linear_layer = linear(4 * (r_max + 1) + 2 * (s_max + 1) + 1, token_z, key)
        self.r_max = r_max
        self.s_max = s_max
        self.fix_sym_check = fix_sym_check
        self.cyclic_pos_enc = cyclic_pos_enc

    def _slab(
        self,
        feats: Feats,
        start: Array | int,
        size: int,
        table: Array,
        dtype: jnp.dtype,
        has_cyclic: Array | None,
        period: Array | None,
    ) -> Float[Array, "r n c_z"]:
        r, s = self.r_max, self.s_max
        asym = feats["asym_id"]
        res = feats["residue_index"]
        entity = feats["entity_id"]
        tok = feats["token_index"]
        sym = feats["sym_id"]

        asym_i = jax.lax.dynamic_slice_in_dim(asym, start, size, axis=0)
        res_i = jax.lax.dynamic_slice_in_dim(res, start, size, axis=0)
        entity_i = jax.lax.dynamic_slice_in_dim(entity, start, size, axis=0)
        tok_i = jax.lax.dynamic_slice_in_dim(tok, start, size, axis=0)
        sym_i = jax.lax.dynamic_slice_in_dim(sym, start, size, axis=0)

        same_chain = asym_i[:, None] == asym[None, :]
        same_residue = res_i[:, None] == res[None, :]
        same_entity = entity_i[:, None] == entity[None, :]

        d_residue = res_i[:, None] - res[None, :]
        if self.cyclic_pos_enc:
            assert has_cyclic is not None
            assert period is not None
            d = d_residue.astype(jnp.float32)
            wrapped = (d - period * jnp.round(d / period)).astype(d_residue.dtype)
            d_residue = jnp.where(has_cyclic, wrapped, d_residue)
        d_residue = jnp.where(same_chain, jnp.clip(d_residue + r, 0, 2 * r), 2 * r + 1)

        d_token = jnp.clip(tok_i[:, None] - tok[None, :] + r, 0, 2 * r)
        d_token = jnp.where(same_chain & same_residue, d_token, 2 * r + 1)

        d_chain = jnp.clip(sym_i[:, None] - sym[None, :] + s, 0, 2 * s)
        unrelated = ~same_entity if self.fix_sym_check else same_chain
        d_chain = jnp.where(unrelated, 2 * s + 1, d_chain)

        # Feature layout: rel_pos (2r + 2) | rel_token (2r + 2) | same_entity | rel_chain,
        # summed in that (the one-hot matmul's) order.
        n_pos = 2 * r + 2
        out = table[d_residue] + table[n_pos + d_token]
        out = out + same_entity[..., None] * table[2 * n_pos]
        out = out + table[2 * n_pos + 1 + d_chain]
        return out.astype(dtype)

    def _cyclic_params(self, feats: Feats) -> tuple[Array | None, Array | None]:
        if not self.cyclic_pos_enc:
            return None, None
        cyclic = feats["cyclic_period"]
        # [n] against [r, n] broadcasts over rows: the period is the key
        # token's (j). Within a chain -- the only pairs that keep this
        # offset -- both tokens share it.
        return jnp.any(cyclic > 0), jnp.where(cyclic > 0, cyclic, 10000.0).astype(jnp.float32)[None, :]

    def row_slice(self, feats: Feats, start: Array | int, size: int) -> Float[Array, "r n c_z"]:
        table, dtype = _one_hot_table(self.linear_layer.weight)
        has_cyclic, period = self._cyclic_params(feats)
        return self._slab(feats, start, size, table, dtype, has_cyclic, period)

    def __call__(
        self,
        feats: Feats,
        *,
        row_slice: tuple[Array | int, int] | None = None,
        row_chunk: int | None = None,
    ) -> Float[Array, "n n c_z"]:
        table, dtype = _one_hot_table(self.linear_layer.weight)
        has_cyclic, period = self._cyclic_params(feats)
        if row_slice is not None:
            start, size = row_slice
            return self._slab(feats, start, size, table, dtype, has_cyclic, period)
        n = int(feats["asym_id"].shape[0])
        c_z = self.linear_layer.out_features
        if row_chunk is None:
            per_row = n * c_z * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return self._slab(feats, 0, n, table, dtype, has_cyclic, period)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: self._slab(feats, i0, row_chunk, table, dtype, has_cyclic, period),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, c_z)
        if full != n:
            tail = self._slab(feats, full, n - full, table, dtype, has_cyclic, period)
            out = jnp.concatenate((out, tail), axis=0)
        return out


class ContactConditioning(eqx.Module):
    fourier_embedding: FourierEmbedding
    encoder: Linear
    encoding_unspecified: Float[Array, " c_z"]
    encoding_unselected: Float[Array, " c_z"]
    cutoff_min: float = eqx.field(static=True)
    cutoff_max: float = eqx.field(static=True)

    def __init__(self, token_z: int, cutoff_min: float, cutoff_max: float, *, key: PRNGKeyArray) -> None:
        k_fourier, k_encoder = jax.random.split(key)
        # Set fp32_phase to compute the Fourier phase in float32 under autocast.
        self.fourier_embedding = FourierEmbedding(token_z, key=k_fourier)
        self.encoder = linear(token_z + NUM_CONTACT_CLASSES - 1, token_z, k_encoder, bias=True)
        self.encoding_unspecified = jnp.zeros((token_z,))
        self.encoding_unselected = jnp.zeros((token_z,))
        self.cutoff_min = cutoff_min
        self.cutoff_max = cutoff_max

    def _slab(self, cc_sl: Array, thr_sl: Array) -> Float[Array, "r n c_z"]:
        cc = cc_sl.astype(jnp.float32)
        normalized = (thr_sl - self.cutoff_min) / (self.cutoff_max - self.cutoff_min)
        fourier = self.fourier_embedding(normalized.reshape(-1)).reshape(*normalized.shape, -1)
        x = jnp.concatenate([cc[..., 2:], normalized[..., None], fourier], axis=-1)
        x = self.encoder(x)
        return (
            x * (1 - cc[..., 0:2].sum(axis=-1, keepdims=True))
            + self.encoding_unspecified * cc[..., 0:1]
            + self.encoding_unselected * cc[..., 1:2]
        )

    def row_slice(self, feats: Feats, start: Array | int, size: int) -> Float[Array, "r n c_z"]:
        cc_sl = jax.lax.dynamic_slice_in_dim(feats["contact_conditioning"], start, size, axis=0)
        thr_sl = jax.lax.dynamic_slice_in_dim(feats["contact_threshold"], start, size, axis=0)
        return self._slab(cc_sl, thr_sl)

    def __call__(self, feats: Feats, *, row_chunk: int | None = None) -> Float[Array, "n n c_z"]:
        cc = feats["contact_conditioning"]
        threshold = feats["contact_threshold"]
        n = int(cc.shape[0])
        c_z = self.encoder.out_features
        if row_chunk is None:
            per_row = n * (2 * c_z + NUM_CONTACT_CLASSES) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            return self._slab(cc, threshold)
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(
            lambda i0: self._slab(
                jax.lax.dynamic_slice_in_dim(cc, i0, row_chunk, axis=0),
                jax.lax.dynamic_slice_in_dim(threshold, i0, row_chunk, axis=0),
            ),
            prevent_cse=False,
        )
        out = jax.lax.map(body, starts).reshape(full, n, c_z)
        if full != n:
            out = jnp.concatenate((out, self._slab(cc[full:], threshold[full:])), axis=0)
        return out


def _add_opm_in_place(
    opm: OuterProductMean,
    z: Float[Array, "n n c_z"],
    m: Float[Array, "s n c_m"],
    msa_mask: Float[Array, "s n"],
    *,
    num_mask: Float[Array, "n n"] | None = None,
    row_chunk: int | None = None,
) -> Float[Array, "n n c_z"]:
    """Add ``opm(m, msa_mask, num_mask=num_mask)`` directly into ``z`` per row slab via ``lax.scan``."""
    mask_dt = msa_mask.astype(m.dtype)
    n_seq, n_tok, c_in = m.shape
    c = opm.proj_a.out_features
    c_out = opm.proj_o.out_features
    num = jnp.maximum(jnp.einsum("si,sj->ij", mask_dt, mask_dt), 1) if num_mask is None else num_mask.astype(m.dtype)

    if n_seq < c:
        ln = opm.norm(m)
        a = opm.proj_a(ln)
        b = opm.proj_b(ln)
        g = mask_dt[..., None].astype(a.dtype)
        a, b, w = cast(a * g, b * g, opm.proj_o.weight.reshape(-1, c, c))
        t = jnp.einsum("sjd,ocd->sjoc", b, w)
        assert opm.proj_o.bias is not None
        bias = opm.proj_o.bias.astype(t.dtype)

        def opm_slab(i0: Array | int, size: int) -> Array:
            a_i = jax.lax.dynamic_slice_in_dim(a, i0, size, axis=1)
            num_i = jax.lax.dynamic_slice_in_dim(num, i0, size, axis=0)
            z_i = (
                jnp.einsum("sic,sjoc->ijo", a_i, t, preferred_element_type=jnp.float32)
                / num_i[..., None].astype(jnp.float32)
            ).astype(t.dtype)
            return (z_i + bias).astype(z.dtype)

        per_row = n_tok * c_out * 4
    else:
        ab_dtype = (
            m.dtype
            if opm.proj_a.precision is not None
            else (compute_dtype() or jnp.result_type(m.dtype, opm.proj_a.weight.dtype))
        )

        def proj_seq(m_s: Array, mask_s: Array) -> tuple[Array, Array]:
            ln = opm.norm(m_s)
            if opm.proj_a.precision is None and opm.proj_b.precision is None and ln.dtype != ab_dtype:
                ln = ln.astype(ab_dtype)
            a_s = opm.proj_a(ln)
            b_s = opm.proj_b(ln)
            g = mask_s[..., None].astype(a_s.dtype)
            return a_s * g, b_s * g

        per_seq = n_tok * (c_in * m.dtype.itemsize + 2 * c * jnp.dtype(ab_dtype).itemsize)
        raw_s = max(1, (256 << 20) // max(1, per_seq))
        s_chunk = min(n_seq, 1 << (raw_s.bit_length() - 1))
        if n_seq <= s_chunk:
            a, b = proj_seq(m, mask_dt)
        else:
            full_s = (n_seq // s_chunk) * s_chunk
            starts_s = jnp.arange(0, full_s, s_chunk, dtype=jnp.int32)
            body_s = jax.checkpoint(
                lambda s0: proj_seq(
                    jax.lax.dynamic_slice_in_dim(m, s0, s_chunk, axis=0),
                    jax.lax.dynamic_slice_in_dim(mask_dt, s0, s_chunk, axis=0),
                ),
                prevent_cse=False,
            )
            a_sl, b_sl = jax.lax.map(body_s, starts_s)
            a, b = a_sl.reshape(full_s, n_tok, c), b_sl.reshape(full_s, n_tok, c)
            if full_s != n_seq:
                a_t, b_t = proj_seq(m[full_s:], mask_dt[full_s:])
                a, b = jnp.concatenate((a, a_t), axis=0), jnp.concatenate((b, b_t), axis=0)

        opm_fn = (
            cuda_dt_op(
                "supports_outer_product_mean",
                "outer_product_mean",
                fallback_flag="has_opm_outer_bf16",
                fallback_op="opm_outer_bf16",
            )
            if (
                c == 32
                and a.dtype == jnp.bfloat16
                and b.dtype == jnp.bfloat16
                and opm.proj_o.precision is None
                and jax.config.jax_default_matmul_precision is None
            )
            else None
        )

        def opm_slab(i0: Array | int, size: int) -> Array:
            a_i = jax.lax.dynamic_slice_in_dim(a, i0, size, axis=1)
            num_i = jax.lax.dynamic_slice_in_dim(num, i0, size, axis=0)
            if opm_fn is not None:
                return opm.proj_o(opm_fn(a_i, b, num_i)).astype(z.dtype)
            z_i = jnp.einsum("sic,sjd->ijcd", a_i, b, preferred_element_type=jnp.float32)
            z_i = z_i.reshape(*z_i.shape[:2], -1) / num_i[..., None]
            return opm.proj_o(z_i).astype(z.dtype)

        per_row = n_tok * c * c * (2 if opm_fn is not None else 4)

    if row_chunk is None:
        raw = max(1, (256 << 20) // max(1, per_row))
        i_chunk = min(n_tok, 1 << (raw.bit_length() - 1))
    else:
        i_chunk = min(n_tok, row_chunk)
    if n_tok <= i_chunk:
        return z + opm_slab(0, n_tok)
    full = (n_tok // i_chunk) * i_chunk
    starts = jnp.arange(0, full, i_chunk, dtype=jnp.int32)

    def step(z_c: Array, i0: Array) -> tuple[Array, None]:
        z_sl = jax.lax.dynamic_slice_in_dim(z_c, i0, i_chunk, axis=0)
        return jax.lax.dynamic_update_slice_in_dim(z_c, z_sl + opm_slab(i0, i_chunk), i0, axis=0), None

    z_out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z, starts)
    if full != n_tok:
        z_tail = jax.lax.dynamic_slice_in_dim(z_out, full, n_tok - full, axis=0)
        z_out = jax.lax.dynamic_update_slice_in_dim(z_out, z_tail + opm_slab(full, n_tok - full), full, axis=0)
    return z_out


class MSALayer(eqx.Module):
    """One MSA block. Unlike promera's, the pair track is a nested ``pairformer_layer``."""

    msa_transition: Transition
    pair_weighted_averaging: PairWeightedAveraging
    pairformer_layer: PairformerNoSeqLayer
    outer_product_mean: OuterProductMean

    def __init__(
        self,
        msa_s: int,
        token_z: int,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 4)
        self.msa_transition = Transition(msa_s, msa_s * 4, key=keys[0])
        self.pair_weighted_averaging = PairWeightedAveraging(msa_s, token_z, 32, 8, key=keys[1])
        self.pairformer_layer = PairformerNoSeqLayer(token_z, pairwise_head_width, pairwise_num_heads, key=keys[2])
        self.outer_product_mean = OuterProductMean(msa_s, 32, token_z, key=keys[3])

    def __call__(
        self,
        z: Float[Array, "n n c_z"],
        m: Float[Array, "s n c_m"],
        token_mask: Float[Array, "n n"] | None,
        msa_mask: Float[Array, "s n"],
        *,
        kernel: TriangleKernelSpec = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
        num_mask: Float[Array, "n n"] | None = None,
    ) -> tuple[Float[Array, "n n c_z"], Float[Array, "s n c_m"]]:
        m = msa_row_update(
            m,
            z,
            token_mask,
            self.pair_weighted_averaging,
            self.msa_transition,
            kernel=split_triangle_kernels(kernel)[0],
        )
        if z.dtype == jnp.bfloat16 and z.shape[0] > env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
            z = _add_opm_in_place(self.outer_product_mean, z, m, msa_mask, num_mask=num_mask)
        else:
            z = z + self.outer_product_mean(m, msa_mask, num_mask=num_mask).astype(z.dtype)
        z = self.pairformer_layer(z, token_mask, kernel=kernel, pair_plan=pair_plan, prepared_pair=prepared_pair)
        return z, m


class MSAModule(eqx.Module):
    s_proj: Linear
    msa_proj: Linear
    layers: list[MSALayer] | Stacked
    use_paired_feature: bool = eqx.field(static=True)

    def __init__(
        self,
        msa_s: int,
        token_z: int,
        token_s: int,
        msa_blocks: int,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        use_paired_feature: bool = True,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 2 + msa_blocks)
        self.s_proj = linear(token_s, msa_s, keys[0])
        self.msa_proj = linear(NUM_TOKENS + 2 + int(use_paired_feature), msa_s, keys[1])
        self.layers = [MSALayer(msa_s, token_z, pairwise_head_width, pairwise_num_heads, key=k) for k in keys[2:]]
        self.use_paired_feature = use_paired_feature

    def embed(self, emb: Float[Array, "n c_s"], feats: Feats) -> Float[Array, "s n c_m"]:
        """`msa_proj([one_hot(msa), has_deletion, deletion_value, msa_paired])` plus `s_proj(emb)` on every row
        (`msa_paired` only with `use_paired_feature`).
        """
        extra = [feats["has_deletion"], feats["deletion_value"]]
        if self.use_paired_feature:
            extra.append(feats["msa_paired"])
        table, dtype = _one_hot_table(self.msa_proj.weight)
        # Design uses continuous token probabilities; ordinary inference keeps
        # the allocation-free integer gather. Both paths share the same table.
        m = (
            feats["msa_probabilities"].astype(dtype).astype(jnp.float32) @ table[:NUM_TOKENS]
            if "msa_probabilities" in feats
            else table[feats["msa"]]
        )
        for row, value in enumerate(extra, start=NUM_TOKENS):
            # Rounded to the compute dtype first, as the Linear's input would be.
            m = m + value.astype(dtype).astype(jnp.float32)[..., None] * table[row]
        return m.astype(dtype) + self.s_proj(emb)[None]

    def prepare_pair(
        self, z: Float[Array, "n n c_z"], kernel: TriangleKernelSpec = "auto"
    ) -> tuple[Any, Any, Any, Any]:
        """Pre-stack and optionally FP8-quantize MSA pairformer weights once outside recycles."""
        stacked, static = stack_blocks(self.layers, "MSA")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static).pairformer_layer
        z_dtype = jnp.bfloat16 if bf16_pair_carry(z.shape[0]) else jnp.float32
        plan = _plan_pair_layer(sample, z.astype(z_dtype), kernel)
        prepared = None
        if plan is not None:
            infer = cuda_infer(split_triangle_kernels(kernel)[0])
            assert infer is not None
            prepared = _prepare_pair_layer(stacked.pairformer_layer, plan, infer)
        return stacked, static, plan, prepared

    def __call__(
        self,
        z: Float[Array, "n n c_z"],
        emb: Float[Array, "n c_s"],
        feats: Feats,
        *,
        kernel: TriangleKernelSpec = "auto",
        padded: bool = True,
        num_mask: Float[Array, "n n"] | None = None,
        remat: bool = False,
        m_init: Float[Array, "s n c_m"] | None = None,
        prepared_stack: tuple[Any, Any, Any, Any] | None = None,
    ) -> Float[Array, "n n c_z"]:
        m = self.embed(emb, feats) if m_init is None else m_init
        token_mask = None
        if padded:
            token_mask = feats["token_pad_mask"].astype(jnp.float32)
            token_mask = token_mask[:, None] * token_mask[None, :]
        msa_mask = feats["msa_mask"].astype(jnp.float32)

        # One carry dtype for the scan; keep `m` in fp32 and keep `z` in bf16 for large-N bf16.
        z_dtype = jnp.bfloat16 if bf16_pair_carry(z.shape[0]) else jnp.float32
        carry = (z.astype(z_dtype), m.astype(jnp.float32))
        if not self.layers:
            return carry[0]
        if num_mask is None:
            num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask, msa_mask), 1)
        if prepared_stack is not None:
            stacked, static, plan, prepared = prepared_stack
        else:
            stacked, static, plan, prepared = self.prepare_pair(carry[0], kernel)
        if plan is None:

            def apply(layer: MSALayer, c: tuple[Array, Array]) -> tuple[Array, Array]:
                return layer(*c, token_mask, msa_mask, kernel=kernel, num_mask=num_mask)

            z, _ = scan_blocks(
                self.layers,
                carry,
                eqx.filter_checkpoint(apply) if remat else apply,
                what="MSA",
            )
            return z

        def step(carry_: tuple[Array, Array], xs: tuple[MSALayer, Any]) -> tuple[tuple[Array, Array], None]:
            params, q_params = xs
            layer = eqx.combine(params, static)
            return (
                layer(
                    *carry_,
                    token_mask,
                    msa_mask,
                    kernel=kernel,
                    pair_plan=plan,
                    prepared_pair=q_params,
                    num_mask=num_mask,
                ),
                None,
            )

        (z, _), _ = jax.lax.scan(jax.checkpoint(step) if remat else step, carry, (stacked, prepared))
        return z


class DistogramModule(eqx.Module):
    fp32_weights: ClassVar[bool] = True
    distogram: Linear
    num_distograms: int = eqx.field(static=True)
    num_bins: int = eqx.field(static=True)

    def __init__(self, token_z: int, num_bins: int, num_distograms: int = 1, *, key: PRNGKeyArray) -> None:
        self.distogram = linear(token_z, num_distograms * num_bins, key, bias=True)
        self.num_distograms = num_distograms
        self.num_bins = num_bins

    def __call__(self, z: Float[Array, "n n c_z"], *, row_chunk: int | None = None) -> Float[Array, "n n k b"]:
        n, _, c_z = z.shape

        def slab(i0: Array | int, size: int) -> Array:
            z_row = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=0)
            z_col = jax.lax.dynamic_slice_in_dim(z, i0, size, axis=1)
            return self.distogram(z_row + jnp.swapaxes(z_col, 0, 1))

        if row_chunk is None:
            per_row = n * (c_z + self.num_distograms * self.num_bins) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
            row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
        if n <= row_chunk:
            out = self.distogram(z + jnp.swapaxes(z, 0, 1))
        else:
            full = (n // row_chunk) * row_chunk
            starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
            body = jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False)
            out = jax.lax.map(body, starts).reshape(full, n, -1)
            if full != n:
                out = jnp.concatenate((out, slab(full, n - full)), axis=0)
        return out.reshape(*z.shape[:2], self.num_distograms, self.num_bins)


class BFactorModule(eqx.Module):
    """B-factor histogram logits per token."""

    bfactor: Linear
    num_bins: int = eqx.field(static=True)

    def __init__(self, token_s: int, num_bins: int, *, key: PRNGKeyArray) -> None:
        self.bfactor = linear(token_s, num_bins, key, bias=True)
        self.num_bins = num_bins

    def __call__(self, s: Float[Array, "n c_s"]) -> Float[Array, "n b"]:
        return self.bfactor(s)


def token_bonds_linear(token_z: int, *, key: PRNGKeyArray) -> Linear:
    """``token_bonds = nn.Linear(1, token_z, bias=False)`` (``maximum_bond_distance`` 0)."""
    return linear(1, token_z, key)


def token_bonds_type_embedding(token_z: int, *, key: PRNGKeyArray) -> Embedding:
    return Embedding(NUM_BOND_TYPES, token_z, key=key)


def add_pair_inputs(
    z: Float[Array, "n n c_z"],
    feats: Feats,
    *,
    rel_pos: RelativePositionEncoder,
    token_bonds: Linear,
    token_bonds_type: Embedding | None,
    contact_conditioning: ContactConditioning,
) -> tuple[Float[Array, "n n c_z"], Float[Array, "n n c_z"]]:
    relpos = rel_pos(feats)
    z = z + relpos
    z = z + token_bonds(feats["token_bonds"].astype(jnp.float32))
    if token_bonds_type is not None:
        z = z + token_bonds_type(feats["type_bonds"])
    z = z + contact_conditioning(feats)
    return z, relpos


class TrunkModel(Protocol):
    s_init: Linear
    z_init_1: Linear
    z_init_2: Linear
    rel_pos: RelativePositionEncoder
    token_bonds: Linear
    token_bonds_type: Embedding
    contact_conditioning: ContactConditioning
    s_norm: LayerNorm
    z_norm: LayerNorm
    s_recycle: Linear
    z_recycle: Linear
    template_module: TemplateV2Module | None
    msa_module: MSAModule
    pairformer_module: PairformerModule


def _pair_init_slab(
    model: TrunkModel,
    z1: Array,
    z2: Array,
    feats: Feats,
    i0: Array | int,
    size: int,
    *,
    out_dtype: Any = None,
) -> Array:
    z1_sl = jax.lax.dynamic_slice_in_dim(z1, i0, size, axis=0)
    z_sl = z1_sl[:, None] + z2[None, :]
    z_sl = z_sl + model.rel_pos.row_slice(feats, i0, size)
    tb_sl = jax.lax.dynamic_slice_in_dim(feats["token_bonds"], i0, size, axis=0)
    z_sl = z_sl + model.token_bonds(tb_sl.astype(jnp.float32))
    if model.token_bonds_type is not None:
        ty_sl = jax.lax.dynamic_slice_in_dim(feats["type_bonds"], i0, size, axis=0)
        z_sl = z_sl + model.token_bonds_type(ty_sl)
    z_sl = z_sl + model.contact_conditioning.row_slice(feats, i0, size)
    return z_sl.astype(out_dtype) if out_dtype is not None else z_sl


def trunk_inputs(
    model: TrunkModel,
    s_inputs: Float[Array, "n c_s"],
    feats: Feats,
    *,
    return_relpos: bool = True,
    row_chunk: int | None = None,
) -> EmbeddedInputs:
    s_init = model.s_init(s_inputs)
    z1 = model.z_init_1(s_inputs)
    z2 = model.z_init_2(s_inputs)
    msa_num_mask = None
    if "msa_mask" in feats:
        msa_mask = feats["msa_mask"].astype(jnp.float32)
        msa_num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask, msa_mask), 1)
    if return_relpos:
        z_init = z1[:, None] + z2[None, :]
        z_init, relpos = add_pair_inputs(
            z_init,
            feats,
            rel_pos=model.rel_pos,
            token_bonds=model.token_bonds,
            token_bonds_type=model.token_bonds_type,
            contact_conditioning=model.contact_conditioning,
        )
        return EmbeddedInputs(
            s_inputs=s_inputs,
            s_init=s_init,
            z_init=z_init,
            relpos=relpos,
            msa_num_mask=msa_num_mask,
        )

    n, c_z = int(z1.shape[0]), int(z1.shape[-1])
    out_dtype = jnp.bfloat16 if bf16_pair_carry(n) else None

    def slab(i0: Array | int, size: int) -> Array:
        return _pair_init_slab(model, z1, z2, feats, i0, size, out_dtype=out_dtype)

    if row_chunk is None:
        per_row = n * (3 * c_z) * 4
        raw = max(1, (64 << 20) // max(1, per_row))
        row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
    if n <= row_chunk:
        z_init = slab(0, n)
    else:
        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
        body = jax.checkpoint(lambda i0: slab(i0, row_chunk), prevent_cse=False)
        z_init = jax.lax.map(body, starts).reshape(full, n, c_z)
        if full != n:
            z_init = jnp.concatenate((z_init, slab(full, n - full)), axis=0)
    return EmbeddedInputs(
        s_inputs=s_inputs,
        s_init=s_init,
        z_init=z_init,
        relpos=None,
        msa_num_mask=msa_num_mask,
    )


def _recycle_pair(
    z_init: Array | None,
    z: Array,
    z_norm: LayerNorm,
    z_recycle: Linear,
    *,
    z_dtype: Any,
    z_init_slab: Callable[[Array | int, int], Array] | None = None,
    row_chunk: int | None = None,
) -> Array:
    """Compute ``z_init + z_recycle(z_norm(z)).astype(z_dtype)`` row-chunked (in-place over bf16/recomputed z)."""
    if z_init is None and z_init_slab is None:
        raise ValueError("either z_init or z_init_slab must be provided")
    n, _, c_z = z.shape

    def slab(z_src: Array, i0: Array | int, size: int) -> Array:
        if z_init_slab is not None:
            zi = z_init_slab(i0, size)
        else:
            assert z_init is not None
            zi = jax.lax.dynamic_slice_in_dim(z_init, i0, size, axis=0)
        zs = jax.lax.dynamic_slice_in_dim(z_src, i0, size, axis=0)
        return (zi + z_recycle(z_norm(zs)).astype(z_dtype)).astype(z_dtype)

    if row_chunk is None:
        if (
            z_init_slab is None
            and not bf16_pair_carry(n)
            and n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE)
        ):
            assert z_init is not None
            return z_init + z_recycle(z_norm(z)).astype(z_dtype)
        if z_init_slab is not None:
            per_row = n * (3 * c_z) * 4
            raw = max(1, (64 << 20) // max(1, per_row))
        else:
            per_row = n * c_z * max(z.dtype.itemsize, 2)
            raw = max(1, (512 << 20) // max(1, per_row))
        row_chunk = min(n, 256, 1 << (raw.bit_length() - 1))
    if n <= row_chunk:
        return slab(z, 0, n)
    full = (n // row_chunk) * row_chunk
    starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)
    if z.dtype == jnp.bfloat16 or z_init_slab is not None:
        z_work = z if z.dtype == z_dtype else z.astype(z_dtype)

        def step(z_c: Array, i0: Array) -> tuple[Array, None]:
            return jax.lax.dynamic_update_slice_in_dim(z_c, slab(z_c, i0, row_chunk), i0, axis=0), None

        out, _ = jax.lax.scan(jax.checkpoint(step, prevent_cse=False), z_work, starts)
        if full != n:
            out = jax.lax.dynamic_update_slice_in_dim(out, slab(out, full, n - full), full, axis=0)
        return out
    body = jax.checkpoint(lambda i0: slab(z, i0, row_chunk), prevent_cse=False)
    out = jax.lax.map(body, starts).reshape(full, n, c_z)
    if full != n:
        out = jnp.concatenate((out, slab(z, full, n - full)), axis=0)
    return out


def trunk_forward(
    model: TrunkModel,
    s_inputs: Float[Array, "n c_s"],
    s_init: Float[Array, "n c_s"],
    z_init: Float[Array, "n n c_z"] | None,
    feats: Feats,
    *,
    recycling_steps: int,
    templates: bool = True,
    kernel: TriangleKernelSpec = "auto",
    remat: bool = False,
    stop_recycling_gradient: bool = False,
    initial_state: RecyclingState | None = None,
    padded: bool = True,
    msa_num_mask: Float[Array, "n n"] | None = None,
) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_z"]]:
    """Runs recycling_steps + 1 passes. The returned single and pair states can seed a subsequent call."""
    mask = feats["token_pad_mask"].astype(jnp.float32)
    pair_mask = mask[:, None] * mask[None, :] if padded else None
    if msa_num_mask is None:
        msa_mask = feats["msa_mask"].astype(jnp.float32)
        msa_num_mask = jnp.maximum(jnp.einsum("si,sj->ij", msa_mask, msa_mask), 1)
    template_module = model.template_module if templates else None
    n_tok = int(s_inputs.shape[0])
    z_dtype = jnp.bfloat16 if bf16_pair_carry(n_tok) else jnp.float32
    z_init_slab: Callable[[Array | int, int], Array] | None = None
    if z_init is None:
        c_z = int(model.z_init_1.out_features)
        z1 = model.z_init_1(s_inputs)
        z2 = model.z_init_2(s_inputs)
        z_init_slab = lambda i0, size: _pair_init_slab(model, z1, z2, feats, i0, size, out_dtype=z_dtype)  # noqa: E731
        z_like: Any = jax.ShapeDtypeStruct((n_tok, n_tok, c_z), z_dtype)
    else:
        if z_init.dtype != z_dtype:
            z_init = z_init.astype(z_dtype)
        z_like = z_init
    carry = initial_carry(initial_state, s_init, z_like, dtype=jnp.float32, z_dtype=z_dtype)
    prepared_msa = (
        model.msa_module.prepare_pair(carry[1], kernel) if getattr(model.msa_module, "layers", None) else None
    )
    prepared_pf = (
        model.pairformer_module.prepare_pair(carry[1], kernel)
        if getattr(model.pairformer_module, "layers", None)
        else None
    )
    # Hoist loop-invariant MSA embedding out of recycles when its buffer is compact (< ~128 MB).
    m_shape = feats["msa_mask"].shape
    embed_msa = getattr(model.msa_module, "embed", None)
    m_init = (
        embed_msa(s_inputs, feats)
        if (embed_msa is not None and not remat and recycling_steps > 0 and m_shape[0] * m_shape[1] <= 1_000_000)
        else None
    )

    def one_pass(carry: tuple[Array, Array], _: None) -> tuple[Array, Array]:
        s, z = carry
        s = s_init + model.s_recycle(model.s_norm(s))
        z = _recycle_pair(z_init, z, model.z_norm, model.z_recycle, z_dtype=z_dtype, z_init_slab=z_init_slab)
        if template_module is not None:
            z = z + template_module(z, feats, pair_mask, kernel=kernel, remat=remat).astype(z_dtype)
        z = z + model.msa_module(
            z,
            s_inputs,
            feats,
            kernel=kernel,
            padded=padded,
            num_mask=msa_num_mask,
            remat=remat,
            m_init=m_init,
            prepared_stack=prepared_msa,
        ).astype(z_dtype)
        return model.pairformer_module(s, z, mask, pair_mask, kernel=kernel, remat=remat, prepared_stack=prepared_pf)

    return recycle(one_pass, carry, recycling_steps + 1, stop_gradient=stop_recycling_gradient)
