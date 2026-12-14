import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from mufold.nn.alphafold3.pairformer import PairformerBlock, _plan_pair_block, _prepare_pair_block
from mufold.nn.alphafold3.transition import INTERMEDIATE_BUDGET, Transition
from mufold.nn.attention import project_pair_bias
from mufold.nn.chunk import map_rows, row_chunk_size
from mufold.nn.kernels import TriangleKernel, cuda_infer, cuda_rt_available
from mufold.nn.linear import Linear
from mufold.nn.msa import resolve_opm_kernel, try_opm_proj_add
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype
from mufold.nn.scan import stack_blocks

__all__ = [
    "MSABlock",
    "MSAModule",
    "MSAPairWeightedAveraging",
    "MSAStack",
    "OuterProductMean",
    "opm_mask_norm",
]


def opm_mask_norm(mask: Array) -> Array:
    """FP32 per-token-pair sequence count `[..., n, n, 1]` for `OuterProductMean`."""
    m32 = mask.astype(jnp.float32)
    return jnp.einsum("...si,...sj->...ij", m32, m32, preferred_element_type=jnp.float32)[..., None]


# Widths of the per-sequence MSA features concatenated on input, in order.
MSA_FEATURE_WIDTHS = {"msa": 32, "has_deletion": 1, "deletion_value": 1}


# Sequence-chunk budget for OuterProductMean's [s_chunk, n_tok, c] projections.
# Keeps peak ab workspace around ~1-1.5 GiB while keeping linear_out projection count small.
_OPM_SEQ_BUDGET: int = 2 << 30


def _map_seq_chunks(
    fn: Callable[..., Array],
    m: Array,
    extra: tuple[Array, ...],
    chunk: int,
    *,
    active_seqs: Array | None = None,
) -> Array:
    """Apply `fn(m_c, *extra_c)` over chunks along axis -3 (`n_seq`)."""
    n_seq = m.shape[-3]
    if n_seq <= chunk:
        return fn(m, *extra)
    move = m.ndim > 3
    m0 = jnp.moveaxis(m, -3, 0) if move else m
    e0 = tuple(jnp.moveaxis(x, -2 if x.ndim == m.ndim - 1 else -3, 0) if move else x for x in extra)
    full = (n_seq // chunk) * chunk
    slabs = (m0[:full].reshape(-1, chunk, *m0.shape[1:]), *(x[:full].reshape(-1, chunk, *x.shape[1:]) for x in e0))
    if move:
        body = jax.checkpoint(
            lambda xs: jnp.moveaxis(
                fn(
                    jnp.moveaxis(xs[0], 0, -3),
                    *(jnp.moveaxis(x, 0, -2 if x.ndim == m.ndim - 1 else -3) for x in xs[1:]),
                ),
                -3,
                0,
            ),
            prevent_cse=False,
        )
    else:
        body = jax.checkpoint(lambda xs: fn(*xs), prevent_cse=False)
    if active_seqs is not None:
        out_dtype = jax.eval_shape(body, jax.tree.map(lambda a: a[0], slabs)).dtype
        starts = jnp.arange(full // chunk, dtype=jnp.int32) * chunk

        def cond_body(item: tuple[Array, tuple[Array, ...]]) -> Array:
            start, xs = item
            return jax.lax.cond(start < active_seqs, body, lambda x: x[0].astype(out_dtype), xs)

        out = jax.lax.map(cond_body, (starts, slabs))
        out = out.reshape(full, *out.shape[2:])
        if full != n_seq:
            tail_xs = (m0[full:], *(x[full:] for x in e0))
            tail = jax.lax.cond(full < active_seqs, body, lambda x: x[0].astype(out_dtype), tail_xs)
            out = jnp.concatenate((out, tail), axis=0)
    else:
        out = jax.lax.map(body, slabs)
        out = out.reshape(full, *out.shape[2:])
        if full != n_seq:
            tail = body((m0[full:], *(x[full:] for x in e0)))
            out = jnp.concatenate((out, tail), axis=0)
    return jnp.moveaxis(out, 0, -3) if move else out


class OuterProductMean(eqx.Module):
    layer_norm: LayerNorm
    linear_1: Linear
    linear_2: Linear
    linear_out: Linear
    eps: float = eqx.field(static=True)

    def __init__(self, c_m: int, c_z: int, c_hidden: int, *, key: PRNGKeyArray, eps: float = 1e-3) -> None:
        keys = jax.random.split(key, 3)
        self.layer_norm = LayerNorm(c_m)
        self.linear_1 = Linear(c_m, c_hidden, key=keys[0], use_bias=False)
        self.linear_2 = Linear(c_m, c_hidden, key=keys[1], use_bias=False)
        self.linear_out = Linear(c_hidden**2, c_z, key=keys[2], initializer="zeros")
        self.eps = eps

    def __call__(
        self,
        m: Float[Array, "... n_seq n_token c_m"],
        mask: Float[Array, "... n_seq n_token"] | None = None,
        *,
        chunk_size: int | None = None,
        active_seqs: Array | None = None,
        norm: Float[Array, "... n_token n_token 1"] | None = None,
        add_to: Float[Array, "... n_token n_token c_z"] | None = None,
    ) -> Float[Array, "... n_token n_token c_z"]:
        if mask is None:
            mask = jnp.ones(m.shape[:-1], m.dtype)
        lead = m.shape[:-3]
        n_seq, n_tok, c_m = m.shape[-3:]
        c_hidden = self.linear_1.out_features

        # Normalize by how many sequences actually cover each token pair (FP32 so deep MSAs keep exact counts).
        if norm is None:
            norm = opm_mask_norm(mask)

        def proj_out_linear(x: Array) -> Array:
            lin = self.linear_out
            if lin.precision is None:
                xc, wc = cast(x, lin.weight)
                return xc @ wc.T
            return (x.astype(lin.precision) @ lin.weight.astype(lin.precision).T).astype(x.dtype)

        def outer_for_ab(a_s: Array, b_s: Array, *, include_bias: bool, target: Array | None = None) -> Array:
            if (
                fused := try_opm_proj_add(
                    a_s,
                    b_s,
                    lambda: (norm + jnp.float32(self.eps))[..., 0],
                    self.linear_out,
                    bias_div_num=True,
                    include_bias=include_bias,
                    add_to=target,
                    allowed=(not lead and chunk_size in (None, 0)),
                )
            ) is not None:
                return fused
            opm_fn = resolve_opm_kernel(a_s, b_s, self.linear_out, allowed=not lead)

            def outer_slab(a_i: Array, norm_i: Array) -> Array:
                denom_i = norm_i + jnp.float32(self.eps)
                if opm_fn is not None:
                    flat = opm_fn(a_i, b_s, denom_i[..., 0])
                    out = proj_out_linear(flat)
                else:
                    outer_i = jnp.einsum("...sic,...sje->...ijce", a_i, b_s, preferred_element_type=jnp.float32)
                    flat = outer_i.reshape(*outer_i.shape[:-2], -1)
                    out = proj_out_linear(flat / denom_i)
                if include_bias and self.linear_out.bias is not None:
                    out = out + (self.linear_out.bias.astype(jnp.float32) / denom_i).astype(out.dtype)
                return out

            elem_bytes = 2 if opm_fn is not None else a_s.dtype.itemsize
            i_chunk = row_chunk_size(
                n_tok,
                math.prod(lead) * n_tok * c_hidden * c_hidden * elem_bytes,
                budget=INTERMEDIATE_BUDGET,
                max_chunk=None,
                chunk_size=chunk_size,
            )
            out = map_rows(
                n_tok,
                lambda i0, size: outer_slab(
                    jax.lax.dynamic_slice_in_dim(a_s, i0, size, axis=-2),
                    jax.lax.dynamic_slice_in_dim(norm, i0, size, axis=-3),
                ),
                chunk_size=i_chunk,
                axis=-3,
            )
            return out if target is None else target + out.astype(target.dtype)

        ab_dtype = (
            m.dtype
            if self.linear_1.precision is not None
            else (compute_dtype() or jnp.result_type(m.dtype, self.linear_1.weight.dtype))
        )

        def slab_for_seq(m_s: Array, mask_s: Array, *, include_bias: bool, target: Array | None = None) -> Array:
            ln = self.layer_norm(m_s)
            if self.linear_1.precision is None and self.linear_2.precision is None and ln.dtype != ab_dtype:
                ln = ln.astype(ab_dtype)
            gate = mask_s[..., None].astype(ab_dtype)
            return outer_for_ab(
                self.linear_1(ln) * gate, self.linear_2(ln) * gate, include_bias=include_bias, target=target
            )

        per_seq = math.prod(lead) * n_tok * (c_m + 2 * c_hidden) * m.dtype.itemsize
        s_chunk = row_chunk_size(n_seq, per_seq, budget=_OPM_SEQ_BUDGET, max_chunk=None, chunk_size=chunk_size)
        if active_seqs is not None and chunk_size is None and n_seq >= 2048:
            # Cap chunk size to ~1/16 of n_seq (min 256) so inactive prefix-packed tails can be skipped.
            s_chunk = min(s_chunk, max(256, 1 << ((n_seq // 16).bit_length() - 1)))
        if n_seq <= s_chunk:
            return slab_for_seq(m, mask, include_bias=True, target=add_to)

        move = m.ndim > 3
        m0 = jnp.moveaxis(m, -3, 0) if move else m
        mask0 = jnp.moveaxis(mask, -2, 0) if move else mask
        full_s = (n_seq // s_chunk) * s_chunk
        m_slabs = m0[:full_s].reshape(-1, s_chunk, *m0.shape[1:])
        mask_slabs = mask0[:full_s].reshape(-1, s_chunk, *mask0.shape[1:])
        chunk_fn = jax.checkpoint(
            (lambda ms, mks: slab_for_seq(jnp.moveaxis(ms, 0, -3), jnp.moveaxis(mks, 0, -2), include_bias=False))
            if move
            else (lambda ms, mks: slab_for_seq(ms, mks, include_bias=False)),
            prevent_cse=False,
        )
        out_dtype = (
            m.dtype
            if self.linear_out.precision is not None
            else (compute_dtype() or jnp.result_type(m.dtype, self.linear_out.weight.dtype))
        )

        z_acc = jnp.zeros((*lead, n_tok, n_tok, self.linear_out.out_features), jnp.float32)
        if active_seqs is not None:
            starts = jnp.arange(m_slabs.shape[0], dtype=jnp.int32) * s_chunk

            def accum_active(acc: Array, xs: tuple[Array, Array, Array]) -> tuple[Array, None]:
                start, ms, mks = xs
                return jax.lax.cond(
                    start < active_seqs,
                    lambda a: a + chunk_fn(ms, mks).astype(jnp.float32),
                    lambda a: a,
                    acc,
                ), None

            z_acc, _ = jax.lax.scan(accum_active, z_acc, (starts, m_slabs, mask_slabs))
            if full_s != n_seq:
                z_acc = jax.lax.cond(
                    full_s < active_seqs,
                    lambda a: a + chunk_fn(m0[full_s:], mask0[full_s:]).astype(jnp.float32),
                    lambda a: a,
                    z_acc,
                )
        else:

            def accum(acc: Array, xs: tuple[Array, Array]) -> tuple[Array, None]:
                return acc + chunk_fn(*xs).astype(jnp.float32), None

            z_acc, _ = jax.lax.scan(accum, z_acc, (m_slabs, mask_slabs))
            if full_s != n_seq:
                z_acc = z_acc + chunk_fn(m0[full_s:], mask0[full_s:]).astype(jnp.float32)
        if self.linear_out.bias is not None:
            z_acc = z_acc + self.linear_out.bias.astype(jnp.float32) / (norm + jnp.float32(self.eps))
        out = z_acc.astype(out_dtype)
        return out if add_to is None else add_to + out.astype(add_to.dtype)


class MSAPairWeightedAveraging(eqx.Module):
    layernorm_m: LayerNorm
    linear_no_bias_mv: Linear
    layernorm_z: LayerNorm
    linear_no_bias_z: Linear
    linear_no_bias_mg: Linear
    linear_no_bias_out: Linear
    c: int = eqx.field(static=True)
    n_heads: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        c_m: int = 64,
        c: int = 32,
        c_z: int = 128,
        n_heads: int = 8,
    ) -> None:
        keys = jax.random.split(key, 4)
        inner = c * n_heads
        self.layernorm_m = LayerNorm(c_m)
        self.linear_no_bias_mv = Linear(c_m, inner, key=keys[0], use_bias=False)
        self.layernorm_z = LayerNorm(c_z)
        self.linear_no_bias_z = Linear(c_z, n_heads, key=keys[1], use_bias=False)
        self.linear_no_bias_mg = Linear(c_m, inner, key=keys[2], use_bias=False, initializer="zeros")
        self.linear_no_bias_out = Linear(inner, c_m, key=keys[3], use_bias=False, initializer="zeros")
        self.c = c
        self.n_heads = n_heads

    def pair_weights(
        self,
        z: Float[Array, "... n_token n_token c_z"],
        token_mask: Bool[Array, " n_token"] | None = None,
    ) -> tuple[Array, str]:
        """Compute softmaxed pair weights once for reuse across sequence chunks."""
        b = project_pair_bias(z, self.layernorm_z, self.linear_no_bias_z, heads_first=True)
        if token_mask is not None:
            b = jnp.where(token_mask, b, -1e9)
        return jax.nn.softmax(b, axis=-1), "...hij,...mjhc->...mihc"

    def apply_with_weights(self, m_c: Array, w: Array, eqn: str) -> Array:
        heads = (self.n_heads, self.c)
        m_c = self.layernorm_m(m_c)
        if (
            self.linear_no_bias_mv.bias is None
            and self.linear_no_bias_mg.bias is None
            and self.linear_no_bias_mv.precision is None
            and self.linear_no_bias_mg.precision is None
        ):
            w_vg = jnp.concatenate([self.linear_no_bias_mv.weight, self.linear_no_bias_mg.weight], axis=0)
            m_cast, w_cast = cast(m_c, w_vg)
            v_flat, g_flat = jnp.split(m_cast @ w_cast.T, 2, axis=-1)
            v = v_flat.reshape(*m_c.shape[:-1], *heads)
            g = jax.nn.sigmoid(g_flat).reshape(*m_c.shape[:-1], *heads)
        else:
            v = self.linear_no_bias_mv(m_c).reshape(*m_c.shape[:-1], *heads)
            g = jax.nn.sigmoid(self.linear_no_bias_mg(m_c)).reshape(*m_c.shape[:-1], *heads)
        wv = jnp.einsum(eqn, w, v)
        o = (g * wv).reshape(*m_c.shape[:-1], self.n_heads * self.c)
        return self.linear_no_bias_out(o)

    def __call__(
        self,
        m: Float[Array, "... n_seq n_token c_m"],
        z: Float[Array, "... n_token n_token c_z"],
        token_mask: Bool[Array, " n_token"] | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Float[Array, "... n_seq n_token c_m"]:
        """`token_mask`, when given, keeps masked-out (padding) tokens out of every average."""
        w, eqn = self.pair_weights(z, token_mask)
        lead = m.shape[:-3]
        n_seq, n_tok, c_m = m.shape[-3:]
        inner = self.n_heads * self.c
        v_dtype = (
            m.dtype
            if self.linear_no_bias_mv.precision is not None
            else (compute_dtype() or jnp.result_type(m.dtype, self.linear_no_bias_mv.weight.dtype))
        )
        per_seq = math.prod(lead) * n_tok * (3 * inner * jnp.dtype(v_dtype).itemsize + c_m * m.dtype.itemsize)
        s_chunk = row_chunk_size(n_seq, per_seq, budget=INTERMEDIATE_BUDGET, max_chunk=None, chunk_size=chunk_size)
        return _map_seq_chunks(lambda m_c: self.apply_with_weights(m_c, w, eqn), m, (), s_chunk)


class MSAStack(eqx.Module):
    msa_pair_weighted_averaging: MSAPairWeightedAveraging
    transition_m: Transition

    def __init__(self, *, key: PRNGKeyArray, c_m: int = 64, c_z: int = 128, c: int = 8) -> None:
        key_avg, key_transition = jax.random.split(key)
        self.msa_pair_weighted_averaging = MSAPairWeightedAveraging(key=key_avg, c_m=c_m, c=c, c_z=c_z)
        self.transition_m = Transition(c_m, 4, key=key_transition)

    def __call__(
        self,
        m: Float[Array, "... n_seq n_token c_m"],
        z: Float[Array, "... n_token n_token c_z"],
        token_mask: Bool[Array, " n_token"] | None = None,
        *,
        chunk_size: int | None = None,
        active_seqs: Array | None = None,
        kernel: TriangleKernel = "xla",
    ) -> Float[Array, "... n_seq n_token c_m"]:
        # Walk the sequence axis in chunks across both ops together so neither
        # residual copy nor the expanded intermediates are materialized for all rows.
        pwa = self.msa_pair_weighted_averaging
        w, eqn = pwa.pair_weights(z, token_mask)

        def update_chunk(m_c: Array) -> Array:
            pwa_out = pwa.apply_with_weights(m_c, w, eqn)
            return self.transition_m(m_c, kernel=kernel, residual=True, update=pwa_out, chunk_size=0)

        lead = m.shape[:-3]
        n_seq, n_tok, c_m = m.shape[-3:]
        inner = pwa.n_heads * pwa.c
        hidden = self.transition_m.linear_no_bias_a.out_features
        v_dtype = compute_dtype() or jnp.result_type(m.dtype, pwa.linear_no_bias_mv.weight.dtype)
        per_seq = (
            math.prod(lead)
            * n_tok
            * (max(3 * inner, 2 * hidden) * jnp.dtype(v_dtype).itemsize + 2 * c_m * m.dtype.itemsize)
        )
        budget = (512 << 20) if cuda_rt_available() else INTERMEDIATE_BUDGET
        s_chunk = row_chunk_size(n_seq, per_seq, budget=budget, max_chunk=None, chunk_size=chunk_size)
        return _map_seq_chunks(update_chunk, m, (), s_chunk, active_seqs=active_seqs)


class MSABlock(eqx.Module):
    """One MSA block: update the MSA, fold it into the pair, then a pair stack."""

    msa_stack: MSAStack | None
    outer_product_mean_msa: OuterProductMean
    pair_stack: PairformerBlock
    is_last_block: bool = eqx.field(static=True)
    opm_first: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        c_m: int = 64,
        c_z: int = 128,
        c_hidden: int = 32,
        is_last_block: bool = False,
        hidden_scale_up: bool = False,
        opm_first: bool = False,
    ) -> None:
        keys = jax.random.split(key, 3)
        has_msa_stack = not (opm_first and is_last_block)
        self.msa_stack = MSAStack(key=keys[0], c_m=c_m, c_z=c_z) if has_msa_stack else None
        self.outer_product_mean_msa = OuterProductMean(c_m=c_m, c_z=c_z, c_hidden=c_hidden, key=keys[1])
        # A pair-only pairformer block: no single representation here.
        self.pair_stack = PairformerBlock(key=keys[2], c_z=c_z, c_s=0, hidden_scale_up=hidden_scale_up)
        self.is_last_block = is_last_block
        self.opm_first = opm_first

    def __call__(
        self,
        m: Float[Array, "... n_seq n_token c_m"],
        z: Float[Array, "... n_token n_token c_z"],
        pair_mask: Float[Array, "... n_token n_token"] | None = None,
        *,
        msa_mask: Float[Array, "... n_seq n_token"] | None = None,
        token_mask: Bool[Array, " n_token"] | None = None,
        active_seqs: Array | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
        opm_norm: Array | None = None,
    ) -> tuple[Float[Array, "... n_seq n_token c_m"] | None, Float[Array, "... n_token n_token c_z"]]:
        """`msa_mask` selects the rows (and tokens) the outer product mean averages over; `token_mask` keeps padding
        tokens out of the pair-weighted averages.
        """
        if self.opm_first:
            z = self.outer_product_mean_msa(m, msa_mask, active_seqs=active_seqs, norm=opm_norm, add_to=z)
            if self.msa_stack is not None:
                m = self.msa_stack(m, z, token_mask, active_seqs=active_seqs, kernel=trimul_kernel)
        else:
            assert self.msa_stack is not None
            m = self.msa_stack(m, z, token_mask, active_seqs=active_seqs, kernel=trimul_kernel)
            z = self.outer_product_mean_msa(m, msa_mask, active_seqs=active_seqs, norm=opm_norm, add_to=z)
        _, z = self.pair_stack(
            None,
            z,
            pair_mask,
            trimul_kernel=trimul_kernel,
            triattn_kernel=triattn_kernel,
            pair_plan=pair_plan,
            prepared_pair=prepared_pair,
        )
        return (None if self.is_last_block else m), z


class MSAModule(eqx.Module):
    linear_no_bias_m: Linear
    linear_no_bias_s: Linear
    blocks: list[MSABlock]

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        n_blocks: int = 4,
        c_m: int = 64,
        c_z: int = 128,
        c_s_inputs: int = 449,
        hidden_scale_up: bool = False,
        opm_first: bool = False,
    ) -> None:
        key_m, key_s, key_blocks = jax.random.split(key, 3)
        self.linear_no_bias_m = Linear(sum(MSA_FEATURE_WIDTHS.values()), c_m, key=key_m, use_bias=False)
        self.linear_no_bias_s = Linear(c_s_inputs, c_m, key=key_s, use_bias=False)
        self.blocks = [
            MSABlock(
                key=block_key,
                c_m=c_m,
                c_z=c_z,
                is_last_block=(i + 1 == n_blocks),
                hidden_scale_up=hidden_scale_up,
                opm_first=opm_first,
            )
            for i, block_key in enumerate(jax.random.split(key_blocks, n_blocks))
        ]

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    def embed_msa(
        self,
        msa: Array,
        has_deletion: Float[Array, "... n_seq n_token 1"],
        deletion_value: Float[Array, "... n_seq n_token 1"],
        s_inputs: Float[Array, "... n_token c_s_inputs"],
        *,
        active_seqs: Array | None = None,
    ) -> Float[Array, "... n_seq n_token c_m"]:
        if jnp.issubdtype(msa.dtype, jnp.integer):
            lin = self.linear_no_bias_m
            w = lin.weight.T  # [34, c_m]
            dtype = lin.precision or compute_dtype() or jnp.result_type(s_inputs.dtype, w.dtype)
            table = w.astype(dtype).astype(jnp.float32)
            s_proj = self.linear_no_bias_s(s_inputs)
            m_dtype = s_inputs.dtype if lin.precision is not None else dtype

            def _embed_rows(msa_c: Array, hd_c: Array, dv_c: Array) -> Array:
                m = table[:32][msa_c]
                m = m + hd_c.astype(dtype).astype(jnp.float32) * table[32]
                m = m + dv_c.astype(dtype).astype(jnp.float32) * table[33]
                return m.astype(m_dtype) + s_proj

            if active_seqs is not None and msa.ndim == 2 and msa.shape[0] >= 2048:
                n_seq, n_tok = msa.shape
                c_m = w.shape[1]
                s_chunk = max(256, 1 << ((n_seq // 16).bit_length() - 1))
                out_dtype = jnp.result_type(m_dtype, s_proj.dtype)
                full = (n_seq // s_chunk) * s_chunk
                starts = jnp.arange(full // s_chunk, dtype=jnp.int32) * s_chunk
                slabs = (
                    msa[:full].reshape(-1, s_chunk, n_tok),
                    has_deletion[:full].reshape(-1, s_chunk, n_tok, 1),
                    deletion_value[:full].reshape(-1, s_chunk, n_tok, 1),
                )

                def _chunk(item: tuple[Array, tuple[Array, Array, Array]]) -> Array:
                    start, (ms, hd, dv) = item
                    return jax.lax.cond(
                        start < active_seqs,
                        lambda xs: _embed_rows(*xs),
                        lambda xs: jnp.zeros((xs[0].shape[0], n_tok, c_m), out_dtype),
                        (ms, hd, dv),
                    )

                out = jax.lax.map(_chunk, (starts, slabs)).reshape(full, n_tok, c_m)
                if full != n_seq:
                    tail = jax.lax.cond(
                        full < active_seqs,
                        lambda xs: _embed_rows(*xs),
                        lambda xs: jnp.zeros((xs[0].shape[0], n_tok, c_m), out_dtype),
                        (msa[full:], has_deletion[full:], deletion_value[full:]),
                    )
                    out = jnp.concatenate((out, tail), axis=0)
                return out
            return _embed_rows(msa, has_deletion, deletion_value)
        features = jnp.concatenate([msa, has_deletion, deletion_value], axis=-1)
        return self.linear_no_bias_m(features) + self.linear_no_bias_s(s_inputs)

    def prepare_pair(
        self,
        z: Float[Array, "... n_token n_token c_z"],
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
    ) -> tuple[Any, Any]:
        """Pre-stack and optionally prepare MSA pair-stack weights once outside a recycle loop."""
        if not self.blocks:
            return None, None
        *scanned, last = self.blocks
        infer = cuda_infer(trimul_kernel)
        plan = None
        scanned_prep = None
        if scanned:
            stacked, static = stack_blocks(scanned, "MSA module")
            stacked = eqx.tree_at(lambda b: b.pair_stack, stacked, stacked.pair_stack.with_stacked_weights())
            sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static).pair_stack
            plan = _plan_pair_block(sample, z, trimul_kernel, triattn_kernel)
            prepared = None
            if plan is not None:
                assert infer is not None
                prepared = _prepare_pair_block(stacked.pair_stack, plan, infer)
            scanned_prep = (stacked, static, plan, prepared)
        last_pair = last.pair_stack.with_stacked_weights()
        if plan is None:
            plan = _plan_pair_block(last_pair, z, trimul_kernel, triattn_kernel)
        q_last = None
        if plan is not None:
            assert infer is not None
            q_last = _prepare_pair_block(last_pair, plan, infer)
        last_stacked = eqx.tree_at(lambda b: b.pair_stack, last, last_pair)
        return scanned_prep, (last_stacked, plan, q_last)

    def __call__(
        self,
        m: Float[Array, "... n_seq n_token c_m"],
        z: Float[Array, "... n_token n_token c_z"],
        pair_mask: Float[Array, "... n_token n_token"] | None = None,
        *,
        msa_mask: Float[Array, "... n_seq n_token"] | None = None,
        token_mask: Bool[Array, " n_token"] | None = None,
        active_seqs: Array | None = None,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        remat: bool = False,
        prepared_pair: tuple[Any, Any] | None = None,
        opm_norm: Array | None = None,
    ) -> Float[Array, "... n_token n_token c_z"]:
        """Returns the updated pair representation; the MSA itself is discarded."""
        if not self.blocks:
            return z
        *scanned, _last = self.blocks
        # Only the final block may drop the MSA; anything earlier doing so
        # means `is_last_block` was set on the wrong block.
        if any(block.is_last_block for block in scanned):
            raise ValueError("an MSA block before the last drops the MSA")

        if opm_norm is None:
            opm_norm = (
                opm_mask_norm(msa_mask)
                if msa_mask is not None
                else jnp.full((*m.shape[:-3], m.shape[-2], m.shape[-2], 1), m.shape[-3], jnp.float32)
            )

        def step(
            block: MSABlock, m: Array, z: Array, pair_plan: Any = None, prepared_pair: Any = None
        ) -> tuple[Array | None, Array]:
            return block(
                m,
                z,
                pair_mask,
                msa_mask=msa_mask,
                token_mask=token_mask,
                active_seqs=active_seqs,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                pair_plan=pair_plan,
                prepared_pair=prepared_pair,
                opm_norm=opm_norm,
            )

        if prepared_pair is None:
            scanned_prep, last_prep = self.prepare_pair(z, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel)
        else:
            scanned_prep, last_prep = prepared_pair

        if scanned_prep is not None:
            stacked, static, plan, prepared = scanned_prep

            def scan_step(carry: tuple[Array, Array], xs: tuple[MSABlock, Any]) -> tuple[tuple[Array, Array], None]:
                params, q_params = xs
                m, z = step(eqx.combine(params, static), *carry, pair_plan=plan, prepared_pair=q_params)
                assert m is not None
                return (m, z), None

            (m, z), _ = jax.lax.scan(jax.checkpoint(scan_step) if remat else scan_step, (m, z), (stacked, prepared))
        last_stacked, last_plan, q_last = last_prep
        _, z = (eqx.filter_checkpoint(step) if remat else step)(last_stacked, m, z, last_plan, q_last)
        return z
