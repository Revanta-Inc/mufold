from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.attention import project_pair_bias
from mufold.nn.chunk import map_rows, row_chunk_size, update_rows_inplace
from mufold.nn.kernels import TriangleKernel, cuda_dt_op, cuda_rt_available
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import cast, compute_dtype, dropout_residual

__all__ = [
    "MSA_INTERMEDIATE_BUDGET",
    "OuterProductMean",
    "PairWeightedAveraging",
    "msa_row_update",
    "prepare_pwa_cuda",
    "resolve_opm_kernel",
    "try_opm_proj_add",
]

# Target peak workspace per chunk along sequence or token axes in MSA ops.
MSA_INTERMEDIATE_BUDGET: int = 256 << 20
# Sequence-chunk budget for OuterProductMean's [s_chunk, n_tok, c] projections.
# Keeps peak ab workspace around ~1-1.5 GiB while keeping W_out projection count small.
_OPM_SEQ_BUDGET: int = 2 << 30


def resolve_opm_kernel(a: Array, b: Array, proj_out: Linear, *, allowed: bool = True) -> Any | None:
    """Return fused ``outer_product_mean`` CUDA kernel when ``a``/``b`` and ``proj_out`` qualify, else None."""
    if (
        allowed
        and a.shape[-1] == 32
        and a.dtype == jnp.bfloat16
        and b.dtype == jnp.bfloat16
        and proj_out.precision is None
    ):
        return cuda_dt_op("supports_outer_product_mean", "outer_product_mean")
    return None


def try_opm_proj_add(
    a: Array,
    b: Array,
    denom: Array | Callable[[], Array],
    proj_out: Linear,
    *,
    bias_div_num: bool,
    include_bias: bool = True,
    add_to: Array | None = None,
    scale: Array | None = None,
    transpose_ab: bool = False,
    allowed: bool = True,
) -> Array | None:
    """Run fused ``outer_product_mean_proj_add`` CUDA kernel when inputs qualify, else None."""
    if not (
        allowed
        and a.ndim == b.ndim == 3
        and a.shape[-1] == b.shape[-1] == 32
        and a.dtype == b.dtype == jnp.bfloat16
        and proj_out.precision is None
        and proj_out.weight.ndim == 2
        and proj_out.weight.shape[-1] == 1024
        and (add_to is None or add_to.dtype in (jnp.bfloat16, jnp.float32))
    ):
        return None
    if (fn := cuda_dt_op("supports_outer_product_mean_proj_add", "outer_product_mean_proj_add")) is None:
        return None
    if transpose_ab:
        a, b = jnp.swapaxes(a, 0, 1), jnp.swapaxes(b, 0, 1)
    d = (denom if isinstance(denom, jax.Array) else denom()).astype(jnp.float32)
    return fn(
        a,
        b,
        d,
        proj_out.weight,
        bias=proj_out.bias if include_bias else None,
        bias_div_num=bias_div_num,
        add_to=add_to,
        scale=None if scale is None else scale.astype(jnp.float32),
    )


def _pwa_op(head_dim: int) -> Any | None:
    if head_dim not in (8, 16, 32):
        return None
    return cuda_dt_op(
        "supports_msa_pair_weighted_averaging",
        "msa_pair_weighted_averaging",
        flag_kwargs={"head_dim": head_dim} if head_dim != 32 else None,
    )


def prepare_pwa_cuda(
    head_dim: int,
    dtype: Any,
    proj_v: Linear,
    proj_g: Linear,
    *,
    allowed: bool = True,
) -> tuple[Any, Array] | None:
    """Return ``(pwa_fn, w_vg_bf16)`` for fused zero-transpose ``msa_pair_weighted_averaging``, else None."""
    if (
        not allowed
        or dtype != jnp.bfloat16
        or proj_v.bias is not None
        or proj_g.bias is not None
        or proj_v.precision is not None
        or proj_g.precision is not None
        or (pwa_fn := _pwa_op(head_dim)) is None
    ):
        return None
    w_vg = jnp.concatenate([proj_v.weight, proj_g.weight], axis=0).astype(jnp.bfloat16)
    return pwa_fn, w_vg


class OuterProductMean(eqx.Module):
    """MSA -> pair: the masked mean over rows of ``a_i (x) b_j``, projected."""

    norm: LayerNorm
    proj_a: Linear
    proj_b: Linear
    proj_o: Linear

    def __init__(self, c_in: int, c_hidden: int, c_out: int, *, key: PRNGKeyArray) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.norm = LayerNorm(c_in)
        self.proj_a = linear(c_in, c_hidden, k1)
        self.proj_b = linear(c_in, c_hidden, k2)
        self.proj_o = linear(c_hidden * c_hidden, c_out, k3, bias=True, init="final")

    def _proj_o_linear(self, x: Array) -> Array:
        """Linear part of `proj_o` (without bias), so sequence chunks can sum before adding bias once."""
        if self.proj_o.precision is None:
            x_c, w_c = cast(x, self.proj_o.weight)
            return x_c @ w_c.T
        out = x.astype(self.proj_o.precision) @ self.proj_o.weight.astype(self.proj_o.precision).T
        return out.astype(x.dtype)

    def __call__(
        self,
        m: Float[Array, "s n c"],
        mask: Float[Array, "s n"],
        *,
        chunk_size: int | None = None,
        num_mask: Float[Array, "n n"] | None = None,
        add_to: Float[Array, "n n c_out"] | None = None,
    ) -> Float[Array, "n n c_out"]:
        mask = mask.astype(m.dtype)
        n_seq, n_tok, c_in = m.shape
        c = self.proj_a.out_features
        if num_mask is None:
            mask_f = mask.astype(jnp.float32)
            num_mask = jnp.maximum(jnp.einsum("si,sj->ij", mask_f, mask_f, preferred_element_type=jnp.float32), 1.0)
        else:
            num_mask = num_mask.astype(jnp.float32)

        def emit_rows(
            slab_fn: Callable[[Array, Array], Array], a_src: Array, i_chunk: int, target: Array | None
        ) -> Array:
            def run_slab(i0: Array | int, sz: int) -> Array:
                return slab_fn(
                    jax.lax.dynamic_slice_in_dim(a_src, i0, sz, axis=1),
                    jax.lax.dynamic_slice_in_dim(num_mask, i0, sz, axis=0),
                )

            if target is not None:
                return update_rows_inplace(
                    target, lambda z_sl, i0, sz: z_sl + run_slab(i0, sz).astype(target.dtype), chunk_size=i_chunk
                )
            return map_rows(n_tok, run_slab, chunk_size=i_chunk)

        if n_seq < c:
            ln = self.norm(m)
            a = self.proj_a(ln)
            b = self.proj_b(ln)
            g = mask[..., None].astype(a.dtype)
            a = a * g
            b = b * g
            # For shallow alignments, project first to avoid materializing a [tokens, tokens, channels, channels]
            # intermediate; accumulate in float32 before dividing so FP16 sums stay finite.
            a, b, w = cast(a, b, self.proj_o.weight.reshape(-1, c, c))  # w: [c_out, c, d]
            t = jnp.einsum("sjd,ocd->sjoc", b, w)
            assert self.proj_o.bias is not None
            bias = self.proj_o.bias.astype(t.dtype)

            def shallow_slab(a_i: Array, num_i: Array) -> Array:
                z_i = (
                    jnp.einsum("sic,sjoc->ijo", a_i, t, preferred_element_type=jnp.float32) / num_i[..., None]
                ).astype(t.dtype)
                return z_i + bias

            # Row-chunk along i so large N never materializes a full [n, n, c_out] fp32 intermediate.
            c_out = self.proj_o.out_features
            i_chunk = row_chunk_size(
                n_tok, n_tok * c_out * 4, budget=MSA_INTERMEDIATE_BUDGET, max_chunk=None, chunk_size=chunk_size
            )
            return emit_rows(shallow_slab, a, i_chunk, add_to)

        def outer_for_ab(a_s: Array, b_s: Array, *, with_bias: bool, target: Array | None = None) -> Array:
            if (
                fused := try_opm_proj_add(
                    a_s,
                    b_s,
                    num_mask,
                    self.proj_o,
                    bias_div_num=False,
                    include_bias=with_bias,
                    add_to=target,
                    allowed=chunk_size in (None, 0),
                )
            ) is not None:
                return fused
            proj = self.proj_o if with_bias else self._proj_o_linear
            opm_fn = resolve_opm_kernel(a_s, b_s, self.proj_o)

            def outer_slab(a_i: Array, num_i: Array) -> Array:
                if opm_fn is not None:
                    z_i = opm_fn(a_i, b_s, num_i)
                    return proj(z_i)
                # Accumulate bfloat16 products in float32 before division.
                z_i = jnp.einsum("sic,sjd->ijcd", a_i, b_s, preferred_element_type=jnp.float32)
                z_i = z_i.reshape(*z_i.shape[:2], -1) / num_i[..., None]
                return proj(z_i)

            elem_bytes = 2 if opm_fn is not None else 4
            i_chunk = row_chunk_size(
                n_tok, n_tok * c * c * elem_bytes, budget=MSA_INTERMEDIATE_BUDGET, max_chunk=None, chunk_size=chunk_size
            )
            # Walk left-token slabs without copying [s, n, c] into [n, s, c].
            return emit_rows(outer_slab, a_s, i_chunk, target)

        ab_dtype = (
            m.dtype
            if self.proj_a.precision is not None
            else (compute_dtype() or jnp.result_type(m.dtype, self.proj_a.weight.dtype))
        )

        def proj_seq(m_s: Array, mask_s: Array) -> tuple[Array, Array]:
            ln = self.norm(m_s)
            if self.proj_a.precision is None and self.proj_b.precision is None and ln.dtype != ab_dtype:
                ln = ln.astype(ab_dtype)
            a_s = self.proj_a(ln)
            b_s = self.proj_b(ln)
            g = mask_s[..., None].astype(a_s.dtype)
            return a_s * g, b_s * g

        def slab_for_seq(m_s: Array, mask_s: Array, *, with_bias: bool) -> Array:
            a_s, b_s = proj_seq(m_s, mask_s)
            return outer_for_ab(a_s, b_s, with_bias=with_bias)

        per_seq = n_tok * (c_in * m.dtype.itemsize + 2 * c * jnp.dtype(ab_dtype).itemsize)
        if add_to is not None:
            s_chunk = row_chunk_size(n_seq, per_seq, budget=MSA_INTERMEDIATE_BUDGET, max_chunk=n_seq)
            a_all, b_all = map_rows(
                n_seq,
                lambda s0, sz: proj_seq(
                    jax.lax.dynamic_slice_in_dim(m, s0, sz, axis=0),
                    jax.lax.dynamic_slice_in_dim(mask, s0, sz, axis=0),
                ),
                chunk_size=s_chunk,
            )
            return outer_for_ab(a_all, b_all, with_bias=True, target=add_to)
        s_chunk = row_chunk_size(n_seq, per_seq, budget=_OPM_SEQ_BUDGET, max_chunk=None, chunk_size=chunk_size)
        if n_seq <= s_chunk:
            return slab_for_seq(m, mask, with_bias=True)

        full_s = (n_seq // s_chunk) * s_chunk
        m_slabs = m[:full_s].reshape(-1, s_chunk, n_tok, c_in)
        mask_slabs = mask[:full_s].reshape(-1, s_chunk, n_tok)
        out_dtype = (
            m.dtype
            if self.proj_o.precision is not None
            else (compute_dtype() or jnp.result_type(m.dtype, self.proj_o.weight.dtype))
        )
        chunk_fn = jax.checkpoint(lambda ms, mks: slab_for_seq(ms, mks, with_bias=False), prevent_cse=False)

        def accum(acc: Array, xs: tuple[Array, Array]) -> tuple[Array, None]:
            return acc + chunk_fn(*xs).astype(jnp.float32), None

        z_acc = jnp.zeros((n_tok, n_tok, self.proj_o.out_features), jnp.float32)
        z_acc, _ = jax.lax.scan(accum, z_acc, (m_slabs, mask_slabs))
        if full_s != n_seq:
            z_acc = z_acc + chunk_fn(m[full_s:], mask[full_s:]).astype(jnp.float32)
        z_out = z_acc.astype(out_dtype)
        return z_out if self.proj_o.bias is None else z_out + self.proj_o.bias.astype(out_dtype)


class PairWeightedAveraging(eqx.Module):
    norm_m: LayerNorm
    norm_z: LayerNorm
    proj_m: Linear
    proj_g: Linear
    proj_z: Linear
    proj_o: Linear
    c_h: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)
    inf: float = eqx.field(static=True)

    def __init__(self, c_m: int, c_z: int, c_h: int, num_heads: int, *, inf: float = 1e6, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 4)
        self.norm_m = LayerNorm(c_m)
        self.norm_z = LayerNorm(c_z)
        self.proj_m = linear(c_m, c_h * num_heads, keys[0])
        self.proj_g = linear(c_m, c_h * num_heads, keys[1])
        self.proj_z = linear(c_z, num_heads, keys[2])
        self.proj_o = linear(c_h * num_heads, c_m, keys[3], init="final")
        self.c_h = c_h
        self.num_heads = num_heads
        self.inf = inf

    def pair_weights(
        self,
        z: Float[Array, "n n c_z"],
        mask: Float[Array, "n n"] | None = None,
        *,
        m_dtype: Any = jnp.float32,
    ) -> Float[Array, "h n n"]:
        b = project_pair_bias(z, self.norm_z, self.proj_z, out_dtype=jnp.float32, heads_first=True)
        if mask is not None:
            b = b + (1 - mask[None]) * -self.inf
        # float32 softmax, as torch autocast does; the average itself runs in
        # the value dtype.
        v_dtype = (
            m_dtype
            if self.proj_m.precision is not None
            else (compute_dtype() or jnp.result_type(m_dtype, self.proj_m.weight.dtype))
        )
        return jax.nn.softmax(b.astype(jnp.float32), axis=-1).astype(v_dtype)

    def apply_with_weights(
        self,
        m_c: Float[Array, "s n c_m"],
        w: Float[Array, "h n n"],
        *,
        w_mg: Array | None = None,
    ) -> Float[Array, "s n c_m"]:
        m_c = self.norm_m(m_c)
        pwa_fn = _pwa_op(self.c_h) if w.ndim == 3 else None
        if w_mg is not None and m_c.ndim == 3 and w.dtype == jnp.bfloat16 and pwa_fn is not None:
            m_bf16 = m_c.astype(jnp.bfloat16)
            vg = (m_bf16 @ w_mg.T).reshape(*m_c.shape[:2], 2, self.num_heads, self.c_h)
            go = pwa_fn(vg, w, None)
            return self.proj_o(go)
        if (dt_c := compute_dtype()) is not None and self.proj_m.precision is None and self.proj_g.precision is None:
            m_c = m_c.astype(dt_c)
        v = self.proj_m(m_c).reshape(*m_c.shape[:2], self.num_heads, self.c_h)
        g_logits = self.proj_g(m_c)
        if v.ndim == 4 and v.dtype == jnp.bfloat16 and pwa_fn is not None:
            go = pwa_fn(v, w.astype(v.dtype), g_logits)
            return self.proj_o(go)
        g = jax.nn.sigmoid(g_logits)
        o = jnp.einsum("hij,sjhd->sihd", w.astype(v.dtype), v).reshape(*m_c.shape[:2], -1)
        return self.proj_o(g * o)

    def _packed_mg_weight(self, w: Array) -> Array | None:
        packed = prepare_pwa_cuda(self.c_h, w.dtype, self.proj_m, self.proj_g, allowed=(w.ndim == 3))
        return None if packed is None else packed[1]

    def __call__(
        self,
        m: Float[Array, "s n c_m"],
        z: Float[Array, "n n c_z"],
        mask: Float[Array, "n n"] | None = None,
        *,
        chunk_size: int | None = None,
    ) -> Float[Array, "s n c_m"]:
        """No ``mask``: no padding tokens."""
        w = self.pair_weights(z, mask, m_dtype=m.dtype)
        w_mg = self._packed_mg_weight(w)
        n_seq, n_tok, c_m = m.shape
        inner = self.num_heads * self.c_h
        per_seq = n_tok * (3 * inner * w.dtype.itemsize + c_m * m.dtype.itemsize)
        s_chunk = row_chunk_size(n_seq, per_seq, budget=MSA_INTERMEDIATE_BUDGET, max_chunk=None, chunk_size=chunk_size)
        return map_rows(
            n_seq,
            lambda s0, sz: self.apply_with_weights(jax.lax.dynamic_slice_in_dim(m, s0, sz, axis=0), w, w_mg=w_mg),
            chunk_size=s_chunk,
        )


def msa_row_update(
    m: Float[Array, "s n c_m"],
    z: Float[Array, "n n c_z"],
    token_mask: Float[Array, "n n"] | None,
    pwa: PairWeightedAveraging,
    transition: Any,
    *,
    chunk_size: int | None = None,
    kernel: TriangleKernel = "xla",
) -> Float[Array, "s n c_m"]:
    """Fused sequence-chunked `m + dropout_residual(pwa(m, z))` followed by `m + transition(m)`."""
    w = pwa.pair_weights(z, token_mask, m_dtype=m.dtype)
    w_mg = pwa._packed_mg_weight(w)
    keep_bf16_u = kernel != "xla" and cuda_rt_available() and m.dtype == jnp.float32

    def update_chunk(m_c: Array) -> Array:
        raw_upd = pwa.apply_with_weights(m_c, w, w_mg=w_mg)
        if kernel != "xla":
            upd = raw_upd if keep_bf16_u else dropout_residual(raw_upd)
            return transition(m_c, kernel=kernel, residual=True, update=upd, chunk_size=0)
        m_c = m_c + dropout_residual(raw_upd)
        return m_c + transition(m_c, chunk_size=0)

    n_seq, n_tok, c_m = m.shape
    inner = pwa.num_heads * pwa.c_h
    hidden = (
        transition.fc12_weight.shape[-2] // 2 if hasattr(transition, "fc12_weight") else transition.fc1.out_features
    )
    per_seq = n_tok * (max(3 * inner, 2 * hidden) * w.dtype.itemsize + 2 * c_m * m.dtype.itemsize)
    s_chunk = row_chunk_size(n_seq, per_seq, budget=MSA_INTERMEDIATE_BUDGET, max_chunk=None, chunk_size=chunk_size)
    return map_rows(
        n_seq, lambda s0, sz: update_chunk(jax.lax.dynamic_slice_in_dim(m, s0, sz, axis=0)), chunk_size=s_chunk
    )
