from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.alphafold3.transformer import AttentionPairBias
from mufold.nn.alphafold3.transition import Transition
from mufold.nn.kernels import TriangleKernel, cuda_infer
from mufold.nn.linear import Linear
from mufold.nn.precision import autocast, compute_dtype
from mufold.nn.scan import Grouped, Stacked, cast_stacked_bf16, group_blocks, stack_blocks
from mufold.nn.triangle import TriangleAttention
from mufold.nn.trimul import TriangleMultiplicativeUpdate
from mufold.progress import active_recycle, emit_trunk_block

__all__ = ["PairMixerBlock", "PairformerBlock", "PairformerStack", "PairformerWidthAdapter"]


def _plan_pair_block(
    sample: "PairformerBlock",
    z: Array,
    trimul_kernel: TriangleKernel,
    triattn_kernel: TriangleKernel,
) -> Any:
    """Return a CUDA ``PairBlockPlan`` when this pair block can run on accelerated inference kernels."""
    if compute_dtype() != jnp.bfloat16 or z.dtype not in (jnp.bfloat16, jnp.float32):
        return None
    infer = cuda_infer(trimul_kernel)
    if infer is None:
        return None
    c_z = int(z.shape[-1])
    for tm in (sample.tri_mul_out, sample.tri_mul_in):
        if (
            tm.use_bias
            or tm.c_z != c_z
            or tm.c_hidden != c_z
            or tm.layer_norm_in.weight is None
            or tm.layer_norm_in.bias is None
            or tm.layer_norm_out.weight is None
            or tm.layer_norm_out.bias is None
        ):
            return None
    n_heads: int | None = None
    allow_triattn = sample.tri_att_start is not None and cuda_infer(triattn_kernel) is not None
    if allow_triattn:
        for ta in (sample.tri_att_start, sample.tri_att_end):
            if (
                ta is None
                or ta.mha.c_hidden != 32
                or ta.mha.num_heads * 32 != c_z
                or ta.mha.linear_g is None
                or ta.mha.linear_q.bias is not None
                or ta.layer_norm.weight is None
                or ta.layer_norm.bias is None
            ):
                allow_triattn = False
                break
        if allow_triattn:
            assert sample.tri_att_start is not None
            n_heads = int(sample.tri_att_start.mha.num_heads)
    pt = sample.pair_transition
    allow_swiglu = (
        pt.layernorm1.weight is not None
        and pt.layernorm1.bias is not None
        and pt.linear_no_bias_a.precision is None
        and pt.linear_no_bias_b.precision is None
        and pt.linear_no_bias.precision is None
    )
    return infer.plan_pair_block(
        z,
        n_heads=n_heads,
        swiglu_hidden=int(pt.linear_no_bias_a.out_features) if allow_swiglu else None,
        allow_triattn=allow_triattn,
        allow_swiglu=allow_swiglu,
        eps_tm=sample.tri_mul_out.layer_norm_in.eps,
        eps_ta=sample.tri_att_start.layer_norm.eps if sample.tri_att_start is not None else 1e-5,
        eps_sw=pt.layernorm1.eps,
    )


def _trimul_weights(tm: TriangleMultiplicativeUpdate, infer: Any) -> Any:
    wp = (
        jnp.concatenate([tm.linear_a_p.weight, tm.linear_b_p.weight], axis=-2)
        if tm.stacked_p_in is None
        else tm.stacked_p_in
    )
    wg = (
        jnp.concatenate([tm.linear_a_g.weight, tm.linear_b_g.weight], axis=-2)
        if tm.stacked_g_in is None
        else tm.stacked_g_in
    )
    return infer.TriMulWeights(
        wg_in=wg,
        wp_in=wp,
        wo=tm.linear_z.weight,
        wg_out=tm.linear_g.weight,
        nw_in=tm.layer_norm_in.weight,
        nb_in=tm.layer_norm_in.bias,
        nw_out=tm.layer_norm_out.weight,
        nb_out=tm.layer_norm_out.bias,
    )


def _triattn_weights(ta: TriangleAttention, infer: Any) -> Any:
    assert ta.mha.linear_g is not None
    return infer.TriAttnWeights(
        wq=ta.mha.linear_q.weight,
        wk=ta.mha.linear_k.weight,
        wv=ta.mha.linear_v.weight,
        wb=ta.linear.weight,
        wg=ta.mha.linear_g.weight,
        wo=ta.mha.linear_o.weight,
        nw=ta.layer_norm.weight,
        nb=ta.layer_norm.bias,
    )


def _prepare_pair_block(block: "PairformerBlock", plan: Any, infer: Any) -> Any:
    pt = block.pair_transition
    sw = (
        infer.SwiGluWeights(
            w1=pt.linear_no_bias_a.weight,
            w2=pt.linear_no_bias_b.weight,
            w3=pt.linear_no_bias.weight,
            nw=pt.layernorm1.weight,
            nb=pt.layernorm1.bias,
        )
        if plan.use_swiglu
        else None
    )
    return plan.prepare(
        tri_mul_out=_trimul_weights(block.tri_mul_out, infer),
        tri_mul_in=_trimul_weights(block.tri_mul_in, infer),
        tri_att_start=(
            _triattn_weights(block.tri_att_start, infer)
            if plan.use_triattn and block.tri_att_start is not None
            else None
        ),
        tri_att_end=(
            _triattn_weights(block.tri_att_end, infer) if plan.use_triattn and block.tri_att_end is not None else None
        ),
        swiglu=sw,
    )


def _apply_pair_block(
    block: "PairformerBlock",
    plan: Any,
    prepared: Any,
    z: Array,
    pair_mask: Array | None,
    *,
    trimul_kernel: TriangleKernel,
    triattn_kernel: TriangleKernel,
) -> Array:
    fallback_triattn = None
    if block.tri_att_start is not None and block.tri_att_end is not None and not plan.use_triattn:
        ta_s, ta_e = block.tri_att_start, block.tri_att_end

        def fallback_triattn(x: Array) -> Array:
            x = ta_s(x, pair_mask, kernel=triattn_kernel, residual=True)
            return ta_e(x, pair_mask, kernel=triattn_kernel, transpose=True, residual=True)

    fallback_swiglu = None
    if not plan.use_swiglu:
        pt = block.pair_transition
        fallback_swiglu = lambda x: pt(x, kernel=trimul_kernel, residual=True)  # noqa: E731

    return plan.apply(z, pair_mask, prepared, fallback_triattn=fallback_triattn, fallback_swiglu=fallback_swiglu)


class PairformerBlock(eqx.Module):
    """One pairformer block: two triangle updates, two triangle attentions, transitions."""

    tri_mul_out: TriangleMultiplicativeUpdate
    tri_mul_in: TriangleMultiplicativeUpdate
    tri_att_start: TriangleAttention | None
    tri_att_end: TriangleAttention | None
    pair_transition: Transition
    attention_pair_bias: AttentionPairBias | None
    single_transition: Transition | None
    n_heads: int = eqx.field(static=True)
    c_s: int = eqx.field(static=True)
    fp32_single: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        n_heads: int = 16,
        c_z: int = 128,
        c_s: int = 384,
        c_hidden_mul: int = 128,
        c_hidden_pair_att: int = 32,
        no_heads_pair: int = 4,
        num_intermediate_factor: int = 4,
        hidden_scale_up: bool = False,
        triangle_attention: bool = True,
        fp32_single: bool = False,
    ) -> None:
        if hidden_scale_up:
            no_heads_pair = c_z // c_hidden_pair_att
            c_hidden_mul = c_z
        keys = jax.random.split(key, 7)

        self.tri_mul_out = TriangleMultiplicativeUpdate(c_z, c_hidden_mul, outgoing=True, key=keys[0])
        self.tri_mul_in = TriangleMultiplicativeUpdate(c_z, c_hidden_mul, outgoing=False, key=keys[1])
        # Both orientations use starting-node parameter layout. The fused kernel transposes its accesses for ending
        # nodes.
        self.tri_att_start = (
            TriangleAttention(c_z, c_hidden_pair_att, no_heads_pair, key=keys[2]) if triangle_attention else None
        )
        self.tri_att_end = (
            TriangleAttention(c_z, c_hidden_pair_att, no_heads_pair, key=keys[3]) if triangle_attention else None
        )
        self.pair_transition = Transition(c_z, num_intermediate_factor, key=keys[4])

        self.attention_pair_bias = (
            AttentionPairBias(
                has_s=False,
                create_offset_ln_z=True,
                n_heads=n_heads,
                c_a=c_s,
                c_z=c_z,
                key=keys[5],
            )
            if c_s > 0
            else None
        )
        self.single_transition = Transition(c_s, 4, key=keys[6]) if c_s > 0 else None
        self.n_heads = n_heads
        self.c_s = c_s
        self.fp32_single = fp32_single

    def __call__(
        self,
        s: Float[Array, "... n c_s"] | None,
        z: Float[Array, "... n n c_z"],
        pair_mask: Float[Array, "... n n"] | None = None,
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> tuple[Float[Array, "... n c_s"] | None, Float[Array, "... n n c_z"]]:
        if pair_plan is not None and prepared_pair is not None:
            z = _apply_pair_block(
                self, pair_plan, prepared_pair, z, pair_mask, trimul_kernel=trimul_kernel, triattn_kernel=triattn_kernel
            )
        elif (plan := _plan_pair_block(self, z, trimul_kernel, triattn_kernel)) is not None:
            infer = cuda_infer(trimul_kernel)
            assert infer is not None
            z = _apply_pair_block(
                self,
                plan,
                _prepare_pair_block(self, plan, infer),
                z,
                pair_mask,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
            )
        else:
            z = z + self.tri_mul_out(z, pair_mask, kernel=trimul_kernel)
            z = z + self.tri_mul_in(z, pair_mask, kernel=trimul_kernel)
            if self.tri_att_start is not None and self.tri_att_end is not None:
                z = self.tri_att_start(z, pair_mask, kernel=triattn_kernel, residual=True)
                z = self.tri_att_end(z, pair_mask, kernel=triattn_kernel, transpose=True, residual=True)

            z = self.pair_transition(z, kernel=trimul_kernel, residual=True)

        if self.attention_pair_bias is not None and self.single_transition is not None:
            if s is None:
                raise ValueError("this block was built with c_s > 0 but got s=None")
            with autocast(None if self.fp32_single else compute_dtype()):
                s = s + self.attention_pair_bias(s, None, z, extra_attn_bias=extra_attn_bias)
                s = s + self.single_transition(s)
        return s, z

    def _fp32_subtrees(self) -> tuple[Any, ...]:
        return (self.attention_pair_bias, self.single_transition) if self.fp32_single else ()

    def with_stacked_weights(self) -> "PairformerBlock":
        """This block with its layers' weights concatenated once, ahead of a scan over a stack of blocks."""
        return eqx.tree_at(
            lambda b: (b.pair_transition, b.tri_mul_out, b.tri_mul_in),
            self,
            (
                self.pair_transition.with_stacked_ab(),
                self.tri_mul_out.with_stacked_weights(),
                self.tri_mul_in.with_stacked_weights(),
            ),
        )


class PairMixerBlock(PairformerBlock):
    """Mol-1's pairformer block without the two triangle attentions."""

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        n_heads: int = 16,
        c_z: int = 128,
        c_s: int = 384,
        c_hidden_mul: int = 128,
        num_intermediate_factor: int = 4,
        hidden_scale_up: bool = False,
        fp32_single: bool = False,
    ) -> None:
        super().__init__(
            key=key,
            n_heads=n_heads,
            c_z=c_z,
            c_s=c_s,
            c_hidden_mul=c_hidden_mul,
            num_intermediate_factor=num_intermediate_factor,
            hidden_scale_up=hidden_scale_up,
            triangle_attention=False,
            fp32_single=fp32_single,
        )


class PairformerWidthAdapter(eqx.Module):
    pair_adapter: Linear

    def __init__(self, c_z_in: int, c_z_out: int, *, key: PRNGKeyArray) -> None:
        self.pair_adapter = Linear(c_z_in, c_z_out, use_bias=False, key=key)

    def __call__(self, z: Float[Array, "... n n c_in"]) -> Float[Array, "... n n c_out"]:
        return self.pair_adapter(z).astype(z.dtype)


class PairformerStack(eqx.Module):
    """`n_blocks` pairformer blocks applied in sequence."""

    blocks: list[PairformerBlock] | Stacked | Grouped
    adapters: dict[str, PairformerWidthAdapter]
    fp32_single: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        key: PRNGKeyArray,
        n_blocks: int = 48,
        n_heads: int = 16,
        c_z: int = 128,
        c_s: int = 384,
        num_intermediate_factor: int = 4,
        hidden_scale_up: bool = False,
        n_pairmixer_blocks: int = 0,
        c_z_pairmixer: int | None = None,
        c_z_pairformer: int | None = None,
        fp32_single: bool = False,
    ) -> None:
        if isinstance(n_pairmixer_blocks, bool) or not isinstance(n_pairmixer_blocks, int):
            raise TypeError("n_pairmixer_blocks must be an integer")
        if not 0 <= n_pairmixer_blocks <= n_blocks:
            raise ValueError("n_pairmixer_blocks must be between zero and n_blocks")
        widths = (c_z if c_z_pairmixer is None else c_z_pairmixer, c_z if c_z_pairformer is None else c_z_pairformer)
        if any(isinstance(width, bool) or not isinstance(width, int) for width in widths):
            raise TypeError("pair widths must be integers")
        if min(widths) <= 0:
            raise ValueError("pair widths must be positive")
        self.blocks = []
        self.adapters = {}
        self.fp32_single = fp32_single
        current_width = c_z
        # Preserve the existing initializer's key stream when no adapters are needed.
        if widths == (c_z, c_z):
            keys = jax.random.split(key, n_blocks)
            adapter_keys = ()
        else:
            key_blocks, key_adapters = jax.random.split(key)
            keys = jax.random.split(key_blocks, n_blocks)
            adapter_keys = tuple(jax.random.split(key_adapters, n_blocks + 1))
        for i, block_key in enumerate(keys):
            mixer = i < n_pairmixer_blocks
            width = widths[0 if mixer else 1]
            if width != current_width:
                self.adapters[f"before_block_{i}"] = PairformerWidthAdapter(current_width, width, key=adapter_keys[i])
                current_width = width
            block_cls = PairMixerBlock if mixer else PairformerBlock
            self.blocks.append(
                block_cls(
                    key=block_key,
                    n_heads=n_heads,
                    c_z=width,
                    c_s=c_s,
                    num_intermediate_factor=num_intermediate_factor,
                    hidden_scale_up=hidden_scale_up,
                    fp32_single=fp32_single,
                )
            )
        if current_width != c_z:
            self.adapters["after_blocks"] = PairformerWidthAdapter(current_width, c_z, key=adapter_keys[n_blocks])

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    def prepare_pair(
        self,
        z: Float[Array, "... n n c_z"],
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
    ) -> tuple[tuple[Any, Any, Any, Any], ...]:
        """Pre-stack and optionally prepare pair-block weights once outside a recycle loop."""
        if not self.blocks:
            return ()
        grouped = group_blocks(self.blocks)
        groups = grouped.groups if isinstance(grouped, Grouped) else (grouped,)
        prepared_groups: list[tuple[Any, Any, Any, Any]] = []
        cur_c = int(z.shape[-1])
        for group in groups:
            index = group.checkpoint_indices[0] if group.checkpoint_indices is not None else 0
            adapter = self.adapters.get(f"before_block_{index}")
            if adapter is not None:
                cur_c = int(adapter.pair_adapter.out_features)
            z_spec = jax.ShapeDtypeStruct((*z.shape[:-1], cur_c), z.dtype)
            prepared_groups.append(self._prepare_group(group, z_spec, trimul_kernel, triattn_kernel))
        return tuple(prepared_groups)

    def __call__(
        self,
        s: Float[Array, "... n c_s"] | None,
        z: Float[Array, "... n n c_z"],
        pair_mask: Float[Array, "... n n"] | None = None,
        *,
        trimul_kernel: TriangleKernel = "auto",
        triattn_kernel: TriangleKernel = "auto",
        extra_attn_bias: Float[Array, "... n n"] | None = None,
        remat: bool = False,
        prepared_groups: tuple[tuple[Any, Any, Any, Any], ...] | None = None,
    ) -> tuple[Float[Array, "... n c_s"] | None, Float[Array, "... n n c_z"]]:
        if not self.blocks:
            return s, z
        if self.fp32_single and s is not None:
            s = s.astype(jnp.float32)
        grouped = group_blocks(self.blocks)
        groups = grouped.groups if isinstance(grouped, Grouped) else (grouped,)
        track_blocks = s is not None and active_recycle() is not None
        total_blocks = self.n_blocks if track_blocks else 0
        offset = 0
        for gi, group in enumerate(groups):
            index = group.checkpoint_indices[0] if group.checkpoint_indices is not None else 0
            adapter = self.adapters.get(f"before_block_{index}")
            if adapter is not None:
                z = adapter(z)
            s, z = self._scan(
                group,
                s,
                z,
                pair_mask,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                extra_attn_bias=extra_attn_bias,
                remat=remat,
                progress_offset=offset,
                progress_total=total_blocks,
                prepared_group=None if prepared_groups is None else prepared_groups[gi],
            )
            offset += len(group)
        adapter = self.adapters.get("after_blocks")
        return s, z if adapter is None else adapter(z)

    @staticmethod
    def _prepare_group(
        blocks: Stacked,
        z: Any,
        trimul_kernel: TriangleKernel,
        triattn_kernel: TriangleKernel,
    ) -> tuple[Any, Any, Any, Any]:
        stacked, static = stack_blocks(blocks, "Pairformer")
        stacked = stacked.with_stacked_weights()
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        plan = _plan_pair_block(sample, z, trimul_kernel, triattn_kernel)
        prepared = None
        if plan is not None:
            infer = cuda_infer(trimul_kernel)
            assert infer is not None
            prepared = _prepare_pair_block(stacked, plan, infer)
        else:
            targets = ("tri_mul_out", "tri_mul_in", "pair_transition") + (
                ("tri_att_start", "tri_att_end") if sample.tri_att_start is not None else ()
            )
            stacked = cast_stacked_bf16(stacked, *targets)
        return stacked, static, plan, prepared

    @staticmethod
    def _scan(
        blocks: Stacked,
        s: Array | None,
        z: Array,
        pair_mask: Array | None,
        *,
        trimul_kernel: TriangleKernel,
        triattn_kernel: TriangleKernel,
        extra_attn_bias: Array | None,
        remat: bool,
        progress_offset: int = 0,
        progress_total: int = 0,
        prepared_group: tuple[Any, Any, Any, Any] | None = None,
    ) -> tuple[Array | None, Array]:
        if prepared_group is not None:
            stacked, static, plan, prepared = prepared_group
        else:
            stacked, static, plan, prepared = PairformerStack._prepare_group(blocks, z, trimul_kernel, triattn_kernel)

        if progress_total > 0:

            def tracked_step(carry: tuple[Array | None, Array], xs: tuple[PairformerBlock, Any, Any]) -> tuple:
                params, q_params, idx = xs
                block = eqx.combine(params, static)
                s_, z_ = carry
                out = block(
                    s_,
                    z_,
                    pair_mask,
                    trimul_kernel=trimul_kernel,
                    triattn_kernel=triattn_kernel,
                    extra_attn_bias=extra_attn_bias,
                    pair_plan=plan,
                    prepared_pair=q_params,
                )
                emit_trunk_block(idx, progress_total, out, offset=progress_offset)
                return out, None

            (s, z), _ = jax.lax.scan(
                jax.checkpoint(tracked_step) if remat else tracked_step,
                (s, z),
                (stacked, prepared, jnp.arange(len(blocks))),
                unroll=1,
            )
            return s, z

        def step(carry: tuple[Array | None, Array], xs: tuple[PairformerBlock, Any]) -> tuple:
            params, q_params = xs
            block = eqx.combine(params, static)
            s, z = carry
            return block(
                s,
                z,
                pair_mask,
                trimul_kernel=trimul_kernel,
                triattn_kernel=triattn_kernel,
                extra_attn_bias=extra_attn_bias,
                pair_plan=plan,
                prepared_pair=q_params,
            ), None

        (s, z), _ = jax.lax.scan(jax.checkpoint(step) if remat else step, (s, z), (stacked, prepared), unroll=1)
        return s, z
