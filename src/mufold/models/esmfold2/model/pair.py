from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.kernels import TriangleKernel, cuda_infer
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype
from mufold.nn.scan import Stacked, cast_stacked_bf16, scan_blocks, stack_blocks
from mufold.nn.swiglu import fused_swiglu_supported, swiglu_transition
from mufold.nn.transition import _swiglu_chunked
from mufold.nn.triangle import triangle_multiplicative_update
from mufold.progress import active_recycle, emit_trunk_block


def plan_pair_block(block: Any, pair: Array, kernel: TriangleKernel) -> Any:
    """Return a CUDA ``PairBlockPlan`` when an ESMFold2 pair block can run on accelerated inference kernels."""
    if (compute_dtype() or pair.dtype) != jnp.bfloat16:
        return None
    infer = cuda_infer(kernel)
    if infer is None:
        return None
    c = int(pair.shape[-1])
    tr = block.pair_transition
    if tr.norm.weight is None or tr.norm.bias is None:
        return None
    for tm in (block.tri_mul_out._engine, block.tri_mul_in._engine):
        if (
            tm.norm_start.weight is None
            or tm.norm_start.bias is None
            or tm.norm_mix.weight is None
            or tm.norm_mix.bias is None
            or tm.proj_emit.in_features != c
        ):
            return None
    return infer.plan_pair_block(
        pair,
        swiglu_hidden=int(tr.ffn.w3.in_features),
        require_all=True,
        eps_tm=EPS,
        eps_sw=tr.norm.eps,
    )


def _tm_weights(tm: "TriangleMultiplicativeBlock", infer: Any) -> Any:
    w = tm.proj_bundle.weight
    two_h = w.shape[-2] // 2
    return infer.TriMulWeights(
        wg_in=w[..., two_h:, :],
        wp_in=w[..., :two_h, :],
        wo=tm.proj_emit.weight,
        wg_out=tm.proj_gate.weight,
        nw_in=tm.norm_start.weight,
        nb_in=tm.norm_start.bias,
        nw_out=tm.norm_mix.weight,
        nb_out=tm.norm_mix.bias,
    )


def prepare_pair_block(block: Any, plan: Any, infer: Any) -> Any:
    tr = block.pair_transition
    w12 = tr.ffn.w12.weight
    h = w12.shape[-2] // 2
    return plan.prepare(
        tri_mul_out=_tm_weights(block.tri_mul_out._engine, infer),
        tri_mul_in=_tm_weights(block.tri_mul_in._engine, infer),
        swiglu=infer.SwiGluWeights(w12[..., :h, :], w12[..., h:, :], tr.ffn.w3.weight, tr.norm.weight, tr.norm.bias),
    )


__all__ = [
    "FoldingTrunk",
    "PairUpdateBlock",
    "SwiGLUMLP",
    "Transition",
    "TriangleMultiplicativeBlock",
    "TriangleMultiplicativeUpdate",
]

EPS = 1e-5
# FoldingTrunk pads the token axis to a multiple of this. bfloat16 GEMMs over a token count that is not a multiple of
# 8 pad their operands on every call (whole pair tensors, 22% of a 250-token design step's GPU time); padding once per
# trunk, with masked tokens, is exact and costs two copies.
TOKEN_MULTIPLE = 8


class SwiGLUMLP(eqx.Module):
    """``w3(silu(x1) * x2)`` with ``[x1 | x2] = w12(x)``, no biases."""

    w12: Linear
    w3: Linear

    def __init__(self, d_model: int, expansion_ratio: int = 4, *, key: PRNGKeyArray) -> None:
        k12, k3 = jax.random.split(key)
        hidden = expansion_ratio * d_model
        self.w12 = Linear(d_model, 2 * hidden, key=k12, use_bias=False)
        self.w3 = Linear(hidden, d_model, key=k3, use_bias=False)

    def __call__(self, x: Float[Array, "... c"]) -> Float[Array, "... c"]:
        x1, x2 = jnp.split(self.w12(x), 2, axis=-1)
        return self.w3(jax.nn.silu(x1) * x2)


class Transition(eqx.Module):
    """LayerNorm and a SwiGLU: `x + ffn(norm(x))`, or `ffn(norm(x))` alone for `residual=False`."""

    norm: LayerNorm
    ffn: SwiGLUMLP
    residual: bool = eqx.field(static=True)

    def __init__(self, d_model: int, expansion_ratio: int = 4, *, residual: bool = True, key: PRNGKeyArray) -> None:
        self.norm = LayerNorm(d_model)
        self.ffn = SwiGLUMLP(d_model, expansion_ratio, key=key)
        self.residual = residual

    def __call__(
        self,
        x: Float[Array, "... c"],
        *,
        kernel: TriangleKernel = "xla",
        added: Float[Array, "... c"] | None = None,
    ) -> Float[Array, "... c"]:
        """The transition of `x`, or of `x + added` (the residual add before it, fused with it on a GPU)."""
        norm, w12, w3 = self.norm, self.ffn.w12.weight, self.ffn.w3.weight
        dtype = compute_dtype() or x.dtype
        if kernel != "xla" and fused_swiglu_supported(dtype, x.shape[-1], w12, w3):
            assert norm.weight is not None
            assert norm.bias is not None
            return swiglu_transition(
                x,
                norm.weight,
                norm.bias,
                w12,
                w3,
                eps=norm.eps,
                residual=self.residual,
                update=added,
                matmul_dtype=dtype,
            )
        if added is not None:
            x = x + added
        return _swiglu_chunked(x, self.norm, w12, self.ffn.w3, None, residual=self.residual)


class TriangleMultiplicativeBlock(eqx.Module):
    norm_start: LayerNorm
    norm_mix: LayerNorm
    proj_bundle: Linear
    proj_emit: Linear
    proj_gate: Linear
    outgoing: bool = eqx.field(static=True)

    def __init__(self, input_channels: int, latent_channels: int, *, outgoing: bool, key: PRNGKeyArray) -> None:
        k_bundle, k_emit, k_gate = jax.random.split(key, 3)
        self.norm_start = LayerNorm(input_channels, eps=EPS)
        self.norm_mix = LayerNorm(latent_channels, eps=EPS)
        self.proj_bundle = Linear(input_channels, 4 * latent_channels, key=k_bundle, use_bias=False)
        self.proj_emit = Linear(latent_channels, input_channels, key=k_emit, use_bias=False)
        self.proj_gate = Linear(input_channels, input_channels, key=k_gate, use_bias=False)
        self.outgoing = outgoing

    def __call__(
        self,
        z: Float[Array, "... n n c"],
        mask: Float[Array, "... n n"] | None = None,
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "... n n c"]:
        start, mix = self.norm_start, self.norm_mix
        # both norms are affine
        assert start.weight is not None
        assert start.bias is not None
        assert mix.weight is not None
        assert mix.bias is not None
        two_h = self.proj_bundle.out_features // 2
        weight = self.proj_bundle.weight
        return triangle_multiplicative_update(
            z,
            mask,
            outgoing=self.outgoing,
            norm_in_weight=start.weight,
            norm_in_bias=start.bias,
            p_in_weight=weight[:two_h],
            g_in_weight=weight[two_h:],
            norm_out_weight=mix.weight,
            norm_out_bias=mix.bias,
            p_out_weight=self.proj_emit.weight,
            g_out_weight=self.proj_gate.weight,
            eps=EPS,
            kernel=kernel,
        )


class TriangleMultiplicativeUpdate(eqx.Module):
    _engine: TriangleMultiplicativeBlock

    def __init__(self, dim: int, *, outgoing: bool, key: PRNGKeyArray) -> None:
        self._engine = TriangleMultiplicativeBlock(dim, dim, outgoing=outgoing, key=key)

    def __call__(
        self,
        z: Float[Array, "... n n c"],
        mask: Float[Array, "... n n"] | None = None,
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "... n n c"]:
        return self._engine(z, mask, kernel=kernel)


class PairUpdateBlock(eqx.Module):
    tri_mul_out: TriangleMultiplicativeUpdate
    tri_mul_in: TriangleMultiplicativeUpdate
    pair_transition: Transition

    def __init__(self, d_pair: int = 256, expansion_ratio: int = 4, *, key: PRNGKeyArray) -> None:
        k_out, k_in, k_transition = jax.random.split(key, 3)
        self.tri_mul_out = TriangleMultiplicativeUpdate(d_pair, outgoing=True, key=k_out)
        self.tri_mul_in = TriangleMultiplicativeUpdate(d_pair, outgoing=False, key=k_in)
        self.pair_transition = Transition(d_pair, expansion_ratio, key=k_transition)

    def __call__(
        self,
        pair: Float[Array, "... n n c"],
        pair_mask: Float[Array, "... n n"] | None = None,
        *,
        kernel: TriangleKernel = "auto",
        pair_plan: Any = None,
        prepared_pair: Any = None,
    ) -> Float[Array, "... n n c"]:
        if pair_plan is not None and prepared_pair is not None:
            return pair_plan.apply(pair, pair_mask, prepared_pair)
        if (plan := plan_pair_block(self, pair, kernel)) is not None:
            infer = cuda_infer(kernel)
            assert infer is not None
            return plan.apply(pair, pair_mask, prepare_pair_block(self, plan, infer))
        # Zero-rate residual dropout is a plain addition.
        pair = pair + self.tri_mul_out(pair, pair_mask, kernel=kernel)
        return self.pair_transition(pair, kernel=kernel, added=self.tri_mul_in(pair, pair_mask, kernel=kernel))


class FoldingTrunk(eqx.Module):
    """`n_layers` pair blocks, scanned so one block body is traced and compiled."""

    blocks: list[PairUpdateBlock] | Stacked

    def __init__(self, n_layers: int = 24, d_pair: int = 256, expansion_ratio: int = 4, *, key: PRNGKeyArray) -> None:
        self.blocks = [
            PairUpdateBlock(d_pair, expansion_ratio, key=block_key) for block_key in jax.random.split(key, n_layers)
        ]

    def prepare_weights(self, pair: Array, kernel: TriangleKernel) -> tuple[Any, Any] | None:
        """Pre-prepare stacked pair-block weights once outside a recurrence loop."""
        if not self.blocks:
            return None
        stacked, static = stack_blocks(self.blocks, "FoldingTrunk")
        sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
        plan = plan_pair_block(sample, pair, kernel)
        if plan is None:
            return None
        infer = cuda_infer(kernel)
        assert infer is not None
        return plan, prepare_pair_block(stacked, plan, infer)

    def __call__(
        self,
        pair: Float[Array, "... n n c"],
        pair_mask: Float[Array, "... n n"] | None = None,
        *,
        kernel: TriangleKernel = "auto",
        remat: bool = False,
        prepared: tuple[Any, Any] | None = None,
        progress_offset: int = 0,
        progress_total: int | None = None,
    ) -> Float[Array, "... n n c"]:
        n = pair.shape[-2]
        padded = -(-n // TOKEN_MULTIPLE) * TOKEN_MULTIPLE
        if padded != n:
            # The padded tokens are masked out of every triangle contraction, so the real ones never see them.
            mask = jnp.ones(pair.shape[:-1], pair.dtype) if pair_mask is None else pair_mask
            widths = [(0, 0)] * (pair.ndim - 3) + [(0, padded - n), (0, padded - n)]
            out = self(
                jnp.pad(pair, [*widths, (0, 0)]),
                jnp.pad(mask, widths),
                kernel=kernel,
                remat=remat,
                prepared=prepared,
                progress_offset=progress_offset,
                progress_total=progress_total,
            )
            return out[..., :n, :n, :]

        if not self.blocks:
            return pair
        stacked, static = stack_blocks(self.blocks, "FoldingTrunk")
        track_blocks = active_recycle() is not None
        n_blocks = len(self.blocks)
        total_blocks = n_blocks if progress_total is None else progress_total
        if prepared is not None:
            plan, q_stacked = prepared
        else:
            sample = eqx.combine(jax.tree.map(lambda a: a[0], stacked), static)
            plan = plan_pair_block(sample, pair, kernel)
            if plan is None:

                def apply(block: PairUpdateBlock, carry: Array) -> Array:
                    return block(carry, pair_mask, kernel=kernel)

                return scan_blocks(
                    Stacked(cast_stacked_bf16(stacked), static),
                    pair,
                    eqx.filter_checkpoint(apply) if remat else apply,
                    what="FoldingTrunk",
                    on_step=(
                        (lambda idx, out_: emit_trunk_block(idx, total_blocks, out_, offset=progress_offset))
                        if track_blocks
                        else None
                    ),
                )
            infer = cuda_infer(kernel)
            assert infer is not None
            q_stacked = prepare_pair_block(stacked, plan, infer)

        if track_blocks:

            def tracked_step(carry: Array, xs: tuple[PairUpdateBlock, Any, Any]) -> tuple[Array, None]:
                params, q_params, idx = xs
                out_ = eqx.combine(params, static)(
                    carry, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params
                )
                emit_trunk_block(idx, total_blocks, out_, offset=progress_offset)
                return out_, None

            out, _ = jax.lax.scan(
                jax.checkpoint(tracked_step) if remat else tracked_step,
                pair,
                (stacked, q_stacked, jnp.arange(n_blocks)),
            )
            return out

        def step(carry: Array, xs: tuple[PairUpdateBlock, Any]) -> tuple[Array, None]:
            params, q_params = xs
            return eqx.combine(params, static)(
                carry, pair_mask, kernel=kernel, pair_plan=plan, prepared_pair=q_params
            ), None

        out, _ = jax.lax.scan(jax.checkpoint(step) if remat else step, pair, (stacked, q_stacked))
        return out
