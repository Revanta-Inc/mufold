from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.genie3.frames import masked_pair
from mufold.models.genie3.loops import run_blocks, trimul_kernel
from mufold.models.genie3.nn import (
    PairTransition,
    ReducedInvariantPointAttention,
    StructureTransition,
    linear,
)
from mufold.nn.kernels import cuda_infer
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import compute_dtype
from mufold.nn.trimul import TriangleMultiplicativeUpdate

__all__ = ["LatentTransformer", "LatentTransformerBlock"]


def _tm_weights(tm: TriangleMultiplicativeUpdate, infer: Any) -> Any:
    wg = (
        jnp.concatenate([tm.linear_a_g.weight, tm.linear_b_g.weight], axis=-2)
        if tm.stacked_g_in is None
        else tm.stacked_g_in
    )
    wp = (
        jnp.concatenate([tm.linear_a_p.weight, tm.linear_b_p.weight], axis=-2)
        if tm.stacked_p_in is None
        else tm.stacked_p_in
    )
    bg_in = bp_in = bo = bg_out = None
    if tm.use_bias:
        assert tm.linear_a_g.bias is not None
        assert tm.linear_b_g.bias is not None
        assert tm.linear_a_p.bias is not None
        assert tm.linear_b_p.bias is not None
        assert tm.linear_z.bias is not None
        assert tm.linear_g.bias is not None
        bg_in = jnp.concatenate([tm.linear_a_g.bias, tm.linear_b_g.bias], axis=-1)
        bp_in = jnp.concatenate([tm.linear_a_p.bias, tm.linear_b_p.bias], axis=-1)
        bo = tm.linear_z.bias
        bg_out = tm.linear_g.bias
    return infer.TriMulWeights(
        wg_in=wg,
        wp_in=wp,
        wo=tm.linear_z.weight,
        wg_out=tm.linear_g.weight,
        nw_in=tm.layer_norm_in.weight,
        nb_in=tm.layer_norm_in.bias,
        nw_out=tm.layer_norm_out.weight,
        nb_out=tm.layer_norm_out.bias,
        bg_in=bg_in,
        bp_in=bp_in,
        bo=bo,
        bg_out=bg_out,
    )


class LatentTransformerBlock(eqx.Module):
    """One Evoformer-lite block: pair -> single via reduced IPA, then single -> pair, then the triangle updates and pair
    transition.
    """

    tri_mul_out: TriangleMultiplicativeUpdate
    tri_mul_in: TriangleMultiplicativeUpdate
    pair_transition: PairTransition
    ipa: ReducedInvariantPointAttention
    ipa_layer_norm: LayerNorm
    ipa_transition: StructureTransition
    linear_pi: Linear
    linear_pj: Linear
    linear_p: Linear

    def __init__(
        self,
        c_s: int,
        c_p: int,
        c_hidden_mul: int,
        pair_transition_n: int,
        c_hidden_ipa: int,
        n_head: int,
        n_structure_transition_layer: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 8)
        self.tri_mul_out = TriangleMultiplicativeUpdate(c_p, c_hidden_mul, outgoing=True, use_bias=True, key=keys[0])
        self.tri_mul_in = TriangleMultiplicativeUpdate(c_p, c_hidden_mul, outgoing=False, use_bias=True, key=keys[1])
        self.pair_transition = PairTransition(c_p, pair_transition_n, key=keys[2])
        self.ipa = ReducedInvariantPointAttention(c_s, c_p, c_hidden_ipa, n_head, key=keys[3])
        self.ipa_layer_norm = LayerNorm(c_s)
        self.ipa_transition = StructureTransition(c_s, n_structure_transition_layer, key=keys[4])
        self.linear_pi = linear(c_s, c_p, keys[5], bias=False)
        self.linear_pj = linear(c_s, c_p, keys[6], bias=False)
        self.linear_p = linear(c_p, c_p, keys[7], bias=False)

    def __call__(
        self,
        s: Float[Array, "n c_s"],
        p: Float[Array, "n n c_p"],
        token_mask: Float[Array, " n"],
    ) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_p"]]:
        pair_mask = masked_pair(token_mask)

        s = s + self.ipa(s, p, token_mask)
        s = self.ipa_layer_norm(s)
        s = self.ipa_transition(s)
        s = s * token_mask[..., None]

        pi, pj = self.linear_pi(s), self.linear_pj(s)
        p = p + self.linear_p(pi[:, None, :] + pj[None, :, :])

        kernel = trimul_kernel()
        infer = cuda_infer(kernel)
        plan = (
            infer.plan_pair_block(
                p,
                c_hidden=self.tri_mul_out.c_hidden,
                trimul_bias=self.tri_mul_out.use_bias,
                eps_tm=self.tri_mul_out.layer_norm_in.eps,
            )
            if infer is not None and (compute_dtype() == jnp.bfloat16 or p.dtype == jnp.bfloat16)
            else None
        )
        if plan is not None:
            assert infer is not None
            prepared = plan.prepare(
                tri_mul_out=_tm_weights(self.tri_mul_out, infer),
                tri_mul_in=_tm_weights(self.tri_mul_in, infer),
            )
            p = plan.apply(p, pair_mask, prepared)
        else:
            p = p + self.tri_mul_out(p, pair_mask, kernel=kernel)
            p = p + self.tri_mul_in(p, pair_mask, kernel=kernel)
        p = p + self.pair_transition(p, pair_mask)
        return s, p * pair_mask[..., None]


class LatentTransformer(eqx.Module):
    net: list[LatentTransformerBlock]
    n_global_token: int = eqx.field(static=True)

    def __init__(
        self,
        c_s: int,
        c_p: int,
        n_pair_transform_layer: int,
        c_hidden_mul: int,
        pair_transition_n: int,
        c_hidden_ipa: int,
        n_head_ipa: int,
        n_structure_transition_layer: int,
        n_global_token: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, max(n_pair_transform_layer, 1))
        self.net = [
            LatentTransformerBlock(
                c_s,
                c_p,
                c_hidden_mul,
                pair_transition_n,
                c_hidden_ipa,
                n_head_ipa,
                n_structure_transition_layer,
                key=k,
            )
            for k in keys[:n_pair_transform_layer]
        ]
        self.n_global_token = n_global_token

    def __call__(
        self,
        si: Float[Array, "n c_s"],
        zij: Float[Array, "n n c_p"],
        mask: Float[Array, " n"],
    ) -> tuple[Float[Array, "n c_s"], Float[Array, "n n c_p"]]:
        g = self.n_global_token
        si = jnp.pad(si, ((g, 0), (0, 0)))
        zij = jnp.pad(zij, ((g, 0), (g, 0), (0, 0)))
        # Global tokens are always unmasked: they exist to carry global state.
        mask = jnp.concatenate([jnp.ones((g,), mask.dtype), mask])

        def apply(block: LatentTransformerBlock, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            return block(*carry, mask)

        si, zij = run_blocks(self.net, (si, zij), apply, what="LatentTransformer")
        return si[g:], zij[g:, g:]
