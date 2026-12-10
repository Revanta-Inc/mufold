from functools import partial

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.atoms import single_to_keys
from mufold.nn.diffusion_transformer import (
    AdaLN,
    ConditionedTransitionBlock,
    DiffusionTransformer,
    DiffusionTransformerLayer,
    LayerCondition,
)

__all__ = [
    "AdaLN",
    "AtomTransformer",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerLayer",
    "LayerCondition",
    "diffusion_transformer",
]


def diffusion_transformer(
    depth: int,
    heads: int,
    dim: int,
    dim_single_cond: int,
    *,
    fp32_conditions: bool = False,
    key: PRNGKeyArray,
) -> DiffusionTransformer:
    return DiffusionTransformer(
        depth,
        heads,
        dim,
        dim_single_cond,
        None,
        compute_pair_bias=False,
        fp32_attention=True,
        fp32_conditions=fp32_conditions,
        key=key,
    )


def _window_keys(x: Array, n_atoms: int, W: int, H: int) -> Array:
    """``[..., K, W, D]`` query windows -> ``[..., K, H, D]`` key windows."""
    flat = x.reshape(*x.shape[:-3], n_atoms, x.shape[-1])
    return single_to_keys(flat, None, W, H)


class AtomTransformer(eqx.Module):
    """Windowed atom attention: ``W``-atom query blocks against ``H``-atom key windows."""

    diffusion_transformer: DiffusionTransformer
    attn_window_queries: int = eqx.field(static=True)
    attn_window_keys: int = eqx.field(static=True)

    def __init__(
        self,
        attn_window_queries: int,
        attn_window_keys: int,
        *,
        dim: int,
        dim_single_cond: int,
        depth: int,
        heads: int,
        fp32_conditions: bool = False,
        key: PRNGKeyArray,
    ) -> None:
        self.attn_window_queries = attn_window_queries
        self.attn_window_keys = attn_window_keys
        self.diffusion_transformer = diffusion_transformer(
            depth, heads, dim, dim_single_cond, fp32_conditions=fp32_conditions, key=key
        )

    def pair_biases(self, bias: Float[Array, "K W H c"]) -> Array:
        """`[K, W, H, depth * heads]` (as DiffusionConditioning builds it) -> `[depth, K, heads, W, H]`, shared by every
        sample.
        """
        return self.diffusion_transformer.pair_biases(bias)

    def conditions(self, c: Float[Array, "N D"]) -> LayerCondition | None:
        """Every layer's adaptive-norm modulation and gates on a fixed `c`, per window: `[depth, K, W, ...]`, broadcast
        against the samples.
        """
        n = c.shape[-2]
        return self.diffusion_transformer.conditions(
            c.reshape(n // self.attn_window_queries, self.attn_window_queries, -1)
        )

    def __call__(
        self,
        q: Float[Array, "*S N D"],
        c: Float[Array, "N D"] | None,
        biases: Array,
        mask: Float[Array, " N"],
        conditions: LayerCondition | None = None,
        *,
        bias_includes_mask: bool = False,
        atom_dt_bundle: object | None = None,
    ) -> Float[Array, "*S N D"]:
        """`q` may carry leading sample axes; `c` and `mask` are shared by all samples. `conditions` (`conditions`)
        replaces `c`, which is then unused.
        """
        W, H = self.attn_window_queries, self.attn_window_keys
        *lead, n, d = q.shape
        k = n // W
        to_keys = partial(_window_keys, n_atoms=n, W=W, H=H)
        s = None
        if conditions is None:
            assert c is not None
            s = c.reshape(k, W, -1)
        out = self.diffusion_transformer(
            q.reshape(*lead, k, W, d),
            s,
            biases,
            mask.reshape(k, W).astype(jnp.float32),
            to_keys,
            conditions,
            atom_dt_bundle=atom_dt_bundle,
            atom_window=(W, H),
            bias_includes_mask=bias_includes_mask,
        )
        return out.reshape(*lead, n, d)
