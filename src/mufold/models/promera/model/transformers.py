import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.atoms import indexing_matrix, single_to_keys
from mufold.nn.diffusion_transformer import (
    AdaLN,
    ConditionedTransitionBlock,
    DiffusionTransformer,
    DiffusionTransformerLayer,
    LayerCondition,
    TransitionCondition,
    swiglu,
)

__all__ = [
    "AdaLN",
    "AtomTransformer",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "DiffusionTransformerLayer",
    "LayerCondition",
    "TransitionCondition",
    "indexing_matrix",
    "single_to_keys",
    "swiglu",
]


class AtomTransformer(eqx.Module):
    """Windowed atom attention: 32-atom query blocks against 128-atom key windows."""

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
        dim_pairwise: int,
        depth: int,
        heads: int,
        key: PRNGKeyArray,
    ) -> None:
        self.attn_window_queries = attn_window_queries
        self.attn_window_keys = attn_window_keys
        self.diffusion_transformer = DiffusionTransformer(
            depth,
            heads,
            dim,
            dim_single_cond,
            dim_pairwise,
            fp32_attention=True,
            fp32_residual=True,
            fp32_conditions=True,
            key=key,
        )

    def pair_biases(self, p: Float[Array, "K W H c"], n_samples: int, *, broadcast: bool = False) -> Array:
        biases = self.diffusion_transformer.pair_biases(p)  # [depth, K, h, W, H]
        if not self.diffusion_transformer.layers:
            return biases
        depth, K = biases.shape[:2]
        if broadcast:
            return jnp.broadcast_to(biases[:, None], (depth, n_samples, K, *biases.shape[2:]))
        rep = jnp.repeat(biases, n_samples, axis=1)  # index j -> window j // n_samples
        return rep.reshape(depth, n_samples, K, *biases.shape[2:])

    def conditions(self, c: Float[Array, "N D"]) -> LayerCondition | None:
        """Every layer's conditioning on a fixed `c`, per window and without a sample axis: `[depth, K, W, ...]`,
        broadcast against the samples.
        """
        N = c.shape[-2]
        W = self.attn_window_queries
        return self.diffusion_transformer.conditions(c.reshape(N // W, W, -1))

    def __call__(
        self,
        q: Float[Array, "S N D"],
        c: Float[Array, "S N D"] | None,
        biases: Array,
        mask: Float[Array, " N"],
        matrix: Array,
        conditions: LayerCondition | None = None,
    ) -> Float[Array, "S N D"]:
        """`conditions` (:meth:`conditions`) replaces `c`, which is then unused."""
        W, H = self.attn_window_queries, self.attn_window_keys
        S, N, D = q.shape
        K = N // W
        q = q.reshape(S, K, W, D)
        if conditions is None:
            assert c is not None
            c = jnp.broadcast_to(c, (S, N, c.shape[-1])).reshape(S, K, W, -1)
        mask = jnp.broadcast_to(mask, (S, N)).reshape(S, K, W)

        def to_keys(x: Array) -> Array:
            return single_to_keys(x.reshape(S, N, -1), matrix, W, H)

        q = self.diffusion_transformer(q, c, biases, mask, to_keys, conditions)
        return q.reshape(S, N, D)
