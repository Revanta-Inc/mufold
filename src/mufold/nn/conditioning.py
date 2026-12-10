import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.nn.precision import BF16_PAIR_ABOVE, autocast, env_threshold
from mufold.nn.transition import Transition

__all__ = ["FourierEmbedding", "PairwiseConditioning", "SingleConditioning"]


class FourierEmbedding(eqx.Module):
    proj: Linear
    fp32_phase: bool = eqx.field(static=True)

    def __init__(self, dim: int, *, fp32_phase: bool = True, key: PRNGKeyArray) -> None:
        self.proj = Linear(1, dim, key=key, initializer="normal")
        self.fp32_phase = fp32_phase

    def __call__(self, times: Float[Array, " S"]) -> Float[Array, "S d"]:
        if not self.fp32_phase:
            return jnp.cos(2 * math.pi * self.proj(times[:, None]))
        with autocast(None):
            return jnp.cos(2 * math.pi * self.proj(times[:, None].astype(jnp.float32)))


class SingleConditioning(eqx.Module):
    norm_single: LayerNorm
    single_embed: Linear
    fourier_embed: FourierEmbedding
    norm_fourier: LayerNorm
    fourier_to_single: Linear
    transitions: list[Transition]

    def __init__(
        self,
        s_input_dim: int,
        token_s: int = 384,
        dim_fourier: int = 256,
        num_transitions: int = 2,
        transition_expansion_factor: int = 2,
        *,
        fp32_phase: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 3 + num_transitions)
        input_dim = token_s + s_input_dim
        self.norm_single = LayerNorm(input_dim)
        self.single_embed = linear(input_dim, 2 * token_s, keys[0], bias=True)
        self.fourier_embed = FourierEmbedding(dim_fourier, fp32_phase=fp32_phase, key=keys[1])
        self.norm_fourier = LayerNorm(dim_fourier)
        self.fourier_to_single = linear(dim_fourier, 2 * token_s, keys[2])
        self.transitions = [Transition(2 * token_s, transition_expansion_factor * 2 * token_s, key=k) for k in keys[3:]]

    def __call__(self, times: Float[Array, " S"], s_trunk: Array, s_inputs: Array) -> Float[Array, "S n c"]:
        """`times` may be `[1]` (one level shared by every sample): the result then has a size-1 sample axis that
        broadcasts.
        """
        s = self.single_embed(self.norm_single(jnp.concatenate([s_trunk, s_inputs], axis=-1)))
        normed_fourier = self.norm_fourier(self.fourier_embed(times))
        s = self.fourier_to_single(normed_fourier)[:, None, :] + s[None]
        for transition in self.transitions:
            s = transition(s) + s
        return s


class PairwiseConditioning(eqx.Module):
    dim_pairwise_init_proj: list  # nn.Sequential(LayerNorm, LinearNoBias)
    transitions: list[Transition]

    def __init__(
        self,
        token_z: int,
        dim_token_rel_pos_feats: int,
        num_transitions: int = 2,
        transition_expansion_factor: int = 2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 1 + num_transitions)
        c_in = token_z + dim_token_rel_pos_feats
        self.dim_pairwise_init_proj = [LayerNorm(c_in), linear(c_in, token_z, keys[0])]
        self.transitions = [Transition(token_z, transition_expansion_factor * token_z, key=k) for k in keys[1:]]

    def __call__(
        self,
        z_trunk: Array,
        relpos: Array | None,
        *,
        relpos_slice: Callable[[Array | int, int], Array] | None = None,
        row_chunk: int | None = None,
    ) -> Array:
        if relpos is None and relpos_slice is None:
            raise ValueError("either relpos or relpos_slice must be provided")

        def slab(z_sl: Array, rel_sl: Array) -> Array:
            z = jnp.concatenate([z_sl, rel_sl], axis=-1)
            for layer in self.dim_pairwise_init_proj:
                z = layer(z)
            for transition in self.transitions:
                z = transition(z) + z
            return z

        if z_trunk.ndim != 3:
            assert relpos is not None
            return slab(z_trunk, relpos)

        n, _, c_z = z_trunk.shape
        c_in = self.dim_pairwise_init_proj[1].in_features
        if row_chunk is None:
            if n <= env_threshold("MUFOLD_BF16_PAIR_ABOVE", BF16_PAIR_ABOVE):
                row_chunk = n
            else:
                per_row = n * max(c_in, 4 * c_z) * 4
                raw = max(1, (64 << 20) // max(1, per_row))
                row_chunk = min(n, 1 << (raw.bit_length() - 1))
        if relpos is not None:
            get_rel: Callable[[Array | int, int], Array] = lambda i0, sz: jax.lax.dynamic_slice_in_dim(  # noqa: E731
                relpos, i0, sz, axis=0
            )
        else:
            assert relpos_slice is not None
            get_rel = relpos_slice

        if n <= row_chunk:
            rel = relpos if relpos is not None else get_rel(0, n)
            return slab(z_trunk, rel)

        full = (n // row_chunk) * row_chunk
        starts = jnp.arange(0, full, row_chunk, dtype=jnp.int32)

        def body(i0: Array) -> Array:
            z_sl = jax.lax.dynamic_slice_in_dim(z_trunk, i0, row_chunk, axis=0)
            return slab(z_sl, get_rel(i0, row_chunk))

        out = jax.lax.map(jax.checkpoint(body, prevent_cse=False), starts).reshape(full, n, -1)
        if full != n:
            rel_tail = relpos[full:] if relpos is not None else get_rel(full, n - full)
            out = jnp.concatenate((out, slab(z_trunk[full:], rel_tail)), axis=0)
        return out
