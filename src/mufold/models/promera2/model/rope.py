"""3D rotary positional embeddings for Promera-2's atom and token diffusion transformers."""

import functools

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from mufold.models.promera2.config import RoPEConfig

__all__ = ["Rope", "hpf_apply_3d_rope", "mean_position_by_token", "rope_3d"]

type Rope = tuple[Array, Array]  # float32 (cos, sin), each [..., n, head_dim / 2]


def rope_3d(positions: Float[Array, "... n 3"], mask: Array, head_dim: int, cfg: RoPEConfig) -> Rope:
    """Rotary phases of positions centered on their masked mean. Masked entries get the identity rotation."""
    mask = mask.astype(bool)[..., None]
    positions = positions.astype(jnp.float32)
    weights = mask.astype(jnp.float32)
    center = (positions * weights).sum(-2, keepdims=True) / jnp.maximum(weights.sum(-2, keepdims=True), 1.0)
    centered = jnp.where(mask, positions - center, 0.0)

    pairs = cfg.spatial_pairs_per_axis
    exponents = jnp.arange(pairs, dtype=jnp.float32) / pairs
    frequencies = jnp.float32(cfg.spatial_frequency_scale) / jnp.float32(cfg.spatial_base_frequency) ** exponents
    phases = (centered[..., None] * frequencies).reshape(*centered.shape[:-1], 3 * pairs)
    # Rotary pairs beyond the three axes keep a zero phase.
    unused = head_dim // 2 - 3 * pairs
    phases = jnp.pad(phases, [(0, 0)] * (phases.ndim - 1) + [(0, unused)])
    return jnp.cos(phases), jnp.sin(phases)


@functools.partial(jax.jit, inline=False)
def hpf_apply_3d_rope(
    x: Float[Array, "... n h d"], cos: Float[Array, "... n half"], sin: Float[Array, "... n half"]
) -> Float[Array, "... n h d"]:
    """Half-split rotation of queries or keys, kept as a named call that highpairformer can match and fuse."""
    first, second = jnp.split(x, 2, axis=-1)
    c, s = (y[..., None, :].astype(x.dtype) for y in (cos, sin))
    return jnp.concatenate([first * c - second * s, second * c + first * s], axis=-1)


def mean_position_by_token(r: Float[Array, "S N 3"], feats: dict[str, Array]) -> tuple[Float[Array, "S M 3"], Array]:
    """Each token's mean atom position, and the mask `[M]` of real tokens with at least one atom."""
    r = r.astype(jnp.float32)
    # `mufold.nn.atoms` averages with an epsilon in the denominator, which the rotary frequencies would amplify.
    if "token_atom_index" in feats:
        mask = feats["token_atom_mask"].astype(jnp.float32)
        counts = mask.sum(-1)
        sums = (r[:, feats["token_atom_index"]] * mask[..., None]).sum(-2)
    else:
        mask, owner = feats["atom_pad_mask"].astype(jnp.float32), feats["atom_to_token"]
        n_tokens = feats["token_pad_mask"].shape[0]
        counts = jnp.zeros((n_tokens,), jnp.float32).at[owner].add(mask)
        sums = jnp.zeros((len(r), n_tokens, 3), jnp.float32).at[:, owner].add(r * mask[:, None])
    return sums / jnp.maximum(counts, 1.0)[:, None], (counts > 0) & feats["token_pad_mask"].astype(bool)
