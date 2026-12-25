"""3D rotary positional embeddings for Promera-2's atom and token diffusion transformers."""

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

__all__ = [
    "apply_atom_3d_rope",
    "build_atom_3d_rope",
    "center_3d_rope_positions",
    "masked_3d_rope",
    "mean_noisy_positions_by_token",
]


def center_3d_rope_positions(positions: Float[Array, "... n 3"], mask: Array) -> Float[Array, "... n 3"]:
    """Center coordinate-valid positions before constructing rotary phases, in float32."""
    mask_b = mask.astype(bool)
    pos32 = positions.astype(jnp.float32)
    weights = mask_b[..., None].astype(jnp.float32)
    center = (pos32 * weights).sum(axis=-2, keepdims=True) / jnp.maximum(weights.sum(axis=-2, keepdims=True), 1.0)
    return jnp.where(mask_b[..., None], pos32 - center, 0.0)


def build_atom_3d_rope(
    positions: Float[Array, "... n 3"],
    head_dim: int,
    *,
    spatial_pairs_per_axis: int,
    spatial_base_frequency: float,
    spatial_frequency_scale: float,
) -> tuple[Float[Array, "... n half"], Float[Array, "... n half"]]:
    """Build axis-wise 3D rotary phases of positions `(..., N, 3)` in float32."""
    if head_dim % 2:
        raise ValueError(f"3D RoPE requires an even head_dim, got {head_dim}")
    if positions.shape[-1] != 3:
        raise ValueError(f"3D RoPE positions must end in xyz, got {positions.shape}")
    half_dim = head_dim // 2
    active_pairs = 3 * spatial_pairs_per_axis
    if active_pairs > half_dim:
        raise ValueError(f"3D RoPE requests {active_pairs} rotary pairs but head_dim={head_dim} has only {half_dim}")
    if spatial_base_frequency <= 0 or spatial_frequency_scale <= 0:
        raise ValueError("3D RoPE base frequencies must be positive")

    inv_freq = jnp.float32(spatial_frequency_scale) / (
        jnp.float32(spatial_base_frequency)
        ** (jnp.arange(spatial_pairs_per_axis, dtype=jnp.float32) / max(spatial_pairs_per_axis, 1))
    )
    phases = jnp.einsum("...na,k->...nak", positions.astype(jnp.float32), inv_freq).reshape(
        *positions.shape[:-1], active_pairs
    )
    if active_pairs < half_dim:
        pad_width = [(0, 0)] * (phases.ndim - 1) + [(0, half_dim - active_pairs)]
        phases = jnp.pad(phases, pad_width)
    return jnp.cos(phases), jnp.sin(phases)


def masked_3d_rope(
    positions: Float[Array, "... n 3"],
    mask: Array,
    *,
    head_dim: int,
    spatial_pairs_per_axis: int,
    spatial_base_frequency: float,
    spatial_frequency_scale: float,
) -> tuple[Float[Array, "... n half"], Float[Array, "... n half"]]:
    """Rotary `(cos, sin)` of positions centered on their mask; masked entries get identity rotation."""
    mask_b = mask.astype(bool)
    cos, sin = build_atom_3d_rope(
        center_3d_rope_positions(positions, mask_b),
        head_dim,
        spatial_pairs_per_axis=spatial_pairs_per_axis,
        spatial_base_frequency=spatial_base_frequency,
        spatial_frequency_scale=spatial_frequency_scale,
    )
    m = mask_b[..., None]
    return jnp.where(m, cos, jnp.ones_like(cos)), jnp.where(m, sin, jnp.zeros_like(sin))


def apply_atom_3d_rope(
    x: Float[Array, "... n h d"],
    cos: Float[Array, "... n half"],
    sin: Float[Array, "... n half"],
) -> Float[Array, "... n h d"]:
    """Apply precomputed 3D RoPE to `[..., N, H, D]` Q or K."""
    rotary_dim = 2 * cos.shape[-1]
    if rotary_dim > x.shape[-1]:
        raise ValueError(f"rotary dimension {rotary_dim} exceeds head dimension {x.shape[-1]}")
    rotary = x[..., :rotary_dim]
    first, second = jnp.split(rotary, 2, axis=-1)
    rotated_half = jnp.concatenate([-second, first], axis=-1)
    c = jnp.concatenate([cos, cos], axis=-1)[..., None, :].astype(x.dtype)
    s = jnp.concatenate([sin, sin], axis=-1)[..., None, :].astype(x.dtype)
    rotated = rotary * c + rotated_half * s
    if rotary_dim < x.shape[-1]:
        return jnp.concatenate([rotated, x[..., rotary_dim:]], axis=-1)
    return rotated


def mean_noisy_positions_by_token(
    r_noisy: Float[Array, "S N 3"],
    feats: dict[str, Array],
) -> tuple[Float[Array, "S M 3"], Bool[Array, "S M"]]:
    """Mean coordinate of valid atoms per token and mask of tokens with at least one valid atom."""
    r32 = r_noisy.astype(jnp.float32)
    tok_mask = feats["token_pad_mask"].astype(bool)
    if "token_atom_index" in feats and "token_atom_mask" in feats:
        ta_idx = feats["token_atom_index"]
        ta_mask = feats["token_atom_mask"].astype(jnp.float32)
        counts = ta_mask.sum(axis=-1)
        gathered = r32[:, ta_idx] * ta_mask[None, :, :, None]
        token_positions = gathered.sum(axis=-2) / jnp.maximum(counts[None, :, None], 1.0)
    else:
        num_tokens = tok_mask.shape[0]
        atom_mask = feats["atom_pad_mask"].astype(jnp.float32)
        atom_to_token = feats["atom_to_token"]
        counts = jnp.zeros((num_tokens,), dtype=jnp.float32).at[atom_to_token].add(atom_mask)
        sums = jnp.zeros((r32.shape[0], num_tokens, 3), dtype=jnp.float32)
        sums = sums.at[:, atom_to_token].add(r32 * atom_mask[None, :, None])
        token_positions = sums / jnp.maximum(counts[None, :, None], 1.0)
    valid_tokens = jnp.broadcast_to(((counts > 0) & tok_mask)[None, :], (r32.shape[0], tok_mask.shape[0]))
    token_positions = jnp.where(valid_tokens[..., None], token_positions, 0.0)
    return token_positions, valid_tokens
