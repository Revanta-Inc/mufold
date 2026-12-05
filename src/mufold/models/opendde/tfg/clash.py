from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

SOFT = 0.85
HARD = 0.75
W_REFINE = 20.0
W_SEARCH = 10.0

_BLOCK_M = 64
_BLOCK_N = 128

__all__ = [
    "HARD",
    "SOFT",
    "W_REFINE",
    "W_SEARCH",
    "cdist_distance",
    "clash_terms",
    "nearest_fixed_distance",
    "rodrigues",
    "skew_matrix",
]


def skew_matrix(w: Float[Array, "... 3"]) -> Float[Array, "... 3 3"]:
    """Map rotation vectors ``w`` to skew-symmetric ``3 x 3`` matrices."""
    z = jnp.zeros_like(w[..., 0])
    return jnp.stack(
        [
            jnp.stack([z, -w[..., 2], w[..., 1]], axis=-1),
            jnp.stack([w[..., 2], z, -w[..., 0]], axis=-1),
            jnp.stack([-w[..., 1], w[..., 0], z], axis=-1),
        ],
        axis=-2,
    )


def rodrigues(w: Float[Array, "... 3"]) -> Float[Array, "... 3 3"]:
    theta_sq = jnp.sum(w * w, axis=-1)
    small = theta_sq < 1e-10
    safe_theta_sq = jnp.where(small, 1.0, theta_sq)
    theta = jnp.sqrt(safe_theta_sq)
    a = jnp.where(small, 1.0 - theta_sq / 6.0, jnp.sin(theta) / theta)
    b = jnp.where(small, 0.5 - theta_sq / 24.0, (1.0 - jnp.cos(theta)) / safe_theta_sq)
    k = skew_matrix(w)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=w.dtype), k.shape)
    return eye + a[..., None, None] * k + b[..., None, None] * jnp.matmul(k, k)


def cdist_distance(x: Float[Array, "... 3"], b: Float[Array, "... 3"]) -> Float[Array, "..."]:
    """Accumulates squared distances in the order (dx² + dz²) + dy²."""
    diff = x - b
    sq = diff * diff
    return jnp.sqrt((sq[..., 0] + sq[..., 2]) + sq[..., 1])


def _pad_atoms(
    coords: Float[Array, "n 3"],
    radii: Float[Array, " n"],
    block: int,
) -> tuple[Float[Array, "nb block 3"], Float[Array, "nb block"], Bool[Array, "nb block"]]:
    n = coords.shape[0]
    rem = n % block
    pad = (block - rem) % block
    if pad:
        coords = jnp.pad(coords, ((0, pad), (0, 0)))
        radii = jnp.pad(radii, (0, pad))
    mask = jnp.arange(n + pad) < n
    nb = (n + pad) // block
    return coords.reshape(nb, block, 3), radii.reshape(nb, block), mask.reshape(nb, block)


def _clash_single_pose(
    x: Float[Array, "m 3"],
    ra: Float[Array, " m"],
    b: Float[Array, "n 3"],
    rb: Float[Array, " n"],
    x_old: Float[Array, "m 3"] | None,
    *,
    with_grad: bool,
) -> tuple[Float[Array, ""], Float[Array, ""], Bool[Array, ""] | None, Float[Array, "m 3"] | None]:
    """Clash terms for one moving cloud ``x`` against one fixed cloud ``b``, tiled over ``(m, n)``."""
    m = x.shape[0]
    x_blk, ra_blk, m_blk = _pad_atoms(x, ra, _BLOCK_M)
    b_blk, rb_blk, n_blk = _pad_atoms(b, rb, _BLOCK_N)
    has_old = x_old is not None
    if has_old:
        assert x_old is not None
        xo_blk, _, _ = _pad_atoms(x_old, ra, _BLOCK_M)
    else:
        xo_blk = x_blk

    def m_step(
        carry: tuple[Array, Array, Array],
        m_tile: tuple[Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array], Array]:
        clash_acc, depth_acc, new_acc = carry
        xt, rat, mt, xot = m_tile  # [BM, 3], [BM], [BM], [BM, 3]

        def n_step(
            inner: tuple[Array, Array, Array, Array],
            n_tile: tuple[Array, Array, Array],
        ) -> tuple[tuple[Array, Array, Array, Array], None]:
            c_acc, d_acc, nw_acc, g_acc = inner
            bt, rbt, nt = n_tile  # [BN, 3], [BN], [BN]
            valid = mt[:, None] & nt[None, :]
            rs = rat[:, None] + rbt[None, :]
            d_raw = cdist_distance(xt[:, None, :], bt[None, :, :])
            d = jnp.maximum(d_raw, 1e-6)
            overlap = jnp.where(valid, jnp.maximum(SOFT * rs - d, 0.0), 0.0)
            c_acc = c_acc + jnp.sum(overlap * overlap)
            sev_depth = jnp.where(valid, jnp.maximum(HARD * rs - d, 0.0), 0.0)
            d_acc = jnp.maximum(d_acc, jnp.max(sev_depth))
            if has_old:
                d_old = jnp.maximum(cdist_distance(xot[:, None, :], bt[None, :, :]), 1e-6)
                fresh = valid & (d < HARD * rs) & (d_old >= HARD * rs)
                nw_acc = nw_acc | jnp.any(fresh)
            if with_grad:
                coeff = jnp.where(valid & (d > 1e-6), -W_REFINE * overlap / d, 0.0)
                total = jnp.sum(coeff, axis=-1)
                pull = jnp.einsum("ij,jc->ic", coeff, bt)
                g_acc = g_acc + (total[:, None] * xt - pull)
            return (c_acc, d_acc, nw_acc, g_acc), None

        init_g = jnp.zeros_like(xt)
        (clash_acc, depth_acc, new_acc, grad_tile), _ = jax.lax.scan(
            n_step,
            (clash_acc, depth_acc, new_acc, init_g),
            (b_blk, rb_blk, n_blk),
        )
        return (clash_acc, depth_acc, new_acc), grad_tile

    init = (jnp.float32(0.0), jnp.float32(0.0), jnp.bool_(False))
    (clash, depth, new_severe), grad_blks = jax.lax.scan(m_step, init, (x_blk, ra_blk, m_blk, xo_blk))
    grad = grad_blks.reshape(-1, 3)[:m] if with_grad else None
    return clash, depth, (new_severe if has_old else None), grad


@functools.partial(jax.jit, static_argnames=("with_grad", "has_old"))
def _clash_batch_jit(
    x: Float[Array, "q m 3"],
    ra: Float[Array, " m"],
    b: Float[Array, "s n 3"],
    rb: Float[Array, " n"],
    inst: Array,
    x_old: Float[Array, "s m 3"],
    *,
    with_grad: bool,
    has_old: bool,
) -> tuple[Float[Array, " q"], Float[Array, " q"], Bool[Array, " q"], Float[Array, "q m 3"]]:
    def one(xq: Array, s: Array) -> tuple[Array, Array, Array, Array]:
        xo = x_old[s] if has_old else None
        c, d, nw, g = _clash_single_pose(xq, ra, b[s], rb, xo, with_grad=with_grad)
        return (
            c,
            d,
            jnp.bool_(False) if nw is None else nw,
            jnp.zeros((1, 3), xq.dtype) if g is None else g,
        )

    return jax.vmap(one)(x, inst)


def clash_terms(
    x: Float[Array, "q m 3"],
    ra: Float[Array, " m"],
    b: Float[Array, "s n 3"],
    rb: Float[Array, " n"],
    inst: Array,
    x_old: Float[Array, "s m 3"] | None = None,
    *,
    with_grad: bool = False,
) -> tuple[Float[Array, " q"], Float[Array, " q"], Bool[Array, " q"] | None, Float[Array, "q m 3"] | None]:
    """Compute clash energy, max severe depth, optional new-severe flag, and optional gradient."""
    x32 = jnp.asarray(x, jnp.float32)
    b32 = jnp.asarray(b, jnp.float32)
    ra32 = jnp.asarray(ra, jnp.float32)
    rb32 = jnp.asarray(rb, jnp.float32)
    inst_i = jnp.asarray(inst, jnp.int32)
    has_old = x_old is not None
    xo32 = jnp.asarray(x_old, jnp.float32) if has_old else jnp.zeros((b32.shape[0], 1, 3), jnp.float32)
    clash, depth, new_sev, grad = _clash_batch_jit(
        x32, ra32, b32, rb32, inst_i, xo32, with_grad=with_grad, has_old=has_old
    )
    return clash, depth, (new_sev if has_old else None), (grad if with_grad else None)


@jax.jit
def nearest_fixed_distance(
    x: Float[Array, "s m 3"],
    b: Float[Array, "s n 3"],
) -> Float[Array, "s m"]:
    """Distance of every moving atom to its nearest fixed atom (tiled, ``cdist`` order)."""

    def one(xs: Array, bs: Array) -> Array:
        m = xs.shape[0]
        dummy_ra = jnp.zeros(m, xs.dtype)
        dummy_rb = jnp.zeros(bs.shape[0], bs.dtype)
        x_blk, _, _ = _pad_atoms(xs, dummy_ra, _BLOCK_M)
        b_blk, _, n_blk = _pad_atoms(bs, dummy_rb, _BLOCK_N)

        def m_step(_: None, xt: Array) -> tuple[None, Array]:
            def n_step(best: Array, n_tile: tuple[Array, Array]) -> tuple[Array, None]:
                bt, nt = n_tile
                d = cdist_distance(xt[:, None, :], bt[None, :, :])
                d = jnp.where(nt[None, :], d, jnp.inf)
                return jnp.minimum(best, jnp.min(d, axis=-1)), None

            best, _ = jax.lax.scan(n_step, jnp.full((_BLOCK_M,), jnp.inf, xs.dtype), (b_blk, n_blk))
            return None, best

        _, mins = jax.lax.scan(m_step, None, x_blk)
        return mins.reshape(-1)[:m]

    return jax.vmap(one)(jnp.asarray(x, jnp.float32), jnp.asarray(b, jnp.float32))
