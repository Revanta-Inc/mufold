import jax
import jax.numpy as jnp
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn.kernels import cuda_dt_op, is_differentiating, mlx_available

__all__ = [
    "augment_coordinates",
    "center_coordinates",
    "random_rotations",
    "rotations_from_normals",
    "weighted_rigid_align",
]


def center_coordinates(
    coords: Float[Array, "... N 3"],
    mask: Float[Array, "... N"] | None = None,
    *,
    min_weight: float = 0.0,
    eps: float = 0.0,
) -> Float[Array, "... N 3"]:
    """With a mask, subtracts the weighted atom centroid."""
    if mask is None:
        return coords - coords.mean(axis=-2, keepdims=True)
    weight = mask[..., None]
    denom = jnp.maximum(weight.sum(axis=-2, keepdims=True), min_weight) + eps
    return coords - (coords * weight).sum(axis=-2, keepdims=True) / denom


def augment_coordinates(
    coords: Float[Array, "... N 3"],
    rotation: Float[Array, "... 3 3"],
    translation: Float[Array, "... 3"],
    *,
    mask: Float[Array, "... N"] | None = None,
    min_weight: float = 0.0,
    precision: jax.lax.Precision | None = None,
) -> Float[Array, "... N 3"]:
    """Center, right-multiply by a rotation, and translate; padded atoms are retained."""
    centered = center_coordinates(coords, mask, min_weight=min_weight)
    return jnp.matmul(centered, rotation, precision=precision) + translation[..., None, :]


def rotations_from_normals(normals: Float[Array, "... 4"]) -> Float[Array, "... 3 3"]:
    """Uses four independent standard-normal draws per quaternion."""
    o = normals
    s = jnp.sum(o * o, axis=-1)
    o = o / jnp.where(o[..., 0] < 0, -1.0, 1.0)[..., None] / jnp.sqrt(s)[..., None]
    r, i, j, k = o[..., 0], o[..., 1], o[..., 2], o[..., 3]
    two_s = 2.0 / jnp.sum(o * o, axis=-1)
    m = jnp.stack(
        [
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ],
        axis=-1,
    )
    return m.reshape(*o.shape[:-1], 3, 3)


def random_rotations(key: PRNGKeyArray, n: int) -> Float[Array, "n 3 3"]:
    """A uniform rotation from a normalized quaternion."""
    return rotations_from_normals(jax.random.normal(key, (n, 4)))


def _svd_rotation(cov: Float[Array, "... 3 3"]) -> Float[Array, "... 3 3"]:
    """Proper rotation maximizing ``tr(R^T cov)`` via 3x3 SVD."""
    u, _, vh = jnp.linalg.svd(cov)
    v = jnp.swapaxes(vh, -1, -2)
    rot = jnp.einsum("...ij,...kj->...ik", u, v, precision=jax.lax.Precision.HIGHEST)
    f = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), rot.shape).at[..., -1, -1].set(jnp.linalg.det(rot))
    return jnp.einsum("...ij,...jk,...lk->...il", u, f, v, precision=jax.lax.Precision.HIGHEST)


def _jacobi_largest_eigvec(a: list[list[Array]]) -> tuple[Array, Array, Array, Array]:
    """Leading eigenvector of a pre-scaled symmetric 4x4 matrix via 5 cyclic Jacobi sweeps (pure JAX, MLX-safe)."""
    zeros = jnp.zeros_like(a[0][0])
    ones = jnp.ones_like(a[0][0])
    v = [[ones if i == j else zeros for j in range(4)] for i in range(4)]
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

    def sweep(a: list[list[Array]], v: list[list[Array]]) -> tuple[list[list[Array]], list[list[Array]]]:
        a, v = [row.copy() for row in a], [row.copy() for row in v]
        for p, q in pairs:
            apq = a[p][q]
            active = jnp.abs(apq) > 1e-12
            safe_apq = jnp.where(active, apq, 1.0)
            tau = (a[q][q] - a[p][p]) / (2.0 * safe_apq)
            denom = jnp.abs(tau) + jnp.sqrt(1.0 + tau * tau)
            t = jnp.where(tau >= 0.0, 1.0 / denom, -1.0 / denom)
            t = jnp.where(active, t, 0.0)
            c = jax.lax.rsqrt(1.0 + t * t)
            s = t * c
            a[p][p] = a[p][p] - t * apq
            a[q][q] = a[q][q] + t * apq
            a[p][q] = jnp.where(active, 0.0, apq)
            a[q][p] = a[p][q]
            for r in range(4):
                if r != p and r != q:
                    arp, arq = a[r][p], a[r][q]
                    nrp = c * arp - s * arq
                    nrq = s * arp + c * arq
                    a[r][p] = a[p][r] = nrp
                    a[r][q] = a[q][r] = nrq
            for r in range(4):
                vrp, vrq = v[r][p], v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq
        return a, v

    a, v = jax.lax.fori_loop(0, 5, lambda _, state: sweep(*state), (a, v))

    best = a[0][0]
    q0, q1, q2, q3 = v[0][0], v[1][0], v[2][0], v[3][0]
    for col in (1, 2, 3):
        dc = a[col][col]
        take = dc > best
        best = jnp.where(take, dc, best)
        q0 = jnp.where(take, v[0][col], q0)
        q1 = jnp.where(take, v[1][col], q1)
        q2 = jnp.where(take, v[2][col], q2)
        q3 = jnp.where(take, v[3][col], q3)
    return q0, q1, q2, q3


def _horn_rotation(cov: Float[Array, "... 3 3"]) -> Float[Array, "... 3 3"]:
    """Proper rotation maximizing `tr(R^T cov)` via Horn's 4x4 eigensystem (`eigh` off MLX, 5-sweep Jacobi on MLX)."""
    # Pre-scale cov into [-1, 1] by division (avoiding subnormal 1/1e38 underflow under FTZ)
    # so the Davenport matrix entries stay bounded in [-3, 3] and never overflow float32.
    cov_scale = jnp.max(jnp.abs(cov), axis=(-2, -1))
    degenerate = cov_scale < 1e-30
    safe_scale = jnp.where(degenerate, 1.0, cov_scale)
    cov_s = jnp.where(degenerate[..., None, None], 0.0, cov / safe_scale[..., None, None])
    c00, c01, c02 = cov_s[..., 0, 0], cov_s[..., 0, 1], cov_s[..., 0, 2]
    c10, c11, c12 = cov_s[..., 1, 0], cov_s[..., 1, 1], cov_s[..., 1, 2]
    c20, c21, c22 = cov_s[..., 2, 0], cov_s[..., 2, 1], cov_s[..., 2, 2]

    # Symmetric 4x4 Davenport/Horn matrix.
    k01, k02, k03 = c21 - c12, c02 - c20, c10 - c01
    k12, k13, k23 = c01 + c10, c02 + c20, c12 + c21
    m00, m11, m22, m33 = c00 + c11 + c22, c00 - c11 - c22, -c00 + c11 - c22, -c00 - c11 + c22
    rows: list[list[Array]] = [
        [m00, k01, k02, k03],
        [k01, m11, k12, k13],
        [k02, k12, m22, k23],
        [k03, k13, k23, m33],
    ]

    if not mlx_available():
        # On CUDA/CPU, `jnp.linalg.eigh` solves the 4x4 symmetric eigensystem in a single
        # cuSOLVER/LAPACK op rather than unrolling 32 scalar arrays through a 5-sweep Jacobi loop.
        mat = jnp.stack([jnp.stack(row, axis=-1) for row in rows], axis=-2)
        eye4 = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), mat.shape)
        _, vecs = jnp.linalg.eigh(jnp.where(degenerate[..., None, None], eye4, mat))
        q = vecs[..., :, -1]
        q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    else:
        q0, q1, q2, q3 = _jacobi_largest_eigvec(rows)

    inv_n = jax.lax.rsqrt(jnp.maximum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 1e-30))
    w, x, y, z = q0 * inv_n, q1 * inv_n, q2 * inv_n, q3 * inv_n
    rot = jnp.stack(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(*cov.shape[:-2], 3, 3)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), rot.shape)
    return jnp.where(degenerate[..., None, None], eye, rot)


@jax.custom_vjp
def _kabsch_rotation(cov: Float[Array, "... 3 3"]) -> Float[Array, "... 3 3"]:
    return _horn_rotation(cov)


def _kabsch_rotation_fwd(
    cov: Float[Array, "... 3 3"],
) -> tuple[Float[Array, "... 3 3"], tuple[Float[Array, "... 3 3"], Float[Array, "... 3 3"]]]:
    rot = _horn_rotation(cov)
    return rot, (cov, rot)


def _kabsch_rotation_bwd(
    res: tuple[Float[Array, "... 3 3"], Float[Array, "... 3 3"]], g_rot: Float[Array, "... 3 3"]
) -> tuple[Float[Array, "... 3 3"]]:
    # Implicit VJP of `R^T C = S = S^T` at forward `rot`: `[M omega]_x = R^T dC - dC^T R`, `M = tr(S) I - S`.
    cov, rot = res
    cov_scale = jnp.max(jnp.abs(cov), axis=(-2, -1))
    degenerate = cov_scale < 1e-30
    safe_scale = jnp.where(degenerate, 1.0, cov_scale)
    cov_s = jnp.where(degenerate[..., None, None], 0.0, cov / safe_scale[..., None, None])

    s = jnp.einsum("...ji,...jk->...ik", rot, cov_s, precision=jax.lax.Precision.HIGHEST)
    s = 0.5 * (s + jnp.swapaxes(s, -1, -2))
    a = s[..., 1, 1] + s[..., 2, 2]
    b = s[..., 0, 0] + s[..., 2, 2]
    c = s[..., 0, 0] + s[..., 1, 1]
    d, e, f = -s[..., 0, 1], -s[..., 0, 2], -s[..., 1, 2]

    c00 = b * c - f * f
    c01 = e * f - d * c
    c02 = d * f - b * e
    c11 = a * c - e * e
    c12 = d * e - a * f
    c22 = a * b - d * d
    det = a * c00 + d * c01 + e * c02
    singular = degenerate | (det <= 1e-6)
    scale_factor = jnp.where(singular, 0.0, 1.0 / jnp.where(singular, 1.0, det)) / safe_scale

    rt_g = jnp.einsum("...ji,...jk->...ik", rot, g_rot, precision=jax.lax.Precision.HIGHEST)
    r0 = rt_g[..., 2, 1] - rt_g[..., 1, 2]
    r1 = rt_g[..., 0, 2] - rt_g[..., 2, 0]
    r2 = rt_g[..., 1, 0] - rt_g[..., 0, 1]
    u0 = (c00 * r0 + c01 * r1 + c02 * r2) * scale_factor
    u1 = (c01 * r0 + c11 * r1 + c12 * r2) * scale_factor
    u2 = (c02 * r0 + c12 * r1 + c22 * r2) * scale_factor

    zeros = jnp.zeros_like(u0)
    skew = jnp.stack(
        [
            jnp.stack([zeros, -u2, u1], axis=-1),
            jnp.stack([u2, zeros, -u0], axis=-1),
            jnp.stack([-u1, u0, zeros], axis=-1),
        ],
        axis=-2,
    )
    return (jnp.einsum("...ij,...jk->...ik", rot, skew, precision=jax.lax.Precision.HIGHEST),)


_kabsch_rotation.defvjp(_kabsch_rotation_fwd, _kabsch_rotation_bwd)


def weighted_rigid_align(
    true_coords: Float[Array, "... N 3"],
    pred_coords: Float[Array, "... N 3"],
    weights: Float[Array, "... N"],
    mask: Float[Array, "... N"],
    *,
    stop_alignment_gradient: bool = True,
    min_weight: float = 0.0,
    precision: jax.lax.Precision | None = None,
) -> Float[Array, "... N 3"]:
    def _ref(tc: Array, pc: Array, wt: Array, mk: Array) -> Array:
        w = (mk * wt)[..., None]
        denom = jnp.maximum(w.sum(axis=-2, keepdims=True), min_weight)
        true_centroid = (tc * w).sum(axis=-2, keepdims=True) / denom
        pred_centroid = (pc * w).sum(axis=-2, keepdims=True) / denom
        true_c = tc - true_centroid
        pred_c = pc - pred_centroid
        cov = jnp.einsum("...ni,...nj->...ij", w * pred_c, true_c, precision=precision).astype(jnp.float32)
        rot = _kabsch_rotation(cov)
        if stop_alignment_gradient:
            rot = jax.lax.stop_gradient(rot)
            pred_centroid = jax.lax.stop_gradient(pred_centroid)
        return jnp.einsum("...ni,...ji->...nj", true_c, rot, precision=precision) + pred_centroid

    fused = (
        precision in (None, jax.lax.Precision.HIGHEST)
        and not is_differentiating()
        and true_coords.ndim >= 2
        and true_coords.shape[-1] == 3
        and true_coords.shape == pred_coords.shape
    )
    if fused and (align_fn := cuda_dt_op("supports_weighted_rigid_align", "weighted_rigid_align")) is not None:
        out = align_fn(true_coords, pred_coords, weights, mask, min_weight=min_weight, fallback=_ref)
        return out.astype(true_coords.dtype)
    if fused and mlx_available():
        out = hpf_jax.weighted_rigid_align(true_coords, pred_coords, weights * mask, min_weight=min_weight)
        return out.astype(true_coords.dtype)
    return _ref(true_coords, pred_coords, weights, mask)
