import functools

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

__all__ = [
    "abs_dihedral",
    "dihedral",
    "distance",
    "flat_bottom",
    "gather_dihedral",
    "reference_norm",
    "union_energy",
    "union_energy_reference",
]

_UNIT = jnp.asarray([1.0, 1.0, 1.0])
_X, _Y, _Z = jnp.eye(3)
# The smallest float32 x with exp(x) > 0 under IEEE gradual underflow: the
# float32 just above -150 ln 2, below which exp rounds to 0 (torch agrees).
_EXP_UNDERFLOW = np.float32(-103.97207641601562)


def distance(coords: Float[Array, "n 3"], index: Int[Array, "2 p"], mask: Bool[Array, " p"]) -> Float[Array, " p"]:
    r = coords[index[0]] - coords[index[1]]
    r = jnp.where(mask[:, None], r, _UNIT)
    return jnp.linalg.norm(r, axis=-1)


def _dihedral_arccos(
    r_ij: Float[Array, "p 3"], r_kj: Float[Array, "p 3"], r_kl: Float[Array, "p 3"]
) -> Float[Array, " p"]:
    n_ijk = jnp.cross(r_ij, r_kj)
    n_jkl = jnp.cross(r_kj, r_kl)
    n_ijk_norm = jnp.linalg.norm(n_ijk, axis=-1)
    n_jkl_norm = jnp.linalg.norm(n_jkl, axis=-1)
    sign_phi = jnp.sign(jnp.sum(r_kj * jnp.cross(n_ijk, n_jkl), axis=-1))
    cos = jnp.sum(n_ijk * n_jkl, axis=-1) / (n_ijk_norm * n_jkl_norm)
    return sign_phi * jnp.arccos(jnp.clip(cos, -1 + 1e-8, 1 - 1e-8))


def _dihedral_atan2(
    r_ij: Float[Array, "p 3"], r_kj: Float[Array, "p 3"], r_kl: Float[Array, "p 3"]
) -> Float[Array, " p"]:
    """The same torsion, well conditioned everywhere except collinear triples."""
    n_ijk = jnp.cross(r_ij, r_kj)
    n_jkl = jnp.cross(r_kj, r_kl)
    r_kj_hat = r_kj / jnp.linalg.norm(r_kj, axis=-1, keepdims=True)
    sin = jnp.sum(r_kj_hat * jnp.cross(n_ijk, n_jkl), axis=-1)
    cos = jnp.sum(n_ijk * n_jkl, axis=-1)
    return jnp.arctan2(sin, cos)


@jax.custom_jvp
def dihedral(r_ij: Float[Array, "p 3"], r_kj: Float[Array, "p 3"], r_kl: Float[Array, "p 3"]) -> Float[Array, " p"]:
    return _dihedral_arccos(r_ij, r_kj, r_kl)


@dihedral.defjvp
def _dihedral_jvp(primals: tuple[Array, Array, Array], tangents: tuple[Array, Array, Array]) -> tuple[Array, Array]:
    _, d_phi = jax.jvp(_dihedral_atan2, primals, tangents)
    return _dihedral_arccos(*primals), d_phi


def gather_dihedral(
    coords: Float[Array, "n 3"], index: Int[Array, "4 p"], mask: Bool[Array, " p"]
) -> Float[Array, " p"]:
    """Signed torsion of each indexed quadruple; padded entries read a dummy pi/2."""
    x_i, x_j, x_k, x_l = (coords[index[a]] for a in range(4))
    m = mask[:, None]
    r_ij = jnp.where(m, x_i - x_j, _X)
    r_kj = jnp.where(m, x_k - x_j, _Y)
    r_kl = jnp.where(m, x_k - x_l, _Z)
    return dihedral(r_ij, r_kj, r_kl)


def abs_dihedral(phi: Float[Array, " p"]) -> Float[Array, " p"]:
    return jnp.where(phi < 0, -phi, phi)


def flat_bottom(
    value: Float[Array, "*p"],
    lower: Float[Array, "*p"] | float,
    upper: Float[Array, "*p"] | float,
    mask: Bool[Array, "*p"] | bool,
) -> Float[Array, "*p"]:
    energy = jnp.where(value < lower, lower - value, 0.0)
    energy = jnp.where(value > upper, value - upper, energy)
    return jnp.where(mask, energy, 0.0)


def _union_softmax(
    energy: Float[Array, " p"],
    lam: Float[Array, ""],
    union_index: Int[Array, " p"],
    mask: Bool[Array, " p"],
    n_union: int,
) -> Float[Array, " p"]:
    """Normalizes pair weights within each union using a max shift to avoid underflow."""
    logits = jnp.where(mask, -lam * energy, -jnp.inf)
    peak = jax.ops.segment_max(logits, union_index, n_union)
    empty = (peak < _EXP_UNDERFLOW)[union_index]
    peak = jax.lax.stop_gradient(jnp.where(jnp.isfinite(peak), peak, 0.0))
    shifted = jnp.exp(logits - peak[union_index])
    s = shifted / jax.ops.segment_sum(shifted, union_index, n_union)[union_index]
    return jnp.where(empty | ~mask, 0.0, s)


def union_energy(
    energy: Float[Array, " p"],
    lam: Float[Array, ""],
    union_index: Int[Array, " p"],
    mask: Bool[Array, " p"],
    n_union: int,
) -> Float[Array, ""]:
    s = _union_softmax(energy, lam, union_index, mask, n_union)
    return jnp.sum(jnp.where(mask, energy * s, 0.0))


@functools.partial(jax.custom_vjp, nondiff_argnums=(4,))
def union_energy_reference(
    energy: Float[Array, " p"],
    lam: Float[Array, ""],
    union_index: Int[Array, " p"],
    mask: Bool[Array, " p"],
    n_union: int,
) -> Float[Array, ""]:
    return union_energy(energy, lam, union_index, mask, n_union)


def _union_reference_fwd(
    energy: Array, lam: Array, union_index: Array, mask: Array, n_union: int
) -> tuple[Array, tuple[Array, ...]]:
    s = _union_softmax(energy, lam, union_index, mask, n_union)
    weighted = jnp.where(mask, energy * s, 0.0)
    f = jax.ops.segment_sum(weighted, union_index, n_union)[union_index]
    return jnp.sum(weighted), (energy, lam, s, f, mask)


def _union_reference_bwd(n_union: int, residuals: tuple[Array, ...], g: Array) -> tuple[Array, Array, None, None]:
    del n_union
    energy, lam, s, f, mask = residuals
    d_energy = jnp.where(mask, g * s * (1 + lam * (energy - f)), 0.0)
    return d_energy, jnp.zeros_like(lam), None, None


union_energy_reference.defvjp(_union_reference_fwd, _union_reference_bwd)


@jax.custom_vjp
def reference_norm(r: Float[Array, "f t 3"], mask: Float[Array, "f t"]) -> Float[Array, "f t"]:
    return jnp.linalg.norm(r, axis=-1)


def _reference_norm_fwd(r: Array, mask: Array) -> tuple[Array, tuple[Array, Array, Array]]:
    norm = jnp.linalg.norm(r, axis=-1)
    return norm, (r, norm, mask)


def _reference_norm_bwd(residuals: tuple[Array, Array, Array], g: Array) -> tuple[Array, None]:
    r, norm, mask = residuals
    r_hat0 = r[0] / norm[0][:, None] * mask[0][:, None]
    d_r = jnp.zeros_like(r).at[0].set(jnp.sum(g, axis=0)[:, None] * r_hat0)
    return d_r, None


reference_norm.defvjp(_reference_norm_fwd, _reference_norm_bwd)
