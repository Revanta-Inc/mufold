"""Doubly-calibrated biophysical amino-acid RKHS basis, asymmetric asinh warp, and Matérn-5/2 kernels.

Constructs a rarity-debiased amino-acid feature basis over ``mufold.alphabet.AMINO_ACIDS`` by combining:
  1. Correlation-normalized BLOSUM62 + isotropic floor (eliminating rarity-diagonal variance inflation on C/W).
  2. Sinkhorn-in-RKHS alternating projection enforcing both exact ``pi_0``-ANOVA centering
     (``E_{a ~ pi_0}[phi1[a]] = 0``) and unit marginal prior variance (``||phi1[a]||_2 = 1``).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "AABasis",
    "apply_asinh_warp",
    "asinh_warp",
    "build_aa_basis",
    "invert_asinh_warp",
    "matern52",
    "matern52_and_deriv_d2",
    "matern52_from_sqdist",
    "pad_length_bucket",
    "sample_matern52_rff",
]

# Standard BLOSUM62 ordered by mufold.alphabet.AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV".
_BLOSUM62 = np.array(
    [
        # A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
        [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],  # A
        [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],  # R
        [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],  # N
        [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],  # D
        [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],  # C
        [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],  # Q
        [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],  # E
        [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],  # G
        [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],  # H
        [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],  # I
        [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],  # L
        [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],  # K
        [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],  # M
        [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],  # F
        [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],  # P
        [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],  # S
        [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],  # T
        [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],  # W
        [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],  # Y
        [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],  # V
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class AABasis:
    """Doubly-calibrated ``pi_0``-centered unit-norm RKHS basis over the 20 canonical amino acids."""

    phi1: np.ndarray  # [20, r1] float32: E_pi0[phi1] = 0, ||phi1[a]||_2 = 1 for allowed a
    phie: np.ndarray  # [20, re] float32: E_pi0[phie] = 0, ||phie[a]||_2 = 1 for allowed a
    dist_aa: np.ndarray  # [20, 20] float32: ||phi1[a] - phi1[b]||_2
    pi0: np.ndarray  # [20] float32: background distribution over allowed letters
    allowed_mask: np.ndarray  # [20] bool
    r1: int
    re: int


@functools.cache
def _uniref50_pi0() -> np.ndarray:
    path = Path(__file__).resolve().parents[1] / "uniref50_marginals.npz"
    if path.exists():
        with np.load(path) as data:
            return np.asarray(data["unigram"], dtype=np.float64)
    return np.full(20, 1.0 / 20.0, dtype=np.float64)


def _sinkhorn_rkhs_project(phi: np.ndarray, pi_sub: np.ndarray, n_iters: int = 32) -> np.ndarray:
    """Alternating projection onto ``{phi^T pi_0 = 0}`` and ``{||phi[a]||_2 = 1 for all a}``."""
    n_aa, dim = phi.shape
    if n_aa <= 1 or dim == 0:
        return phi
    x = phi.astype(np.float64, copy=True)
    for _ in range(n_iters):
        x = x - (pi_sub @ x)[None, :]
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    x = x - (pi_sub @ x)[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12) if np.max(np.abs(norms - 1.0)) > 1e-6 else x


def build_aa_basis(
    *,
    letter_mask: np.ndarray | jax.Array | None = None,
    pi0: np.ndarray | None = None,
    iso_floor: float = 0.25,
    beta_blosum: float = 1.1,
    r_epistasis: int = 4,
) -> AABasis:
    """Build rarity-debiased, unit-norm, ``pi_0``-centered BLOSUM62 + isotropic RKHS basis."""
    if letter_mask is None:
        forbidden = np.zeros(20, dtype=bool)
    else:
        lm_arr = np.asarray(letter_mask)
        if lm_arr.dtype != np.bool_ or lm_arr.shape != (20,) or lm_arr.all():
            raise ValueError("letter_mask must be bool[20] leaving at least one allowed letter")
        forbidden = lm_arr.copy()
    allowed = ~forbidden
    idx = np.flatnonzero(allowed)
    n_allowed = len(idx)

    pi_full = _uniref50_pi0() if pi0 is None else np.asarray(pi0, dtype=np.float64)
    pi_sub = np.where(pi_full[idx] > 0.0, pi_full[idx], 1.0)
    pi_sub = pi_sub / pi_sub.sum()
    pi_out = np.zeros(20, dtype=np.float64)
    pi_out[idx] = pi_sub

    b_sub = _BLOSUM62[np.ix_(idx, idx)]
    b_diag = np.sqrt(np.maximum(np.diag(b_sub), 1e-8))
    b_corr = np.clip(b_sub / (b_diag[:, None] * b_diag[None, :]), -1.0, 1.0)
    k_sub = (1.0 - iso_floor) * np.exp(-beta_blosum * (1.0 - b_corr)) + iso_floor * np.eye(n_allowed, dtype=np.float64)

    c_pi = np.eye(n_allowed, dtype=np.float64) - np.outer(np.ones(n_allowed), pi_sub)
    k_cent = c_pi @ k_sub @ c_pi.T
    sqrt_pi = np.sqrt(pi_sub)
    k_w = (sqrt_pi[:, None] * (0.5 * (k_cent + k_cent.T))) * sqrt_pi[None, :]
    eigvals, eigvecs = np.linalg.eigh(0.5 * (k_w + k_w.T))
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    r1 = max(n_allowed - 1, 1)
    phi1_sub = (eigvecs[:, :r1] / sqrt_pi[:, None]) * np.sqrt(np.maximum(eigvals[:r1], 0.0))[None, :]

    if n_allowed >= 3 and np.max(pi_sub) < 0.49:
        phi1_sub = _sinkhorn_rkhs_project(phi1_sub, pi_sub, n_iters=32)
        g_w = (phi1_sub * pi_sub[:, None]).T @ phi1_sub
        ev_g, u_g = np.linalg.eigh(0.5 * (g_w + g_w.T))
        phi1_sub = phi1_sub @ u_g[:, np.argsort(ev_g)[::-1]]
    elif (var1 := float(np.sum(pi_sub[:, None] * (phi1_sub**2)))) > 1e-12:
        phi1_sub = phi1_sub / np.sqrt(var1)

    re = min(r_epistasis, r1)
    phie_sub = phi1_sub[:, :re].copy()
    if n_allowed >= 3 and re >= 2 and np.max(pi_sub) < 0.49:
        phie_sub = _sinkhorn_rkhs_project(phie_sub, pi_sub, n_iters=32)
    elif (vare := float(np.sum(pi_sub[:, None] * (phie_sub**2)))) > 1e-12:
        phie_sub = phie_sub / np.sqrt(vare)

    phi1 = np.zeros((20, r1), dtype=np.float32)
    phie = np.zeros((20, re), dtype=np.float32)
    phi1[idx], phie[idx] = phi1_sub.astype(np.float32), phie_sub.astype(np.float32)
    diff = phi1[:, None, :] - phi1[None, :, :]
    dist_aa = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0)).astype(np.float32)
    return AABasis(
        phi1=phi1, phie=phie, dist_aa=dist_aa, pi0=pi_out.astype(np.float32), allowed_mask=allowed, r1=r1, re=re
    )


def asinh_warp(y: np.ndarray, kappa: float = 1.5) -> tuple[np.ndarray, float, float]:
    """C^2 asymmetric asinh-quantile loss warp (linear for ``u <= 0``, compressed for ``u > 0``)."""
    y = np.asarray(y, dtype=np.float64)
    q25, q50, q75 = np.quantile(y, [0.25, 0.50, 0.75])
    scale = max(float(q75 - q25), float(np.std(y)) * 0.25, 1e-12)
    return apply_asinh_warp(y, float(q50), scale, kappa), float(q50), float(scale)


def apply_asinh_warp(y: np.ndarray | float, q50: float, scale: float, kappa: float = 1.5) -> np.ndarray:
    """Warp values with the ``(q50, scale)`` that :func:`asinh_warp` fitted."""
    u = (np.asarray(y, dtype=np.float64) - q50) / scale
    return np.where(u <= 0.0, u, kappa * np.arcsinh(u / kappa))


def invert_asinh_warp(z: np.ndarray, q50: float, scale: float, kappa: float = 1.5) -> np.ndarray:
    """Exact inverse of :func:`asinh_warp` (strictly linear for ``z <= 0``)."""
    z = np.asarray(z, dtype=np.float64)
    u = np.where(z <= 0.0, z, kappa * np.sinh(np.clip(z / kappa, -5.5, 5.5)))
    return q50 + scale * u


def matern52_and_deriv_d2(d2: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Singularity-free Matérn-5/2 kernel ``k(d^2)`` and derivative ``dk/d(d^2)``."""
    d2_safe = jnp.maximum(d2, 0.0)
    r = jnp.where(d2_safe > 0.0, jnp.sqrt(d2_safe + 1e-30), 0.0)
    s5r = jnp.sqrt(5.0) * r
    exp_term = jnp.exp(-s5r)
    return (1.0 + s5r + (5.0 / 3.0) * d2_safe) * exp_term, -(5.0 / 6.0) * (1.0 + s5r) * exp_term


@jax.custom_jvp
def matern52_from_sqdist(d2: jax.Array) -> jax.Array:
    """Singularity-free Matérn-5/2 kernel evaluated from squared distance ``d2``."""
    val, _ = matern52_and_deriv_d2(d2)
    return val


@matern52_from_sqdist.defjvp
def _matern52_jvp(primals: tuple[jax.Array], tangents: tuple[jax.Array]) -> tuple[jax.Array, jax.Array]:
    (d2,), (d2_dot,) = primals, tangents
    val, dk_dd2 = matern52_and_deriv_d2(d2)
    return val, dk_dd2 * d2_dot


def matern52(d2: np.ndarray) -> np.ndarray:
    """Matérn-5/2 kernel from squared scaled distances, on the host."""
    s5r = np.sqrt(5.0 * np.maximum(d2, 0.0))
    return (1.0 + s5r + s5r * s5r / 3.0) * np.exp(-s5r)


def sample_matern52_rff(
    rng: np.random.Generator, dim: int, n_features: int, lengthscale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact Student-t(nu=5) Random Fourier Features for Matérn-5/2 on ``R^dim``."""
    g = rng.standard_normal((dim, n_features))
    chi = rng.chisquare(df=5.0, size=(1, n_features))
    w = (1.0 / max(lengthscale, 1e-6)) * g / np.sqrt(chi / 5.0)
    b = rng.uniform(0.0, 2.0 * np.pi, size=(n_features,))
    return w.astype(np.float32), b.astype(np.float32)


def pad_length_bucket(length: int) -> int:
    """Coarse static length bucket in ``{64, 128, 192, ...}`` to amortize XLA compilation."""
    return max(64, int(64 * ((length + 63) // 64)))
