"""Doubly-calibrated biophysical amino-acid RKHS basis, asymmetric asinh warp, and Matérn-5/2 kernels.

Constructs a rarity-debiased amino-acid feature basis over ``mufold.alphabet.AMINO_ACIDS`` by combining:
  1. Correlation-normalized BLOSUM62 (eliminating rarity-diagonal variance inflation on rare AAs like C/W).
  2. Standardized 6-descriptor physicochemical RBF kernel (hydropathy, charge, volume, polarity, helix, sheet).
  3. Sinkhorn-in-RKHS alternating projection enforcing both exact ``pi_0``-ANOVA centering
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
    "BLOSUM62",
    "PHYS_6",
    "AABasis",
    "apply_asinh_warp",
    "asinh_warp",
    "build_aa_basis",
    "inv_asinh_deriv",
    "invert_asinh_warp",
    "load_uniref50_pi0",
    "matern52_and_deriv_d2",
    "matern52_from_sqdist",
    "pad_length_bucket",
    "sample_matern52_rff",
]

# Standard BLOSUM62 ordered by mufold.alphabet.AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV".
BLOSUM62 = np.array(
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

# 6-descriptor biophysical table ordered by ARNDCQEGHILKMFPSTWYV:
# [Kyte-Doolittle hydropathy, charge, side-chain volume (A^3), Grantham polarity,
#  Chou-Fasman alpha-helix propensity, Chou-Fasman beta-sheet propensity].
_RAW_PHYS_6 = np.array(
    [
        [1.8, 0.0, 88.6, 8.1, 1.42, 0.83],  # A
        [-4.5, 1.0, 173.4, 10.5, 0.98, 0.93],  # R
        [-3.5, 0.0, 114.1, 11.6, 0.67, 0.89],  # N
        [-3.5, -1.0, 111.1, 13.0, 1.01, 0.54],  # D
        [2.5, 0.0, 108.5, 5.5, 0.70, 1.19],  # C
        [-3.5, 0.0, 143.8, 10.5, 1.11, 1.10],  # Q
        [-3.5, -1.0, 138.4, 12.3, 1.51, 0.37],  # E
        [-0.4, 0.0, 60.1, 9.0, 0.57, 0.75],  # G
        [-3.2, 0.1, 153.2, 10.4, 1.00, 0.87],  # H
        [4.5, 0.0, 166.7, 5.2, 1.08, 1.60],  # I
        [3.8, 0.0, 166.7, 4.9, 1.21, 1.30],  # L
        [-3.9, 1.0, 168.6, 11.3, 1.16, 0.74],  # K
        [1.9, 0.0, 162.9, 5.7, 1.45, 1.05],  # M
        [2.8, 0.0, 189.9, 5.2, 1.13, 1.38],  # F
        [-1.6, 0.0, 112.7, 8.0, 0.57, 0.55],  # P
        [-0.8, 0.0, 89.0, 9.2, 0.77, 0.75],  # S
        [-0.7, 0.0, 116.1, 8.6, 0.83, 1.19],  # T
        [-0.9, 0.0, 227.8, 5.4, 1.08, 1.37],  # W
        [-1.3, 0.0, 193.6, 6.2, 0.69, 1.47],  # Y
        [4.2, 0.0, 140.0, 5.9, 1.06, 1.70],  # V
    ],
    dtype=np.float64,
)
PHYS_6 = (
    (_RAW_PHYS_6 - _RAW_PHYS_6.mean(axis=0, keepdims=True)) / (_RAW_PHYS_6.std(axis=0, keepdims=True) + 1e-8)
).astype(np.float32)


@dataclass(frozen=True)
class AABasis:
    """Doubly-calibrated ``pi_0``-centered unit-norm RKHS basis over the 20 canonical amino acids."""

    phi1: np.ndarray  # [20, r1] float32: E_pi0[phi1] = 0, ||phi1[a]||_2 = 1 for allowed a
    phie: np.ndarray  # [20, re] float32: E_pi0[phie] = 0, ||phie[a]||_2 = 1 for allowed a
    k_aa: np.ndarray  # [20, 20] float32: phi1 @ phi1.T
    dist_aa: np.ndarray  # [20, 20] float32: ||phi1[a] - phi1[b]||_2
    pi0: np.ndarray  # [20] float32: background distribution over allowed letters
    allowed_mask: np.ndarray  # [20] bool
    r1: int
    re: int


@functools.cache
def _cached_uniref50_pi0() -> np.ndarray:
    path = Path(__file__).resolve().parents[1] / "uniref50_marginals.npz"
    if path.exists():
        with np.load(path) as data:
            return np.asarray(data["unigram"], dtype=np.float64)
    return np.full(20, 1.0 / 20.0, dtype=np.float64)


def load_uniref50_pi0() -> np.ndarray:
    """Return UniRef50 unigram amino-acid frequencies ``[20]`` (or uniform if data file is absent)."""
    return _cached_uniref50_pi0().copy()


def _sinkhorn_rkhs_project(phi: np.ndarray, pi_sub: np.ndarray, n_iters: int = 32) -> np.ndarray:
    """Alternating projection onto ``{phi^T pi_0 = 0}`` and ``{||phi[a]||_2 = 1 for all a}``."""
    n_aa, dim = phi.shape
    if n_aa <= 1 or dim == 0:
        return phi
    x = phi.astype(np.float64, copy=True)
    for _ in range(n_iters):
        x = x - (pi_sub @ x)[None, :]
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.maximum(norms, 1e-12)
    x = x - (pi_sub @ x)[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.max(np.abs(norms - 1.0)) > 1e-6:
        x = x / np.maximum(norms, 1e-12)
    return x


def build_aa_basis(
    *,
    letter_mask: np.ndarray | jax.Array | None = None,
    pi0: np.ndarray | None = None,
    iso_floor: float = 0.25,
    gamma_phys: float = 0.35,
    beta_blosum: float = 1.1,
    ell_phys: float = 2.2,
    r_epistasis: int = 4,
    sinkhorn_unit_norm: bool = True,
) -> AABasis:
    """Build rarity-debiased, unit-norm, ``pi_0``-centered biophysical + isotropic RKHS basis."""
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

    pi_full = load_uniref50_pi0() if pi0 is None else np.asarray(pi0, dtype=np.float64).copy()
    pi_sub = np.where(pi_full[idx] > 0.0, pi_full[idx], 1.0)
    pi_sub = pi_sub / pi_sub.sum()
    pi_out = np.zeros(20, dtype=np.float64)
    pi_out[idx] = pi_sub

    # 1) Correlation-normalized BLOSUM62 (removes rarity-diagonal variance inflation on C/W).
    b_sub = BLOSUM62[np.ix_(idx, idx)]
    b_diag = np.sqrt(np.maximum(np.diag(b_sub), 1e-8))
    b_corr = np.clip(b_sub / (b_diag[:, None] * b_diag[None, :]), -1.0, 1.0)
    k_blosum = np.exp(-beta_blosum * (1.0 - b_corr))

    # 2) 6-descriptor physicochemical RBF kernel.
    v_sub = PHYS_6[idx].astype(np.float64)
    diff_v = v_sub[:, None, :] - v_sub[None, :, :]
    d2_v = np.sum(diff_v * diff_v, axis=-1)
    k_phys = np.exp(-d2_v / (2.0 * ell_phys * ell_phys))

    k_raw = (1.0 - gamma_phys) * k_blosum + gamma_phys * k_phys
    k_raw = 0.5 * (k_raw + k_raw.T)
    w_raw, v_raw = np.linalg.eigh(k_raw)
    w_raw = np.maximum(w_raw, 0.0)
    k_bio = (v_raw * w_raw) @ v_raw.T
    k_bio = k_bio / max(float(np.mean(np.diag(k_bio))), 1e-12)
    k_sub = (1.0 - iso_floor) * k_bio + iso_floor * np.eye(n_allowed, dtype=np.float64)

    # 3) Exact pi_0 centering in L^2(pi_0).
    c_pi = np.eye(n_allowed, dtype=np.float64) - np.outer(np.ones(n_allowed), pi_sub)
    k_cent = c_pi @ k_sub @ c_pi.T
    k_cent = 0.5 * (k_cent + k_cent.T)
    sqrt_pi = np.sqrt(pi_sub)
    k_w = (sqrt_pi[:, None] * k_cent) * sqrt_pi[None, :]
    k_w = 0.5 * (k_w + k_w.T)
    eigvals, eigvecs = np.linalg.eigh(k_w)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    r1 = max(n_allowed - 1, 1)
    pos_vals = np.maximum(eigvals[:r1], 0.0)
    phi1_sub = (eigvecs[:, :r1] / sqrt_pi[:, None]) * np.sqrt(pos_vals)[None, :]

    if sinkhorn_unit_norm and n_allowed >= 3 and np.max(pi_sub) < 0.49:
        phi1_sub = _sinkhorn_rkhs_project(phi1_sub, pi_sub, n_iters=32)
        # Re-orthogonalize columns in L^2(pi_0) so leading re modes capture maximum variance cleanly.
        g_w = (phi1_sub * pi_sub[:, None]).T @ phi1_sub
        ev_g, u_g = np.linalg.eigh(0.5 * (g_w + g_w.T))
        phi1_sub = phi1_sub @ u_g[:, np.argsort(ev_g)[::-1]]
    else:
        var1 = float(np.sum(pi_sub[:, None] * (phi1_sub**2)))
        if var1 > 1e-12:
            phi1_sub = phi1_sub / np.sqrt(var1)

    re = min(r_epistasis, r1)
    phie_sub = phi1_sub[:, :re].copy()
    if sinkhorn_unit_norm and n_allowed >= 3 and re >= 2 and np.max(pi_sub) < 0.49:
        phie_sub = _sinkhorn_rkhs_project(phie_sub, pi_sub, n_iters=32)
    else:
        vare = float(np.sum(pi_sub[:, None] * (phie_sub**2)))
        if vare > 1e-12:
            phie_sub = phie_sub / np.sqrt(vare)

    phi1 = np.zeros((20, r1), dtype=np.float32)
    phie = np.zeros((20, re), dtype=np.float32)
    phi1[idx] = phi1_sub.astype(np.float32)
    phie[idx] = phie_sub.astype(np.float32)

    k_aa = (phi1 @ phi1.T).astype(np.float32)
    diff = phi1[:, None, :] - phi1[None, :, :]
    dist_aa = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0)).astype(np.float32)

    return AABasis(
        phi1=phi1,
        phie=phie,
        k_aa=k_aa,
        dist_aa=dist_aa,
        pi0=pi_out.astype(np.float32),
        allowed_mask=allowed,
        r1=r1,
        re=re,
    )


def asinh_warp(y: np.ndarray, kappa: float = 1.5) -> tuple[np.ndarray, float, float]:
    """C^2 asymmetric asinh-quantile loss warp (linear for ``u <= 0``, compressed for ``u > 0``)."""
    y = np.asarray(y, dtype=np.float64)
    q25, q50, q75 = np.quantile(y, [0.25, 0.50, 0.75])
    scale = max(float(q75 - q25), float(np.std(y)) * 0.25, 1e-12)
    u = (y - q50) / scale
    warped = np.where(u <= 0.0, u, kappa * np.arcsinh(u / kappa))
    return warped.astype(np.float64), float(q50), float(scale)


def apply_asinh_warp(y: np.ndarray, q50: float, scale: float, kappa: float = 1.5) -> np.ndarray:
    """Apply an existing asymmetric asinh warp ``(q50, scale, kappa)`` to ``y``."""
    y = np.asarray(y, dtype=np.float64)
    u = (y - q50) / max(scale, 1e-12)
    return np.where(u <= 0.0, u, kappa * np.arcsinh(u / kappa))


def invert_asinh_warp(z: np.ndarray, q50: float, scale: float, kappa: float = 1.5) -> np.ndarray:
    """Exact inverse of :func:`asinh_warp` (strictly linear for ``z <= 0``)."""
    z = np.asarray(z, dtype=np.float64)
    u = np.where(z <= 0.0, z, kappa * np.sinh(np.clip(z / kappa, -5.5, 5.5)))
    return q50 + scale * u


def inv_asinh_deriv(z: np.ndarray, scale: float, kappa: float = 1.5) -> np.ndarray:
    """Exact derivative ``d(h^{-1})/dz = scale * (1 if z <= 0 else cosh(z / kappa))``."""
    z = np.asarray(z, dtype=np.float64)
    return scale * np.where(z <= 0.0, 1.0, np.cosh(np.clip(z / kappa, -5.5, 5.5)))


def matern52_and_deriv_d2(d2: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Singularity-free Matérn-5/2 kernel ``k(d^2)`` and derivative ``dk/d(d^2)``."""
    d2_safe = jnp.maximum(d2, 0.0)
    r = jnp.where(d2_safe > 0.0, jnp.sqrt(d2_safe + 1e-30), 0.0)
    s5r = jnp.sqrt(5.0) * r
    exp_term = jnp.exp(-s5r)
    val = (1.0 + s5r + (5.0 / 3.0) * d2_safe) * exp_term
    dk_dd2 = -(5.0 / 6.0) * (1.0 + s5r) * exp_term
    return val, dk_dd2


@jax.custom_jvp
def matern52_from_sqdist(d2: jax.Array) -> jax.Array:
    """Singularity-free Matérn-5/2 kernel evaluated from squared distance ``d2``."""
    val, _ = matern52_and_deriv_d2(d2)
    return val


@matern52_from_sqdist.defjvp
def _matern52_jvp(primals: tuple[jax.Array], tangents: tuple[jax.Array]) -> tuple[jax.Array, jax.Array]:
    (d2,) = primals
    (d2_dot,) = tangents
    val, dk_dd2 = matern52_and_deriv_d2(d2)
    return val, dk_dd2 * d2_dot


def sample_matern52_rff(
    rng: np.random.Generator,
    dim: int,
    n_features: int,
    lengthscale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact Student-t(nu=5) Random Fourier Features for Matérn-5/2 on ``R^dim``."""
    g = rng.standard_normal((dim, n_features))
    chi = rng.chisquare(df=5.0, size=(1, n_features))
    w = (1.0 / max(lengthscale, 1e-6)) * g / np.sqrt(chi / 5.0)
    b = rng.uniform(0.0, 2.0 * np.pi, size=(n_features,))
    return w.astype(np.float32), b.astype(np.float32)


def pad_length_bucket(length: int) -> int:
    """Coarse static length bucket in ``{64, 128, 192, ...}`` to amortize XLA compilation."""
    if length <= 64:
        return 64
    return int(64 * ((length + 63) // 64))
