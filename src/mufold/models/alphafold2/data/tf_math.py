from collections.abc import Callable

import numpy as np

__all__ = ["atan", "log", "packet_atan", "packet_log"]

_F = np.float32


def _fma(a: np.ndarray, b: np.ndarray | np.float32, c: np.ndarray | np.float32) -> np.ndarray:
    """Correctly rounded float32 `a * b + c` (NEON `vfmaq_f32`)."""
    p = np.asarray(a, np.float64) * np.asarray(b, np.float64)
    c = np.asarray(c, np.float64)
    s = p + c
    bp = s - c
    err = (p - (s - bp)) + (c - bp)
    fix = (err != 0) & ((s.view(np.int64) & 1) == 0)
    s = np.where(fix, np.nextafter(s, np.where(err > 0, np.inf, -np.inf)), s)
    return s.astype(np.float32)


def _recip_estimate(x: np.ndarray) -> np.ndarray:
    """NEON ``vrecpeq_f32`` (Arm ARM ``FPRecipEstimate``) for finite non-zero float32."""
    bits = x.view(np.uint32).astype(np.int64)
    sign = bits & 0x80000000
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    subnormal = exp == 0
    top = (frac >> 22) & 1
    frac = np.where(subnormal, np.where(top == 0, frac << 2, frac << 1) & 0x7FFFFF, frac)
    exp = np.where(subnormal, np.where(top == 0, -1, 0), exp)
    scaled = 256 | (frac >> 15)  # 9-bit fixed point in [0.5, 1)
    estimate = ((1 << 19) // (scaled * 2 + 1) + 1) // 2  # in [256, 512)
    result_exp = 253 - exp
    out = (estimate & 0xFF) << 15
    out = np.where(result_exp == 0, (1 << 22) | (out >> 1), out)
    out = np.where(result_exp == -1, (1 << 21) | (out >> 2), out)
    result_exp = np.maximum(result_exp, 0)
    return (sign | (result_exp << 23) | out).astype(np.uint32).view(np.float32)


def _reciprocal(x: np.ndarray) -> np.ndarray:
    finite = np.isfinite(x)
    r = np.where(finite, _recip_estimate(np.where(finite, x, _F(1.0))), _F(0.0))
    for _ in range(2):
        step = np.where(finite, _fma(-np.where(finite, x, _F(1.0)), r, _F(2.0)), _F(2.0))
        r = step * r
    return r


def _polevl(x: np.ndarray, coeffs: tuple[float, ...]) -> np.ndarray:
    p = np.full_like(x, _F(coeffs[0]))
    for c in coeffs[1:]:
        p = _fma(p, x, _F(c))
    return p


_ATAN_P = (1.12026982009410858154296875e-01, 7.296695709228515625e-01, 8.109951019287109375e-01)
_ATAN_Q = (
    1.00917108356952667236328125e-02,
    2.8318560123443603515625e-01,
    1.0,
    8.109951019287109375e-01,
)
_PI_2 = _F(np.pi / 2)


def _atan_packet(x: np.ndarray) -> np.ndarray:
    """``generic_atan`` for float32 (``patan_reduced<float>`` on ``[0, 1]``)."""
    ax = np.abs(x)
    large = ax > _F(1.0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        r = np.where(large, _reciprocal(np.where(large, ax, _F(1.0))), ax)
        r2 = r * r
        p = r * (_polevl(r2, _ATAN_P) / _polevl(r2, _ATAN_Q))
    return np.copysign(np.where(large, _PI_2 - p, p), x)  # pxor with the sign bit


_LOG_P = (0.18256296349849254, 1.0000000190281063, 1.0000000190281136)
_LOG_Q = (0.049616247954120038, 0.59923249590823520, 1.4999999999999927, 1.0)
_SQRT_HALF = _F(0.707106781186547524)
_LN2 = _F(0.693147180559945309417232121458176568)


def _log_packet(x: np.ndarray) -> np.ndarray:
    positive = x > 0
    safe = np.where(positive & np.isfinite(x), x, _F(1.0))
    bits = safe.view(np.uint32).astype(np.int64)
    e = (((bits >> 23) & 0xFF) - 126).astype(np.float32)  # pfrexp: m in [0.5, 1)
    m = ((bits & 0x807FFFFF) | 0x3F000000).astype(np.uint32).view(np.float32)
    small = m < _SQRT_HALF
    y = (m - _F(1.0)) + np.where(small, m, _F(0.0))
    e = e - np.where(small, _F(1.0), _F(0.0))
    y = (y * _polevl(y, _LOG_P)) / _polevl(y, _LOG_Q)
    out = _fma(e, _LN2, y)
    out = np.where(x == np.inf, _F(np.inf), out)
    out = np.where(x == 0, _F(-np.inf), out)
    return np.where(positive | (x == 0), out, _F(np.nan))


def _dedup(x: np.ndarray, packet: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """`packet` element-wise over float32 `x`, evaluated once per distinct value."""
    x = np.asarray(x, dtype=np.float32)
    flat = np.where(np.abs(x) < np.finfo(np.float32).tiny, _F(0.0), x).reshape(-1)
    nonzero = flat != 0
    with np.errstate(divide="ignore"):
        out = np.full(flat.shape, packet(np.zeros(1, np.float32))[0], dtype=np.float32)
    if nonzero.any():
        values, inverse = np.unique(flat[nonzero], return_inverse=True)
        out[nonzero] = packet(values)[inverse]
    return out.reshape(x.shape)


def packet_atan(x: np.ndarray) -> np.ndarray:
    """Eigen's vectorized float32 ``atan`` applied to every element (no scalar tail)."""
    x = np.asarray(x, dtype=np.float32)
    # An odd function: deduplicate magnitudes and restore signs (keeps -0.0).
    return np.copysign(_dedup(np.abs(x), _atan_packet), x)


def packet_log(x: np.ndarray) -> np.ndarray:
    """Eigen's vectorized float32 ``log`` applied to every element (no scalar tail)."""
    return _dedup(x, _log_packet)


def _with_scalar_tail(
    x: np.ndarray,
    packet: Callable[[np.ndarray], np.ndarray],
    scalar: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = packet(x).reshape(-1)
    tail = x.size % 4
    if tail:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[-tail:] = scalar(x.reshape(-1)[-tail:])
    return out.reshape(x.shape)


def atan(x: np.ndarray) -> np.ndarray:
    return _with_scalar_tail(x, packet_atan, np.arctan)


def log(x: np.ndarray) -> np.ndarray:
    return _with_scalar_tail(x, packet_log, np.log)
