from collections.abc import Mapping

import jax
import jax.numpy as jnp
from jaxtyping import Array

type Parameters = Mapping[str, Array]
type Scalar = Array | float


def interpolate(x: Array, x0: Scalar, p0: Scalar, d0: Scalar, x1: Scalar, p1: Scalar, d1: Scalar) -> Array:
    width = x1 - x0
    t = (x - x0) / width
    a, b = d0 * width, d1 * width
    return p0 + t * (a + t * (-2 * a - b - 3 * p0 + 3 * p1 + t * (a + b + 2 * p0 - 2 * p1)))


def _interpolate_val_deriv(
    x: Array, x0: Scalar, p0: Scalar, d0: Scalar, x1: Scalar, p1: Scalar, d1: Scalar
) -> tuple[Array, Array]:
    width = x1 - x0
    t = (x - x0) / width
    a, b = d0 * width, d1 * width
    c2 = -2 * a - b - 3 * p0 + 3 * p1
    c3 = a + b + 2 * p0 - 2 * p1
    return p0 + t * (a + t * (c2 + t * c3)), (a + t * (2 * c2 + 3 * t * c3)) / width


def _to_zero(x: Array, x0: Array, p0: Array, d0: Array, x1: Array) -> Array:
    width = x1 - x0
    t = (x - x0) / width
    a = d0 * width
    return p0 + t * (a + t * (-2 * a - 3 * p0 + t * (a + 2 * p0)))


def _to_zero_val_deriv(x: Array, x0: Array, p0: Array, d0: Array, x1: Array) -> tuple[Array, Array]:
    width = x1 - x0
    t = (x - x0) / width
    a = d0 * width
    c2 = -2 * a - 3 * p0
    c3 = a + 2 * p0
    return p0 + t * (a + t * (c2 + t * c3)), (a + t * (2 * c2 + 3 * t * c3)) / width


def connectivity_weight(path: Array) -> Array:
    return jnp.where(path > 4, 1.0, jnp.where(path == 4, 0.2, 0.0))


def lj_sigma(i: Parameters, j: Parameters, g: Parameters) -> Array:
    donor_acceptor = (i["is_donor"] & j["is_acceptor"]) | (j["is_donor"] & i["is_acceptor"])
    hydroxyl_donor = (i["is_donor"] & i["is_hydroxyl"]) | (j["is_donor"] & j["is_hydroxyl"])
    hydrogen_acceptor = (i["is_polarh"] & j["is_acceptor"]) | (j["is_polarh"] & i["is_acceptor"])
    return jnp.where(
        donor_acceptor,
        jnp.where(hydroxyl_donor, g["lj_hbond_OH_donor_dis"], g["lj_hbond_dis"]),
        jnp.where(hydrogen_acceptor, g["lj_hbond_hdis"], i["lj_radius"] + j["lj_radius"]),
    )


def _vdw(r: Array, sigma: Array, epsilon: Array) -> tuple[Array, Array]:
    ratio6 = (sigma / r) ** 6
    return epsilon * (ratio6**2 - 2 * ratio6), 12 * epsilon * (ratio6 - ratio6**2) / r


@jax.custom_jvp
def lj_radial(
    r: Array,
    weight: Array,
    sigma: Array,
    epsilon: Array,
    linear: Array,
    far: Array,
    linear_value: Array,
    linear_slope: Array,
    far_value: Array,
    far_slope: Array,
    max_dis: Array,
) -> tuple[Array, Array]:
    safe = jnp.maximum(r, linear)
    value = jnp.where(
        r > far,
        _to_zero(r, far, far_value, far_slope, max_dis),
        jnp.where(r > linear, _vdw(safe, sigma, epsilon)[0], linear_value + linear_slope * (r - linear)),
    )
    return weight * jnp.where(r < sigma, -epsilon, value), weight * jnp.where(r < sigma, value + epsilon, 0.0)


@lj_radial.defjvp
def _lj_radial_jvp(
    primals: tuple[Array, ...], tangents: tuple[Array, ...]
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    r, weight, sigma, epsilon, linear, far, linear_value, linear_slope, far_value, far_slope, max_dis = primals
    dr = tangents[0]
    safe = jnp.maximum(r, linear)
    vdw_val, vdw_deriv = _vdw(safe, sigma, epsilon)
    far_val, far_deriv = _to_zero_val_deriv(r, far, far_value, far_slope, max_dis)
    value = jnp.where(r > far, far_val, jnp.where(r > linear, vdw_val, linear_value + linear_slope * (r - linear)))
    dvalue = jnp.where(r > far, far_deriv, jnp.where(r > linear, vdw_deriv, linear_slope))
    below = r < sigma
    atr = weight * jnp.where(below, -epsilon, value)
    rep = weight * jnp.where(below, value + epsilon, 0.0)
    datr = weight * jnp.where(below, 0.0, dvalue) * dr
    drep = weight * jnp.where(below, dvalue, 0.0) * dr
    return (atr, rep), (datr, drep)


def lj_score(r: Array, path: Array, i: Parameters, j: Parameters, g: Parameters) -> tuple[Array, Array]:
    sigma = lj_sigma(i, j, g)
    epsilon = jnp.sqrt(i["lj_wdepth"]) * jnp.sqrt(j["lj_wdepth"])
    linear = sigma * g["lj_dlin_sigma_factor"]
    far = jnp.minimum(jnp.maximum(sigma, g["max_dis"] - 1.5), g["max_dis"] - 0.1)
    linear_value, linear_slope = _vdw(linear, sigma, epsilon)
    far_value, far_slope = _vdw(far, sigma, epsilon)
    weight = connectivity_weight(path) * (r < g["max_dis"])
    return lj_radial(
        r, weight, sigma, epsilon, linear, far, linear_value, linear_slope, far_value, far_slope, g["max_dis"]
    )


def _desolv(r: Array, i: Parameters, j: Parameters) -> tuple[Array, Array]:
    # Use a float32 pi**1.5 constant even when x64 is enabled.
    coefficient = -i["lk_dgfree"] / (2 * jnp.asarray(5.56832799683, jnp.float32) * i["lk_lambda"])
    inv_lambda2 = 1 / i["lk_lambda"] ** 2
    delta = r - i["lj_radius"]
    value = j["lk_volume"] * coefficient / r**2 * jnp.exp(-(delta**2) * inv_lambda2)
    return value, value * (-2 / r - 2 * delta * inv_lambda2)


@jax.custom_jvp
def lk_radial(
    r: Array,
    weight: Array,
    close_start: Array,
    close_end: Array,
    plateau: Array,
    close_value: Array,
    close_slope: Array,
    far_start: Array,
    far_value: Array,
    far_slope: Array,
    coefficient: Array,
    inv_lambda2: Array,
    radius: Array,
    max_dis: Array,
) -> Array:
    safe = jnp.maximum(r, close_end)
    direct = coefficient / safe**2 * jnp.exp(-((safe - radius) ** 2) * inv_lambda2)
    value = jnp.where(
        r > far_start,
        _to_zero(r, far_start, far_value, far_slope, max_dis),
        jnp.where(
            r > close_end,
            direct,
            jnp.where(
                r > close_start,
                interpolate(r, close_start, plateau, 0.0, close_end, close_value, close_slope),
                plateau,
            ),
        ),
    )
    return weight * value


@lk_radial.defjvp
def _lk_radial_jvp(primals: tuple[Array, ...], tangents: tuple[Array, ...]) -> tuple[Array, Array]:
    (
        r,
        weight,
        close_start,
        close_end,
        plateau,
        close_value,
        close_slope,
        far_start,
        far_value,
        far_slope,
        coefficient,
        inv_lambda2,
        radius,
        max_dis,
    ) = primals
    dr = tangents[0]
    safe = jnp.maximum(r, close_end)
    delta = safe - radius
    direct = coefficient / safe**2 * jnp.exp(-(delta**2) * inv_lambda2)
    ddirect = direct * (-2 / safe - 2 * delta * inv_lambda2)
    far_val, far_deriv = _to_zero_val_deriv(r, far_start, far_value, far_slope, max_dis)
    close_val, close_deriv = _interpolate_val_deriv(r, close_start, plateau, 0.0, close_end, close_value, close_slope)
    value = jnp.where(
        r > far_start, far_val, jnp.where(r > close_end, direct, jnp.where(r > close_start, close_val, plateau))
    )
    dvalue = jnp.where(
        r > far_start, far_deriv, jnp.where(r > close_end, ddirect, jnp.where(r > close_start, close_deriv, 0.0))
    )
    return weight * value, weight * dvalue * dr


def lk_directed_score(r: Array, path: Array, i: Parameters, j: Parameters, g: Parameters) -> Array:
    """Directed LK desolvation, shared by isotropic and anisotropic solvation."""
    minimum = lj_sigma(i, j, g) * 0.89
    minimum = jnp.where(i["is_carbon_lk"] & j["is_carbon_lk"], jnp.maximum(minimum, 4.2), minimum)
    grid = jnp.floor(20 * minimum**2)
    close_start = jnp.sqrt(jnp.maximum(0, grid - 29) / 20)
    close_end = jnp.sqrt(jnp.minimum(grid + 21, 405) / 20)
    far_start = g["max_dis"] - 1.5
    plateau = _desolv(minimum, i, j)[0]
    close_value, close_slope = _desolv(close_end, i, j)
    far_value, far_slope = _desolv(far_start, i, j)
    coefficient = j["lk_volume"] * (-i["lk_dgfree"] / (2 * jnp.asarray(5.56832799683, jnp.float32) * i["lk_lambda"]))
    inv_lambda2 = 1 / i["lk_lambda"] ** 2
    weight = connectivity_weight(path) * ((r < g["max_dis"]) & ~i["is_hydrogen"] & ~j["is_hydrogen"])
    return lk_radial(
        r,
        weight,
        close_start,
        close_end,
        plateau,
        close_value,
        close_slope,
        far_start,
        far_value,
        far_slope,
        coefficient,
        inv_lambda2,
        i["lj_radius"],
        g["max_dis"],
    )


def lk_isotropic_score(r: Array, path: Array, i: Parameters, j: Parameters, g: Parameters) -> Array:
    return lk_directed_score(r, path, i, j, g) + lk_directed_score(r, path, j, i, g)


def _dielectric(r: Array, d_val: Array, d0_val: Array, s_val: Array) -> tuple[Array, Array]:
    s = r * s_val
    difference = d_val - d0_val
    exponential = jnp.exp(-s)
    return (
        d_val - 0.5 * difference * (2 + 2 * s + s**2) * exponential,
        0.5 * difference * r**2 * s_val**3 * exponential,
    )


@jax.custom_jvp
def _elec_radial(
    r: Array,
    scale: Array,
    min_dis: Array,
    max_dis: Array,
    d_val: Array,
    d0_val: Array,
    s_val: Array,
    min_score: Array,
    low_score: Array,
    low_deriv: Array,
    high_score: Array,
    high_deriv: Array,
    cutoff_offset: Array,
) -> Array:
    low_start, low_end = min_dis - 0.25, min_dis + 0.25
    high_start = max_dis - 1
    safe_r = jnp.maximum(r, low_end)
    dielectric = _dielectric(safe_r, d_val, d0_val, s_val)[0]
    value = jnp.where(
        r < low_start,
        min_score,
        jnp.where(
            r < low_end,
            interpolate(r, low_start, min_score, 0.0, low_end, low_score, low_deriv),
            jnp.where(
                r < high_start,
                322.0637 / (safe_r * dielectric) - cutoff_offset,
                jnp.where(r < max_dis, _to_zero(r, high_start, high_score, high_deriv, max_dis), 0.0),
            ),
        ),
    )
    return scale * value


@_elec_radial.defjvp
def _elec_radial_jvp(primals: tuple[Array, ...], tangents: tuple[Array, ...]) -> tuple[Array, Array]:
    (
        r,
        scale,
        min_dis,
        max_dis,
        d_val,
        d0_val,
        s_val,
        min_score,
        low_score,
        low_deriv,
        high_score,
        high_deriv,
        cutoff_offset,
    ) = primals
    dr = tangents[0]
    low_start, low_end = min_dis - 0.25, min_dis + 0.25
    high_start = max_dis - 1
    safe_r = jnp.maximum(r, low_end)
    eps, deps = _dielectric(safe_r, d_val, d0_val, s_val)
    denom = safe_r * eps
    mid_val = 322.0637 / denom - cutoff_offset
    mid_deriv = -322.0637 * (eps + safe_r * deps) / (denom * denom)
    low_val, low_d = _interpolate_val_deriv(r, low_start, min_score, 0.0, low_end, low_score, low_deriv)
    high_val, high_d = _to_zero_val_deriv(r, high_start, high_score, high_deriv, max_dis)
    value = jnp.where(
        r < low_start,
        min_score,
        jnp.where(r < low_end, low_val, jnp.where(r < high_start, mid_val, jnp.where(r < max_dis, high_val, 0.0))),
    )
    dvalue = jnp.where(
        r < low_start,
        0.0,
        jnp.where(r < low_end, low_d, jnp.where(r < high_start, mid_deriv, jnp.where(r < max_dis, high_d, 0.0))),
    )
    return scale * value, scale * dvalue * dr


def elec(r: Array, charge_i: Array, charge_j: Array, path: Array, g: Parameters) -> Array:
    scale = connectivity_weight(path) * charge_i * charge_j
    return _elec_radial(
        r,
        scale,
        g["min_dis"],
        g["max_dis"],
        g["D"],
        g["D0"],
        g["S"],
        g["min_score"],
        g["low_score"],
        g["low_deriv"],
        g["high_score"],
        g["high_deriv"],
        g["cutoff_offset"],
    )
