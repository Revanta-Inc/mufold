from collections.abc import Mapping

import jax.numpy as jnp
from jaxtyping import Array

type Parameters = Mapping[str, Array]
type Scalar = Array | float


def interpolate(x: Array, x0: Scalar, p0: Scalar, d0: Scalar, x1: Scalar, p1: Scalar, d1: Scalar) -> Array:
    width = x1 - x0
    t = (x - x0) / width
    a, b = d0 * width, d1 * width
    return p0 + t * (a + t * (-2 * a - b - 3 * p0 + 3 * p1 + t * (a + b + 2 * p0 - 2 * p1)))


def _to_zero(x: Array, x0: Array, p0: Array, d0: Array, x1: Array) -> Array:
    t = (x - x0) / (x1 - x0)
    a = d0 * (x1 - x0)
    return p0 + t * (a + t * (-2 * a - 3 * p0 + t * (a + 2 * p0)))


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


def lj_score(r: Array, path: Array, i: Parameters, j: Parameters, g: Parameters) -> tuple[Array, Array]:
    sigma = lj_sigma(i, j, g)
    epsilon = jnp.sqrt(i["lj_wdepth"]) * jnp.sqrt(j["lj_wdepth"])
    linear_end = sigma * g["lj_dlin_sigma_factor"]
    far_start = jnp.minimum(jnp.maximum(sigma, g["max_dis"] - 1.5), g["max_dis"] - 0.1)
    linear_value, linear_slope = _vdw(linear_end, sigma, epsilon)
    far_value, far_slope = _vdw(far_start, sigma, epsilon)
    safe_r = jnp.maximum(r, linear_end)
    value = jnp.where(
        r > far_start,
        _to_zero(r, far_start, far_value, far_slope, g["max_dis"]),
        jnp.where(r > linear_end, _vdw(safe_r, sigma, epsilon)[0], linear_value + linear_slope * (r - linear_end)),
    )
    weight = connectivity_weight(path) * (r < g["max_dis"])
    atr = jnp.where(r < sigma, -epsilon, value)
    rep = jnp.where(r < sigma, value + epsilon, 0.0)
    return weight * atr, weight * rep


def _desolv(r: Array, i: Parameters, j: Parameters) -> tuple[Array, Array]:
    # Use a float32 pi**1.5 constant even when x64 is enabled.
    coefficient = -i["lk_dgfree"] / (2 * jnp.asarray(5.56832799683, jnp.float32) * i["lk_lambda"])
    inv_lambda2 = 1 / i["lk_lambda"] ** 2
    delta = r - i["lj_radius"]
    value = j["lk_volume"] * coefficient / r**2 * jnp.exp(-(delta**2) * inv_lambda2)
    return value, value * (-2 / r - 2 * delta * inv_lambda2)


def lk_directed_score(r: Array, path: Array, i: Parameters, j: Parameters, g: Parameters) -> Array:
    """Directed LK desolvation, shared by isotropic and anisotropic solvation."""
    minimum = lj_sigma(i, j, g) * 0.89
    minimum = jnp.where(i["is_carbon_lk"] & j["is_carbon_lk"], jnp.maximum(minimum, 4.2), minimum)
    grid = jnp.floor(20 * minimum**2)
    close_start = jnp.sqrt(jnp.maximum(0, grid - 29) / 20)
    close_end = jnp.sqrt(jnp.minimum(grid + 21, 405) / 20)
    far_start = g["max_dis"] - 1.5

    def directed(a: Parameters, b: Parameters) -> Array:
        plateau = _desolv(minimum, a, b)[0]
        close_value, close_slope = _desolv(close_end, a, b)
        far_value, far_slope = _desolv(far_start, a, b)
        return jnp.where(
            r > far_start,
            _to_zero(r, far_start, far_value, far_slope, g["max_dis"]),
            jnp.where(
                r > close_end,
                _desolv(jnp.maximum(r, close_end), a, b)[0],
                jnp.where(
                    r > close_start,
                    interpolate(r, close_start, plateau, 0.0, close_end, close_value, close_slope),
                    plateau,
                ),
            ),
        )

    active = (r < g["max_dis"]) & ~i["is_hydrogen"] & ~j["is_hydrogen"]
    return connectivity_weight(path) * active * directed(i, j)


def lk_isotropic_score(r: Array, path: Array, i: Parameters, j: Parameters, g: Parameters) -> Array:
    return lk_directed_score(r, path, i, j, g) + lk_directed_score(r, path, j, i, g)


def _dielectric(r: Array, g: Parameters) -> tuple[Array, Array]:
    s = r * g["S"]
    difference = g["D"] - g["D0"]
    exponential = jnp.exp(-s)
    return (
        g["D"] - 0.5 * difference * (2 + 2 * s + s**2) * exponential,
        0.5 * difference * r**2 * g["S"] ** 3 * exponential,
    )


def elec(r: Array, charge_i: Array, charge_j: Array, path: Array, g: Parameters) -> Array:
    low_start, low_end = g["min_dis"] - 0.25, g["min_dis"] + 0.25
    high_start = g["max_dis"] - 1
    dielectric = _dielectric(jnp.maximum(r, low_end), g)[0]
    product = charge_i * charge_j
    value = jnp.where(
        r < low_start,
        g["min_score"],
        jnp.where(
            r < low_end,
            interpolate(r, low_start, g["min_score"], 0.0, low_end, g["low_score"], g["low_deriv"]),
            jnp.where(
                r < high_start,
                322.0637 / (jnp.maximum(r, low_end) * dielectric) - g["cutoff_offset"],
                jnp.where(
                    r < g["max_dis"], _to_zero(r, high_start, g["high_score"], g["high_deriv"], g["max_dis"]), 0.0
                ),
            ),
        ),
    )
    return connectivity_weight(path) * product * value
