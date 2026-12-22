import json
from functools import cache
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._cystine import add_cystines, hbond_record
from ._neighbors import compact_indices, pair_capacity
from ._parameters import parameter_bytes
from .nonbonded import REFERENCE_REVISION, database, interface_masks


@cache
def hbond_database() -> dict[str, Any]:
    data = json.loads(parameter_bytes("hbond_parameters.json.zst"))
    if data["revision"] != REFERENCE_REVISION:
        raise ValueError("hydrogen-bond parameters do not match the pinned Tmol revision")
    add_cystines(data["residues"], database()["residues"], hbond_record)
    return data


def _polynomial_table(source: dict[str, Any]) -> dict[str, Array]:
    table = {name: jnp.asarray(source[name], jnp.float32) for name in ("chebyshev", "range", "bound")}
    ranges = np.asarray(source["range"], np.float64)
    rounded = ranges.astype(np.float32)
    # Native comparisons promote the float32 argument to double. Directed
    # rounding preserves which float32 inputs belong inside that interval.
    lower = np.where(
        rounded[..., 0].astype(np.float64) < ranges[..., 0],
        np.nextafter(rounded[..., 0], np.float32(np.inf)),
        rounded[..., 0],
    )
    upper = np.where(
        rounded[..., 1].astype(np.float64) > ranges[..., 1],
        np.nextafter(rounded[..., 1], np.float32(-np.inf)),
        rounded[..., 1],
    )
    table["interval"] = jnp.asarray(np.stack((lower, upper), axis=-1))
    return table


@jax.custom_jvp
def _norm(vector: Array) -> Array:
    return jnp.sqrt(jnp.sum(vector * vector, axis=-1))


@_norm.defjvp
def _norm_jvp(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
    (vector,), (tangent,) = primals, tangents
    value = _norm(vector)
    # Tmol defines the distance derivative at zero to be zero.
    return value, jnp.sum(vector * tangent, axis=-1) / jnp.where(value > 0, value, 1)


@jax.custom_jvp
def _angle(u: Array, v: Array) -> Array:
    # Match interior_angle.hh's half-angle form, including its collinear case.
    return 2 * jnp.arctan2(_norm(jnp.cross(u, v)), _norm(u) * _norm(v) + jnp.sum(u * v, axis=-1))


@_angle.defjvp
def _angle_jvp(primals: tuple[Array, Array], tangents: tuple[Array, Array]) -> tuple[Array, Array]:
    u, v = primals
    du, dv = tangents
    cross = jnp.cross(u, v)
    normal = cross / jnp.where(_norm(cross) > 0, _norm(cross), 1)[..., None]
    un = jnp.where(_norm(u) > 0, _norm(u), 1)[..., None]
    vn = jnp.where(_norm(v) > 0, _norm(v), 1)[..., None]
    gradient_u = jnp.cross(u / un, normal) / un
    gradient_v = -jnp.cross(v / vn, normal) / vn
    return _angle(u, v), jnp.sum(gradient_u * du + gradient_v * dv, axis=-1)


def _polynomial(x: Array, table: dict[str, Array]) -> Array:
    """The original degree-10 polynomial in a stable, offline-converted basis."""
    low, high = table["range"][..., 0], table["range"][..., 1]
    below, above = x < table["interval"][..., 0], x > table["interval"][..., 1]
    clipped = jnp.where(below, low, jnp.where(above, high, x))
    scaled = (2 * clipped - low - high) / (high - low)
    coeffs = table["chebyshev"]
    b1, b2 = jnp.zeros_like(x), jnp.zeros_like(x)
    for index in range(10, 0, -1):
        b1, b2 = 2 * scaled * b1 - b2 + coeffs[..., index], b1
    value = scaled * b1 - b2 + coeffs[..., 0]
    return jnp.where(below, table["bound"][..., 0], jnp.where(above, table["bound"][..., 1], value))


def _base_angle(b: Array, a: Array, h: Array, poly: dict[str, Array]) -> Array:
    ah, ba = h - a, a - b
    cosine = jnp.sum(ah * ba, axis=-1) / (_norm(ah) * _norm(ba))
    return _polynomial(cosine, poly)


def _sp2_chi(b0: Array, b: Array, a: Array, h: Array, globals_: dict[str, Array]) -> Array:
    angle = _angle(b - a, h - a)
    left, right = jnp.cross(b0 - b, b - a), jnp.cross(h - a, b - a)
    denominator = _norm(left) * _norm(right)
    cosine = jnp.clip(jnp.sum(left * right, axis=-1) / jnp.where(denominator > 0, denominator, 1), -1, 1)
    # Only cos(2*chi) is used. Squaring the normalized plane dot product
    # avoids the acos derivative singularity at planar sp2 geometries.
    planar = cosine * cosine
    d, m, width = (globals_[name] for name in ("hb_sp2_BAH180_rise", "hb_sp2_range_span", "hb_sp2_outer_width"))
    inner = d / 2 * jnp.cos(3 * (jnp.pi - angle)) + d / 2 - 0.5
    rise = jnp.cos(jnp.pi - (jnp.pi * 2 / 3 - angle) / width)
    outer_f = m / 2 * rise + m / 2 - 0.5
    outer_g = (m - d) / 2 * rise + (m - d) / 2 + d - 0.5
    return jnp.where(
        angle > jnp.pi * 2 / 3,
        planar * inner + (1 - planar) * (d - 0.5),
        jnp.where(angle >= jnp.pi * (2 / 3 - width), planar * outer_f + (1 - planar) * outer_g, m - 0.5),
    )


def hbond_score(
    d: Array,
    h: Array,
    a: Array,
    b: Array,
    b0: Array,
    pair: dict[str, Array],
    polynomials: dict[str, dict[str, Array]],
    globals_: dict[str, Array],
) -> Array:
    energy = _polynomial(_norm(a - h), polynomials["AHdist"])
    energy += _polynomial(_angle(a - h, d - h), polynomials["cosAHD"])
    hybrid = pair["hybridization"]
    base = jnp.where((hybrid == 3)[..., None], (b + b0) / 2, b)
    primary = _base_angle(base, a, h, polynomials["cosBAH"])
    secondary = _base_angle(b0, a, h, polynomials["cosBAH"])
    fade = globals_["hb_sp3_softmax_fade"]
    energy += jnp.where(hybrid == 2, jnp.logaddexp(primary * fade, secondary * fade) / fade, primary)
    # Non-sp2 acceptors may use B0=B; use a nonsingular dummy plane for the
    # inactive torsional calculation, before any normalization or derivatives.
    chi_b0 = jnp.where((hybrid == 1)[..., None], b0, b + jnp.asarray([0.3, 0.7, 0.2], b.dtype))
    energy += jnp.where(hybrid == 1, _sp2_chi(chi_b0, b, a, h, globals_), 0)
    energy *= pair["donor_weight"] * pair["acceptor_weight"]
    return jnp.where(energy > 0.1, 0, jnp.where(energy > -0.1, -0.025 + 0.5 * energy - 2.5 * energy * energy, energy))


class HBond(eqx.Module):
    """Fixed-topology hydrogen bonds with bounded donor/acceptor pair tiles."""

    donors: Array
    acceptors: Array
    eligible: Array
    pair_donor: Array
    pair_acceptor: Array
    pair_params: dict[str, Array]
    polynomials: dict[str, dict[str, Array]]
    globals: dict[str, Array]
    region_a: Array
    region_b: Array
    n_atoms: int = eqx.field(static=True)
    n_donors: int = eqx.field(static=True)
    n_acceptors: int = eqx.field(static=True)
    tile_size: int = eqx.field(static=True)

    def __init__(
        self, n_atoms: int, donors: np.ndarray, acceptors: np.ndarray, paths: np.ndarray, *, tile_size: int = 32
    ) -> None:
        data = hbond_database()
        donors, acceptors, paths = np.asarray(donors), np.asarray(acceptors), np.asarray(paths)
        if not isinstance(n_atoms, int) or isinstance(n_atoms, bool) or n_atoms < 1:
            raise ValueError("n_atoms must be a positive integer")
        for name, rows, width, atom_cols, type_col, count in (
            ("donors", donors, 3, 2, 2, len(data["donor_types"])),
            ("acceptors", acceptors, 5, 3, 3, len(data["acceptor_types"])),
        ):
            if rows.ndim != 2 or rows.shape[1] != width or not np.issubdtype(rows.dtype, np.integer):
                raise ValueError(f"{name} must be an integer matrix with {width} columns")
            if np.any((rows[:, :atom_cols] < 0) | (rows[:, :atom_cols] >= n_atoms)):
                raise ValueError(f"{name} contains an invalid atom index")
            if np.any((rows[:, type_col] < 0) | (rows[:, type_col] >= count)) or len(np.unique(rows[:, 0])) != len(
                rows
            ):
                raise ValueError(f"{name} must have valid types and unique atom identities")
        if len(acceptors) and not np.array_equal(
            acceptors[:, 4], np.asarray(data["hybridization"])[0, acceptors[:, 3]]
        ):
            raise ValueError("acceptor hybridization must agree with the parameter table")
        if paths.shape != (len(donors), len(acceptors)) or not np.issubdtype(paths.dtype, np.integer):
            raise ValueError("paths must be an integer [n_donors,n_acceptors] matrix")
        if np.any((paths < 0) | (paths > 5)):
            raise ValueError("paths must contain distances clipped to [0,5]")
        if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size < 1:
            raise ValueError("tile_size must be a positive integer")
        self.n_atoms, self.n_donors, self.n_acceptors = n_atoms, len(donors), len(acceptors)
        self.tile_size = min(tile_size, max(1, len(donors), len(acceptors)))
        tile = self.tile_size
        pad_d, pad_a = (-len(donors)) % tile, (-len(acceptors)) % tile
        self.donors = jnp.asarray(np.pad(donors, ((0, pad_d), (0, 0))), jnp.int32)
        self.acceptors = jnp.asarray(np.pad(acceptors, ((0, pad_a), (0, 0))), jnp.int32)
        allowed = paths >= 5
        self.eligible = jnp.asarray(np.pad(allowed, ((0, pad_d), (0, pad_a))))
        di, ai = np.nonzero(allowed)
        self.pair_donor, self.pair_acceptor = jnp.asarray(di, jnp.int32), jnp.asarray(ai, jnp.int32)
        self.pair_params = {
            name: jnp.asarray(data[name], jnp.float32) for name in ("donor_weight", "acceptor_weight", "hybridization")
        }
        self.polynomials = {name: _polynomial_table(poly) for name, poly in data["polynomials"].items()}
        self.globals = {name: jnp.asarray(value, jnp.float32) for name, value in data["globals"].items()}
        self.region_a = jnp.ones(n_atoms, bool)
        self.region_b = self.region_a

    def interface(self, region_a: np.ndarray, region_b: np.ndarray) -> "HBond":
        masks = interface_masks(self.n_atoms, region_a, region_b)
        return eqx.tree_at(lambda s: (s.region_a, s.region_b), self, tuple(jnp.asarray(m) for m in masks))

    def __call__(self, coordinates: Array) -> Array:
        if coordinates.shape != (self.n_atoms, 3):
            raise ValueError(f"coordinates must have shape ({self.n_atoms},3)")
        if not self.n_donors or not self.n_acceptors:
            return jnp.zeros((), coordinates.dtype)
        capacity = pair_capacity(self.n_atoms, len(self.pair_donor), 1)
        if self.n_atoms <= 256 or len(self.pair_donor) <= capacity:
            return self.sparse_value(coordinates)
        di, ai = self.pair_donor, self.pair_acceptor
        h, a = self.donors[di, 0], self.acceptors[ai, 0]
        regions = (self.region_a[h] & self.region_b[a]) | (self.region_b[h] & self.region_a[a])
        near = regions & (jnp.sum((coordinates[h] - coordinates[a]) ** 2, -1) < self.globals["max_ha_dis"] ** 2)
        selected, fits = compact_indices(near, capacity)
        pairs = (
            jnp.concatenate((di, jnp.zeros(1, di.dtype)))[selected],
            jnp.concatenate((ai, jnp.zeros(1, ai.dtype)))[selected],
            selected < len(di),
        )
        return jax.lax.cond(fits, lambda: self.sparse_value(coordinates, pairs), lambda: self.tiled_value(coordinates))

    def sparse_value(self, coordinates: Array, pairs: tuple[Array, Array, Array] | None = None) -> Array:
        di, ai, valid = (self.pair_donor, self.pair_acceptor, True) if pairs is None else pairs
        donor, acc = self.donors[di], self.acceptors[ai]
        h, d, dt = donor[:, 0], donor[:, 1], donor[:, 2]
        a, b, b0, at = acc[:, 0], acc[:, 1], acc[:, 2], acc[:, 3]
        active = (
            valid
            & self.eligible[di, ai]
            & ((self.region_a[h] & self.region_b[a]) | (self.region_b[h] & self.region_a[a]))
        )
        active &= jnp.sum((coordinates[h] - coordinates[a]) ** 2, -1) < self.globals["max_ha_dis"] ** 2
        xyz = [
            jnp.where(active[:, None], coordinates[i], jnp.asarray(dummy, coordinates.dtype))
            for i, dummy in ((d, [3, 0.3, 0.2]), (h, [2, 0.2, 0.1]), (a, [0, 0, 0]), (b, [-1, 0, 0]), (b0, [-1, 1, 0]))
        ]
        pair = {name: value[dt, at] for name, value in self.pair_params.items()}
        polys = {
            name: {field: value[dt, at] for field, value in poly.items()} for name, poly in self.polynomials.items()
        }
        return jnp.sum(jnp.where(active, hbond_score(*xyz, pair, polys, self.globals), 0))

    def tiled_value(self, coordinates: Array) -> Array:
        tile = self.tile_size
        n_acc_tiles = len(self.acceptors) // tile

        def block(index: Array, total: Array) -> Array:
            row, col = (index // n_acc_tiles) * tile, (index % n_acc_tiles) * tile
            donor = jax.lax.dynamic_slice(self.donors, (row, 0), (tile, 3))
            acc = jax.lax.dynamic_slice(self.acceptors, (col, 0), (tile, 5))
            h, d, dt = donor[:, 0, None], donor[:, 1, None], donor[:, 2, None]
            a, b, b0, at = acc[:, 0], acc[:, 1], acc[:, 2], acc[:, 3]
            regions = (self.region_a[h] & self.region_b[a]) | (self.region_b[h] & self.region_a[a])
            active = jax.lax.dynamic_slice(self.eligible, (row, col), (tile, tile)) & regions
            active &= jnp.sum((coordinates[h] - coordinates[a]) ** 2, axis=-1) < self.globals["max_ha_dis"] ** 2
            # Dummy geometry must be nonsingular for every inactive polynomial,
            # angle, and torsion branch; masking an already-NaN derivative fails.
            xyz = [
                jnp.where(active[..., None], coordinates[i], jnp.asarray(dummy, coordinates.dtype))
                for i, dummy in (
                    (d, [3, 0.3, 0.2]),
                    (h, [2, 0.2, 0.1]),
                    (a, [0, 0, 0]),
                    (b, [-1, 0, 0]),
                    (b0, [-1, 1, 0]),
                )
            ]
            pair = {name: value[dt, at] for name, value in self.pair_params.items()}
            polys = {
                name: {field: value[dt, at] for field, value in poly.items()} for name, poly in self.polynomials.items()
            }
            values = hbond_score(*xyz, pair, polys, self.globals)
            return total + jnp.where(active, values, 0).sum()

        count = (len(self.donors) // tile) * n_acc_tiles
        return jax.lax.fori_loop(0, count, block, jnp.zeros((), coordinates.dtype))
