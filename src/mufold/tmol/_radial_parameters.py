from __future__ import annotations

from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .potentials import _desolv, _to_zero, _vdw, connectivity_weight, interpolate, lj_sigma

if TYPE_CHECKING:
    from .nonbonded import Nonbonded


@jax.jit
def _derive(types: dict[str, Array], globals_: dict[str, Array]) -> tuple[dict[str, Array], dict[str, Array]]:
    i, j = ({k: v[axis] for k, v in types.items()} for axis in ((slice(None), None), (None, slice(None))))
    sigma = lj_sigma(i, j, globals_)
    epsilon = jnp.sqrt(i["lj_wdepth"]) * jnp.sqrt(j["lj_wdepth"])
    linear = sigma * globals_["lj_dlin_sigma_factor"]
    far = jnp.minimum(jnp.maximum(sigma, globals_["max_dis"] - 1.5), globals_["max_dis"] - 0.1)
    linear_value, linear_slope = _vdw(linear, sigma, epsilon)
    far_value, far_slope = _vdw(far, sigma, epsilon)
    lj = {
        "sigma": sigma,
        "epsilon": epsilon,
        "linear": linear,
        "far": far,
        "linear_value": linear_value,
        "linear_slope": linear_slope,
        "far_value": far_value,
        "far_slope": far_slope,
    }
    minimum = sigma * 0.89
    minimum = jnp.where(i["is_carbon_lk"] & j["is_carbon_lk"], jnp.maximum(minimum, 4.2), minimum)
    grid = jnp.floor(20 * minimum**2)
    close_start = jnp.sqrt(jnp.maximum(0, grid - 29) / 20)
    close_end = jnp.sqrt(jnp.minimum(grid + 21, 405) / 20)
    plateau = _desolv(minimum, i, j)[0]
    close_value, close_slope = _desolv(close_end, i, j)
    far_value, far_slope = _desolv(globals_["max_dis"] - 1.5, i, j)
    coefficient = -i["lk_dgfree"] / (2 * jnp.asarray(5.56832799683, jnp.float32) * i["lk_lambda"])
    lk = {
        "plateau": plateau,
        "close_start": close_start,
        "close_end": close_end,
        "close_value": close_value,
        "close_slope": close_slope,
        "far_value": far_value,
        "far_slope": far_slope,
        "coefficient": j["lk_volume"] * coefficient,
        "inv_lambda2": 1 / i["lk_lambda"] ** 2,
        "radius": i["lj_radius"],
        "heavy": ~i["is_hydrogen"] & ~j["is_hydrogen"],
    }
    shape = sigma.shape
    return (
        {k: jnp.broadcast_to(v, shape).reshape(-1) for k, v in lj.items()},
        {k: jnp.broadcast_to(v, shape).reshape(-1) for k, v in lk.items()},
    )


class RadialParameters(eqx.Module):
    atom_types: Array
    lj: dict[str, Array]
    lk: dict[str, Array]
    cutoff: Array
    n_types: int = eqx.field(static=True)

    def __init__(self, nonbonded: Nonbonded) -> None:
        fields = jax.device_get(nonbonded.type_params)
        keys = sorted(fields)
        matrix = np.stack([fields[k].astype(np.float32) for k in keys], -1)
        _, first, inverse = np.unique(matrix, axis=0, return_index=True, return_inverse=True)
        device = nonbonded.charges.device
        types = jax.device_put({k: fields[k][first] for k in keys}, device)
        self.atom_types = jax.device_put(inverse.astype(np.int32), device)
        self.n_types = len(first)
        self.lj, self.lk = _derive(types, nonbonded.lj_globals)
        self.cutoff = nonbonded.lj_globals["max_dis"]

    def _pairs(self, tables: dict[str, Array], i: Array, j: Array) -> dict[str, Array]:
        index = self.atom_types[i] * self.n_types + self.atom_types[j]
        return {k: v[index] for k, v in tables.items()}

    def lj_score(self, r: Array, path: Array, i: Array, j: Array) -> tuple[Array, Array]:
        p = self._pairs(self.lj, i, j)
        safe = jnp.maximum(r, p["linear"])
        value = jnp.where(
            r > p["far"],
            _to_zero(r, p["far"], p["far_value"], p["far_slope"], self.cutoff),
            jnp.where(
                r > p["linear"],
                _vdw(safe, p["sigma"], p["epsilon"])[0],
                p["linear_value"] + p["linear_slope"] * (r - p["linear"]),
            ),
        )
        weight = connectivity_weight(path) * (r < self.cutoff)
        return weight * jnp.where(r < p["sigma"], -p["epsilon"], value), weight * jnp.where(
            r < p["sigma"], value + p["epsilon"], 0
        )

    def directed(self, r: Array, path: Array, i: Array, j: Array) -> Array:
        p = self._pairs(self.lk, i, j)
        safe = jnp.maximum(r, p["close_end"])
        direct = p["coefficient"] / safe**2 * jnp.exp(-((safe - p["radius"]) ** 2) * p["inv_lambda2"])
        far = self.cutoff - 1.5
        value = jnp.where(
            r > far,
            _to_zero(r, far, p["far_value"], p["far_slope"], self.cutoff),
            jnp.where(
                r > p["close_end"],
                direct,
                jnp.where(
                    r > p["close_start"],
                    interpolate(
                        r, p["close_start"], p["plateau"], 0.0, p["close_end"], p["close_value"], p["close_slope"]
                    ),
                    p["plateau"],
                ),
            ),
        )
        return connectivity_weight(path) * ((r < self.cutoff) & p["heavy"]) * value
