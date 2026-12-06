from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .potentials import _desolv, _vdw, connectivity_weight, lj_radial, lj_sigma, lk_radial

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


LJ_KEYS = ("sigma", "epsilon", "linear", "far", "linear_value", "linear_slope", "far_value", "far_slope")
LK_KEYS = (
    "plateau",
    "close_start",
    "close_end",
    "close_value",
    "close_slope",
    "far_value",
    "far_slope",
    "coefficient",
    "inv_lambda2",
    "radius",
    "heavy",
)


class RadialParameters(eqx.Module):
    atom_types: Array
    lj: dict[str, Array]
    lk: dict[str, Array]
    cutoff: Array
    n_types: int = eqx.field(static=True)

    def __init__(
        self,
        nonbonded: Nonbonded | None = None,
        *,
        atom_types: Array | None = None,
        lj: dict[str, Array] | None = None,
        lk: dict[str, Array] | None = None,
        cutoff: Array | None = None,
        n_types: int | None = None,
    ) -> None:
        if nonbonded is None:
            if atom_types is None or lj is None or lk is None or cutoff is None or n_types is None:
                raise ValueError("RadialParameters requires either nonbonded or explicit tables")
            self.atom_types, self.lj, self.lk, self.cutoff, self.n_types = atom_types, lj, lk, cutoff, n_types
            return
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

    def _pairs_by_type(self, tables: dict[str, Array], ti: Array, tj: Array) -> dict[str, Array]:
        index = ti * self.n_types + tj
        return {k: v[index] for k, v in tables.items()}

    def lj_score_by_type(self, r: Array, path: Array, ti: Array, tj: Array) -> tuple[Array, Array]:
        p = self._pairs_by_type(self.lj, ti, tj)
        weight = connectivity_weight(path) * (r < self.cutoff)
        return lj_radial(
            r,
            weight,
            p["sigma"],
            p["epsilon"],
            p["linear"],
            p["far"],
            p["linear_value"],
            p["linear_slope"],
            p["far_value"],
            p["far_slope"],
            self.cutoff,
        )

    def directed_by_type(self, r: Array, path: Array, ti: Array, tj: Array) -> Array:
        p = self._pairs_by_type(self.lk, ti, tj)
        weight = connectivity_weight(path) * ((r < self.cutoff) & p["heavy"])
        return lk_radial(
            r,
            weight,
            p["close_start"],
            p["close_end"],
            p["plateau"],
            p["close_value"],
            p["close_slope"],
            self.cutoff - 1.5,
            p["far_value"],
            p["far_slope"],
            p["coefficient"],
            p["inv_lambda2"],
            p["radius"],
            self.cutoff,
        )

    def lj_score(self, r: Array, path: Array, i: Array, j: Array) -> tuple[Array, Array]:
        return self.lj_score_by_type(r, path, self.atom_types[i], self.atom_types[j])

    def directed(self, r: Array, path: Array, i: Array, j: Array) -> Array:
        return self.directed_by_type(r, path, self.atom_types[i], self.atom_types[j])

    def packed(self) -> tuple[Array, Array]:
        """Pack [T*T, 8] LJ and [T*T, 11] LK float32 tables for Pallas/Metal GPU kernels."""
        lj_pack = jnp.stack([self.lj[k].astype(jnp.float32) for k in LJ_KEYS], axis=-1)
        lk_pack = jnp.stack([self.lk[k].astype(jnp.float32) for k in LK_KEYS], axis=-1)
        return lj_pack, lk_pack


@cache
def global_radial_parameters(device: jax.Device) -> RadialParameters:
    """Global [T, T] radial tables shared across every canonical protein on a device."""
    from .nonbonded import database

    data = database()
    with jax.ensure_compile_time_eval(), jax.default_device(device):
        types = {k: jnp.asarray(v) for k, v in data["type_params"].items()}
        globals_ = {k: jnp.asarray(v, jnp.float32) for k, v in data["lj_globals"].items()}
        lj, lk = _derive(types, globals_)
        return RadialParameters(
            atom_types=jnp.empty(0, jnp.int32),
            lj=lj,
            lk=lk,
            cutoff=globals_["max_dis"],
            n_types=len(data["atom_types"]),
        )
