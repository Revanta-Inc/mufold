import functools
from collections.abc import Callable, Mapping
from typing import Any

import jax.numpy as jnp
from jaxtyping import Array, Float

from mufold.models.opendde.tfg import geometry

__all__ = [
    "POTENTIALS",
    "Features",
    "PotentialFn",
    "experimental_torsion_energy",
    "flat_bottom_linear",
    "flat_bottom_parabolic",
    "interchain_bond_energy",
    "linear_bond_energy",
    "pairwise_distance_bounds",
    "pairwise_distance_energy",
    "planar_improper_energy",
    "stereo_bond_energy",
    "user_distance_restraint_energy",
    "vdw_radii",
]

type Features = Mapping[str, Any]
type PotentialFn = Callable[[Float[Array, "... n 3"], Features], Float[Array, "..."]]


def flat_bottom_linear(
    value: Float[Array, "... m"],
    *,
    lower: Float[Array, "... m"] | float | None = None,
    upper: Float[Array, "... m"] | float | None = None,
    k: Float[Array, "... m"] | float = 1.0,
) -> Float[Array, "... m"]:
    energy = jnp.zeros_like(value)
    if lower is not None:
        energy = energy + k * jnp.maximum(lower - value, 0.0)
    if upper is not None:
        energy = energy + k * jnp.maximum(value - upper, 0.0)
    return energy


def flat_bottom_parabolic(
    value: Float[Array, "... m"],
    *,
    lower: Float[Array, "... m"] | float | None = None,
    upper: Float[Array, "... m"] | float | None = None,
    k: Float[Array, "... m"] | float = 1.0,
) -> Float[Array, "... m"]:
    energy = jnp.zeros_like(value)
    if lower is not None:
        energy = energy + 0.5 * k * jnp.square(jnp.maximum(lower - value, 0.0))
    if upper is not None:
        energy = energy + 0.5 * k * jnp.square(jnp.maximum(value - upper, 0.0))
    return energy


def _total(energy: Float[Array, "... m"]) -> Float[Array, "..."]:
    """Sum per-restraint energies into one scalar per batch element."""
    return energy.sum(axis=-1)


def _empty(coords: Float[Array, "... n 3"]) -> Float[Array, "..."]:
    return jnp.zeros(coords.shape[:-2], coords.dtype)


@functools.cache
def vdw_radii() -> Float[Array, " 128"]:
    """Van der Waals radii indexed by `ref_element`'s one-hot position."""
    from rdkit.Chem import GetPeriodicTable

    table = GetPeriodicTable()
    return jnp.zeros(128).at[:118].set([table.GetRvdw(z) for z in range(1, 119)])


def interchain_bond_energy(
    coords: Float[Array, "... n 3"], feats: Features, *, buffer: float = 2.0
) -> Float[Array, "..."]:
    index = feats["interchain_bond_index"]
    if index.shape[-1] == 0:
        return _empty(coords)
    return _total(flat_bottom_linear(geometry.distance(coords, index), upper=buffer))


def linear_bond_energy(
    coords: Float[Array, "... n 3"], feats: Features, *, buffer: float = 0.08726646259
) -> Float[Array, "..."]:
    """Hold triple-bonded triples straight: angle >= pi - buffer."""
    index = feats["linear_triple_bond_index"]
    if index.shape[-1] == 0:
        return _empty(coords)
    value = geometry.angle(coords, index)
    return _total(flat_bottom_linear(value, lower=jnp.pi - buffer))


def stereo_bond_energy(
    coords: Float[Array, "... n 3"], feats: Features, *, buffer: float = 0.52360
) -> Float[Array, "..."]:
    index = feats["stereo_bond_index"]
    if index.shape[-1] == 0:
        return _empty(coords)
    trans = feats["stereo_bond_orientation"] > 0.5
    value = geometry.abs_dihedral(coords, index)
    # One bound per restraint; the unused side is pushed out of range.
    lower = jnp.where(trans, jnp.pi - buffer, -jnp.inf)
    upper = jnp.where(trans, jnp.inf, buffer)
    return _total(flat_bottom_linear(value, lower=lower, upper=upper))


def planar_improper_energy(coords: Float[Array, "... n 3"], feats: Features) -> Float[Array, "..."]:
    index = feats["planar_improper_index"]
    if index.shape[-1] == 0:
        return _empty(coords)
    return _total(geometry.out_of_plane_energy(coords, index))


def experimental_torsion_energy(coords: Float[Array, "... n 3"], feats: Features) -> Float[Array, "..."]:
    index = feats["experimental_torsion_index"]
    if index.shape[-1] == 0:
        return _empty(coords)
    force_constants = feats["experimental_torsion_force_constant"]
    signs = feats["experimental_torsion_sign"]

    c = jnp.cos(geometry.dihedral(coords, index))
    c2 = c * c
    cosines = [
        c,
        2.0 * c2 - 1.0,
        c * (4.0 * c2 - 3.0),
        8.0 * c2 * c2 - 8.0 * c2 + 1.0,
        c * (16.0 * c2 * c2 - 20.0 * c2 + 5.0),
        32.0 * c2**3 - 48.0 * c2 * c2 + 18.0 * c2 - 1.0,
    ]
    energy = sum(force_constants[..., order] * (1.0 + signs[..., order] * cos_n) for order, cos_n in enumerate(cosines))
    return _total(energy)


def pairwise_distance_bounds(
    feats: Features,
    *,
    bond_buffer: float = 0.05,
    angle_buffer: float = 0.05,
    clash_buffer: float = 0.05,
) -> tuple[Float[Array, " m"], Float[Array, " m"]]:
    index = feats["pairwise_distance_index"]
    is_bond = feats["pairwise_distance_is_bond"].astype(jnp.int32)
    is_angle = feats["pairwise_distance_is_angle"].astype(jnp.int32)
    kind = is_bond + (is_angle << 1)

    both = min(bond_buffer, angle_buffer)
    lower_slack = jnp.asarray([clash_buffer, bond_buffer, angle_buffer, both])[kind]
    upper_slack = jnp.asarray([0.0, bond_buffer, angle_buffer, both])[kind]

    lower = feats["pairwise_distance_lower_bound"] * (1.0 - lower_slack)
    upper = feats["pairwise_distance_upper_bound"] * (1.0 + upper_slack)
    upper = jnp.where(kind == 0, jnp.inf, upper)

    radii = vdw_radii()[feats["ref_element"].argmax(axis=-1)]
    vdw_limit = 0.35 + 0.5 * (radii[index[0]] + radii[index[1]])
    bonded = (kind & 1).astype(bool)
    lower = jnp.where(bonded, lower, jnp.maximum(lower, vdw_limit))
    upper = jnp.where(bonded, jnp.minimum(upper, vdw_limit), upper)
    return lower, upper


def pairwise_distance_energy(
    coords: Float[Array, "... n 3"],
    feats: Features,
    *,
    bond_buffer: float = 0.05,
    angle_buffer: float = 0.05,
    clash_buffer: float = 0.05,
) -> Float[Array, "..."]:
    index = feats["pairwise_distance_index"]
    if index.shape[-1] == 0:
        return _empty(coords)
    lower, upper = pairwise_distance_bounds(
        feats,
        bond_buffer=bond_buffer,
        angle_buffer=angle_buffer,
        clash_buffer=clash_buffer,
    )
    value = geometry.distance(coords, index)
    return _total(flat_bottom_parabolic(value, lower=lower, upper=upper))


def user_distance_restraint_energy(
    coords: Float[Array, "... n 3"],
    feats: Features,
) -> Float[Array, "..."]:
    index = feats["user_distance_restraint_index"]
    if index.shape[-1] == 0:
        return _empty(coords)
    lower = jnp.asarray(feats["user_distance_restraint_lower_bound"], coords.dtype)
    upper = jnp.asarray(feats["user_distance_restraint_upper_bound"], coords.dtype)
    value = geometry.distance(coords, index)
    return _total(flat_bottom_parabolic(value, lower=lower, upper=upper))


POTENTIALS: dict[str, PotentialFn] = {
    "InterchainBondPotential": interchain_bond_energy,
    "UserDistanceRestraintPotential": user_distance_restraint_energy,
    "LinearBondPotential": linear_bond_energy,
    "StereoBondPotential": stereo_bond_energy,
    "PlanarImproperPotential": planar_improper_energy,
    "ExperimentalTorsionPotential": experimental_torsion_energy,
    "PairwiseDistancePotential": pairwise_distance_energy,
}
