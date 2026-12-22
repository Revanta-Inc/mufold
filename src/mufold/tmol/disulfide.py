"""Full-atom disulfide energy term (``dslf_fa13``)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._kinematics import torsion
from .hbond import _angle, _norm
from .nonbonded import database, interface_masks

if TYPE_CHECKING:
    from ._topology import ProteinTopology

_DETECTION_CUTOFF = 2.5
# tmol/database/default/scoring/disulfide.yaml, homochiral rows
_SHIFT, _TERM_WEIGHT = 2.0, 0.1
_D_LOCATION, _D_SCALE, _D_SHAPE = 2.01, 0.08, 6.0
_ANGLE_LOG_A, _ANGLE_KAPPA, _ANGLE_MU = -419.8120, 419.7, 1.8189
# (log A, kappa, mu) per mixture component
_SS_MIXTURE = ((-32.9599, 30.9053, -1.5026), (-23.3471, 20.9805, 1.6125))
_CS_MIXTURE = ((-15.8644, 13.3778, -1.2601), (-16.9017, 13.6370, 1.3618), (-7.0219, 2.9327, -3.0115))
_DENSITY_FLOOR = float(np.exp(-20.0))
# Stands in for masked rows, whose coincident atoms would give NaN gradients.
_DUMMY = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1], [2, 1, 1], [2, 2, 0]], np.float32)


def _mixture_nll(phi: Array, mixture: tuple[tuple[float, float, float], ...]) -> Array:
    log_a, kappa, mu = jnp.asarray(mixture, phi.dtype).T
    return -jnp.log(_DENSITY_FLOOR + jnp.sum(jnp.exp(log_a + kappa * jnp.cos(phi[..., None] - mu)), axis=-1))


def disulfide_energies(points: Array) -> Array:
    """Unweighted ``dslf_fa13`` of CA1, CB1, SG1, SG2, CB2, CA2 coordinates ``[..., 6, 3]``."""
    ca1, cb1, sg1, sg2, cb2, ca2 = (points[..., k, :] for k in range(6))
    z = (_norm(sg1 - sg2) - _D_LOCATION) / _D_SCALE
    energy = 0.5 * z**2 - jnp.log(jax.scipy.special.erfc(-_D_SHAPE * z / 2**0.5) + _DENSITY_FLOOR)
    for angle in (_angle(cb1 - sg1, sg2 - sg1), _angle(cb2 - sg2, sg1 - sg2)):
        energy += -_ANGLE_LOG_A - _ANGLE_KAPPA * jnp.cos(angle - _ANGLE_MU)
    energy += _mixture_nll(torsion(jnp.stack((cb1, sg1, sg2, cb2), axis=-2)), _SS_MIXTURE)
    for quad in ((ca1, cb1, sg1, sg2), (ca2, cb2, sg2, sg1)):
        energy += _mixture_nll(torsion(jnp.stack(quad, axis=-2)), _CS_MIXTURE)
    return _TERM_WEIGHT * energy - _SHIFT


class DisulfideScore(eqx.Module):
    """Unweighted ``dslf_fa13`` over the disulfide bonds of a prepared system."""

    indices: Array
    active: Array

    def __init__(self, indices: np.ndarray) -> None:
        self.indices = jnp.asarray(indices, jnp.int32)
        self.active = jnp.ones(len(indices), bool)

    def interface(self, region_a: np.ndarray, region_b: np.ndarray) -> DisulfideScore:
        a, b = (jnp.asarray(mask)[self.indices] for mask in interface_masks(len(region_a), region_a, region_b))
        selected = jnp.all(a | b, axis=1) & jnp.any(a, axis=1) & jnp.any(b, axis=1)
        return eqx.tree_at(lambda s: s.active, self, self.active & selected)

    def __call__(self, coordinates: Array) -> Array:
        if not len(self.indices):
            return jnp.zeros((), coordinates.dtype)
        points = jnp.where(self.active[:, None, None], coordinates[self.indices], _DUMMY.astype(coordinates.dtype))
        return jnp.sum(jnp.where(self.active, disulfide_energies(points), 0))


def prepare_disulfides(topology: ProteinTopology) -> DisulfideScore:
    def atoms(r: int) -> list[int]:
        names = database()["residues"][topology.residue_types[r]]["atom_names"]
        return [int(topology.atom_maps[r][names.index(name)]) for name in ("CA", "CB", "SG")]

    rows = [atoms(a) + atoms(b)[::-1] for (a, port), (b, _) in topology.peers.items() if port == "dslf" and a < b]
    return DisulfideScore(np.asarray(rows, np.int32).reshape(-1, 6))


def find_disulfides(sulfurs: Iterable[int], coordinates: np.ndarray) -> list[tuple[int, int]]:
    """Pair each SG in turn with the closest later unpaired SG in bonding range, as Tmol does."""
    unpaired, pairs = [int(i) for i in sulfurs], []
    while len(unpaired) > 1:
        first = unpaired.pop(0)
        distances = np.linalg.norm(coordinates[unpaired] - coordinates[first], axis=-1)
        if distances.min() < _DETECTION_CUTOFF:
            pairs.append((first, unpaired.pop(int(distances.argmin()))))
    return pairs
