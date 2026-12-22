"""Full-atom disulfide energy term (``dslf_fa13``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ._kinematics import torsion
from .hbond import _angle, _norm
from .nonbonded import database

if TYPE_CHECKING:
    from .prepare import PreparedSystem

# tmol/database/default/scoring/disulfide.yaml, homochiral rows
_SHIFT, _TERM_WEIGHT = 2.0, 0.1
_D_LOCATION, _D_SCALE, _D_SHAPE = 2.01, 0.08, 6.0
_ANGLE_LOG_A, _ANGLE_KAPPA, _ANGLE_MU = -419.8120, 419.7, 1.8189
# (log A, kappa, mu) per mixture component
_SS_MIXTURE = ((-32.9599, 30.9053, -1.5026), (-23.3471, 20.9805, 1.6125))
_CS_MIXTURE = ((-15.8644, 13.3778, -1.2601), (-16.9017, 13.6370, 1.3618), (-7.0219, 2.9327, -3.0115))
_DENSITY_FLOOR = float(np.exp(-20.0))


def _mixture_nll(phi: Array, mixture: tuple[tuple[float, float, float], ...]) -> Array:
    log_a, kappa, mu = jnp.asarray(mixture, phi.dtype).T
    return -jnp.log(_DENSITY_FLOOR + jnp.sum(jnp.exp(log_a + kappa * jnp.cos(phi[..., None] - mu)), axis=-1))


class DisulfideScore(eqx.Module):
    """Differentiable full-atom ``dslf_fa13`` disulfide geometry potential."""

    indices: Array  # [P, 6] int32: (CA1, CB1, SG1, SG2, CB2, CA2)
    weight: float = eqx.field(static=True, default=1.25)

    def pair_energies(self, coordinates: Array) -> Array:
        """Return unweighted per-disulfide-bond energies ``[P]``."""
        dtype = coordinates.dtype
        if len(self.indices) == 0:
            return jnp.zeros((0,), dtype)
        pts = coordinates[self.indices]  # [P, 6, 3]
        ca1, cb1, sg1, sg2, cb2, ca2 = (pts[:, k, :] for k in range(6))

        z = (_norm(sg1 - sg2) - _D_LOCATION) / _D_SCALE
        energy = 0.5 * z**2 - jnp.log(jax.scipy.special.erfc(-_D_SHAPE * z / 2**0.5) + _DENSITY_FLOOR)
        for angle in (_angle(cb1 - sg1, sg2 - sg1), _angle(cb2 - sg2, sg1 - sg2)):
            energy += -_ANGLE_LOG_A - _ANGLE_KAPPA * jnp.cos(angle - _ANGLE_MU)
        energy += _mixture_nll(torsion(jnp.stack((cb1, sg1, sg2, cb2), axis=-2)), _SS_MIXTURE)
        for quad in ((ca1, cb1, sg1, sg2), (ca2, cb2, sg2, sg1)):
            energy += _mixture_nll(torsion(jnp.stack(quad, axis=-2)), _CS_MIXTURE)
        return _TERM_WEIGHT * energy - _SHIFT

    def __call__(self, coordinates: Array) -> Array:
        return jnp.asarray(self.weight, coordinates.dtype) * jnp.sum(self.pair_energies(coordinates))

    @classmethod
    def from_system(
        cls,
        system: PreparedSystem,
        *,
        pairs: Sequence[tuple[int, int]] | None = None,
        coordinates: Array | None = None,
        cutoff: float = 2.8,
        weight: float = 1.25,
    ) -> DisulfideScore:
        """Score the given residue-index ``pairs``, or pair each CYS with its closest unpaired SG within ``cutoff``."""
        if system.topology is None:
            raise ValueError("DisulfideScore.from_system requires system.topology")
        templates = database()["residues"]
        coords = np.asarray(system.coordinates if coordinates is None else coordinates, np.float64)

        cys_atoms: dict[int, tuple[int, int, int]] = {}
        for r, (rtype, mapping) in enumerate(
            zip(system.topology.residue_types, system.topology.atom_maps, strict=True)
        ):
            rec = templates[rtype]
            if rec["name3"] != "CYS":
                continue
            names = {str(n): int(mapping[i]) for i, n in enumerate(rec["atom_names"])}
            if {"CA", "CB", "SG"}.issubset(names):
                cys_atoms[r] = (names["CA"], names["CB"], names["SG"])

        selected: list[tuple[int, int]] = []
        if pairs is not None:
            for r1, r2 in pairs:
                if r1 not in cys_atoms or r2 not in cys_atoms:
                    raise ValueError(f"disulfide pair ({r1}, {r2}) does not reference CYS residues with CA/CB/SG")
                selected.append((r1, r2))
        else:
            unpaired = sorted(cys_atoms)
            while unpaired:
                r1 = unpaired.pop(0)
                sg1 = coords[cys_atoms[r1][2]]
                near = [(float(np.linalg.norm(sg1 - coords[cys_atoms[r2][2]])), r2) for r2 in unpaired]
                if near and min(near)[0] <= cutoff:
                    r2 = min(near)[1]
                    unpaired.remove(r2)
                    selected.append((r1, r2))

        rows = [(*cys_atoms[r1], cys_atoms[r2][2], cys_atoms[r2][1], cys_atoms[r2][0]) for r1, r2 in selected]
        idx_arr = np.asarray(rows, np.int32).reshape(-1, 6)
        return cls(indices=jnp.asarray(idx_arr, jnp.int32), weight=float(weight))
