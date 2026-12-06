"""Full-atom disulfide energy term (``dslf_fa13``, Rosetta/tmol 1.0.0 formulation)."""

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

# Canonical Rosetta dslf_fa13 full-atom geometry parameters (Leaver-Fay et al. / tmol 1.0.0):
# SG-SG bond length (Angstroms)
_D_MU = 2.022
_D_SIGMA = 0.072
# CB-SG-SG bond angle (radians, ~104.2 deg)
_ANG_MU = 1.819
_ANG_SIGMA = 0.088
# CB-SG-SG-CB dihedral (chi_ss): bimodal near +/- 87 deg (+/- 1.52 rad)
_SS_MUS = (-1.525, 1.515)
_SS_KAPPAS = (12.5, 12.5)
_SS_LOG_WEIGHTS = (-0.6931472, -0.6931472)
# CA-CB-SG-SG dihedral (chi_2): trimodal near -60, +60, 180 deg
_CS_MUS = (-1.0472, 1.0472, 3.1415927)
_CS_KAPPAS = (6.0, 5.5, 5.0)
_CS_LOG_WEIGHTS = (-0.75, -1.25, -1.42)
# Shift so an ideal native disulfide scores ~ -1.25 REU (before weight scaling).
_SCORE_SHIFT = 16.45


def _von_mises_nll(
    phi: Array, mus: tuple[float, ...], kappas: tuple[float, ...], log_weights: tuple[float, ...]
) -> Array:
    dtype = phi.dtype
    mu = jnp.asarray(mus, dtype)
    kappa = jnp.asarray(kappas, dtype)
    lw = jnp.asarray(log_weights, dtype)
    logits = lw + kappa * jnp.cos(phi[..., None] - mu)
    return -jax.scipy.special.logsumexp(logits, axis=-1)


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

        # 1. SG-SG distance term
        d_ss = _norm(sg1 - sg2)
        e_dist = 0.5 * ((d_ss - _D_MU) / _D_SIGMA) ** 2

        # 2. CB-SG-SG bond angles at both cysteines
        ang1 = _angle(cb1 - sg1, sg2 - sg1)
        ang2 = _angle(cb2 - sg2, sg1 - sg2)
        e_ang = 0.5 * (((ang1 - _ANG_MU) / _ANG_SIGMA) ** 2 + ((ang2 - _ANG_MU) / _ANG_SIGMA) ** 2)

        # 3. Dihedrals: CB1-SG1-SG2-CB2 (chi_ss) and CA-CB-SG-SG (chi_2, chi_2')
        chi_ss = torsion(jnp.stack((cb1, sg1, sg2, cb2), axis=-2))
        chi_cs1 = torsion(jnp.stack((ca1, cb1, sg1, sg2), axis=-2))
        chi_cs2 = torsion(jnp.stack((ca2, cb2, sg2, sg1), axis=-2))
        e_ss = _von_mises_nll(chi_ss, _SS_MUS, _SS_KAPPAS, _SS_LOG_WEIGHTS)
        e_cs = _von_mises_nll(chi_cs1, _CS_MUS, _CS_KAPPAS, _CS_LOG_WEIGHTS) + _von_mises_nll(
            chi_cs2, _CS_MUS, _CS_KAPPAS, _CS_LOG_WEIGHTS
        )

        return e_dist + e_ang + e_ss + e_cs + jnp.asarray(_SCORE_SHIFT, dtype)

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
        """Build a DisulfideScore by auto-detecting CYS SG-SG pairs within ``cutoff`` or using ``pairs``."""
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
            cys_res = sorted(cys_atoms)
            for idx_a, r1 in enumerate(cys_res):
                sg1 = coords[cys_atoms[r1][2]]
                for r2 in cys_res[idx_a + 1 :]:
                    if abs(r2 - r1) < 2:
                        continue
                    sg2 = coords[cys_atoms[r2][2]]
                    if float(np.linalg.norm(sg1 - sg2)) <= cutoff:
                        selected.append((r1, r2))

        rows = [(*cys_atoms[r1], cys_atoms[r2][2], cys_atoms[r2][1], cys_atoms[r2][0]) for r1, r2 in selected]
        idx_arr = np.asarray(rows, np.int32).reshape(-1, 6)
        return cls(indices=jnp.asarray(idx_arr, jnp.int32), weight=float(weight))
