from __future__ import annotations

from typing import TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from .packing import _PairScore


def coupled_score(scorer: _PairScore, a: np.ndarray, b: np.ndarray) -> _PairScore:
    def coupled(indices: np.ndarray) -> np.ndarray:
        valid = indices >= 0
        ids = np.maximum(indices, 0)
        axes = tuple(range(1, indices.ndim))
        return (a[ids] & valid).any(axes) & (b[ids] & valid).any(axes)

    nb = scorer.nonbonded
    i, j = np.asarray(nb.pair_i), np.asarray(nb.pair_j)
    keep = coupled(np.stack((i, j), -1))
    nb = eqx.tree_at(lambda s: (s.pair_i, s.pair_j), nb, (jnp.asarray(i[keep]), jnp.asarray(j[keep])))
    hb = scorer.hbond
    di, ai = np.asarray(hb.pair_donor), np.asarray(hb.pair_acceptor)
    donor, acceptor = np.asarray(hb.donors)[di], np.asarray(hb.acceptors)[ai]
    keep = coupled(np.concatenate((donor[:, :2], acceptor[:, :3]), -1))
    hb = eqx.tree_at(lambda s: (s.pair_donor, s.pair_acceptor), hb, (jnp.asarray(di[keep]), jnp.asarray(ai[keep])))
    cart = scorer.cartbonded
    active = tuple(
        jnp.asarray(np.asarray(mask) & coupled(np.asarray(ids)))
        for ids, mask in zip(cart.indices, cart.active, strict=True)
    )
    cart = eqx.tree_at(lambda s: s.active, cart, active)
    result = eqx.tree_at(lambda s: (s.nonbonded, s.hbond, s.cartbonded), scorer, (nb, hb, cart))
    lk = scorer.lkball
    if lk is not None:
        dependencies = []
        for variable in (a, b):
            dependent = variable.copy()
            for indices, slots in ((lk.donor_indices, lk.donor_slots), (lk.acceptor_indices, lk.acceptor_slots)):
                moving = variable[np.asarray(indices)].any(-1)
                dependent[np.asarray(slots)[moving, 0]] = True
            dependencies.append(dependent)
        i, j = np.asarray(lk.pair_i), np.asarray(lk.pair_j)
        va, vb = dependencies
        keep = (va[i] & vb[j]) | (vb[i] & va[j])
        # LK's region masks remain the full residue interface: water frames may
        # depend on a variable hydrogen attached to a retained backbone atom.
        lk = eqx.tree_at(lambda s: (s.pair_i, s.pair_j), lk, (jnp.asarray(i[keep]), jnp.asarray(j[keep])))
        result = eqx.tree_at(lambda s: s.lkball, result, lk)
    if scorer.backbone is not None:
        backbone = scorer.backbone
        keep = coupled(np.asarray(backbone.indices))
        backbone = eqx.tree_at(lambda s: s.active, backbone, backbone.active & jnp.asarray(keep))
        result = eqx.tree_at(lambda s: s.backbone, result, backbone)
    return result
