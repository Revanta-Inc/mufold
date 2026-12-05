from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .scoring import Beta2016, ScoreFunction

if TYPE_CHECKING:
    from .packing import _OneBodyScore, _PairScore


class CompactScore(eqx.Module):
    compact_model: eqx.Module
    atom_indices: Array
    weights: Array

    def __call__(self, coordinates: Array) -> Array:
        return eqx.tree_at(lambda s: s.weights, self.compact_model, self.weights)(coordinates)


def _components(model: ScoreFunction | _PairScore | _OneBodyScore) -> Iterator[ScoreFunction | _PairScore]:
    if hasattr(model, "intra"):
        one = cast("_OneBodyScore", model)
        yield one.intra
        yield one.frozen
    else:
        yield cast("ScoreFunction | _PairScore", model)


def compact_score(model: ScoreFunction | _PairScore | _OneBodyScore) -> eqx.Module:
    atoms = []
    for component in _components(model):
        nb, hb = component.nonbonded, component.hbond
        atoms.extend((np.asarray(nb.pair_i), np.asarray(nb.pair_j)))
        atoms.extend((np.asarray(hb.donors)[:, :2].ravel(), np.asarray(hb.acceptors)[:, :3].ravel()))
        atoms.extend(np.asarray(x).ravel() for x in component.cartbonded.indices)
        lk = getattr(component, "lkball", None)
        if lk is not None:
            base = getattr(lk, "base", lk)
            atoms.extend(
                np.asarray(x).ravel() for x in (base.pair_i, base.pair_j, base.donor_indices, base.acceptor_indices)
            )
            atoms.extend((np.asarray(base.donor_slots)[:, 0], np.asarray(base.acceptor_slots)[:, 0]))
        backbone = (
            component.statistical.backbone if isinstance(component, Beta2016) else getattr(component, "backbone", None)
        )
        if backbone is not None:
            atoms.append(np.asarray(backbone.indices).ravel())
        if isinstance(component, Beta2016):
            atoms.append(np.asarray(component.statistical.dunbrack.indices).ravel())
    selected = np.unique(np.concatenate(atoms).astype(np.int64))
    selected = selected[selected >= 0]
    capacity = max(32, 1 << (len(selected) - 1).bit_length())
    if capacity > 256:
        return model
    lookup = np.zeros(len(next(_components(model)).nonbonded.charges), np.int32)
    lookup[selected] = np.arange(len(selected))
    selected = np.pad(selected, (0, capacity - len(selected)))

    def remap(value: Array) -> Array:
        original = np.asarray(value)
        return jnp.asarray(np.where(original >= 0, lookup[np.maximum(original, 0)], original))

    def local(component: ScoreFunction | _PairScore) -> ScoreFunction | _PairScore:
        nb, hb, cart = component.nonbonded, component.hbond, component.cartbonded
        nb = eqx.tree_at(
            lambda s: (
                s.type_params,
                s.charges,
                s.paths,
                s.elec_paths,
                s.region_a,
                s.region_b,
                s.pair_i,
                s.pair_j,
                s.reference,
                s.reference_i,
                s.reference_j,
            ),
            nb,
            (
                {k: jnp.asarray(np.asarray(v)[selected]) for k, v in nb.type_params.items()},
                jnp.asarray(np.asarray(nb.charges)[selected]),
                jnp.asarray(np.asarray(nb.paths)[np.ix_(selected, selected)]),
                jnp.asarray(np.asarray(nb.elec_paths)[np.ix_(selected, selected)]),
                jnp.asarray(np.asarray(nb.region_a)[selected]),
                jnp.asarray(np.asarray(nb.region_b)[selected]),
                remap(nb.pair_i),
                remap(nb.pair_j),
                jnp.empty((0, 3), nb.reference.dtype),
                jnp.empty(0, jnp.int32),
                jnp.empty(0, jnp.int32),
            ),
        )
        object.__setattr__(nb, "n_atoms", capacity)
        donors, acceptors = np.asarray(hb.donors).copy(), np.asarray(hb.acceptors).copy()
        donors[:, :2], acceptors[:, :3] = lookup[donors[:, :2]], lookup[acceptors[:, :3]]
        hb = eqx.tree_at(
            lambda s: (s.donors, s.acceptors, s.region_a, s.region_b),
            hb,
            (
                jnp.asarray(donors),
                jnp.asarray(acceptors),
                jnp.asarray(np.asarray(hb.region_a)[selected]),
                jnp.asarray(np.asarray(hb.region_b)[selected]),
            ),
        )
        object.__setattr__(hb, "n_atoms", capacity)
        cart = eqx.tree_at(lambda s: s.indices, cart, tuple(remap(x) for x in cart.indices))
        object.__setattr__(cart, "n_atoms", capacity)
        result = eqx.tree_at(lambda s: (s.nonbonded, s.hbond, s.cartbonded), component, (nb, hb, cart))
        lk = getattr(component, "lkball", None)
        if lk is not None:
            base = getattr(lk, "base", lk)
            ds, acs = np.asarray(base.donor_slots).copy(), np.asarray(base.acceptor_slots).copy()
            ds[:, 0], acs[:, 0] = lookup[ds[:, 0]], lookup[acs[:, 0]]
            compact_lk = eqx.tree_at(
                lambda s: (
                    s.nonbonded,
                    s.pair_i,
                    s.pair_j,
                    s.donor_indices,
                    s.acceptor_indices,
                    s.donor_slots,
                    s.acceptor_slots,
                    s.water_valid,
                    s.reference_i,
                    s.reference_j,
                ),
                base,
                (
                    nb,
                    remap(base.pair_i),
                    remap(base.pair_j),
                    remap(base.donor_indices),
                    remap(base.acceptor_indices),
                    jnp.asarray(ds),
                    jnp.asarray(acs),
                    jnp.asarray(np.asarray(base.water_valid)[selected]),
                    jnp.empty(0, jnp.int32),
                    jnp.empty(0, jnp.int32),
                ),
            )
            lk = eqx.tree_at(lambda s: s.base, lk, compact_lk) if hasattr(lk, "base") else compact_lk
            result = eqx.tree_at(lambda s: s.lkball, result, lk)
        if isinstance(component, Beta2016):
            backbone = component.statistical.backbone
        else:
            backbone = getattr(component, "backbone", None)
        if backbone is not None:
            backbone = eqx.tree_at(lambda s: s.indices, backbone, remap(backbone.indices))
            object.__setattr__(backbone, "n_atoms", capacity)
            result = eqx.tree_at(
                (lambda s: s.statistical.backbone) if isinstance(component, Beta2016) else (lambda s: s.backbone),
                result,
                backbone,
            )
        if isinstance(component, Beta2016):
            dun = result.statistical.dunbrack
            result = eqx.tree_at(lambda s: s.statistical.dunbrack.indices, result, remap(dun.indices))
        return result

    if hasattr(model, "intra"):
        one = cast("_OneBodyScore", model)
        result = eqx.tree_at(lambda s: (s.intra, s.frozen), one, (local(one.intra), local(one.frozen)))
    else:
        result = local(cast("ScoreFunction | _PairScore", model))
    return CompactScore(result, jnp.asarray(selected), model.weights)
