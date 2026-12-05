from __future__ import annotations

from typing import TYPE_CHECKING, cast

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .scoring import Beta2016, ScoreFunction

if TYPE_CHECKING:
    from .packing import _OneBodyScore, _PairScore


class SpatialPruner:
    """Cache local chemistry and bounded selections, keeping global tables shared."""

    def __init__(self) -> None:
        self.metadata: dict[int, tuple] = {}
        self.models: dict[tuple, tuple[eqx.Module, eqx.Module]] = {}
        self.empty: dict[int, tuple[eqx.Module, bool]] = {}

    def is_zero(self, model: eqx.Module) -> bool:
        if id(model) not in self.empty:
            if hasattr(model, "intra"):
                one = cast("_OneBodyScore", model)
                zero = self.is_zero(one.intra) and self.is_zero(one.frozen)
            else:
                component = cast("ScoreFunction | _PairScore", model)
                lk = getattr(component, "lkball", None)
                backbone = (
                    component.statistical.backbone
                    if isinstance(component, Beta2016)
                    else getattr(component, "backbone", None)
                )
                zero = not (
                    len(component.nonbonded.pair_i)
                    or len(component.hbond.pair_donor)
                    or (lk is not None and len(lk.pair_i))
                    or any(np.asarray(x).any() for x in component.cartbonded.active)
                    or (backbone is not None and np.asarray(backbone.active).any())
                    or (
                        isinstance(component, Beta2016)
                        and (
                            np.asarray(component.statistical.dunbrack.active).any()
                            or np.asarray(component.statistical.reference_active).any()
                        )
                    )
                )
            if len(self.empty) >= 4096:
                self.empty.pop(next(iter(self.empty)))
            self.empty[id(model)] = model, bool(zero)
        return self.empty[id(model)][1]

    def __call__(self, model: eqx.Module, lower: np.ndarray, upper: np.ndarray) -> eqx.Module:
        if hasattr(model, "intra"):
            one = cast("_OneBodyScore", model)
            intra, frozen = self(one.intra, lower, upper), self(one.frozen, lower, upper)
            key = id(model), id(intra), id(frozen)
            if key not in self.models:
                self._insert(key, model, eqx.tree_at(lambda s: (s.intra, s.frozen), model, (intra, frozen)))
            return self.models[key][1]
        component = cast("ScoreFunction | _PairScore", model)
        if id(model) not in self.metadata:
            nb, hb = component.nonbonded, component.hbond
            ni, nj = np.asarray(nb.pair_i), np.asarray(nb.pair_j)
            hd = np.asarray(hb.pair_donor)
            ha = np.asarray(hb.pair_acceptor)
            hi, hj = np.asarray(hb.donors)[hd, 0], np.asarray(hb.acceptors)[ha, 0]
            lk = getattr(component, "lkball", None)
            li, lj = (np.asarray(lk.pair_i), np.asarray(lk.pair_j)) if lk is not None else (ni[:0], nj[:0])
            if len(self.metadata) >= 4096:
                self.metadata.pop(next(iter(self.metadata)))
            self.metadata[id(model)] = (
                model,
                ni,
                nj,
                hd,
                ha,
                hi,
                hj,
                li,
                lj,
                max(float(nb.lj_globals["max_dis"]), float(nb.elec_globals["max_dis"])),
                float(hb.globals["max_ha_dis"]),
                float(nb.lj_globals["max_dis"]),
            )
        _, ni, nj, hd, ha, hi, hj, li, lj, nc, hc, lc = self.metadata[id(model)]
        if not (len(ni) or len(hd) or len(li)):
            return model

        def select(i: np.ndarray, j: np.ndarray, cutoff: float) -> np.ndarray:
            gap = np.maximum(np.maximum(lower[i] - upper[j], lower[j] - upper[i]), 0)
            # Enlarge the radius for float32 distance arithmetic. Bounds only
            # exclude pairs that cannot enter the original potential's cutoff.
            radius = cutoff * (1 + 8 * np.finfo(np.float32).eps)
            return np.sum(gap * gap, axis=-1) < radius * radius

        nk, hk, lk_keep = select(ni, nj, nc), select(hi, hj, hc), select(li, lj, lc)
        key = id(model), nk.tobytes(), hk.tobytes(), lk_keep.tobytes()
        if key not in self.models:
            nb = eqx.tree_at(
                lambda s: (s.pair_i, s.pair_j),
                component.nonbonded,
                (jnp.asarray(ni[nk]), jnp.asarray(nj[nk])),
            )
            hb = eqx.tree_at(
                lambda s: (s.pair_donor, s.pair_acceptor),
                component.hbond,
                (jnp.asarray(hd[hk]), jnp.asarray(ha[hk])),
            )
            result = eqx.tree_at(lambda s: (s.nonbonded, s.hbond), component, (nb, hb))
            lk = getattr(component, "lkball", None)
            if lk is not None:
                lk = eqx.tree_at(
                    lambda s: (s.nonbonded, s.pair_i, s.pair_j),
                    lk,
                    (nb, jnp.asarray(li[lk_keep]), jnp.asarray(lj[lk_keep])),
                )
                result = eqx.tree_at(lambda s: s.lkball, result, lk)
            self._insert(key, model, result)
        return self.models[key][1]

    def _insert(self, key: tuple, source: eqx.Module, model: eqx.Module) -> None:
        if len(self.models) >= 4096:
            self.models.pop(next(iter(self.models)))
        self.models[key] = source, model
