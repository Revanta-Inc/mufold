import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .cartbonded import TERMS as CARTBONDED_TERMS
from .cartbonded import CartBonded
from .disulfide import DisulfideScore
from .hbond import HBond
from .lkball import TERMS as LKBALL_TERMS
from .lkball import LKBall
from .nonbonded import TERMS as NONBONDED_TERMS
from .nonbonded import Nonbonded
from .statistical import TERMS as STATISTICAL_TERMS
from .statistical import StatisticalScore

_BASE_TERMS = (*NONBONDED_TERMS, "hbond", *CARTBONDED_TERMS)
TERMS = (*_BASE_TERMS, "dslf_fa13")
BETA2016_TERMS = (*_BASE_TERMS, *LKBALL_TERMS, *STATISTICAL_TERMS, "dslf_fa13")
BETA2016_WEIGHTS = (
    1.0,
    0.55,
    1.0,
    1.0,
    1.0,
    0.5,
    0.5,
    0.5,
    0.5,
    1.0,
    -0.38,
    0.92,
    -0.33,
    -0.33,
    0.48,
    1.0,
    0.76,
    0.69,
    0.78,
    1.0,
    1.25,
)


class ScoreFunction(eqx.Module):
    nonbonded: Nonbonded
    hbond: HBond
    cartbonded: CartBonded
    disulfide: DisulfideScore
    weights: Array

    def __init__(
        self,
        nonbonded: Nonbonded,
        hbond: HBond,
        cartbonded: CartBonded,
        disulfide: DisulfideScore,
        *,
        weights: np.ndarray | None = None,
    ) -> None:
        if nonbonded.n_atoms != hbond.n_atoms or nonbonded.n_atoms != cartbonded.n_atoms:
            raise ValueError("all score components must use the same atom layout")
        weights = np.asarray(
            [*np.asarray(nonbonded.weights), 1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.25] if weights is None else weights,
            np.float32,
        )
        if weights.shape != (len(TERMS),) or not np.isfinite(weights).all():
            raise ValueError("weights must contain eleven finite values in TERMS order")
        self.nonbonded, self.hbond, self.cartbonded, self.disulfide = nonbonded, hbond, cartbonded, disulfide
        self.weights = jnp.asarray(weights)

    def interface(self, region_a: np.ndarray, region_b: np.ndarray) -> "ScoreFunction":
        return eqx.tree_at(
            lambda s: (s.nonbonded, s.hbond, s.cartbonded, s.disulfide),
            self,
            (
                self.nonbonded.interface(region_a, region_b),
                self.hbond.interface(region_a, region_b),
                self.cartbonded.interface(region_a, region_b),
                self.disulfide.interface(region_a, region_b),
            ),
        )

    def _base_values(self, coordinates: Array) -> tuple[Array, ...]:
        return self.nonbonded.values(coordinates), self.hbond(coordinates)[None], self.cartbonded.values(coordinates)

    def values(self, coordinates: Array) -> Array:
        return jnp.concatenate((*self._base_values(coordinates), self.disulfide(coordinates)[None]))

    def terms(self, coordinates: Array) -> dict[str, Array]:
        values = self.values(coordinates)
        return {name: values[i] for i, name in enumerate(TERMS)}

    def __call__(self, coordinates: Array) -> Array:
        return jnp.dot(self.weights, self.values(coordinates))


class Beta2016(ScoreFunction):
    lkball: LKBall
    statistical: StatisticalScore

    def __init__(
        self, base: ScoreFunction, lkball: LKBall, statistical: StatisticalScore, *, weights: np.ndarray | None = None
    ) -> None:
        weights = np.asarray(BETA2016_WEIGHTS if weights is None else weights, np.float32)
        if weights.shape != (len(BETA2016_TERMS),) or not np.isfinite(weights).all():
            raise ValueError("beta2016 weights require twenty-one finite values in BETA2016_TERMS order")
        super().__init__(base.nonbonded, base.hbond, base.cartbonded, base.disulfide)
        self.weights = jnp.asarray(weights)
        self.lkball, self.statistical = lkball, statistical

    def _base_values(self, coordinates: Array) -> tuple[Array, ...]:
        return (
            *super()._base_values(coordinates),
            self.lkball.values(coordinates),
            self.statistical.values(coordinates),
        )

    def terms(self, coordinates: Array) -> dict[str, Array]:
        values = self.values(coordinates)
        return {name: values[i] for i, name in enumerate(BETA2016_TERMS)}

    def interface(self, region_a: np.ndarray, region_b: np.ndarray) -> "Beta2016":
        base = super().interface(region_a, region_b)
        return eqx.tree_at(
            lambda s: (s.lkball, s.statistical),
            base,
            (self.lkball.interface(region_a, region_b), self.statistical.interface(region_a, region_b)),
        )
