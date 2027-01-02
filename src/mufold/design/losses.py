from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from mufold.soft import rounded, straight_through


def loss_weight(weight: Any) -> jax.Array:
    array = jnp.asarray(weight)
    if array.ndim:
        raise ValueError(f"a loss weight must be a scalar, got shape {array.shape}")
    return array


class BatchLoss(eqx.Module):
    """Implement __call__(x[B,L,20], *, key[B]) -> (values[B], aux)."""

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
        raise NotImplementedError

    def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
        """Unscaled independent gradients; adapters may bound backward memory."""
        return summed_value_and_grad(self, x, key)

    def __add__(self, other: Any) -> "Combination":
        if not isinstance(other, BatchLoss):
            return NotImplemented
        left_terms, left_weights = _parts(self)
        right_terms, right_weights = _parts(other)
        return Combination(left_terms + right_terms, left_weights + right_weights)

    def __rmul__(self, weight: float) -> "Combination":
        factor = loss_weight(weight)
        if isinstance(self, Combination):
            return Combination(self.terms, tuple(factor * term_weight for term_weight in self.weights))
        return Combination((self,), (factor,))

    def __neg__(self) -> "Combination":
        return -1.0 * self

    def __sub__(self, other: Any) -> "Combination":
        return self + (-other)

    def at_most(self, bound: float) -> Any:
        """Require ``self <= bound`` as a constraint (hinge under APGM, GP constraint under BO)."""
        from .constraint import Constraint

        return Constraint(self, upper=bound)

    def at_least(self, bound: float) -> Any:
        """Require ``self >= bound`` as a constraint (hinge under APGM, GP constraint under BO)."""
        from .constraint import Constraint

        return Constraint(self, lower=bound)


class StraightThrough(BatchLoss):
    """`loss` scored on each design's rounding, its gradient handed back to the soft sequence unchanged."""

    loss: BatchLoss

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
        # straight_through, not rounded: the value is the same, and differentiating this call gives the gradient.
        return self.loss(straight_through(x), key=key)

    def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
        return self.loss.value_and_grad(rounded(x), key=key)


class NoGrad(BatchLoss):
    """`loss` evaluated forward-only, contributing zero sequence gradient (no backward pass)."""

    loss: BatchLoss

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
        return self.loss(jax.lax.stop_gradient(x), key=key)

    def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
        return self.loss(x, key=key), jax.tree.map(jnp.zeros_like, x)


class Combination(BatchLoss):
    terms: tuple[BatchLoss, ...]
    weights: tuple[jax.Array, ...]

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
        total, aux, _ = self._accumulate(x, key, backward=False)
        return total, aux

    def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
        total, aux, grad = self._accumulate(x, key, backward=True)
        return (total, aux), grad

    def _accumulate(self, x: jax.Array, key: jax.Array, *, backward: bool) -> tuple:
        total = None
        grad = None
        aux: dict = {}
        for i, (term, weight) in enumerate(zip(self.terms, self.weights, strict=True)):
            keys = jax.vmap(lambda k, index=i: jax.random.fold_in(k, index))(key)
            if backward:
                (value, metrics), term_grad = term.value_and_grad(x, key=keys)
                weighted_grad = jax.tree.map(lambda leaf, weight=weight: weight * leaf, term_grad)
                grad = weighted_grad if grad is None else jax.tree.map(lambda a, b: a + b, grad, weighted_grad)
            else:
                value, metrics = term(x, key=keys)
            weighted = weight * value
            total = weighted if total is None else total + weighted
            aux[str(i)] = metrics
        return total, aux, grad


def _parts(loss: BatchLoss) -> tuple[tuple[BatchLoss, ...], tuple[jax.Array, ...]]:
    if isinstance(loss, Combination):
        return loss.terms, loss.weights
    return (loss,), (loss_weight(1.0),)


def summed_value_and_grad(loss: Any, x: Any, keys: jax.Array) -> tuple:
    """Differentiate a sum without dividing each design's gradient by B."""

    def objective(p: Any) -> tuple:
        values, aux = loss(p, key=keys)
        if values.shape != (keys.shape[0],):
            raise ValueError("batched loss must return one scalar per design")
        return values.sum(), (values, aux)

    (_, (values, aux)), grad = jax.value_and_grad(objective, has_aux=True)(x)
    return (values, aux), grad
