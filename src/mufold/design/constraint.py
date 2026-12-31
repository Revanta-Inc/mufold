"""Hard upper bounds on design metrics, for gradient descent and Bayesian optimization alike."""

from typing import Any, TypeGuard, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ._structure_core import OutputCombination, OutputConstraint, OutputLoss, has_constraint_spec, leaf_terms
from ._structure_distogram import TargetTemplateRMSD
from .evaluation import StructureDesignLoss
from .losses import BatchLoss, Combination, NoGrad, StraightThrough
from .pooling import PooledDistogramLoss

__all__ = ["BatchConstraint", "Constraint", "OutputConstraint"]


class BatchConstraint(BatchLoss):
    """`term <= upper` (or `term >= upper` when `lower=True`) for a loss that runs its own evaluation."""

    term: BatchLoss
    upper: jax.Array | float
    lower: bool = eqx.field(static=True, default=False)

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
        values, aux = self.term(x, key=key)
        excess = self.upper - values if self.lower else values - self.upper
        return jax.nn.relu(excess), aux

    def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
        # Through the term's own value_and_grad, which may bound backward memory.
        (values, aux), grad = self.term.value_and_grad(x, key=key)
        excess = self.upper - values if self.lower else values - self.upper
        active = values < self.upper if self.lower else values > self.upper
        sign = -1.0 if self.lower else 1.0
        grad = jax.tree.map(lambda g: jnp.where(active.reshape(-1, *(1,) * (g.ndim - 1)), sign * g, 0), grad)
        return (jax.nn.relu(excess), aux), grad


def scores_terms(loss: Any) -> TypeGuard[StructureDesignLoss]:
    """Whether the loss evaluates its `terms` the standard way, so that telemetry can be read off them."""
    return isinstance(loss, StructureDesignLoss) and type(loss).evaluate_one is StructureDesignLoss.evaluate_one


def unwrap_modifiers(loss: BatchLoss) -> tuple[BatchLoss, bool, bool]:
    """Strip outer ``StraightThrough`` / ``NoGrad`` wrappers -> ``(inner, no_grad, straight_through)``."""
    no_grad = straight_through = False
    while isinstance(loss, (StraightThrough, NoGrad)):
        no_grad |= isinstance(loss, NoGrad)
        straight_through |= isinstance(loss, StraightThrough)
        loss = loss.loss
    return loss, no_grad, straight_through


def contains_no_grad(loss: BatchLoss) -> bool:
    inner, no_grad, _ = unwrap_modifiers(loss)
    return no_grad or (isinstance(inner, Combination) and any(contains_no_grad(t) for t in inner.terms))


def _batch_leaves(loss: BatchLoss) -> list[BatchLoss]:
    loss, _, _ = unwrap_modifiers(loss)
    if isinstance(loss, Combination):
        return [leaf for term in loss.terms for leaf in _batch_leaves(term)]
    return [loss]


@overload
def Constraint(term: OutputLoss, *, upper: float | None = None, lower: float | None = None) -> OutputConstraint: ...
@overload
def Constraint(term: BatchLoss, *, upper: float | None = None, lower: float | None = None) -> BatchConstraint: ...
def Constraint(term: Any, *, upper: float | None = None, lower: float | None = None) -> Any:  # noqa: N802 - reads as a term, next to PLDDTLoss() and friends
    """Require `term <= upper` or `term >= lower`. Prefer `term.at_most(x)` / `term.at_least(x)`.

    Wrap an `OutputLoss` to constrain the structure its neighbours already score, with no extra forward pass, or a
    `BatchLoss` to constrain another complex or a standalone scorer. Terms are minimized, so a floor on a score is a
    ceiling on its loss: `PLDDTLoss().at_most(-0.8)` keeps the mean pLDDT at or above 0.8.

    Under `batched_simplex_APGM` the value is the hinge `relu(term - upper)` (or `relu(lower - term)`), scaled by its
    weight. `bayesian_optimize` instead fits a Gaussian process to the unhinged metric, keeps it out of the objectives
    and prefers feasible designs; there the weight only scales the penalty of the soft gradient phase, and must be
    positive. A design is feasible when every diffusion sample and pooled model it is scored on meets the bound; a
    custom `BatchLoss`, or a loss that overrides `evaluate_one`, is held to the single value it returns.

    `bayesian_optimize` finds constraints in the terms of structure losses and pools, and in weighted sums of losses.
    Inside anything else, such as a custom loss or a function, a `Constraint` is just its hinge.
    """
    if (upper is None) == (lower is None):
        raise ValueError("specify exactly one of upper or lower")
    is_lower = lower is not None
    raw_bound = lower if is_lower else upper
    bound = np.asarray(raw_bound)
    if bound.shape != () or bound.dtype == bool or not np.isfinite(bound):
        raise ValueError("bound must be a finite scalar")
    value = float(bound)
    if isinstance(term, OutputLoss):
        if any(isinstance(leaf, OutputConstraint) for leaf in leaf_terms(term)):
            raise ValueError("a Constraint cannot hold another Constraint")
        return OutputConstraint(-term, -value) if is_lower else OutputConstraint(term, value)
    if not isinstance(term, BatchLoss):
        raise TypeError(f"Constraint wraps an OutputLoss or a BatchLoss, got {type(term).__name__}")
    leaves = _batch_leaves(term)
    terms = [t for leaf in leaves if scores_terms(leaf) for t in leaf_terms(leaf.terms)]
    if any(isinstance(t, BatchConstraint | OutputConstraint) for t in (*leaves, *terms)):
        raise ValueError("a Constraint cannot hold another Constraint")
    averaged = StructureDesignLoss if isinstance(unwrap_modifiers(term)[0], Combination) else PooledDistogramLoss
    if any(isinstance(leaf, averaged) for leaf in leaves):
        raise ValueError(
            "a pool, or a weighted or summed design loss, reports only the mean over its samples and models; put the "
            "weight and the Constraint on the terms inside, where every one of them is held to the bound"
        )
    return BatchConstraint(term, value, lower=is_lower)


def promote_guardrails(term: OutputLoss, weight: Any = 1.0) -> OutputLoss:
    """`term` with each positively weighted guardrail hinge written as the `OutputConstraint` it is equal to."""
    if isinstance(term, OutputCombination):
        children = (promote_guardrails(t, weight * w) for t, w in zip(term.terms, term.weights, strict=True))
        return OutputCombination(tuple(children), term.weights)
    if isinstance(term, OutputConstraint):
        if not float(weight) > 0:
            raise ValueError("bayesian_optimize needs a positive weight on every Constraint")
        return term
    # A hinge that is rewarded or switched off stays an objective, and so does an RMSD to be brought to zero.
    guards = has_constraint_spec(term) and not (isinstance(term, TargetTemplateRMSD) and not term.tolerance > 0)
    return OutputConstraint(term, 0.0) if guards and float(weight) > 0 else term
