"""Hard upper bounds on design metrics, for gradient descent and Bayesian optimization alike."""

from collections.abc import Iterator
from typing import Any, cast, overload

import jax
import jax.numpy as jnp
import numpy as np

from ._structure_confidence import WithinBinderPAE
from ._structure_core import (
    OutputCombination,
    OutputConstraint,
    OutputLoss,
    _NestedOutputLoss,
    acts_as_constraint,
    has_constraint_spec,
)
from ._structure_distogram import PairContacts, PairDistanceRange, TargetTemplateRMSD, _PairRestraint
from .evaluation import StructureDesignLoss
from .losses import BatchLoss, Combination, StraightThrough
from .pooling import PooledDistogramLoss

__all__ = ["BatchConstraint", "Constraint", "OutputConstraint"]


class BatchConstraint(BatchLoss):
    """`term <= upper` for a loss that runs its own evaluation. Build it with `Constraint`."""

    term: BatchLoss
    upper: jax.Array | float

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
        values, aux = self.term(x, key=key)
        return jax.nn.relu(values - self.upper), aux

    def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
        # Through the term's own value_and_grad, which may bound backward memory.
        (values, aux), grad = self.term.value_and_grad(x, key=key)
        active = values > self.upper
        grad = jax.tree.map(lambda g: jnp.where(active.reshape(-1, *(1,) * (g.ndim - 1)), g, 0), grad)
        return (jax.nn.relu(values - self.upper), aux), grad


def _output_leaves(term: OutputLoss) -> Iterator[OutputLoss]:
    if isinstance(term, _NestedOutputLoss) and not isinstance(term, OutputConstraint):
        for child in term._child_terms:
            yield from _output_leaves(child)
    else:
        yield term


def _shares_one_evaluation(loss: Any) -> bool:
    """Whether the loss scores its terms the standard way, so that they can be read off it."""
    return isinstance(loss, StructureDesignLoss) and type(loss).evaluate_one is StructureDesignLoss.evaluate_one


def _unwrapped(loss: BatchLoss) -> BatchLoss:
    return _unwrapped(loss.loss) if isinstance(loss, StraightThrough) else loss


def _batch_leaves(loss: BatchLoss) -> Iterator[BatchLoss]:
    loss = _unwrapped(loss)
    if isinstance(loss, Combination):
        for term in loss.terms:
            yield from _batch_leaves(term)
    else:
        yield loss


def _hides_metric(term: OutputLoss) -> bool:
    """Whether the term's value goes flat where its bound is met."""
    if isinstance(term, WithinBinderPAE | TargetTemplateRMSD) and has_constraint_spec(term):
        return bool((term.target if isinstance(term, WithinBinderPAE) else term.tolerance) > 0)
    return acts_as_constraint(term)


_HIDDEN = (
    "a Constraint cannot wrap a combination that holds another constraint or a hinge such as OffTargetIPTM or "
    "WithinBinderPAE, whose flat side would hide the metric; constrain each term separately"
)


def _check_output_term(term: OutputLoss, upper: float) -> None:
    if isinstance(term, OutputConstraint):
        raise ValueError("a Constraint cannot wrap another Constraint")
    if isinstance(term, _NestedOutputLoss) and any(map(_hides_metric, _output_leaves(term))):
        raise ValueError(_HIDDEN)
    if has_constraint_spec(term) and upper < 0:
        raise ValueError(f"{type(term).__name__} is never negative, so upper must be >= 0")
    if isinstance(term, _PairRestraint) and type(term).__call__ in (PairContacts.__call__, PairDistanceRange.__call__):
        floor = float(term._per_pair_loss(jnp.zeros(())))
        if upper < floor - 1e-6:
            raise ValueError(
                f"{type(term).__name__} is at least {floor:.4g} at target_probability="
                f"{term.target_probability:g}, so upper={upper:g} can never be met"
            )


def _check_batch_term(term: BatchLoss, upper: float) -> None:
    inner = _unwrapped(term)
    if isinstance(inner, BatchConstraint):
        raise ValueError("a Constraint cannot wrap another Constraint")
    if isinstance(inner, PooledDistogramLoss):
        raise ValueError("place Constraint on the terms inside PooledDistogramLoss, where each model is checked")
    if _shares_one_evaluation(inner):
        _check_output_term(cast(StructureDesignLoss, inner).terms, upper)
        return
    for leaf in _batch_leaves(inner) if isinstance(inner, Combination) else ():
        if isinstance(leaf, BatchConstraint):
            raise ValueError(_HIDDEN)
        if isinstance(leaf, PooledDistogramLoss) or (isinstance(leaf, StructureDesignLoss) and leaf.num_samples > 1):
            raise ValueError(
                "a weighted or summed loss reports only the mean over its samples and models; to hold every one of "
                "them to the bound, move the weight and the Constraint onto the terms inside the loss"
            )
        if _shares_one_evaluation(leaf) and any(
            map(_hides_metric, _output_leaves(cast(StructureDesignLoss, leaf).terms))
        ):
            raise ValueError(_HIDDEN)


@overload
def Constraint(term: OutputLoss, *, upper: float) -> OutputConstraint: ...
@overload
def Constraint(term: BatchLoss, *, upper: float) -> BatchConstraint: ...
def Constraint(term: Any, *, upper: float) -> Any:  # noqa: N802 - reads as a term, next to PLDDTLoss() and friends
    """Require `term <= upper`.

    Wrap an `OutputLoss` to constrain the structure its neighbours already score, with no extra forward pass, or a
    `BatchLoss` to constrain another complex or a standalone scorer. Terms are minimized, so a floor on a score is a
    ceiling on its loss: `Constraint(PLDDTLoss(), upper=-0.8)` keeps the mean pLDDT at or above 0.8.

    Under `batched_simplex_APGM` the value is `relu(term - upper)`, scaled by its weight. `bayesian_optimize` instead
    fits a Gaussian process to the unhinged metric, keeps it out of the objectives and prefers feasible designs; there
    the weight only scales the penalty of the soft gradient phase, and must be positive. A design is feasible when
    every diffusion sample and pooled model it is scored on meets the bound; a loss that overrides `evaluate_one` is
    held to the single value it returns.
    """
    bound = np.asarray(upper)
    if bound.shape != () or bound.dtype == bool or not np.isfinite(bound):
        raise ValueError("upper must be a finite scalar")
    upper = float(bound)
    if isinstance(term, OutputLoss):
        _check_output_term(term, upper)
        return OutputConstraint(term, upper)
    if not isinstance(term, BatchLoss):
        raise TypeError(f"Constraint wraps an OutputLoss or a BatchLoss, got {type(term).__name__}")
    _check_batch_term(term, upper)
    return BatchConstraint(term, upper)


def promote_guardrails(term: OutputLoss, weight: Any = 1.0) -> OutputLoss:
    """`term` with each positively weighted guardrail hinge written as the `OutputConstraint` it is equal to."""
    if isinstance(term, OutputCombination):
        children = (promote_guardrails(t, weight * w) for t, w in zip(term.terms, term.weights, strict=True))
        return OutputCombination(tuple(children), term.weights)
    if not acts_as_constraint(term):
        return term
    if isinstance(term, OutputConstraint):
        if not float(weight) > 0:
            raise ValueError("bayesian_optimize needs a positive weight on every Constraint")
        return term
    # A hinge that is rewarded, or switched off, stays an ordinary objective.
    return OutputConstraint(term, 0.0) if float(weight) > 0 else term


def reject_hidden_constraint(loss: Any) -> None:
    """Refuse a loss that buries a `Constraint` where only its hinge would come out."""

    def is_constraint(node: Any) -> bool:
        return isinstance(node, OutputConstraint | BatchConstraint)

    if any(map(is_constraint, jax.tree.leaves(loss, is_leaf=is_constraint))):
        raise ValueError(
            f"bayesian_optimize cannot read the Constraint inside {type(loss).__name__}, which would score it as a "
            "plain hinge; add the Constraint next to that loss instead"
        )
