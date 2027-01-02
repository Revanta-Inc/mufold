from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

import equinox as eqx
import jax
import jax.ad_checkpoint
import jax.extend.core as jax_core
import jax.numpy as jnp

from mufold.nn.recycling import stop_gradient_call

from .losses import BatchLoss
from .outputs import OutputCapabilities, OutputRequirements, validate_output
from .structure import OutputLoss, StructureOutput

if TYPE_CHECKING:
    from .confidence import StructureAtomLayout


class Unset(Enum):
    """Distinguish omitted microbatch size from explicit ``None`` (vmap)."""

    DEFAULT = "default"


def isolated(fn: Any, *args: Any) -> Any:
    """Keep this computation in a separate compiled branch to prevent XLA from inlining it."""
    closed, shapes = jax.make_jaxpr(fn, return_shape=True)(*args)
    always = jax.lax.optimization_barrier(jnp.ones((), bool))  # true at run time, unknown to XLA
    structure = jax.tree.structure(shapes)

    def run(*leaves: jax.Array) -> Any:
        return jax.tree.unflatten(structure, jax_core.jaxpr_as_fun(closed)(*leaves))

    def skip(*leaves: jax.Array) -> Any:
        return jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shapes)

    return jax.lax.cond(always, run, skip, *jax.tree.leaves(args))


def _isolates() -> bool:
    return jax.default_backend() == "gpu"


@dataclass(frozen=True)
class EvaluationOptions:
    """Execution options shared by folding adapters."""

    recycling_steps: int = 0
    sampling_steps: int = 25
    num_samples: int = 1
    batch_size: int | None = 1
    remat: bool = True
    gradient_batching: Literal["mapped", "joint"] = "mapped"
    randomness: Literal["independent", "boltz2_legacy"] = "independent"
    sample_aux: Literal["always", "multiple"] = "always"
    matmul_precision: Literal["default", "high", "highest"] | None = None

    def __post_init__(self) -> None:
        if self.matmul_precision not in (None, "default", "high", "highest"):
            raise ValueError("invalid matmul_precision")
        for name, minimum in (("recycling_steps", 0), ("sampling_steps", 1), ("num_samples", 1), ("batch_size", 1)):
            value = getattr(self, name)
            if name == "batch_size" and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"invalid {name}: expected integer >= {minimum}")
        if self.randomness not in ("independent", "boltz2_legacy") or self.sample_aux not in ("always", "multiple"):
            raise ValueError("invalid random-stream or sample-metric convention")
        if not isinstance(self.remat, bool):
            raise ValueError("remat must be a boolean")
        if self.gradient_batching not in ("mapped", "joint"):
            raise ValueError("invalid gradient_batching: expected 'mapped' or 'joint'")

    def keys(self, key: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        if self.randomness == "boltz2_legacy":
            return key, key, key
        feature, sample, loss = jax.random.split(key, 3)
        return feature, sample, loss

    def loss_keys(self, key: jax.Array) -> jax.Array:
        if self.randomness == "boltz2_legacy" and self.num_samples == 1:
            return key[None]
        return jax.random.split(key, self.num_samples)


@dataclass(frozen=True)
class GradientPolicy:
    """Detach recycled carries and sampling by default."""

    stop_recycling_gradient: bool = True
    coordinate_gradients: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.stop_recycling_gradient, bool) or not isinstance(self.coordinate_gradients, bool):
            raise ValueError("gradient policy switches must be booleans")

    def sampling_inputs(self, state: Any) -> Any:
        return state if self.coordinate_gradients else jax.tree.map(jax.lax.stop_gradient, state)

    def coordinates(self, coordinates: jax.Array) -> jax.Array:
        return coordinates if self.coordinate_gradients else jax.lax.stop_gradient(coordinates)


def matmul_precision_scope(evaluation: EvaluationOptions) -> AbstractContextManager[Any]:
    precision = evaluation.matmul_precision
    return nullcontext() if precision is None else jax.default_matmul_precision(precision)


def evaluation_options(
    options: EvaluationOptions | None, *, defaults: EvaluationOptions, **overrides: Any
) -> EvaluationOptions:
    """Explicit legacy keywords override the supplied shared options."""
    return replace(
        defaults if options is None else options, **{k: v for k, v in overrides.items() if v is not Unset.DEFAULT}
    )


def gradient_policy(policy: GradientPolicy | None, *, defaults: GradientPolicy, **overrides: Any) -> GradientPolicy:
    return replace(defaults if policy is None else policy, **{k: v for k, v in overrides.items() if v is not None})


class StructureDesignLoss(BatchLoss):
    evaluation: EvaluationOptions = eqx.field(static=True)
    gradients: GradientPolicy = eqx.field(static=True)

    @property
    def terms(self) -> OutputLoss:
        loss = getattr(self, "output_loss", None)
        if loss is not None:
            return loss
        raise NotImplementedError

    @property
    def design_length(self) -> int:
        raise NotImplementedError

    @property
    def capabilities(self) -> OutputCapabilities:
        raise NotImplementedError

    def validate_requirements(self, required: OutputRequirements | None = None) -> None:
        required = self.terms.requirements if required is None else required
        self.capabilities.validate(required)
        if required.coordinate_gradients and not self.gradients.coordinate_gradients:
            raise ValueError(
                "a loss term reads sampled coordinates and needs coordinate_gradients=True; "
                "otherwise its sequence gradient is exactly zero"
            )

    def trunk(self, sequence: jax.Array, /, *, key: jax.Array) -> Any:
        raise NotImplementedError

    def atom_layout(self, state: Any) -> "StructureAtomLayout":
        raise NotImplementedError

    def sample(self, state: Any, *, key: jax.Array) -> jax.Array:
        """Return [S,A,3] coordinates using self.evaluation and self.gradients."""
        raise NotImplementedError

    def prepare_output(self, state: Any, *, requirements: OutputRequirements) -> Any:
        """Per-trunk setup shared across every sampled structure."""
        del requirements
        return state

    def output(self, state: Any, coordinates: jax.Array | None, *, requirements: OutputRequirements) -> StructureOutput:
        raise NotImplementedError

    def evaluate_one(self, sequence: jax.Array, *, key: jax.Array, coordinates: jax.Array | None = None) -> tuple:
        """One design; supplied [S,A,3] coordinates enable frozen-sample checks."""
        with matmul_precision_scope(self.evaluation):
            return self._evaluate_one(sequence, key=key, coordinates=coordinates)

    def _evaluate_one(self, sequence: jax.Array, *, key: jax.Array, coordinates: jax.Array | None) -> tuple:
        if sequence.ndim != 2 or sequence.shape != (self.design_length, 20):
            raise ValueError("expected [L_design,20]")
        self.validate_requirements()
        required = self.terms.requirements
        feature_key, sample_key, loss_key = self.evaluation.keys(key)
        with jax.named_scope("design_trunk"):
            state = self.trunk(sequence, key=feature_key)
        return self._score(sequence, state, required, sample_key, loss_key, coordinates)

    def _needs_coordinates(self, required: OutputRequirements) -> bool:
        return required.structure

    def _score(
        self,
        sequence: jax.Array,
        state: Any,
        required: OutputRequirements,
        sample_key: jax.Array,
        loss_key: jax.Array,
        coordinates: jax.Array | None,
        terms: OutputLoss | None = None,
    ) -> tuple:
        """`terms` (this loss's own by default) on the trunk `state`: on each sampled structure, averaged, if they need
        one.
        """
        terms = self.terms if terms is None else terms

        def evaluate(output_state: Any, xyz: jax.Array | None, k: jax.Array) -> tuple:
            with jax.named_scope("design_output"):
                output = self.output(output_state, xyz, requirements=required)
            validate_output(output, required)
            with jax.named_scope("design_losses"):
                value, aux = terms(sequence, output, key=k)
            if getattr(value, "ndim", 0) != 0:
                raise ValueError("an OutputLoss must return a scalar per design and structure")
            return value, aux

        if not self._needs_coordinates(required):
            output_state = self.prepare_output(state, requirements=required)
            return evaluate(output_state, None, loss_key)
        with jax.named_scope("design_sampling"):
            if coordinates is not None:
                coords = coordinates
            elif self.gradients.coordinate_gradients:
                coords = self.sample(state, key=sample_key)
            else:
                coords = stop_gradient_call(lambda loss_, s_, k_: loss_.sample(s_, key=k_), self, state, sample_key)
                coords = jax.ad_checkpoint.checkpoint_name(coords, "detached_coords")
        if coords.ndim != 3 or coords.shape[0] != self.num_samples or coords.shape[-1] != 3:
            raise ValueError("sampled coordinates must have shape [num_samples,A,3]")
        coords = self.gradients.coordinates(coords)
        output_state = self.prepare_output(state, requirements=required)
        keys = self.evaluation.loss_keys(loss_key)
        if self.num_samples == 1 and self.evaluation.sample_aux == "multiple":
            return evaluate(output_state, coords[0], keys[0])
        values, aux = jax.lax.map(lambda sample: evaluate(output_state, *sample), (coords, keys))
        return values.mean(), {"samples": aux}

    def __call__(self, x: jax.Array, *, key: jax.Array) -> tuple:
        self._validate_batch(x, key)

        def single(inputs: tuple) -> tuple:
            sequence, k = inputs
            return self.evaluate_one(sequence, key=k)

        return self._map_designs(single, x, key)

    def _validate_batch(self, x: jax.Array, key: jax.Array) -> None:
        if x.ndim != 3 or x.shape[1:] != (self.design_length, 20) or x.shape[0] < 1:
            raise ValueError("expected nonempty [B,L_design,20]")
        if key.ndim < 1 or key.shape[0] != x.shape[0]:
            raise ValueError("one random key is required per design")

    def _map_designs(self, single: Any, x: jax.Array, key: jax.Array) -> tuple:
        inputs = (x, key)
        if self.batch_size is None:
            return jax.vmap(single)(inputs)
        if x.shape[0] <= self.batch_size and _isolates():
            # One microbatch: lax.map would not loop, and XLA would inline the whole evaluation into
            # the caller, next to any other loss evaluated there (see `isolated`).
            return isolated(jax.vmap(single), inputs)
        return jax.lax.map(single, inputs, batch_size=self.batch_size)

    def value_and_grad(self, x: jax.Array, *, key: jax.Array) -> tuple:
        """Finish each microbatch's backward pass before starting the next."""
        if self.evaluation.gradient_batching == "joint":
            return super().value_and_grad(x, key=key)
        self._validate_batch(x, key)

        def single(inputs: tuple) -> tuple:
            sequence, k = inputs
            return jax.value_and_grad(lambda p: self.evaluate_one(p, key=k), has_aux=True)(sequence)

        return self._map_designs(single, x, key)

    # Read-only compatibility accessors for existing runners and notebooks.
    @property
    def recycling_steps(self) -> int:
        return self.evaluation.recycling_steps

    @property
    def sampling_steps(self) -> int:
        return self.evaluation.sampling_steps

    @property
    def num_samples(self) -> int:
        return self.evaluation.num_samples

    @property
    def batch_size(self) -> int | None:
        return self.evaluation.batch_size

    @property
    def remat(self) -> bool:
        return self.evaluation.remat

    @property
    def stop_recycling_gradient(self) -> bool:
        return self.gradients.stop_recycling_gradient

    @property
    def coordinate_gradients(self) -> bool:
        return self.gradients.coordinate_gradients
