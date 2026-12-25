from collections.abc import Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.distributions import DistanceDistribution

from .losses import loss_weight
from .outputs import OutputRequirements


class LigandContext(eqx.Module):
    """Ligand atoms in the same Angstrom coordinate frame as the backbone."""

    coordinates: jax.Array  # [A,3]
    atomic_numbers: jax.Array  # [A], integers 1..118 for real atoms
    mask: jax.Array  # [A]

    def __init__(
        self,
        coordinates: jax.Array | np.ndarray,
        atomic_numbers: jax.Array | np.ndarray,
        mask: jax.Array | np.ndarray | None = None,
    ) -> None:
        self.coordinates = jnp.asarray(coordinates)
        self.atomic_numbers = jnp.asarray(atomic_numbers)
        self.mask = jnp.ones(self.atomic_numbers.shape, bool) if mask is None else jnp.asarray(mask)
        self.validate()

    @classmethod
    def empty(cls) -> "LigandContext":
        return cls(jnp.zeros((0, 3)), jnp.zeros((0,), jnp.int32))

    def validate(self, *, check_values: bool = False) -> None:
        if self.coordinates.ndim != 2 or self.coordinates.shape[-1] != 3:
            raise ValueError("ligand coordinates must have shape [A,3]")
        if self.atomic_numbers.shape != (self.coordinates.shape[0],) or not np.issubdtype(
            self.atomic_numbers.dtype, np.integer
        ):
            raise ValueError("ligand atomic_numbers must be an integer vector [A]")
        if self.mask.shape != self.atomic_numbers.shape:
            raise ValueError("ligand mask must have shape [A]")
        if check_values:
            mask = np.asarray(self.mask)
            if not np.isin(mask, (0, 1)).all():
                raise ValueError("ligand mask must be binary")
            real = mask.astype(bool)
            numbers = np.asarray(self.atomic_numbers)[real]
            if ((numbers < 1) | (numbers > 118)).any():
                raise ValueError("real ligand atomic_numbers must be in 1..118")
            if not np.isfinite(np.asarray(self.coordinates)[real]).all():
                raise ValueError("nonfinite real ligand coordinates")


# LigandMPNN atom37 slots 5 through 36. Slot 36 is OXT. Slots 0-4 are N, CA, C, CB, O.
_SIDE_CHAIN_ATOM_NAMES = (
    "CG",
    "CG1",
    "CG2",
    "OG",
    "OG1",
    "SG",
    "CD",
    "CD1",
    "CD2",
    "ND1",
    "ND2",
    "OD1",
    "OD2",
    "SD",
    "CE",
    "CE1",
    "CE2",
    "CE3",
    "NE",
    "NE1",
    "NE2",
    "OE1",
    "OE2",
    "CH2",
    "NH1",
    "NH2",
    "OH",
    "CZ",
    "CZ2",
    "CZ3",
    "NZ",
    "OXT",
)

PROTEIN_ATOM_NAMES = ("N", "CA", "C", "CB", "O", *_SIDE_CHAIN_ATOM_NAMES)


def decode_protein_atom_names(atom_name_chars: jax.Array) -> jax.Array:
    """Map ``[A, 4]`` ASCII-minus-32 (or ``[A, 4, C]`` one-hot) atom names to atom37 IDs (``-1`` if unknown)."""
    names = atom_name_chars.argmax(-1) if atom_name_chars.ndim == 3 else atom_name_chars
    if names.ndim != 2 or names.shape[1] != 4:
        raise ValueError("atom names must have shape [A,4] after decoding")
    allowed = jnp.asarray([[ord(c) - 32 for c in name.ljust(4)] for name in PROTEIN_ATOM_NAMES])
    matches = jnp.all(names[:, None] == allowed[None], -1)
    return jnp.where(matches.any(-1), matches.argmax(-1), -1)


def check_distogram_cutoffs(
    cutoffs: Sequence[Any],
    boundaries: Any,
    *,
    label: str = "model's last finite boundary",
) -> None:
    """Validate that concrete distogram ``cutoffs`` do not exceed the last finite entry of ``boundaries``."""
    if boundaries is None or not cutoffs:
        return
    try:
        arr = np.asarray(boundaries)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return
    if arr.size == 0:
        return
    last = float(arr[-1])
    for cutoff in cutoffs:
        try:
            value = np.asarray(cutoff)
        except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
            continue
        if value.shape != () or value.dtype == bool or not np.isfinite(value) or float(value) <= 0:
            raise ValueError("distogram cutoff must be a positive finite distance")
        if float(value) > last:
            raise ValueError(f"distogram cutoff {float(value):g} A exceeds the {label} ({last:g} A)")


class SidechainContext(eqx.Module):
    coordinates: jax.Array
    atomic_numbers: jax.Array
    residue_rows: jax.Array
    mask: jax.Array
    atom_name_ids: jax.Array | None

    def __init__(
        self,
        coordinates: jax.Array,
        atomic_numbers: jax.Array,
        residue_rows: jax.Array,
        mask: jax.Array | None = None,
        *,
        atom_name_ids: jax.Array | None = None,
    ) -> None:
        self.coordinates = jnp.asarray(coordinates)
        self.atomic_numbers = jnp.asarray(atomic_numbers)
        self.residue_rows = jnp.asarray(residue_rows)
        self.mask = jnp.ones(self.atomic_numbers.shape, bool) if mask is None else jnp.asarray(mask)
        self.atom_name_ids = None if atom_name_ids is None else jnp.asarray(atom_name_ids)
        self.validate()

    def validate(self, *, n_tokens: int | None = None, check_values: bool = False) -> None:
        LigandContext(self.coordinates, self.atomic_numbers, self.mask).validate(check_values=check_values)
        if self.atom_name_ids is not None and (
            self.atom_name_ids.shape != self.atomic_numbers.shape
            or not np.issubdtype(self.atom_name_ids.dtype, np.integer)
        ):
            raise ValueError("atom_name_ids must be integer [A] atom37 IDs; -1 denotes unknown")
        if self.residue_rows.shape != self.atomic_numbers.shape or not np.issubdtype(
            self.residue_rows.dtype, np.integer
        ):
            raise ValueError("side-chain residue_rows must be an integer vector [A]")
        if check_values:
            if self.atom_name_ids is not None:
                ids = np.asarray(self.atom_name_ids)
                if ((ids < -1) | (ids >= len(PROTEIN_ATOM_NAMES))).any():
                    raise ValueError("atom_name_ids must be -1 or canonical atom37 IDs")
            rows = np.asarray(self.residue_rows)[np.asarray(self.mask, bool)]
            if (rows < 0).any() or (n_tokens is not None and (rows >= n_tokens).any()):
                raise ValueError("real side-chain owners must be valid prepared token rows")

    @classmethod
    def from_atom_features(
        cls,
        coordinates: jax.Array,
        atomic_numbers: jax.Array,
        residue_rows: jax.Array,
        atom_name_chars: jax.Array,
        mask: jax.Array,
    ) -> "SidechainContext":
        numbers = atomic_numbers.argmax(-1) if atomic_numbers.ndim == 2 else atomic_numbers
        ids = decode_protein_atom_names(atom_name_chars)
        if ids.shape != (coordinates.shape[0],):
            raise ValueError("side-chain atom names must have shape [A,4] after decoding")
        included = ids >= 5
        return cls(coordinates, numbers, residue_rows, mask.astype(bool) & included & (numbers > 1), atom_name_ids=ids)


class StructureOutput(eqx.Module):
    """One model evaluation, with explicit design/target rows and padding masks."""

    distogram_logits: jax.Array | None  # [N,N,K], None for models without a distogram
    distogram_bins: jax.Array | None  # [K]
    full_sequence: jax.Array  # [N,20]
    residue_idx: jax.Array  # [N]
    asym_id: jax.Array  # [N]
    token_mask: jax.Array  # [N]
    binder_rows: jax.Array  # [L]
    target_rows: jax.Array  # [T]
    backbone_coordinates: jax.Array | None = None  # [N,4,3]
    backbone_mask: jax.Array | None = None  # [N,4]
    structure_coordinates: jax.Array | None = None  # native [A,3]
    plddt_token: jax.Array | None = None
    plddt_atom: jax.Array | None = None
    pae: jax.Array | None = None
    pae_logits: jax.Array | None = None
    pae_bins: jax.Array | None = None
    structure_mask: jax.Array | None = None  # [A], real atoms in a fixed-capacity buffer
    plddt_ca: jax.Array | None = None  # [N], protein backbone CA
    plddt_contact_rep: jax.Array | None = None  # [N], CB or glycine CA
    ligand_context: LigandContext | None = None
    sidechain_context: SidechainContext | None = None
    # [K-1] the boundaries the model's distogram was trained on: a distance d falls in bin sum(d > boundaries).
    distogram_boundaries: jax.Array | None = None
    # A steering prediction has no designated binder. Its two row selections cover the same tokens.
    shared_contact_rows: bool = eqx.field(static=True, default=False)

    @property
    def distogram_distribution(self) -> DistanceDistribution | None:
        if self.distogram_logits is None or self.distogram_boundaries is None:
            return None
        return DistanceDistribution(
            self.distogram_logits,
            bins=self.distogram_bins,
            boundaries=self.distogram_boundaries,
            token_mask=self.token_mask,
            asym_id=self.asym_id,
        )


class OutputLoss(eqx.Module):
    """Scalar loss on a shared output. Compose these *inside* the model adapter."""

    channel: ClassVar[str] = "scalar"

    @property
    def requires_structure(self) -> bool:
        return False

    @property
    def requires_confidence(self) -> bool:
        return False

    @property
    def requires_sequence(self) -> bool:
        return True

    @property
    def backbone_atoms(self) -> tuple[str, ...]:
        return ("N", "CA", "C", "O") if self.requirements.backbone else ()

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(
            distogram=True,
            backbone=self.requires_structure,
            coordinates=self.requires_structure,
            plddt_token=self.requires_confidence,
            pae=self.requires_confidence,
            pae_logits=self.requires_confidence,
        )

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        """The distances this term compares the distogram's bin values with (`< cutoff`), for adapters to validate."""
        return ()

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        raise NotImplementedError

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        """Evaluate ``(value, metrics, per_residue[L] | None)`` in one pass."""
        value, metrics = self(sequence, output, key=key)
        return value, metrics, None

    def constraint_spec(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, jax.Array | float, dict[str, Any]]:
        """Unhinged ``(raw, upper, metrics)``, for a term to define when its value is ``relu(raw - upper)``.

        ``bayesian_optimize`` then models ``raw`` with a constraint GP instead of fitting the hinge as an objective,
        unless `is_guardrail` is false.
        """
        raise NotImplementedError

    @property
    def is_guardrail(self) -> bool:
        """Whether a term that defines `constraint_spec` acts as a constraint without being wrapped in `Constraint`."""
        return True

    def margin_satisfied(self, metrics: dict[str, Any]) -> jax.Array | None:
        """Boolean JAX scalar if this objective defines a stopping margin, or None if unbounded."""
        return None

    def __add__(self, other: Any) -> "OutputCombination":
        if not isinstance(other, OutputLoss):
            return NotImplemented
        left = self if isinstance(self, OutputCombination) else OutputCombination((self,), (loss_weight(1.0),))
        right = other if isinstance(other, OutputCombination) else OutputCombination((other,), (loss_weight(1.0),))
        return OutputCombination(left.terms + right.terms, left.weights + right.weights)

    def __rmul__(self, weight: float) -> "OutputCombination":
        if isinstance(self, OutputCombination):
            return OutputCombination(self.terms, tuple(loss_weight(weight) * w for w in self.weights))
        return OutputCombination((self,), (loss_weight(weight),))

    def __neg__(self) -> "OutputCombination":
        return -1.0 * self

    def __sub__(self, other: Any) -> "OutputCombination":
        return self + (-other)


def with_loss(metrics: dict[str, Any], value: jax.Array) -> dict[str, Any]:
    if "loss" in metrics:
        raise ValueError("a term's metrics may not be named 'loss': its combination records the term's loss there")
    return {**metrics, "loss": value}


class _NestedOutputLoss(OutputLoss):
    """A term built from other terms, whose requirements are the union of theirs."""

    @property
    def _child_terms(self) -> tuple[OutputLoss, ...]:
        raise NotImplementedError

    @property
    def requires_structure(self) -> bool:
        required = self.requirements
        return required.backbone or required.coordinates or required.ligand_context or required.sidechain_context

    @property
    def requires_confidence(self) -> bool:
        return self.requirements.confidence

    @property
    def requires_sequence(self) -> bool:
        return any(term.requires_sequence for term in self._child_terms)

    @property
    def backbone_atoms(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(atom for term in self._child_terms for atom in term.backbone_atoms))

    @property
    def requirements(self) -> OutputRequirements:
        required = OutputRequirements()
        for term in self._child_terms:
            required |= term.requirements
        return required

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return tuple(cutoff for term in self._child_terms for cutoff in term.distogram_cutoffs)


class _CompositeOutputLoss(_NestedOutputLoss):
    """A sum of terms whose metrics already record each term's loss."""


class OutputCombination(_CompositeOutputLoss):
    terms: tuple[OutputLoss, ...]
    weights: tuple[jax.Array, ...]

    @property
    def _child_terms(self) -> tuple[OutputLoss, ...]:
        return self.terms

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        total, aux = 0.0, {}
        for i, (term, weight) in enumerate(zip(self.terms, self.weights, strict=True)):
            value, metrics = term(sequence, output, key=key)
            total = total + weight * value
            aux[str(i)] = metrics if isinstance(term, OutputCombination) else with_loss(metrics, value)
            # Advance the key once per term, in a flat order.
            key = jax.random.fold_in(key, 1)
        return total, aux

    def margin_satisfied(self, metrics: dict[str, Any]) -> jax.Array | None:
        checks: list[jax.Array] = []
        for i, (term, weight) in enumerate(zip(self.terms, self.weights, strict=True)):
            flag = term.margin_satisfied(metrics[str(i)])
            if flag is None:
                return None
            checks.append((weight > 0) & flag)
        return jnp.all(jnp.stack(checks)) if checks else None


def defining_class(term: OutputLoss, *names: str) -> int:
    """MRO position of the most specific class that defines any of `names`."""
    mro = type(term).__mro__
    return next((i for i, cls in enumerate(mro) if any(name in cls.__dict__ for name in names)), len(mro))


def has_constraint_spec(term: OutputLoss) -> bool:
    """True when `constraint_spec` is defined at least as specifically as the score it unhinges."""
    spec = defining_class(term, "constraint_spec")
    return type(term).__mro__[spec] is not OutputLoss and spec <= defining_class(term, "__call__", "per_residue_score")


def acts_as_constraint(term: OutputLoss) -> bool:
    return isinstance(term, OutputConstraint) or (has_constraint_spec(term) and term.is_guardrail)


_evaluated_hinges: ContextVar[list[str] | None] = ContextVar("evaluated_hinges", default=None)


@contextmanager
def record_hinges() -> Generator[list[str]]:
    """List the constraints that are scored as hinges within the block, or traced there for the first time."""
    names: list[str] = []
    token = _evaluated_hinges.set(names)
    try:
        yield names
    finally:
        _evaluated_hinges.reset(token)


def note_hinge(term: Any) -> None:
    if (names := _evaluated_hinges.get()) is not None:
        names.append(type(term).__name__)


class OutputConstraint(_NestedOutputLoss):
    """`term <= upper` on the structure its neighbours are scored on. Build it with `Constraint`."""

    channel: ClassVar[str] = "constraint"
    term: OutputLoss
    upper: jax.Array | float

    @property
    def _child_terms(self) -> tuple[OutputLoss, ...]:
        return (self.term,)

    def constraint_spec(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, jax.Array | float, dict[str, Any]]:
        if has_constraint_spec(self.term):
            # relu(raw - inner) <= upper exactly when raw <= inner + upper, for upper >= 0.
            raw, inner, metrics = self.term.constraint_spec(sequence, output, key=key)
            return raw, inner + self.upper, metrics
        value, metrics = self.term(sequence, output, key=key)
        return value, self.upper, metrics

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        note_hinge(self.term)
        raw, upper, metrics = self.constraint_spec(sequence, output, key=key)
        return jax.nn.relu(raw - upper), metrics

    def margin_satisfied(self, metrics: dict[str, Any]) -> jax.Array | None:
        # Only a combination records the term's loss beside its metrics.
        return metrics["loss"] <= 0 if "loss" in metrics else None


def largest(x: jax.Array, k: int) -> jax.Array:
    """The `k` largest entries along the last axis, in descending order; all of them if the axis is shorter."""
    return jax.lax.top_k(x, min(k, x.shape[-1]))[0]


def contact_cross_entropy(logits: jax.Array, contact_dist: float, bins: jax.Array) -> jax.Array:
    logp = jax.nn.log_softmax(logits, axis=-1)
    conditional = jax.nn.softmax(logp, axis=-1, where=bins < contact_dist)
    return jnp.sum(conditional * logp, axis=-1)


def contact_log_probability(logits: jax.Array, contact_dist: float, bins: jax.Array) -> jax.Array:
    logp = jax.nn.log_softmax(logits, axis=-1)
    return jax.nn.logsumexp(logp, axis=-1, where=bins < contact_dist)
