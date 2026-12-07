import functools
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.distributions import DistanceDistribution
from mufold.geometry import weighted_rigid_align

from .losses import loss_weight
from .outputs import OutputConventions, OutputRequirements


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
        names = atom_name_chars.argmax(-1) if atom_name_chars.ndim == 3 else atom_name_chars
        if names.shape != (coordinates.shape[0], 4):
            raise ValueError("side-chain atom names must have shape [A,4] after decoding")
        allowed = jnp.asarray([[ord(c) - 32 for c in name.ljust(4)] for name in PROTEIN_ATOM_NAMES])
        matches = jnp.all(names[:, None] == allowed[None], -1)
        ids = jnp.where(matches.any(-1), matches.argmax(-1), -1)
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
    plddt: jax.Array | None = None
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
    conventions: OutputConventions = eqx.field(static=True, default=OutputConventions())
    # A steering prediction has no designated binder. Its two row selections cover the same tokens.
    shared_contact_rows: bool = eqx.field(static=True, default=False)

    @property
    def distogram_distribution(self) -> DistanceDistribution | None:
        if self.distogram_logits is None or self.distogram_boundaries is None:
            return None
        return DistanceDistribution(
            self.distogram_logits,
            representation="logits",
            bins=self.distogram_bins,
            boundaries=self.distogram_boundaries,
            token_mask=self.token_mask,
            asym_id=self.asym_id,
        )


class OutputLoss(eqx.Module):
    """Scalar loss on a shared output. Compose these *inside* the model adapter."""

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
            plddt=self.requires_confidence,
            pae=self.requires_confidence,
            pae_logits=self.requires_confidence,
        )

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        """The distances this term compares the distogram's bin values with (`< cutoff`), for adapters to validate."""
        return ()

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        raise NotImplementedError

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


class OutputCombination(OutputLoss):
    terms: tuple[OutputLoss, ...]
    weights: tuple[jax.Array, ...]

    @property
    def requires_structure(self) -> bool:
        return any(
            term.requirements.backbone
            or term.requirements.coordinates
            or term.requirements.ligand_context
            or term.requirements.sidechain_context
            for term in self.terms
        )

    @property
    def requires_confidence(self) -> bool:
        return self.requirements.confidence

    @property
    def requires_sequence(self) -> bool:
        return any(term.requires_sequence for term in self.terms)

    @property
    def backbone_atoms(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(atom for term in self.terms for atom in term.backbone_atoms))

    @property
    def requirements(self) -> OutputRequirements:
        required = OutputRequirements()
        for term in self.terms:
            required |= term.requirements
        return required

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return tuple(cutoff for term in self.terms for cutoff in term.distogram_cutoffs)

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


class _DistogramLoss(OutputLoss):
    @property
    def requires_sequence(self) -> bool:
        return False

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(distogram=True)


class BinderTargetContact(_DistogramLoss):
    contact_distance: float = 20.0
    epitope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)
    paratope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)
    paratope_size: int | None = eqx.field(static=True, default=None)

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.contact_distance,)

    def pair_scores(self, output: StructureOutput, binder: jax.Array, target: jax.Array) -> jax.Array:
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("BinderTargetContact requires distogram logits and bins")
        return contact_cross_entropy(
            output.distogram_logits[binder[:, None], target[None, :]], self.contact_distance, output.distogram_bins
        )

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        binder, target = output.binder_rows, output.target_rows
        if self.epitope_idx is not None:
            target = target[jnp.asarray(self.epitope_idx)]
        if target.size == 0 or binder.size == 0:
            raise ValueError("contact terms require nonempty binder and target rows")
        if self.paratope_idx is not None:
            binder = binder[jnp.asarray(self.paratope_idx)]
        if not binder.size:
            raise ValueError("paratope must be nonempty")
        scores = self.pair_scores(output, binder, target)
        if self.paratope_size is not None and not 1 <= self.paratope_size <= binder.size:
            raise ValueError("paratope_size must be between 1 and the number of selected binder rows")
        if output.shared_contact_rows:
            chains = output.asym_id[output.binder_rows]
            cross = output.asym_id[binder, None] != output.asym_id[target][None, :]
            partners = cross | jnp.all(chains == chains[0])
            best = largest(jnp.where(partners, scores, -jnp.inf), 3)
            count = jnp.minimum(partners.sum(-1), 3)
            per_residue = jnp.where(best != -jnp.inf, best, 0.0).sum(-1) / jnp.maximum(count, 1)
            n_eligible = (count > 0).sum()
            per_residue = eqx.error_if(
                per_residue, n_eligible < (self.paratope_size or 1), "too few eligible binder-target partners"
            )
            per_residue = jnp.where(count > 0, per_residue, -jnp.inf)
        else:
            per_residue = largest(scores, 3).mean(-1)
        if self.paratope_size is not None:
            per_residue = jax.lax.top_k(per_residue, self.paratope_size)[0]
        score = per_residue.mean(where=per_residue != -jnp.inf) if output.shared_contact_rows else per_residue.mean()
        return -score, {"target_contact": score}


class SampledBinderTargetContact(BinderTargetContact):
    """Smooth CA-contact log probabilities on sampled structures, in Angstroms."""

    contact_distance: float = 8.0
    softness: float = eqx.field(static=True, default=1.0)

    @property
    def requires_structure(self) -> bool:
        return True

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(backbone=True, coordinate_gradients=True)

    @property
    def requires_sequence(self) -> bool:
        return False

    @property
    def backbone_atoms(self) -> tuple[str, ...]:
        return ("CA",)

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return ()

    def pair_scores(self, output: StructureOutput, binder: jax.Array, target: jax.Array) -> jax.Array:
        if output.backbone_coordinates is None or output.backbone_mask is None:
            raise ValueError("SampledBinderTargetContact requires N/CA/C/O backbone coordinates and masks")
        if not np.isfinite(self.softness) or self.softness <= 0:
            raise ValueError("contact softness must be finite and positive")
        ca = output.backbone_coordinates[:, 1]
        displacement = ca[binder, None] - ca[None, target]
        distance = jnp.sqrt(jnp.maximum(jnp.square(displacement).sum(-1), 1e-12))
        scores = jax.nn.log_sigmoid((self.contact_distance - distance) / self.softness)
        mask = output.backbone_mask.astype(bool)
        valid = mask[binder, 1, None] & mask[target, 1][None]
        return jnp.where(valid, scores, -1e6)


class WithinBinderContact(_DistogramLoss):
    """Top-25, 14-Angstrom compactness term, including its finite mask."""

    max_contact_distance: float = 14.0
    min_sequence_separation: int = eqx.field(static=True, default=8)
    num_contacts_per_residue: int = eqx.field(static=True, default=25)

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.max_contact_distance,)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("WithinBinderContact requires distogram logits and bins")
        rows = output.binder_rows
        if rows.size == 0 or self.num_contacts_per_residue < 1:
            raise ValueError("binder and number of contacts must be nonempty/positive")
        scores = contact_cross_entropy(
            output.distogram_logits[rows[:, None], rows[None, :]], self.max_contact_distance, output.distogram_bins
        )
        positions = jnp.arange(rows.size)
        eligible = jnp.abs(positions[:, None] - positions[None, :]) > self.min_sequence_separation
        score = largest(scores + (~eligible) * -30, self.num_contacts_per_residue).mean(-1).mean()
        return -score, {"intra_contact": score}


def _boundary_centers(boundaries: jax.Array) -> jax.Array:
    """Derive monotonic bin centers in Angstroms from the [K-1] native bin boundaries."""
    if boundaries.size == 1:
        b0 = boundaries[0]
        return jnp.stack((0.5 * b0, 1.5 * b0))
    first = jnp.maximum(boundaries[0] - 0.5 * (boundaries[1] - boundaries[0]), 0.0)
    mid = 0.5 * (boundaries[:-1] + boundaries[1:])
    last = boundaries[-1] + 0.5 * (boundaries[-1] - boundaries[-2])
    return jnp.concatenate((first[None], mid, last[None]))


class _PairRestraint(_DistogramLoss):
    pairs: jax.Array
    target_probability: float = eqx.field(static=True)
    distance_weight: float = eqx.field(static=True)
    max_loss: float | None = eqx.field(static=True)

    def __init__(
        self,
        pairs: Any,
        *,
        target_probability: float = 0.95,
        distance_weight: float = 0.0,
        max_loss: float | None = None,
    ) -> None:
        pairs = np.asarray(pairs)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not pairs.shape[0]:
            raise ValueError("pairs must be a nonempty [P,2] array of token indices")
        if not np.issubdtype(pairs.dtype, np.integer) or (pairs < 0).any() or (pairs[:, 0] == pairs[:, 1]).any():
            raise ValueError("pairs must contain distinct, nonnegative integer token indices")
        if np.any(pairs > np.iinfo(np.int32).max):
            raise ValueError("pair token index is out of range")
        canonical = np.sort(pairs, axis=1)
        if len(np.unique(canonical, axis=0)) != len(pairs):
            raise ValueError("pairs must be unique, including reversed pairs")
        if (
            isinstance(target_probability, bool)
            or not np.isfinite(target_probability)
            or not 0 < target_probability <= 1
        ):
            raise ValueError("target_probability must be finite and in (0, 1]")
        if isinstance(distance_weight, bool) or not np.isfinite(distance_weight) or distance_weight < 0:
            raise ValueError("distance_weight must be finite and >= 0")
        if max_loss is not None and (isinstance(max_loss, bool) or not np.isfinite(max_loss) or max_loss <= 0):
            raise ValueError("max_loss must be finite and positive, or None")
        self.pairs = jnp.asarray(pairs, jnp.int32)
        self.target_probability = float(target_probability)
        self.distance_weight = float(distance_weight)
        self.max_loss = None if max_loss is None else float(max_loss)

    def _log_probabilities(self, output: StructureOutput) -> tuple[jax.Array, jax.Array]:
        logits, boundaries = output.distogram_logits, output.distogram_boundaries
        if logits is None or boundaries is None or boundaries.size == 0:
            raise ValueError("pair restraints require logits and native training boundaries")
        pairs = eqx.error_if(self.pairs, jnp.any(self.pairs >= logits.shape[0]), "pair token index is out of range")
        pairs = eqx.error_if(pairs, ~jnp.all(output.token_mask[pairs]), "pair refers to a padding token")
        block = logits[pairs[:, 0], pairs[:, 1]].astype(jnp.float32)
        return jax.nn.log_softmax(block, axis=-1), boundaries

    def _per_pair_loss(self, log_event: jax.Array) -> jax.Array:
        log_target = jnp.log(self.target_probability)
        nll = -jnp.where(log_event >= log_target, log_target, log_event)
        if self.max_loss is not None:
            return self.max_loss * jnp.tanh(nll / self.max_loss)
        return nll

    def _interval_loss(
        self, logp: jax.Array, boundaries: jax.Array, lower: jax.Array, upper: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
        """Compute hinged per-pair loss plus optional 1D Wasserstein distance violation outside [lower, upper)."""
        bins = jnp.arange(logp.shape[-1])
        allowed = (lower[:, None] <= bins) & (bins < upper[:, None])
        log_event = jax.nn.logsumexp(jnp.where(allowed, logp, -jnp.inf), axis=-1)
        pair_loss = self._per_pair_loss(log_event)
        if self.distance_weight == 0:
            return pair_loss.mean(), pair_loss, log_event, None
        centers = _boundary_centers(boundaries)
        edges = jnp.concatenate((jnp.zeros(1, boundaries.dtype), boundaries))
        lo_edge = edges[lower]
        hi_edge = boundaries[jnp.minimum(upper - 1, boundaries.size - 1)]
        below = jnp.where(bins < lower[:, None], jnp.maximum(lo_edge[:, None] - centers[None, :], 0.0), 0.0)
        above = jnp.where(bins >= upper[:, None], jnp.maximum(centers[None, :] - hi_edge[:, None], 0.0), 0.0)
        violation = jnp.sum(jnp.exp(logp) * (below + above), axis=-1)
        pair_loss = pair_loss + self.distance_weight * violation
        return pair_loss.mean(), pair_loss, log_event, violation

    def margin_satisfied(self, metrics: dict[str, Any]) -> jax.Array | None:
        if self.target_probability < 1:
            return jnp.all(metrics["pair_probability"] >= self.target_probability)
        return None


class PairContacts(_PairRestraint):
    """Require or forbid contacts on explicit zero-based native token pairs."""

    contact: jax.Array
    cutoff: float

    def __init__(
        self,
        pairs: Any,
        *,
        cutoff: float,
        contact: Any = True,
        target_probability: float = 0.95,
        distance_weight: float = 0.0,
        max_loss: float | None = None,
    ) -> None:
        super().__init__(
            pairs, target_probability=target_probability, distance_weight=distance_weight, max_loss=max_loss
        )
        desired = np.asarray(contact)
        if desired.dtype != bool or desired.shape not in ((), (len(self.pairs),)):
            raise ValueError("contact must be boolean or a boolean vector [P]")
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be finite and positive")
        self.contact = jnp.broadcast_to(jnp.asarray(desired), (len(self.pairs),))
        self.cutoff = float(cutoff)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        logp, boundaries = self._log_probabilities(output)
        n_bins = logp.shape[-1]
        boundary = jnp.argmin(jnp.abs(boundaries - self.cutoff))
        near = jnp.arange(n_bins) <= boundary
        lower = jnp.where(self.contact, 0, boundary + 1)
        upper = jnp.where(self.contact, boundary + 1, n_bins)
        loss, pair_loss, log_event, violation = self._interval_loss(logp, boundaries, lower, upper)
        metrics: dict[str, Any] = {
            "pair_contacts": loss,
            "pair_loss": pair_loss,
            "pair_probability": jnp.exp(log_event),
            "contact_probability": jnp.exp(jax.nn.logsumexp(jnp.where(near, logp, -jnp.inf), axis=-1)),
            "pairs": self.pairs,
            "contact": self.contact,
            "effective_cutoff": boundaries[boundary],
        }
        if violation is not None:
            metrics["expected_violation"] = violation
        return loss, metrics


class PairDistanceRange(_PairRestraint):
    """Restrain each pair to a physical distance interval, in Angstroms."""

    min_distance: jax.Array
    max_distance: jax.Array

    def __init__(
        self,
        pairs: Any,
        *,
        min_distance: Any = 0.0,
        max_distance: Any,
        target_probability: float = 0.95,
        distance_weight: float = 0.0,
        max_loss: float | None = None,
    ) -> None:
        super().__init__(
            pairs, target_probability=target_probability, distance_weight=distance_weight, max_loss=max_loss
        )
        shape = (len(self.pairs),)
        lower, upper = (np.asarray(v, dtype=np.float32) for v in (min_distance, max_distance))
        if lower.shape not in ((), shape) or upper.shape not in ((), shape):
            raise ValueError("distance bounds must be scalars or vectors [P]")
        if not (np.isfinite(lower).all() and np.isfinite(upper).all() and (lower >= 0).all() and (lower < upper).all()):
            raise ValueError("distance bounds must be finite and satisfy 0 <= min_distance < max_distance")
        self.min_distance = jnp.broadcast_to(jnp.asarray(lower), shape)
        self.max_distance = jnp.broadcast_to(jnp.asarray(upper), shape)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        logp, boundaries = self._log_probabilities(output)
        edges = jnp.concatenate((jnp.zeros(1, boundaries.dtype), boundaries))
        lower = jnp.argmin(jnp.abs(self.min_distance[:, None] - edges), axis=-1)
        upper = 1 + jnp.argmin(jnp.abs(self.max_distance[:, None] - boundaries), axis=-1)
        upper = eqx.error_if(upper, jnp.any(lower >= upper), "distance interval contains no resolvable native bin")
        loss, pair_loss, log_event, violation = self._interval_loss(logp, boundaries, lower, upper)
        metrics: dict[str, Any] = {
            "pair_distance_range": loss,
            "pair_loss": pair_loss,
            "pairs": self.pairs,
            "pair_probability": jnp.exp(log_event),
            "requested_range": jnp.stack((self.min_distance, self.max_distance), axis=-1),
            "effective_range": jnp.stack((edges[lower], edges[upper]), axis=-1),
        }
        if violation is not None:
            metrics["expected_violation"] = violation
        return loss, metrics


class ESMFoldInterContact(_DistogramLoss):
    """Each target residue contributes its most confident binder contacts."""

    contact_distance: float = 22.0
    num_contacts: int = eqx.field(static=True, default=1)
    epitope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)
    paratope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)
    reduction: str = eqx.field(static=True, default="mean")

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.contact_distance,)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if self.reduction not in ("mean", "min"):
            raise ValueError("ESMFoldInterContact reduction must be 'mean' or 'min'")
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("ESMFoldInterContact requires distogram logits and bins")
        binder, target = output.binder_rows, output.target_rows
        if self.epitope_idx is not None:
            if len(self.epitope_idx) == 0:
                raise ValueError("ESMFoldInterContact epitope_idx must be nonempty")
            target = target[jnp.asarray(self.epitope_idx)]
        if self.paratope_idx is not None:
            if len(self.paratope_idx) == 0:
                raise ValueError("ESMFoldInterContact paratope_idx must be nonempty")
            binder = binder[jnp.asarray(self.paratope_idx)]
        if target.size == 0 or not 1 <= self.num_contacts <= binder.size:
            raise ValueError("num_contacts must be between 1 and the number of binder rows")
        scores = contact_cross_entropy(
            output.distogram_logits[target[:, None], binder[None, :]], self.contact_distance, output.distogram_bins
        )
        per_target = largest(scores, self.num_contacts).mean(-1)
        score = per_target.mean() if self.reduction == "mean" else per_target.min()
        return -score, {"esmfold_inter_contact": score}


class HelixLoss(_DistogramLoss):
    max_distance: float = 6.0
    target_value: float = -2.0

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.max_distance,)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("HelixLoss requires distogram logits and bins")
        rows = output.binder_rows
        if rows.size < 4:
            raise ValueError("HelixLoss requires at least four binder rows")
        logp = contact_log_probability(
            output.distogram_logits[rows[:, None], rows[None, :]], self.max_distance, output.distogram_bins
        )
        contact = jnp.diagonal(logp, 3).mean()
        return jax.nn.elu(self.target_value - contact), {"helix": contact}


class StrandLoss(_DistogramLoss):
    """Uses i-to-i+3 distance probabilities to penalize a chain whose expected extended fraction is below
    target_fraction.
    """

    min_distance: float = 8.0
    target_fraction: float = 0.4

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.min_distance,)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("StrandLoss requires distogram logits and bins")
        rows = output.binder_rows
        if rows.size < 4:
            raise ValueError("StrandLoss requires at least four binder rows")
        near = contact_log_probability(
            output.distogram_logits[rows[:, None], rows[None, :]], self.min_distance, output.distogram_bins
        )
        fraction = (1.0 - jnp.exp(jnp.diagonal(near, 3))).mean()
        return jax.nn.elu(self.target_fraction - fraction), {"extended_fraction": fraction}


def _expected_distance_power(
    output: StructureOutput, rows: jax.Array, power: int, clamp: float | None = None
) -> jax.Array:
    if output.distogram_logits is None or output.distogram_bins is None:
        raise ValueError("distogram geometry losses require distogram logits and bins")
    bins = output.distogram_bins if clamp is None else jnp.minimum(output.distogram_bins, clamp)
    probs = jax.nn.softmax(output.distogram_logits[rows[:, None], rows[None, :]], axis=-1)
    return (probs * bins**power).sum(-1)


def _radius_target(target_radius: float | None, length: int) -> float:
    """Globular radius estimate, 2.38 * L**0.365 Angstroms."""
    return 2.38 * length**0.365 if target_radius is None else target_radius


def _radius_of_gyration(output: StructureOutput, rows: jax.Array, clamp: float | None = None) -> jax.Array:
    """Binder radius of gyration from the distogram, via Rg^2 = sum_{i<j} d_ij^2 / L^2."""
    squared = _expected_distance_power(output, rows, 2, clamp=clamp)
    return jnp.sqrt(jnp.tril(squared, k=-1).sum() / (rows.size * rows.size) + 1e-8)


class DistogramRadiusOfGyration(_DistogramLoss):
    """The estimate saturates at the largest representable distogram distance. Radius thresholds are in angstroms."""

    target_radius: float | None = None

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        rows = output.binder_rows
        rg = _radius_of_gyration(output, rows)
        return jax.nn.elu(rg - _radius_target(self.target_radius, rows.size)), {"radius_of_gyration": rg}


class MAERadiusOfGyration(_DistogramLoss):
    target_radius: float | None = None

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        rows = output.binder_rows
        distance = _expected_distance_power(output, rows, 1)
        mean_distance = jnp.tril(distance, k=-1).sum() / (rows.size * (rows.size - 1) / 2)
        return jax.nn.elu(mean_distance - _radius_target(self.target_radius, rows.size)), {
            "radius_of_gyration": mean_distance
        }


class ESMFoldGlobularity(_DistogramLoss):
    target_radius: float | None = None
    clamp_max: float = 27.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        rows = output.binder_rows
        rg = _radius_of_gyration(output, rows, clamp=self.clamp_max)
        return jax.nn.elu(rg - _radius_target(self.target_radius, rows.size)), {"esmfold_rg": rg}


class ActualRadiusOfGyration(OutputLoss):
    target_radius: float

    @property
    def requires_structure(self) -> bool:
        return True

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(backbone=True, coordinate_gradients=True)

    @property
    def requires_sequence(self) -> bool:
        return False

    @property
    def backbone_atoms(self) -> tuple[str, ...]:
        return ("CA",)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.backbone_coordinates is None:
            raise ValueError("ActualRadiusOfGyration requires backbone coordinates")
        xyz = output.backbone_coordinates[output.binder_rows, 1]
        rg = jnp.sqrt(jnp.square(xyz - xyz.mean(0)).sum(-1).mean())
        return jax.nn.elu(rg - self.target_radius), {"actual_rg": rg}


class TargetTemplateRMSD(OutputLoss):
    """Template Cα coordinates follow target_rows order. The rigid fit excludes masked and nonfinite rows."""

    coordinates: jax.Array
    mask: jax.Array | None = None
    tolerance: float = 0.0
    label: str = eqx.field(static=True, default="template_rmsd")

    @property
    def requires_structure(self) -> bool:
        return True

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(backbone=True, coordinate_gradients=True)

    @property
    def requires_sequence(self) -> bool:
        return False

    @property
    def backbone_atoms(self) -> tuple[str, ...]:
        return ("CA",)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.backbone_coordinates is None:
            raise ValueError("TargetTemplateRMSD requires backbone coordinates")
        rows = output.target_rows
        template = jnp.asarray(self.coordinates)
        if template.shape != (rows.size, 3):
            raise ValueError(f"expected one template row per target row, ({rows.size}, 3), got {template.shape}")
        resolved = jnp.isfinite(template).all(-1)
        if self.mask is not None:
            resolved = resolved & jnp.asarray(self.mask, bool)
        if output.backbone_mask is not None:
            resolved = resolved & output.backbone_mask[rows, 1].astype(bool)
        weight = resolved.astype(jnp.float32)[None]
        template = jnp.where(resolved[:, None], template, 0.0)[None]
        predicted = jnp.where(resolved[:, None], output.backbone_coordinates[rows, 1], 0.0)[None]  # CA is index 1
        fitted = weighted_rigid_align(predicted, template, weight, weight)
        mean_square = (weight * jnp.square(fitted - template).sum(-1)).sum() / jnp.maximum(weight.sum(), 1.0)
        rmsd = jnp.sqrt(mean_square + 1e-8)
        return jax.nn.relu(rmsd - self.tolerance), {self.label: rmsd}


class DistogramCE(_DistogramLoss):
    target: jax.Array
    label: str = eqx.field(static=True, default="distogram_ce")
    lower: float = float("-inf")
    upper: float = float("inf")

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.distogram_logits is None:
            raise ValueError("DistogramCE requires distogram logits")
        rows = output.binder_rows
        target = jnp.asarray(self.target)
        target = jnp.expand_dims(target, tuple(range(3 - target.ndim)))
        logp = jax.nn.log_softmax(output.distogram_logits[rows[:, None], rows[None, :]], axis=-1)
        ce = -jnp.where(jnp.eye(rows.size, dtype=bool), 0, (logp * target).sum(-1)).mean()
        return jnp.clip(ce, self.lower, self.upper), {
            self.label: ce,
            "pair_probability": (jnp.exp(logp) * target).sum(-1),
        }


def _template_pairs(coordinates: jax.Array, mask: jax.Array | None, rows: int) -> tuple[jax.Array, jax.Array]:
    """A template's pair distances ``[T,T]`` and the pairs of resolved rows (off the diagonal) ``[T,T]``."""
    xyz = jnp.asarray(coordinates)
    if xyz.shape != (rows, 3):
        raise ValueError(f"expected one template row per target row, ({rows}, 3), got {xyz.shape}")
    resolved = jnp.isfinite(xyz).all(-1) if mask is None else jnp.asarray(mask, bool) & jnp.isfinite(xyz).all(-1)
    xyz = jnp.where(resolved[:, None], xyz, 0.0)
    distances = jnp.sqrt(jnp.square(xyz[:, None] - xyz[None]).sum(-1))
    return distances, resolved[:, None] & resolved[None, :] & ~jnp.eye(rows, dtype=bool)


class TargetTemplateDistogram(_DistogramLoss):
    """Coordinates follow target_rows order and use the distogram representative atom, typically Cβ or Cα for glycine.
    Masked and nonfinite rows are excluded.
    """

    coordinates: jax.Array
    mask: jax.Array | None = None
    cutoff: float | None = None
    label: str = eqx.field(static=True, default="template_distogram")

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("TargetTemplateDistogram requires distogram logits and bins")
        rows = output.target_rows
        distances, pairs = _template_pairs(self.coordinates, self.mask, rows.size)
        if self.cutoff is not None:
            pairs = pairs & (distances <= self.cutoff)
        bins = output.distogram_bins
        nearest = jnp.argmin(jnp.abs(distances[..., None] - bins), axis=-1)
        logp = jax.nn.log_softmax(output.distogram_logits[rows[:, None], rows[None, :]], axis=-1)
        nll = -jnp.take_along_axis(logp, nearest[..., None], axis=-1)[..., 0]
        count = jnp.maximum(pairs.sum(), 1)
        loss = jnp.where(pairs, nll, 0.0).sum() / count
        expected = (jnp.exp(logp) * bins).sum(-1)
        mae = jnp.where(pairs, jnp.abs(expected - distances), 0.0).sum() / count
        return loss, {
            self.label: loss,
            "template_distance_mae": mae,
            "pair_probability": jnp.where(pairs, jnp.exp(-nll), jnp.nan),
        }


class DistogramIPTMProxy(_DistogramLoss):
    contact_distance: float = 8.0

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.contact_distance,)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("DistogramIPTMProxy requires distogram logits and bins")
        binder, target = output.binder_rows, output.target_rows
        if binder.size == 0 or target.size == 0:
            raise ValueError("contact terms require nonempty binder and target rows")
        block = output.distogram_logits[binder[:, None], target[None, :]]
        contact = output.distogram_bins < self.contact_distance
        scores = -(jax.nn.softmax(block, axis=-1, where=contact) * jax.nn.log_softmax(block, axis=-1)).sum(-1)
        lowest = -jax.lax.top_k(-scores.reshape(-1), binder.size)[0]
        proxy = jnp.clip(1 - lowest.mean() / jnp.log(contact.sum().astype(scores.dtype)), 0.0, 1.0)
        return -proxy, {"distogram_iptm": proxy}


class _ConfidenceLoss(OutputLoss):
    @property
    def requires_confidence(self) -> bool:
        return True

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae=True)


def _masked_mean(values: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.where(mask, values, 0).sum() / jnp.maximum(mask.sum(), 1)


class PLDDTLoss(_ConfidenceLoss):
    """Negative mean binder pLDDT, in [0,1] units (not the PDB's [0,100])."""

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(plddt=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.plddt is None:
            raise ValueError("PLDDTLoss requires plddt")
        rows = output.binder_rows
        score = _masked_mean(output.plddt[rows], output.token_mask[rows].astype(bool))
        return -score, {"plddt": score}


class WithinBinderPAE(_ConfidenceLoss):
    """Penalize mean binder PAE above `target` Angstroms (default 6)."""

    target: float = 6.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.pae is None:
            raise ValueError("WithinBinderPAE requires pae")
        rows = output.binder_rows
        pae = output.pae[rows[:, None], rows[None, :]]
        pae = jnp.where(jnp.eye(rows.size, dtype=bool), 0, pae)
        valid = output.token_mask[rows].astype(bool)
        score = _masked_mean(pae, valid[:, None] & valid[None, :])
        return jax.nn.relu(score - self.target), {"bb_pae": score}


def _directional_pae(output: StructureOutput, rows: jax.Array, columns: jax.Array) -> jax.Array:
    if output.pae is None:
        raise ValueError("directional PAE loss requires pae")
    valid = output.token_mask.astype(bool)
    return _masked_mean(output.pae[rows[:, None], columns[None, :]], valid[rows, None] & valid[None, columns])


def _epitope_rows(output: StructureOutput, epitope_idx: tuple[int, ...] | None) -> jax.Array:
    if epitope_idx is None:
        return output.target_rows
    if not epitope_idx:
        raise ValueError("epitope_idx must be nonempty")
    return output.target_rows[jnp.asarray(epitope_idx)]


class BinderTargetPAE(_ConfidenceLoss):
    """Mean PAE[binder rows, target columns], in Angstroms. `epitope_idx` (indexes into output.target_rows) keeps those
    target columns alone.
    """

    epitope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _directional_pae(output, output.binder_rows, _epitope_rows(output, self.epitope_idx))
        return score, {"bt_pae": score}


class TargetBinderPAE(_ConfidenceLoss):
    """Mean PAE[target rows, binder columns], in Angstroms. `epitope_idx` (indexes into output.target_rows) keeps those
    target rows alone.
    """

    epitope_idx: tuple[int, ...] | None = eqx.field(static=True, default=None)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _directional_pae(output, _epitope_rows(output, self.epitope_idx), output.binder_rows)
        return score, {"tb_pae": score}


def _directional_ipsae(
    output: StructureOutput, rows: jax.Array, columns: jax.Array, pae_cutoff: float | None
) -> jax.Array:
    """Dunbrack's protein ipSAE_d0res, with one d0 per alignment row; ``pae_cutoff=None`` keeps every pair."""
    if output.pae is None:
        raise ValueError("directional ipSAE requires pae")
    pae = output.pae[rows[:, None], columns[None, :]]
    valid = output.token_mask.astype(bool)
    pairs = valid[rows, None] & valid[None, columns]
    if pae_cutoff is not None:
        pairs &= pae < pae_cutoff
    count = pairs.sum(-1, keepdims=True)
    d0 = jnp.maximum(1.0, 1.24 * (jnp.maximum(count, 26) - 15) ** (1.0 / 3.0) - 1.8)
    safe_pae = jnp.where(pairs, pae, 0)
    terms = 1 / (1 + jnp.square(safe_pae / d0))
    per_alignment = jnp.where(pairs, terms, 0).sum(-1) / jnp.maximum(count[:, 0], 1)
    # As for ipTM, prevent CUDA reduction reassociation from dropping max's gradient.
    return jax.lax.optimization_barrier(per_alignment).max(initial=0)


class BinderTargetIPSAE(_ConfidenceLoss):
    """Uses mean PAE below the strict cutoff. An empty interface scores zero."""

    pae_cutoff: float | None = 10.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _directional_ipsae(output, output.binder_rows, output.target_rows, self.pae_cutoff)
        return -score, {"bt_ipsae": score}


class TargetBinderIPSAE(_ConfidenceLoss):
    pae_cutoff: float | None = 10.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _directional_ipsae(output, output.target_rows, output.binder_rows, self.pae_cutoff)
        return -score, {"tb_ipsae": score}


class IPSAE(_ConfidenceLoss):
    pae_cutoff: float | None = 10.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        bt = _directional_ipsae(output, output.binder_rows, output.target_rows, self.pae_cutoff)
        tb = _directional_ipsae(output, output.target_rows, output.binder_rows, self.pae_cutoff)
        score = (bt + tb) / 2
        return -score, {"ipsae": score, "bt_ipsae": bt, "tb_ipsae": tb}


class IPSAEMin(_ConfidenceLoss):
    pae_cutoff: float | None = 10.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        bt = _directional_ipsae(output, output.binder_rows, output.target_rows, self.pae_cutoff)
        tb = _directional_ipsae(output, output.target_rows, output.binder_rows, self.pae_cutoff)
        score = jnp.minimum(bt, tb)
        return -score, {"ipsae_min": score, "bt_ipsae": bt, "tb_ipsae": tb}


def _row_mask(output: StructureOutput, rows: jax.Array) -> jax.Array:
    """Boolean selector over all tokens for rows, excluding padding."""
    valid = output.token_mask.astype(bool)
    return jnp.zeros(valid.shape[0], bool).at[rows].set(True) & valid


def _predicted_tm(output: StructureOutput, pairs: jax.Array) -> jax.Array:
    if output.pae_logits is None or output.pae_bins is None:
        raise ValueError("predicted TM losses require pae_logits and pae_bins")
    d0 = 1.24 * (jnp.maximum(output.token_mask.astype(bool).sum(), 19) - 15) ** (1.0 / 3.0) - 1.8
    per_bin = 1 / (1 + jnp.square(output.pae_bins) / jnp.square(d0))
    expected = (jax.nn.softmax(output.pae_logits, axis=-1) * per_bin).sum(-1)
    weights = pairs / (1e-8 + pairs.sum(-1, keepdims=True))
    per_alignment = (jnp.where(pairs, expected, 0) * weights).sum(-1)
    # Keep the max and its transpose on the same rounded alignment scores.
    # CUDA/XLA can otherwise fuse/reassociate the reductions differently:
    # the equality mask in max's derivative then selects no alignment.
    return jax.lax.optimization_barrier(per_alignment)


def _interface_pairs(output: StructureOutput) -> jax.Array:
    binder, target = _row_mask(output, output.binder_rows), _row_mask(output, output.target_rows)
    return (binder[:, None] & target[None, :]) | (target[:, None] & binder[None, :])


def _binder_target_iptm(output: StructureOutput) -> jax.Array:
    return _predicted_tm(output, _interface_pairs(output))[output.binder_rows].max()


class IPTMLoss(_ConfidenceLoss):
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _predicted_tm(output, _interface_pairs(output)).max()
        return -score, {"iptm": score}


class BinderTargetIPTM(_ConfidenceLoss):
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _binder_target_iptm(output)
        return -score, {"bt_iptm": score}


class OffTargetIPTM(_ConfidenceLoss):
    """Hinge on BinderTargetIPTM's score for a target the binder must not bind: `max(0, iptm - ceiling)`."""

    ceiling: float

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        score = _binder_target_iptm(output)
        return jnp.maximum(score - self.ceiling, 0.0), {"off_target_iptm": score}


class BinderPTMLoss(_ConfidenceLoss):
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        binder = _row_mask(output, output.binder_rows)
        score = _predicted_tm(output, binder[:, None] & binder[None, :])[output.binder_rows].max()
        return -score, {"binder_ptm": score}


class pTMEnergy(_ConfidenceLoss):  # noqa: N801 - public loss name
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(pae_logits=True)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if output.pae_logits is None or output.pae_bins is None:
            raise ValueError("pTMEnergy requires pae_logits and pae_bins")
        valid = output.token_mask.astype(bool)
        d0 = 1.24 * (jnp.maximum(valid.sum(), 19) - 15) ** (1.0 / 3.0) - 1.8
        per_bin = 1 / (1 + jnp.square(output.pae_bins) / jnp.square(d0))
        energy = jax.scipy.special.logsumexp(jax.nn.log_softmax(output.pae_logits, axis=-1), b=per_bin, axis=-1)
        binder, target = output.binder_rows, output.target_rows
        pairs = valid[binder, None] & valid[None, target]
        binder_target = _masked_mean(energy[binder[:, None], target[None, :]], pairs)
        target_binder = _masked_mean(energy[target[:, None], binder[None, :]], pairs.T)
        loss = -(binder_target + target_binder) / 2
        return loss, {"pTMEnergy": loss}


@functools.cache
def _natural_marginals() -> tuple[np.ndarray, np.ndarray]:
    """UniRef50 amino-acid [20] and adjacent-pair [20, 20] frequencies, each summing to 1."""
    with np.load(Path(__file__).with_name("uniref50_marginals.npz")) as data:
        return data["unigram"].astype(np.float32), data["bigram"].astype(np.float32)


class _SequenceLoss(OutputLoss):
    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements()


class UnigramExcess(_SequenceLoss):
    natural: jax.Array = eqx.field(default_factory=lambda: jnp.asarray(_natural_marginals()[0]))

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        excess = (jax.nn.relu(sequence.mean(0) - self.natural) ** 2).sum()
        return excess, {"unigram_excess": excess}


class BigramExcess(_SequenceLoss):
    """UnigramExcess for adjacent pairs: relu(f[a, b] - natural[a, b])^2, summed."""

    natural: jax.Array = eqx.field(default_factory=lambda: jnp.asarray(_natural_marginals()[1]))

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        if sequence.shape[0] < 2:
            raise ValueError("BigramExcess requires at least two positions")
        pairs = jnp.einsum("ia,ib->ab", sequence[:-1], sequence[1:]) / (sequence.shape[0] - 1)
        excess = (jax.nn.relu(pairs - self.natural) ** 2).sum()
        return excess, {"bigram_excess": excess}
