from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.geometry import weighted_rigid_align

from ._structure_core import (
    OutputLoss,
    StructureOutput,
    contact_cross_entropy,
    contact_log_probability,
    largest,
)
from .outputs import OutputRequirements


class _DistogramLoss(OutputLoss):
    @property
    def requires_sequence(self) -> bool:
        return False

    @property
    def requirements(self) -> OutputRequirements:
        return OutputRequirements(distogram=True)


class BinderTargetContact(_DistogramLoss):
    channel: ClassVar[str] = "interface"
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

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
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
        full_per_res: jax.Array | None = None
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
            if self.paratope_size is None:
                if self.paratope_idx is None:
                    full_per_res = -per_residue
                else:
                    scale = output.binder_rows.size / max(binder.size, 1)
                    full_per_res = (
                        jnp.zeros(output.binder_rows.size, dtype=per_residue.dtype)
                        .at[jnp.asarray(self.paratope_idx)]
                        .add(-per_residue * scale)
                    )
        if self.paratope_size is not None:
            per_residue = jax.lax.top_k(per_residue, self.paratope_size)[0]
        score = per_residue.mean(where=per_residue != -jnp.inf) if output.shared_contact_rows else per_residue.mean()
        return -score, {"target_contact": score}, full_per_res

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        value, metrics, _ = self.per_residue_score(sequence, output, key=key)
        return value, metrics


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

    channel: ClassVar[str] = "fold"
    max_contact_distance: float = 14.0
    min_sequence_separation: int = eqx.field(static=True, default=8)
    num_contacts_per_residue: int = eqx.field(static=True, default=25)

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.max_contact_distance,)

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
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
        per_res = largest(scores + (~eligible) * -30, self.num_contacts_per_residue).mean(-1)
        score = per_res.mean()
        return -score, {"intra_contact": score}, -per_res

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        value, metrics, _ = self.per_residue_score(sequence, output, key=key)
        return value, metrics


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
    channel: ClassVar[str] = "dynamic"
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
            return nll / (1.0 + nll / self.max_loss)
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

    @property
    def is_guardrail(self) -> bool:
        return False

    def margin_satisfied(self, metrics: dict[str, Any]) -> jax.Array | None:
        if self.target_probability < 1:
            return jnp.all(metrics["pair_probability"] >= self.target_probability)
        return None

    def split_pair_telemetry(
        self, output: StructureOutput, pair_loss: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Split per-pair restraint losses into ``(fold_pr, iface_pr, fold_val, iface_val)``."""
        binder = output.binder_rows
        L = binder.size
        P = max(int(self.pairs.shape[0]), 1)
        dtype = pair_loss.dtype
        m0 = self.pairs[:, 0, None] == binder[None, :]
        m1 = self.pairs[:, 1, None] == binder[None, :]
        in0, in1 = m0.any(-1), m1.any(-1)
        idx0, idx1 = m0.argmax(-1), m1.argmax(-1)
        is_intra = in0 & in1
        is_cross = in0 ^ in1

        w_pair = pair_loss / P
        fold_val = jnp.where(is_cross, 0.0, w_pair).sum()
        iface_val = jnp.where(is_cross, w_pair, 0.0).sum()

        scale = jnp.asarray(L / P, dtype=dtype)
        intra_half = jnp.where(is_intra, 0.5 * scale * pair_loss, 0.0)
        fold_pr = jnp.zeros((L,), dtype=dtype).at[idx0].add(intra_half).at[idx1].add(intra_half)
        cross_idx = jnp.where(in0, idx0, idx1)
        iface_pr = jnp.zeros((L,), dtype=dtype).at[cross_idx].add(jnp.where(is_cross, scale * pair_loss, 0.0))
        return fold_pr, iface_pr, fold_val, iface_val


def _pair_constraint_spec(
    self: _PairRestraint, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
) -> tuple[jax.Array, jax.Array | float, dict[str, Any]]:
    """The loss itself down to its floor, where every pair has met its target. From there the least likely pair keeps
    lowering it, so it exceeds a bound above the floor exactly when the loss does.
    """
    value, metrics = self(sequence, output, key=key)
    if self.distance_weight == 0 and type(self)._per_pair_loss is _PairRestraint._per_pair_loss:
        value = value - jnp.log(jnp.maximum(metrics["pair_probability"].min() / self.target_probability, 1.0))
    return value, 0.0, metrics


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

    constraint_spec = _pair_constraint_spec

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

    constraint_spec = _pair_constraint_spec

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

    channel: ClassVar[str] = "interface"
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
    channel: ClassVar[str] = "fold"
    max_distance: float = 6.0
    target_value: float = -2.0

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.max_distance,)

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("HelixLoss requires distogram logits and bins")
        rows = output.binder_rows
        if rows.size < 4:
            raise ValueError("HelixLoss requires at least four binder rows")
        logp = contact_log_probability(
            output.distogram_logits[rows[:, None], rows[None, :]], self.max_distance, output.distogram_bins
        )
        diag3 = jnp.diagonal(logp, 3)
        contact = diag3.mean()
        val = jax.nn.elu(self.target_value - contact)
        per_pair = jax.nn.elu(self.target_value - diag3) * (rows.size / jnp.maximum(2.0 * diag3.size, 1.0))
        per_res = jnp.zeros(rows.size, dtype=val.dtype).at[:-3].add(per_pair).at[3:].add(per_pair)
        return val, {"helix": contact}, per_res

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        value, metrics, _ = self.per_residue_score(sequence, output, key=key)
        return value, metrics


class StrandLoss(_DistogramLoss):
    """Uses i-to-i+3 distance probabilities to penalize a chain whose expected extended fraction is below
    target_fraction.
    """

    channel: ClassVar[str] = "fold"
    min_distance: float = 8.0
    target_fraction: float = 0.4

    @property
    def distogram_cutoffs(self) -> tuple[float, ...]:
        return (self.min_distance,)

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        if output.distogram_logits is None or output.distogram_bins is None:
            raise ValueError("StrandLoss requires distogram logits and bins")
        rows = output.binder_rows
        if rows.size < 4:
            raise ValueError("StrandLoss requires at least four binder rows")
        near = contact_log_probability(
            output.distogram_logits[rows[:, None], rows[None, :]], self.min_distance, output.distogram_bins
        )
        ext = 1.0 - jnp.exp(jnp.diagonal(near, 3))
        fraction = ext.mean()
        val = jax.nn.elu(self.target_fraction - fraction)
        per_pair = jax.nn.elu(self.target_fraction - ext) * (rows.size / jnp.maximum(2.0 * ext.size, 1.0))
        per_res = jnp.zeros(rows.size, dtype=val.dtype).at[:-3].add(per_pair).at[3:].add(per_pair)
        return val, {"extended_fraction": fraction}, per_res

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        value, metrics, _ = self.per_residue_score(sequence, output, key=key)
        return value, metrics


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

    channel: ClassVar[str] = "fold"
    target_radius: float | None = None

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        rows = output.binder_rows
        rg = _radius_of_gyration(output, rows)
        return jax.nn.elu(rg - _radius_target(self.target_radius, rows.size)), {"radius_of_gyration": rg}


class MAERadiusOfGyration(_DistogramLoss):
    channel: ClassVar[str] = "fold"
    target_radius: float | None = None

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        rows = output.binder_rows
        distance = _expected_distance_power(output, rows, 1)
        mean_distance = jnp.tril(distance, k=-1).sum() / (rows.size * (rows.size - 1) / 2)
        return jax.nn.elu(mean_distance - _radius_target(self.target_radius, rows.size)), {
            "radius_of_gyration": mean_distance
        }


class ESMFoldGlobularity(_DistogramLoss):
    channel: ClassVar[str] = "fold"
    target_radius: float | None = None
    clamp_max: float = 27.0

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        rows = output.binder_rows
        rg = _radius_of_gyration(output, rows, clamp=self.clamp_max)
        return jax.nn.elu(rg - _radius_target(self.target_radius, rows.size)), {"esmfold_rg": rg}


class ActualRadiusOfGyration(OutputLoss):
    channel: ClassVar[str] = "fold"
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
    """Template Cα coordinates follow target_rows order. The rigid fit excludes masked and nonfinite rows.

    With a positive `tolerance`, `bayesian_optimize` treats the term as the constraint `rmsd <= tolerance`.
    """

    channel: ClassVar[str] = "fold"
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

    @property
    def is_guardrail(self) -> bool:
        return bool(self.tolerance > 0)  # at zero tolerance the RMSD itself is minimized; no design could satisfy it

    def _rmsd(self, output: StructureOutput) -> jax.Array:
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
        return jnp.sqrt(mean_square + 1e-8)

    def constraint_spec(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, jax.Array | float, dict[str, Any]]:
        rmsd = self._rmsd(output)
        return rmsd, self.tolerance, {self.label: rmsd}

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        rmsd = self._rmsd(output)
        return jax.nn.relu(rmsd - self.tolerance), {self.label: rmsd}


class DistogramCE(_DistogramLoss):
    channel: ClassVar[str] = "fold"
    target: jax.Array
    label: str = eqx.field(static=True, default="distogram_ce")
    lower: float = float("-inf")
    upper: float = float("inf")

    def per_residue_score(
        self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array
    ) -> tuple[jax.Array, dict[str, Any], jax.Array | None]:
        if output.distogram_logits is None:
            raise ValueError("DistogramCE requires distogram logits")
        rows = output.binder_rows
        target = jnp.asarray(self.target)
        target = jnp.expand_dims(target, tuple(range(3 - target.ndim)))
        logp = jax.nn.log_softmax(output.distogram_logits[rows[:, None], rows[None, :]], axis=-1)
        ce_mat = -jnp.where(jnp.eye(rows.size, dtype=bool), 0, (logp * target).sum(-1))
        ce = ce_mat.mean()
        val = jnp.clip(ce, self.lower, self.upper)
        per_res = jnp.where((ce >= self.lower) & (ce <= self.upper), ce_mat.mean(-1), val)
        return val, {self.label: ce, "pair_probability": (jnp.exp(logp) * target).sum(-1)}, per_res

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        value, metrics, _ = self.per_residue_score(sequence, output, key=key)
        return value, metrics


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

    channel: ClassVar[str] = "fold"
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
    channel: ClassVar[str] = "interface"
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
