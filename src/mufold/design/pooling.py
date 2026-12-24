from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .evaluation import StructureDesignLoss, matmul_precision_scope
from .losses import loss_weight
from .outputs import OutputCapabilities, OutputRequirements, validate_output
from .structure import (
    BinderTargetContact,
    DistogramCE,
    DistogramIPTMProxy,
    ESMFoldInterContact,
    HelixLoss,
    OutputCombination,
    OutputLoss,
    StructureOutput,
    WithinBinderContact,
    _CompositeOutputLoss,
    check_distogram_cutoffs,
    with_loss,
)

__all__ = [
    "GRID_EDGES",
    "PooledDistogramLoss",
    "bin_edges",
    "on_grid",
    "pool_distograms",
    "rebinning",
]

FAR = 1e4  # Angstroms: stands in for the open end of a last bin
# The common partition: below 2 A, 2-21.5 A in 0.25 A steps (within every model's 21.6875+ A reach, and every
# shared contact cutoff falls on an edge), above.
GRID_EDGES = np.concatenate([[0.0], np.arange(2.0, 21.5 + 1e-6, 0.25), [FAR]])
_TINY = 1e-30  # log floor for the empty disagreement bin (and any degenerate zero-share grid bin)
_SHORTFALL = 1e-6  # least mass left to the disagreement bin, so its log stays finite
DISTOGRAM = OutputRequirements(distogram=True)
# Terms that read a pooled distogram soundly: the mass below a cutoff (the field named here) within the grid, which
# the disagreement bin, past every such cutoff, never adds to; and DistogramCE, which reads bins by position.
_CUTOFF_TERMS = {
    BinderTargetContact: "contact_distance",
    WithinBinderContact: "max_contact_distance",
    ESMFoldInterContact: "contact_distance",
    HelixLoss: "max_distance",
    DistogramIPTMProxy: "contact_distance",
}


def _float_dtype(*arrays: Any) -> jnp.dtype:
    """Common floating dtype at least float32 (preserving float64 when x64 is enabled)."""
    return jnp.result_type(*(jnp.asarray(array) for array in arrays), jnp.float32)


def _concrete(value: Any) -> np.ndarray | None:
    """`value` as a numpy array, or None while it is traced."""
    try:
        return np.asarray(value)
    except jax.errors.TracerArrayConversionError:
        return None


def _check_grid(edges: Any, *, require_concrete: bool = False) -> np.ndarray | None:
    grid = _concrete(edges)
    if grid is None:
        if require_concrete:
            raise ValueError("construct a pooled loss with concrete grid edges before tracing")
        return None
    if (
        grid.ndim != 1
        or grid.dtype == bool
        or len(grid) < 3
        or not np.isfinite(grid).all()
        or not np.all(np.diff(grid) > 0)
    ):
        raise ValueError("grid edges must be at least three strictly increasing distances")
    if grid[0] != 0 or grid[-1] != FAR:
        raise ValueError(f"grid edges must run from 0 to FAR ({FAR:g}), so every member's mass lands on the grid")
    return grid


def _check_boundaries(boundaries: Any, edges: Any | None = None) -> None:
    bounds = _concrete(boundaries)
    if bounds is None:
        return
    if bounds.ndim != 1 or bounds.dtype == bool or not np.isfinite(bounds).all():
        raise ValueError("distogram boundaries must be a finite 1-D array")
    if bounds.size and (float(bounds[0]) <= 0 or float(bounds[-1]) >= FAR or not np.all(np.diff(bounds) > 0)):
        raise ValueError(f"distogram boundaries must be strictly increasing in (0, {FAR:g})")
    if edges is not None:
        grid = _concrete(edges)
        if grid is not None and (not bounds.size or float(bounds[-1]) < float(grid[-2])):
            last = 0.0 if not bounds.size else float(bounds[-1])
            raise ValueError(
                f"distogram boundaries end at {last:g} A, short of the grid's last finite edge ({float(grid[-2]):g} A)"
            )


def _check_cutoff(cutoff: Any, label: str) -> float | None:
    value = _concrete(cutoff)
    if value is None:
        return None
    if value.shape != () or value.dtype == bool or not np.isfinite(value) or float(value) <= 0:
        raise ValueError(f"{label} must be a positive finite distance")
    return float(value)


def _check_scalar(value: Any) -> None:
    if getattr(value, "ndim", 0) != 0:
        raise ValueError("an OutputLoss must return a scalar per design and structure")


def _merge_aux(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    if collision := sorted(base.keys() & updates.keys()):
        raise ValueError(f"pooled term metrics clash with reserved pool metric names: {', '.join(collision)}")
    return base | updates


def bin_edges(boundaries: jax.Array | np.ndarray) -> tuple[jax.Array, jax.Array]:
    _check_boundaries(boundaries)
    dtype = _float_dtype(boundaries)
    bounds = jnp.asarray(boundaries, dtype)
    zero, far = jnp.zeros(1, dtype), jnp.full(1, FAR, dtype)
    return jnp.concatenate([zero, bounds]), jnp.concatenate([bounds, far])


def rebinning(boundaries: jax.Array | np.ndarray, edges: jax.Array | np.ndarray) -> jax.Array:
    """`[K, G]`: the share of each of the K bins split by `boundaries` that falls in each of the G intervals between
    `edges`.
    """
    _check_grid(edges)
    _check_boundaries(boundaries, edges)
    dtype = _float_dtype(boundaries, edges)
    bounds = jnp.asarray(boundaries, dtype)
    grid = jnp.asarray(edges, dtype)
    lower = jnp.concatenate([jnp.zeros(1, dtype), bounds])[:-1]
    upper = bounds
    finite = jnp.clip(jnp.minimum(upper[:, None], grid[None, 1:-1]) - jnp.maximum(lower[:, None], grid[None, :-2]), 0.0)
    beyond = jnp.clip(upper - jnp.maximum(lower, grid[-2]), 0.0)[:, None]
    finite_rows = jnp.concatenate([finite, beyond], axis=-1) / (upper - lower)[:, None]
    open_row = jax.nn.one_hot(grid.shape[0] - 2, grid.shape[0] - 1, dtype=dtype)[None, :]
    return jnp.concatenate([finite_rows, open_row], axis=0)


def _representatives(edges: jax.Array) -> jax.Array:
    """Each grid interval's distance: its middle, and the open one past the grid 1 A beyond the last finite edge."""
    return jnp.concatenate([(edges[:-2] + edges[1:-1]) / 2, edges[-2:-1] + 1.0])


def _pooled_bins(edges: jax.Array) -> jax.Array:
    """The grid's distances and the disagreement bin's, 2 A past the last finite edge: past the open bin."""
    return jnp.concatenate([_representatives(edges), edges[-2:-1] + 2.0])


def _leaves(
    loss: OutputLoss, path: tuple[int, ...] = (), weight: Any = 1.0
) -> Iterator[tuple[tuple[int, ...], OutputLoss, Any]]:
    if isinstance(loss, OutputCombination):
        for index, (term, term_weight) in enumerate(zip(loss.terms, loss.weights, strict=True)):
            yield from _leaves(term, (*path, index), weight * term_weight)
    else:
        yield path, loss, weight


class _RoutedLoss(_CompositeOutputLoss):
    terms: tuple[OutputLoss, ...]
    weights: tuple[jax.Array, ...]
    paths: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    @property
    def _child_terms(self) -> tuple[OutputLoss, ...]:
        return self.terms

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        total, aux = 0.0, {}
        for term, weight, path in zip(self.terms, self.weights, self.paths, strict=True):
            term_key = key
            # OutputCombination folds in 1 once per preceding sibling, including at each nested level.
            for _ in range(sum(path)):
                term_key = jax.random.fold_in(term_key, 1)
            value, metrics = term(sequence, output, key=term_key)
            _check_scalar(value)
            total = total + weight * value
            parent = aux
            for index in path[:-1]:
                parent = parent.setdefault(str(index), {})
            parent[str(path[-1])] = with_loss(metrics, value)
        return total, aux


class _MemberLoss(_CompositeOutputLoss):
    routed: OutputLoss
    explicit: OutputLoss

    @property
    def _child_terms(self) -> tuple[OutputLoss, ...]:
        return (self.routed, self.explicit)

    def __call__(self, sequence: jax.Array, output: StructureOutput, *, key: jax.Array) -> tuple:
        total, aux = 0.0, {}
        # Routed terms retain their original key positions. Appending an ordinary combination could put an
        # explicit term on one of those same keys, so give the two objectives independent roots first.
        for terms, stream in zip((self.routed, self.explicit), jax.random.split(key), strict=True):
            # A combination's first term reads the key it is given, so each group reads its stream as before.
            value, metrics = terms(sequence, output, key=stream)
            _check_scalar(value)
            total = total + value
            if isinstance(terms, OutputCombination):
                parts = list(metrics.values())
            else:
                # Grouped terms already record each leaf's loss; a single leaf term records its own here.
                parts = [metrics if isinstance(terms, _CompositeOutputLoss) else with_loss(metrics, value)]
            aux.update((str(index), metric) for index, metric in enumerate(parts, start=len(aux)))
        return total, aux


def _is_grouped(loss: OutputLoss) -> bool:
    return isinstance(loss, _CompositeOutputLoss)


def _selected(loss: OutputLoss, paths: tuple[tuple[int, ...], ...]) -> OutputLoss | None:
    if not paths:
        return None
    if len(paths) == sum(1 for _ in _leaves(loss)):
        return loss
    terms, weights = [], []
    for path in paths:
        term, weight = loss, loss_weight(1.0)
        for index in path:
            assert isinstance(term, OutputCombination)
            weight = weight * term.weights[index]
            term = term.terms[index]
        terms.append(term)
        weights.append(weight)
    return _RoutedLoss(tuple(terms), tuple(weights), paths)


def _routing_paths(loss: OutputLoss, grid: np.ndarray) -> tuple[dict[str, tuple[tuple[int, ...], ...]], int | None]:
    routes: dict[str, list[tuple[int, ...]]] = {"pooled": [], "sequence": [], "member": []}
    binder_length = None
    representatives = (grid[:-2] + grid[1:-1]) / 2
    for path, term, weight in _leaves(loss):
        required = term.requirements
        if required == OutputRequirements():
            route = "sequence"
        elif required | DISTOGRAM != DISTOGRAM:
            route = "member"
        elif isinstance(term, DistogramCE):
            shape = np.shape(term.target)
            if len(shape) > 3 or (shape and shape[-1] not in (1, len(grid))):
                raise ValueError(f"DistogramCE target must broadcast to the pool's {len(grid)} bins, got {shape}")
            # The residue axes must broadcast to [L,L]. Record their common non-unit dimension, if any, so
            # incompatible targets fail before factories run and the first member can be checked immediately.
            lengths = set(shape[:-1]) - {1}
            if binder_length is not None:
                lengths.add(binder_length)
            if len(lengths) > 1 or any(length < 1 for length in lengths):
                raise ValueError("DistogramCE targets must broadcast to the pooled binder distogram")
            if lengths:
                binder_length = lengths.pop()
            target = _concrete(term.target)
            if target is not None:
                if not np.isfinite(target).all():
                    raise ValueError("DistogramCE target must be finite")
                disagreement_mass = target if not shape or shape[-1] == 1 else target[..., -1]
                if np.any(disagreement_mass != 0):
                    raise ValueError("DistogramCE target must put zero mass on the disagreement bin")
            route = "pooled"
        else:
            # Unknown distogram terms use native outputs; requirements alone do not describe bin interpretation.
            field = next((name for kind, name in _CUTOFF_TERMS.items() if isinstance(term, kind)), None)
            route = "member"
            if field is not None:
                cutoff = _check_cutoff(getattr(term, field), f"{type(term).__name__}'s {field}")
                if cutoff is None:
                    raise ValueError("construct a pooled loss with concrete cutoffs before tracing")
                effective = _concrete(weight)
                if effective is None:
                    raise ValueError("construct a pooled loss with concrete weights before tracing")
                if effective.shape != () or effective.dtype == bool or not np.isfinite(effective):
                    raise ValueError("pooling term weights must be finite scalars")
                min_bins = 2 if isinstance(term, DistogramIPTMProxy) else 1
                if (
                    float(effective) >= 0
                    and cutoff <= float(grid[-2])
                    and int(np.sum(representatives < cutoff)) >= min_bins
                ):
                    route = "pooled"
        routes[route].append(path)
    return {name: tuple(paths) for name, paths in routes.items()}, binder_length


def _member_requirements(terms: OutputLoss | None) -> OutputRequirements:
    return DISTOGRAM if terms is None else DISTOGRAM | terms.requirements


def _member_boundaries(member: StructureDesignLoss) -> Any:
    boundaries = getattr(member, "distogram_boundaries", None)
    if boundaries is not None:
        return boundaries
    return getattr(getattr(member, "source", None), "distogram_boundaries", None)


def _check_member_boundaries(member: StructureDesignLoss, edges: jax.Array, member_terms: OutputLoss | None) -> None:
    boundaries = _member_boundaries(member)
    if boundaries is None:
        return
    _check_boundaries(boundaries, edges)
    if member_terms is not None:
        check_distogram_cutoffs(member_terms.distogram_cutoffs, boundaries, label="member's last finite boundary")


def _check_weights(weights: Sequence[float], members: int) -> tuple[float, ...]:
    weights = tuple(map(float, weights))
    if len(weights) != members:
        raise ValueError("one weight per member")
    if not weights or not np.isfinite(weights).all() or min(weights) <= 0 or abs(sum(weights) - 1) > 1e-6:
        raise ValueError("pooling weights must be positive and sum to one")
    return weights


def _laid_out(first: StructureOutput, logits: jax.Array, bins: jax.Array) -> StructureOutput:
    rows = jnp.concatenate([first.binder_rows, first.target_rows])
    binder = len(first.binder_rows)
    return StructureOutput(
        distogram_logits=logits,
        distogram_bins=bins,
        full_sequence=first.full_sequence[rows],
        residue_idx=first.residue_idx[rows],
        asym_id=first.asym_id[rows],
        token_mask=jnp.ones(len(rows), bool),
        binder_rows=jnp.arange(binder),
        target_rows=binder + jnp.arange(len(first.target_rows)),
    )


def _log_rebin(logp: jax.Array, shares: jax.Array) -> jax.Array:
    """``[n, n, G]``: exact ``log(exp(logp) @ shares)`` in log space without an ``[n, n, K, G]`` intermediate."""
    positive = shares > 0
    log_shares = jnp.where(positive, jnp.log(jnp.where(positive, shares, 1.0)), 0.0)
    floor = jnp.log(jnp.asarray(_TINY, logp.dtype))

    @jax.checkpoint
    def one_bin(_: None, col: tuple[jax.Array, jax.Array]) -> tuple[None, jax.Array]:
        mask, log_share = col
        has_mass = mask.any()
        safe_mask = jnp.where(has_mass, mask, True)
        terms = jnp.where(mask, logp + log_share, 0.0)
        log_val = jax.nn.logsumexp(terms, axis=-1, where=safe_mask)
        return None, jnp.where(has_mass, log_val, floor)

    _, columns = jax.lax.scan(one_bin, None, (positive.T, log_shares.T))
    return jnp.moveaxis(columns, 0, -1)


def _log_rebinned(output: StructureOutput, edges: jax.Array) -> jax.Array:
    """``[n, n, G]`` log probabilities of the binder and target rows' distogram on the grid."""
    if output.distogram_logits is None or output.distogram_boundaries is None:
        raise ValueError("every pooled member needs distogram logits and the boundaries its bins were trained on")
    validate_output(output, DISTOGRAM)
    rows = jnp.concatenate([output.binder_rows, output.target_rows])
    logits = output.distogram_logits[rows[:, None], rows[None, :]]
    dtype = _float_dtype(logits)
    logp = jax.nn.log_softmax(logits.astype(dtype), axis=-1)
    shares = rebinning(output.distogram_boundaries, edges).astype(dtype)
    return _log_rebin(logp, shares)


def _with_empty_disagreement(log: jax.Array) -> jax.Array:
    return jnp.concatenate([log, jnp.full((*log.shape[:-1], 1), jnp.log(jnp.asarray(_TINY, log.dtype)), log.dtype)], -1)


def _pool(logs: Sequence[jax.Array], weights: Sequence[float]) -> tuple[jax.Array, jax.Array]:
    pooled = sum(weight * log for log, weight in zip(logs, weights, strict=True))
    log_mass = jnp.minimum(jax.nn.logsumexp(pooled, axis=-1), -_SHORTFALL)
    shortfall = jnp.log(-jnp.expm1(log_mass))
    return jnp.concatenate([pooled, shortfall[..., None]], axis=-1), -log_mass


def _check_members(outputs: Sequence[StructureOutput]) -> None:
    if not outputs:
        raise ValueError("pooling needs at least one member")
    if len({(len(o.binder_rows), len(o.target_rows)) for o in outputs}) != 1:
        raise ValueError("pooled members must have the same binder and target lengths")


def on_grid(output: StructureOutput, edges: jax.Array | np.ndarray = GRID_EDGES) -> StructureOutput:
    """One member's distogram moved onto the grid, laid out as `pool_distograms` lays out the pool: the same bins, its
    disagreement bin empty, so a term reads the same number of bins on either.
    """
    _check_grid(edges)
    grid = jnp.asarray(edges, _float_dtype(edges))
    return _laid_out(output, _with_empty_disagreement(_log_rebinned(output, grid)), _pooled_bins(grid))


def pool_distograms(
    outputs: Sequence[StructureOutput], weights: Sequence[float], edges: jax.Array | np.ndarray = GRID_EDGES
) -> tuple[StructureOutput, jax.Array]:
    """The pooled token order is binder rows followed by target rows. Pairwise disagreement is zero for identical
    distributions.
    """
    _check_members(outputs)
    weights = _check_weights(weights, len(outputs))
    _check_grid(edges)
    grid = jnp.asarray(edges, _float_dtype(edges))
    logits, disagreement = _pool([_log_rebinned(output, grid) for output in outputs], weights)
    return _laid_out(outputs[0], logits, _pooled_bins(grid)), disagreement


def _weighted(trees: Sequence, weights: Sequence[float]):  # noqa: ANN202 - any pytree of metrics
    return jax.tree.map(lambda *leaves: sum(w * leaf for w, leaf in zip(weights, leaves, strict=True)), *trees)


def _has_sample_axis(member: StructureDesignLoss, required: OutputRequirements) -> bool:
    return required.structure and not (member.num_samples == 1 and member.evaluation.sample_aux == "multiple")


def _per_design(aux: Any, *, sampled: bool) -> Any:
    if sampled:
        return jax.tree.map(lambda leaf: leaf.mean(0), aux["samples"])
    return aux


class PooledDistogramLoss(StructureDesignLoss):
    """All members must describe the same binder and target residues in the same order. Their distograms are mapped to a
    common distance grid before scoring.
    """

    members: tuple[StructureDesignLoss, ...]
    output_loss: OutputLoss
    member_loss: OutputLoss | None
    edges: jax.Array
    names: tuple[str, ...] = eqx.field(static=True)
    weights: tuple[float, ...] = eqx.field(static=True)
    mode: Literal["distribution", "loss"] = eqx.field(static=True)
    _pooled_paths: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    _sequence_paths: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    _member_paths: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    def __init__(
        self,
        members: Sequence[StructureDesignLoss | Callable[[OutputLoss], StructureDesignLoss]],
        *,
        names: Sequence[str],
        output_loss: OutputLoss,
        member_loss: OutputLoss | None = None,
        weights: Sequence[float] | None = None,
        mode: Literal["distribution", "loss"] = "distribution",
        edges: jax.Array | np.ndarray = GRID_EDGES,
    ) -> None:
        if len(members) < 2 or len(names) != len(members) or len(set(names)) != len(names):
            raise ValueError("pooling needs two or more members, each with its own name")
        weights = _check_weights(tuple(1 / len(members) for _ in members) if weights is None else weights, len(members))
        if mode not in ("distribution", "loss"):
            raise ValueError(f"unknown pooling mode {mode!r}")
        grid = _check_grid(edges, require_concrete=True)
        assert grid is not None
        routes, binder_length = _routing_paths(output_loss, grid)
        self.output_loss, self.member_loss, self.edges = (
            output_loss,
            member_loss,
            jnp.asarray(edges, _float_dtype(edges)),
        )
        self._pooled_paths, self._sequence_paths, self._member_paths = (
            routes["pooled"],
            routes["sequence"],
            routes["member"],
        )
        objective = self.member_terms
        needed = _member_requirements(objective)
        factory_objective = OutputCombination((), ()) if objective is None else objective
        built = []
        for name, item in zip(names, members, strict=True):
            member = item if isinstance(item, StructureDesignLoss) else item(factory_objective)
            if isinstance(member, PooledDistogramLoss):
                raise ValueError(f"member {name!r} is already a PooledDistogramLoss; nested pooling is unsupported")
            if not isinstance(member, StructureDesignLoss):
                raise ValueError(f"member {name!r} must be a StructureDesignLoss")
            if binder_length is not None and member.design_length != binder_length:
                raise ValueError("DistogramCE target must broadcast to the pooled binder distogram")
            if built and member.design_length != built[0].design_length:
                raise ValueError("pooled members must design the same binder length")
            try:
                member.validate_requirements(needed)
                if member._needs_coordinates(DISTOGRAM):
                    raise ValueError("its distogram needs sampled coordinates, which pooling does not supply")
                _check_member_boundaries(member, self.edges, objective)
            except ValueError as error:
                raise ValueError(f"member {name!r}: {error}") from error
            built.append(member)
        self.members, self.names, self.weights, self.mode = tuple(built), tuple(names), weights, mode
        self.evaluation, self.gradients = built[0].evaluation, built[0].gradients

    @classmethod
    def from_factories(
        cls,
        factories: Sequence[Callable[[OutputLoss], StructureDesignLoss]],
        *,
        names: Sequence[str],
        output_loss: OutputLoss,
        member_loss: OutputLoss | None = None,
        weights: Sequence[float] | None = None,
        mode: Literal["distribution", "loss"] = "distribution",
        edges: jax.Array | np.ndarray = GRID_EDGES,
    ) -> Self:
        """Build members with only the terms they score."""
        return cls(
            factories,
            names=names,
            output_loss=output_loss,
            member_loss=member_loss,
            weights=weights,
            mode=mode,
            edges=edges,
        )

    @property
    def terms(self) -> OutputLoss:
        return self.output_loss

    @property
    def pooled_loss(self) -> OutputLoss | None:
        return _selected(self.output_loss, self._pooled_paths)

    @property
    def sequence_loss(self) -> OutputLoss | None:
        return _selected(self.output_loss, self._sequence_paths)

    @property
    def member_terms(self) -> OutputLoss | None:
        native = _selected(self.output_loss, self._member_paths)
        if native is None:
            return self.member_loss
        return native if self.member_loss is None else _MemberLoss(native, self.member_loss)

    @property
    def routing(self) -> dict[str, OutputLoss | None]:
        """Resolved objectives with their weights; None denotes an empty group."""
        return {"pooled": self.pooled_loss, "sequence": self.sequence_loss, "member": self.member_terms}

    def validate_requirements(self, required: OutputRequirements | None = None) -> None:
        _check_grid(self.edges)
        objective = self.member_terms
        needed = _member_requirements(objective) if required is None else DISTOGRAM | required
        for name, member in zip(self.names, self.members, strict=True):
            try:
                member.validate_requirements(needed)
                if required is None:
                    _check_member_boundaries(member, self.edges, objective)
            except ValueError as error:
                raise ValueError(f"member {name!r}: {error}") from error

    @property
    def design_length(self) -> int:
        return self.members[0].design_length

    @property
    def capabilities(self) -> OutputCapabilities:
        return OutputCapabilities(DISTOGRAM)

    def evaluate_one(self, sequence: jax.Array, *, key: jax.Array, coordinates: jax.Array | None = None) -> tuple:
        if coordinates is not None:
            raise ValueError("a pooled loss takes no supplied coordinates")
        if sequence.shape != (self.design_length, 20):
            raise ValueError("expected [L_design,20]")
        self.validate_requirements()
        with matmul_precision_scope(self.evaluation):
            return self._evaluate_pool(sequence, key)

    def _member_distogram(self, member: StructureDesignLoss, state: object) -> StructureOutput:
        with jax.named_scope("design_output"):
            output = member.output(state, None, requirements=DISTOGRAM)
        validate_output(output, DISTOGRAM)
        return output

    def _evaluate_pool(
        self,
        sequence: jax.Array,
        key: jax.Array,
        *,
        telemetry_wrap: Callable[[OutputLoss, OutputRequirements], OutputLoss] | None = None,
    ) -> tuple:
        states, outputs, logs, keys = [], [], [], []
        for index, member in enumerate(self.members):
            feature_key, sample_key, loss_key = member.evaluation.keys(jax.random.fold_in(key, index))
            with matmul_precision_scope(member.evaluation):
                with jax.named_scope("design_trunk"):
                    states.append(member.trunk(sequence, key=feature_key))
                outputs.append(self._member_distogram(member, states[-1]))
                logs.append(_log_rebinned(outputs[-1], self.edges))
            keys.append((sample_key, loss_key))
        _check_members(outputs)
        logits, disagreement = _pool(logs, self.weights)
        pooled_key = jax.random.fold_in(key, len(self.members))
        bins = _pooled_bins(self.edges)
        pooled = _laid_out(outputs[0], logits, bins)
        pooled_loss, sequence_loss, member_terms = self.pooled_loss, self.sequence_loss, self.member_terms
        value, aux = jnp.zeros((), sequence.dtype), {}
        members: dict[str, dict[str, Any]] = {name: {} for name in self.names}
        telem_acc: dict[str, jax.Array] | None = None
        has_plddt = False
        if telemetry_wrap is not None:
            empty_wrap = telemetry_wrap(OutputCombination((), ()), OutputRequirements())
            telem_acc = dict(empty_wrap(sequence, pooled, key=pooled_key)[1]["telemetry"])

        def _add_telem(part: dict[str, jax.Array], weight: float = 1.0, *, take_plddt: bool = False) -> None:
            nonlocal telem_acc, has_plddt
            assert telem_acc is not None
            for k in (
                "per_residue",
                "fold_per_residue",
                "interface_per_residue",
                "fold_total",
                "interface_total",
                "scalar_total",
            ):
                if k in part:
                    telem_acc[k] = telem_acc[k] + weight * part[k]
            if take_plddt and "plddt" in part:
                telem_acc["plddt"] = (
                    weight * part["plddt"] if not has_plddt else telem_acc["plddt"] + weight * part["plddt"]
                )
                has_plddt = True
            if "mpnn_target" in part and "mpnn_log_probs" in part and "mpnn_weight" in part:
                eff_w = weight * part["mpnn_weight"]
                if "mpnn_target" not in telem_acc:
                    telem_acc["mpnn_target"] = part["mpnn_target"]
                    telem_acc["mpnn_log_probs"] = part["mpnn_log_probs"]
                    telem_acc["mpnn_weight"] = eff_w
                else:
                    old_w = telem_acc["mpnn_weight"]
                    new_w = old_w + eff_w
                    safe_w = jnp.where(new_w > 0.0, new_w, 1.0)
                    telem_acc["mpnn_target"] = jnp.where(
                        new_w > 0.0, (old_w * telem_acc["mpnn_target"] + eff_w * part["mpnn_target"]) / safe_w, 0.0
                    )
                    telem_acc["mpnn_log_probs"] = jnp.where(
                        new_w > 0.0,
                        (old_w * telem_acc["mpnn_log_probs"] + eff_w * part["mpnn_log_probs"]) / safe_w,
                        0.0,
                    )
                    telem_acc["mpnn_weight"] = new_w

        if pooled_loss is not None:
            grouped = _is_grouped(pooled_loss)
            w_pooled = pooled_loss if telemetry_wrap is None else telemetry_wrap(pooled_loss, OutputRequirements())

            def score_grid(target_output: StructureOutput) -> tuple:
                term_value, raw = w_pooled(sequence, target_output, key=pooled_key)
                _check_scalar(term_value)
                if telemetry_wrap is not None:
                    term_metrics, term_telem = raw["aux"], raw["telemetry"]
                else:
                    term_metrics, term_telem = raw, None
                return term_value, (term_metrics if grouped else with_loss(term_metrics, term_value)), term_telem

            scored_full = [
                score_grid(_laid_out(output, _with_empty_disagreement(log), bins))
                for output, log in zip(outputs, logs, strict=True)
            ]
            scored = [(v, m) for v, m, _ in scored_full]
            if self.mode == "distribution":
                value, aux, pooled_telem = score_grid(pooled)
                if telemetry_wrap is not None and pooled_telem is not None:
                    _add_telem(pooled_telem, 1.0)
            else:
                value, aux = _weighted(scored, self.weights)
                if telemetry_wrap is not None:
                    for w_m, (_, _, t_m) in zip(self.weights, scored_full, strict=True):
                        if t_m is not None:
                            _add_telem(t_m, w_m)
            for name, (_, metrics) in zip(self.names, scored, strict=True):
                members[name]["distogram"] = metrics
        if sequence_loss is not None:
            w_seq = sequence_loss if telemetry_wrap is None else telemetry_wrap(sequence_loss, OutputRequirements())
            sequence_value, raw_seq = w_seq(sequence, pooled, key=pooled_key)
            _check_scalar(sequence_value)
            if telemetry_wrap is not None:
                sequence_aux = raw_seq["aux"]
                _add_telem(raw_seq["telemetry"], 1.0)
            else:
                sequence_aux = raw_seq
            if not _is_grouped(sequence_loss):
                sequence_aux = with_loss(sequence_aux, sequence_value)
            value = value + sequence_value
            aux = _merge_aux(aux, {"sequence": sequence_aux})
        if member_terms is not None:
            structure = []
            member_telems: list[tuple[float, dict[str, jax.Array], bool]] = []
            for w_m, member, state, (sample_key, loss_key) in zip(
                self.weights, self.members, states, keys, strict=True
            ):
                if telemetry_wrap is not None:
                    want_plddt = member_terms.requirements.structure and member.capabilities.outputs.plddt_token
                    w_mem = telemetry_wrap(member_terms, OutputRequirements(plddt_token=want_plddt))
                    req_m = w_mem.requirements
                else:
                    w_mem, req_m, want_plddt = member_terms, member_terms.requirements, False
                with matmul_precision_scope(member.evaluation):
                    m_val, m_raw = member._score(sequence, state, req_m, sample_key, loss_key, None, w_mem)
                if telemetry_wrap is not None:
                    if isinstance(m_raw, dict) and "samples" in m_raw and "telemetry" not in m_raw:
                        m_aux = {"samples": m_raw["samples"]["aux"]}
                        m_telem = jax.tree.map(lambda a: jnp.mean(a, axis=0), m_raw["samples"]["telemetry"])
                    else:
                        m_aux, m_telem = m_raw["aux"], m_raw["telemetry"]
                    structure.append((m_val, m_aux))
                    member_telems.append((w_m, m_telem, want_plddt))
                else:
                    structure.append((m_val, m_raw))
            value = value + sum(w * v for w, (v, _) in zip(self.weights, structure, strict=True))
            grouped = _is_grouped(member_terms)
            designs = []
            for member, (member_value, member_aux) in zip(self.members, structure, strict=True):
                design = _per_design(member_aux, sampled=_has_sample_axis(member, member_terms.requirements))
                designs.append(design if grouped else with_loss(design, member_value))
            aux = _merge_aux(aux, {"structure": _weighted(designs, self.weights)})
            for name, design in zip(self.names, designs, strict=True):
                members[name]["structure"] = design
            for w_m, m_telem, want_plddt in member_telems:
                _add_telem(m_telem, w_m, take_plddt=want_plddt)
        final_aux = _merge_aux(aux, {"pool": {"members": members, **self._disagreement(disagreement)}})
        if telemetry_wrap is not None:
            assert telem_acc is not None
            return value, {"aux": final_aux, "telemetry": telem_acc}
        return value, final_aux

    def _disagreement(self, disagreement: jax.Array) -> dict[str, jax.Array]:
        binder = self.design_length
        means = {}
        if disagreement.shape[0] > binder:
            means["disagreement_binder_target"] = disagreement[:binder, binder:].mean()
        if binder > 1:
            distinct = ~jnp.eye(binder, dtype=bool)
            means["disagreement_binder"] = jnp.where(distinct, disagreement[:binder, :binder], 0).sum() / distinct.sum()
        return means
