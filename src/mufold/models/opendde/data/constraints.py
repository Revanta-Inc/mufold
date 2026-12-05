from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from biotite.structure import AtomArray

MAX_DISTANCE_ANGSTROM = 32.0
N_DISTANCE_CONSTRAINT_CHANNELS = 5

__all__ = [
    "MAX_DISTANCE_ANGSTROM",
    "N_DISTANCE_CONSTRAINT_CHANNELS",
    "ConstraintInputError",
    "DistanceConstraint",
    "DistanceConstraintLike",
    "PairDistanceConstraint",
    "SiteDistanceConstraint",
    "TokenSelector",
    "build_distance_constraint_tensor",
    "resolve_distance_constraint",
    "validate_distance_constraint_tensor",
]


class ConstraintInputError(ValueError):
    pass


def _strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ConstraintInputError(f"{name} must be an integer")
    return int(value)


def _strict_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ConstraintInputError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ConstraintInputError(f"{name} must be a finite number")
    return number


def _validated_bound(value: Any, *, name: str, allow_zero: bool) -> float:
    number = _strict_number(value, name)
    lower_invalid = number < 0.0 if allow_zero else number <= 0.0
    if lower_invalid or number > MAX_DISTANCE_ANGSTROM:
        interval = "[0" if allow_zero else "(0"
        raise ConstraintInputError(f"{name} must lie within {interval}, {MAX_DISTANCE_ANGSTROM}] Å")
    return number


def _validated_token_indices(indices: Sequence[int], *, n_token: int, name: str) -> list[int]:
    if not indices:
        raise ConstraintInputError(f"{name} must select at least one token")
    normalized = []
    for index in indices:
        idx = _strict_int(index, f"{name} token indices")
        if idx < 0 or idx >= n_token:
            raise ConstraintInputError(f"{name} token index {idx} is outside [0, {n_token})")
        normalized.append(idx)
    return sorted(set(normalized))


def _coerce_selectors(
    value: TokenSelector | Sequence[TokenSelector],
    label: str,
) -> tuple[TokenSelector, ...]:
    if isinstance(value, TokenSelector):
        return (value,)
    selectors = tuple(value)
    if not selectors:
        raise ConstraintInputError(f"{label} must select at least one TokenSelector")
    for sel in selectors:
        if not isinstance(sel, TokenSelector):
            raise ConstraintInputError(f"{label} entries must be TokenSelector instances")
    return selectors


@dataclass(frozen=True, slots=True)
class TokenSelector:
    """Select residue or ligand tokens by chain ID or 1-based entity/copy index."""

    chain: str | None = None
    entity: int | None = None
    copy: int | None = None
    positions: Sequence[int] | None = None

    def __post_init__(self) -> None:
        if self.chain is None and self.entity is None:
            raise ConstraintInputError("TokenSelector requires either 'chain' or 'entity'")
        if self.chain is not None and (self.entity is not None or self.copy is not None):
            raise ConstraintInputError("TokenSelector cannot combine 'chain' with 'entity' or 'copy'")
        if self.entity is not None:
            entity = _strict_int(self.entity, "TokenSelector.entity")
            if entity < 1:
                raise ConstraintInputError("TokenSelector.entity must be >= 1")
            object.__setattr__(self, "entity", entity)
        if self.copy is not None:
            copy = _strict_int(self.copy, "TokenSelector.copy")
            if copy < 1:
                raise ConstraintInputError("TokenSelector.copy must be >= 1")
            object.__setattr__(self, "copy", copy)
        if self.positions is not None:
            positions = tuple(_strict_int(p, "TokenSelector.positions") for p in self.positions)
            if not positions:
                raise ConstraintInputError("TokenSelector.positions cannot be empty")
            object.__setattr__(self, "positions", positions)

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any], *, label: str = "selector") -> TokenSelector:
        if not isinstance(spec, Mapping):
            raise ConstraintInputError(f"{label} must be a mapping")
        allowed = {"chain", "entity", "copy", "positions"}
        extra = set(spec) - allowed
        if extra:
            raise ConstraintInputError(f"{label} has unknown keys: {sorted(extra)}")
        return cls(
            chain=spec.get("chain"),
            entity=spec.get("entity"),
            copy=spec.get("copy"),
            positions=spec.get("positions"),
        )


@dataclass(frozen=True, slots=True)
class PairDistanceConstraint:
    left: tuple[TokenSelector, ...]
    right: tuple[TokenSelector, ...]
    max_distance: float
    min_distance: float = 0.0

    def __init__(
        self,
        left: TokenSelector | Sequence[TokenSelector],
        right: TokenSelector | Sequence[TokenSelector],
        max_distance: float,
        min_distance: float = 0.0,
    ) -> None:
        object.__setattr__(self, "left", _coerce_selectors(left, "PairDistanceConstraint.left"))
        object.__setattr__(self, "right", _coerce_selectors(right, "PairDistanceConstraint.right"))
        lo = _validated_bound(min_distance, name="min_distance", allow_zero=True)
        hi = _validated_bound(max_distance, name="max_distance", allow_zero=False)
        if lo > hi:
            raise ConstraintInputError("min_distance must be <= max_distance")
        object.__setattr__(self, "min_distance", lo)
        object.__setattr__(self, "max_distance", hi)


@dataclass(frozen=True, slots=True)
class SiteDistanceConstraint:
    """Ask that each token in ``site`` lies within ``max_distance`` Å of its nearest token in ``source``."""

    source: tuple[TokenSelector, ...]
    site: tuple[TokenSelector, ...]
    max_distance: float

    def __init__(
        self,
        source: TokenSelector | Sequence[TokenSelector],
        site: TokenSelector | Sequence[TokenSelector],
        max_distance: float,
    ) -> None:
        object.__setattr__(self, "source", _coerce_selectors(source, "SiteDistanceConstraint.source"))
        object.__setattr__(self, "site", _coerce_selectors(site, "SiteDistanceConstraint.site"))
        object.__setattr__(self, "max_distance", _validated_bound(max_distance, name="max_distance", allow_zero=False))


@dataclass(frozen=True, slots=True)
class DistanceConstraint:
    pair: tuple[PairDistanceConstraint, ...] = ()
    site: tuple[SiteDistanceConstraint, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "pair", tuple(self.pair))
        object.__setattr__(self, "site", tuple(self.site))

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> DistanceConstraint:
        if not isinstance(spec, Mapping) or not spec or set(spec) - {"pair", "site"}:
            raise ConstraintInputError("distance_constraint must be an object with the keys pair and/or site.")
        pairs: list[PairDistanceConstraint] = []
        for idx, entry in enumerate(spec.get("pair", [])):
            label = f"distance_constraint.pair[{idx}]"
            if not isinstance(entry, Mapping):
                raise ConstraintInputError(f"{label} must be an object")
            left = entry.get("left")
            right = entry.get("right")
            if not isinstance(left, list) or not left:
                raise ConstraintInputError(f"{label}.left must be a non-empty list of selectors.")
            if not isinstance(right, list) or not right:
                raise ConstraintInputError(f"{label}.right must be a non-empty list of selectors.")
            pairs.append(
                PairDistanceConstraint(
                    left=[TokenSelector.from_dict(s, label=f"{label}.left") for s in left],
                    right=[TokenSelector.from_dict(s, label=f"{label}.right") for s in right],
                    min_distance=entry.get("min_distance", 0.0),
                    max_distance=entry.get("max_distance"),
                )
            )
        sites: list[SiteDistanceConstraint] = []
        for idx, entry in enumerate(spec.get("site", [])):
            label = f"distance_constraint.site[{idx}]"
            if not isinstance(entry, Mapping):
                raise ConstraintInputError(f"{label} must be an object")
            source = entry.get("source")
            site = entry.get("site")
            if not isinstance(source, list) or not source:
                raise ConstraintInputError(f"{label}.source must be a non-empty list of selectors.")
            if not isinstance(site, list) or not site:
                raise ConstraintInputError(f"{label}.site must be a non-empty list of selectors.")
            sites.append(
                SiteDistanceConstraint(
                    source=[TokenSelector.from_dict(s, label=f"{label}.source") for s in source],
                    site=[TokenSelector.from_dict(s, label=f"{label}.site") for s in site],
                    max_distance=entry.get("max_distance"),
                )
            )
        return cls(pair=tuple(pairs), site=tuple(sites))


type DistanceConstraintLike = (
    DistanceConstraint | Sequence[PairDistanceConstraint | SiteDistanceConstraint] | Mapping[str, Any] | np.ndarray
)


def validate_distance_constraint_tensor(
    distance: np.ndarray,
    *,
    name: str = "distance_constraint",
) -> np.ndarray:
    """Validate and return a canonical ``[..., N_token, N_token, 5]`` distance-constraint array."""
    arr = np.asarray(distance)
    if arr.ndim < 3 or arr.shape[-3] != arr.shape[-2] or arr.shape[-1] != N_DISTANCE_CONSTRAINT_CHANNELS:
        raise ValueError(
            f"{name} must have shape [..., N_token, N_token, {N_DISTANCE_CONSTRAINT_CHANNELS}]; got {arr.shape}"
        )
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(f"{name} must use a floating dtype")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")

    pair_present_value = arr[..., 0]
    site_present_value = arr[..., 3]
    for channel_name, present in (
        ("pair_present", pair_present_value),
        ("site_present", site_present_value),
    ):
        if np.any((present != 0) & (present != 1)):
            raise ValueError(f"{name} {channel_name} must be binary")

    normalized_bounds = arr[..., (1, 2, 4)]
    if np.any((normalized_bounds < 0) | (normalized_bounds > 1)):
        raise ValueError(f"{name} normalized bounds must lie in [0, 1]")

    pair_present = pair_present_value.astype(bool)
    site_present = site_present_value.astype(bool)
    pair_min = arr[..., 1]
    pair_max = arr[..., 2]
    site_max = arr[..., 4]

    if np.any(pair_present & (pair_min > pair_max)):
        raise ValueError(f"{name} pair distance constraints require min_distance <= max_distance")
    if np.any(pair_present & (pair_max <= 0)):
        raise ValueError(f"{name} pair distance max_distance must be positive")
    if np.any(site_present & (site_max <= 0)):
        raise ValueError(f"{name} site distance max_distance must be positive")

    if np.any(~pair_present & ((pair_min != 0) | (pair_max != 0))):
        raise ValueError(f"{name} pair distance bounds must be zero without pair_present")
    if np.any(~site_present & (site_max != 0)):
        raise ValueError(f"{name} site_max_norm must be zero without site_present")

    if np.any(np.diagonal(pair_present, axis1=-2, axis2=-1)):
        raise ValueError(f"{name} pair distance constraints must not target a token itself")
    if not np.array_equal(pair_present, np.swapaxes(pair_present, -1, -2)):
        raise ValueError(f"{name} pair distance presence must be symmetric")
    for channel, channel_name in ((pair_min, "pair_min_norm"), (pair_max, "pair_max_norm")):
        if not np.array_equal(channel, np.swapaxes(channel, -1, -2)):
            raise ValueError(f"{name} pair distance {channel_name} must be symmetric")

    if np.any(np.diagonal(site_present, axis1=-2, axis2=-1)):
        raise ValueError(f"{name} site distance source and site tokens must be disjoint")

    if arr.shape[-2] > 0:
        active_site_column = site_present.any(axis=-2)
        minimum = np.where(site_present, site_max, np.inf).min(axis=-2)
        maximum = np.where(site_present, site_max, -np.inf).max(axis=-2)
        if np.any(active_site_column & (minimum != maximum)):
            raise ValueError(f"{name} all sources of one site token must share one max_distance")

    return arr


type PairTokenConstraint = tuple[Sequence[int], Sequence[int], float, float]
type SiteTokenConstraint = tuple[Sequence[int], Sequence[int], float]


def build_distance_constraint_tensor(
    n_token: int,
    *,
    pair_constraints: Sequence[PairTokenConstraint] = (),
    site_constraints: Sequence[SiteTokenConstraint] = (),
) -> np.ndarray:
    """Build the canonical ``[n_token, n_token, 5]`` float32 tensor from resolved token indices."""
    if isinstance(n_token, bool) or not isinstance(n_token, int) or n_token < 0:
        raise ConstraintInputError("n_token must be a non-negative integer")
    feature = np.zeros((n_token, n_token, N_DISTANCE_CONSTRAINT_CHANNELS), dtype=np.float32)

    pair_bounds: dict[tuple[int, int], tuple[float, float]] = {}
    for spec_index, (left, right, min_distance, max_distance) in enumerate(pair_constraints):
        left_idx = _validated_token_indices(left, n_token=n_token, name=f"pair_constraints[{spec_index}].left")
        right_idx = _validated_token_indices(right, n_token=n_token, name=f"pair_constraints[{spec_index}].right")
        lo = _validated_bound(min_distance, name="minDistance", allow_zero=True)
        hi = _validated_bound(max_distance, name="maxDistance", allow_zero=False)
        if lo > hi:
            raise ConstraintInputError("minDistance must be less than or equal to maxDistance")
        for row in left_idx:
            for col in right_idx:
                for key in ((row, col), (col, row)):
                    existing = pair_bounds.get(key)
                    merged_min = lo if existing is None else max(existing[0], lo)
                    merged_max = hi if existing is None else min(existing[1], hi)
                    if merged_min > merged_max:
                        raise ConstraintInputError(
                            f"overlapping pair_distance constraints have an empty distance intersection for pair {key}"
                        )
                    pair_bounds[key] = (merged_min, merged_max)

    for (row, col), (lo, hi) in pair_bounds.items():
        feature[row, col, 0] = 1.0
        feature[row, col, 1] = lo / MAX_DISTANCE_ANGSTROM
        feature[row, col, 2] = hi / MAX_DISTANCE_ANGSTROM

    claimed_site_tokens: set[int] = set()
    for spec_index, (source, site, max_distance) in enumerate(site_constraints):
        source_idx = _validated_token_indices(source, n_token=n_token, name=f"site_constraints[{spec_index}].source")
        site_idx = _validated_token_indices(site, n_token=n_token, name=f"site_constraints[{spec_index}].site")
        overlapping = sorted(set(source_idx).intersection(site_idx))
        if overlapping:
            raise ConstraintInputError(
                f"site_distance source and site selections must be disjoint; overlapping token indices: {overlapping}"
            )
        repeated = sorted(claimed_site_tokens.intersection(site_idx))
        if repeated:
            raise ConstraintInputError(
                f"one site token cannot belong to multiple independent site_distance constraints; repeated: {repeated}"
            )
        claimed_site_tokens.update(site_idx)
        hi = _validated_bound(max_distance, name="maxDistance", allow_zero=False)
        src = np.asarray(source_idx, dtype=np.int64)[:, None]
        dst = np.asarray(site_idx, dtype=np.int64)[None, :]
        feature[src, dst, 3] = 1.0
        feature[src, dst, 4] = hi / MAX_DISTANCE_ANGSTROM

    return validate_distance_constraint_tensor(feature)


def _select_tokens(
    atom_array: AtomArray,
    atom_to_token_idx: np.ndarray,
    selectors: Sequence[TokenSelector],
    label: str,
) -> list[int]:
    tokens: set[int] = set()
    entity_ids = atom_array.get_annotation("entity_id_int")
    sym_ids = atom_array.get_annotation("sym_id_int")
    for sel in selectors:
        if sel.chain is not None:
            mask = atom_array.chain_id == sel.chain
        else:
            assert sel.entity is not None
            mask = entity_ids == (sel.entity - 1)
            if sel.copy is not None:
                mask = mask & (sym_ids == (sel.copy - 1))
        if sel.positions is not None:
            mask = mask & np.isin(atom_array.res_id, sel.positions)
        hit = np.unique(atom_to_token_idx[mask])
        if hit.size == 0:
            raise ConstraintInputError(f"{label}: selector {sel} matches no residue.")
        tokens.update(int(t) for t in hit)
    return sorted(tokens)


def _coerce_constraint(constraint: DistanceConstraintLike) -> DistanceConstraint:
    if isinstance(constraint, DistanceConstraint):
        return constraint
    if isinstance(constraint, Mapping):
        return DistanceConstraint.from_dict(constraint)
    pairs: list[PairDistanceConstraint] = []
    sites: list[SiteDistanceConstraint] = []
    for item in constraint:
        if isinstance(item, PairDistanceConstraint):
            pairs.append(item)
        elif isinstance(item, SiteDistanceConstraint):
            sites.append(item)
        else:
            raise TypeError(f"expected PairDistanceConstraint or SiteDistanceConstraint, got {type(item).__name__}")
    return DistanceConstraint(pair=tuple(pairs), site=tuple(sites))


def resolve_distance_constraint(
    constraint: DistanceConstraintLike,
    atom_array: AtomArray,
    atom_to_token_idx: np.ndarray,
    n_token: int,
) -> np.ndarray:
    """Resolve a :class:`DistanceConstraint`, sequence of entries, dict, or array to ``[n_token, n_token, 5]``."""
    if isinstance(constraint, np.ndarray):
        arr = validate_distance_constraint_tensor(constraint)
        if arr.shape != (n_token, n_token, N_DISTANCE_CONSTRAINT_CHANNELS):
            raise ValueError(f"distance_constraint shape {arr.shape} does not match n_token={n_token}")
        return arr.astype(np.float32, copy=False)

    resolved = _coerce_constraint(constraint)
    pair_specs = [
        (
            _select_tokens(atom_array, atom_to_token_idx, entry.left, f"distance_constraint.pair[{i}].left"),
            _select_tokens(atom_array, atom_to_token_idx, entry.right, f"distance_constraint.pair[{i}].right"),
            entry.min_distance,
            entry.max_distance,
        )
        for i, entry in enumerate(resolved.pair)
    ]
    site_specs = [
        (
            _select_tokens(atom_array, atom_to_token_idx, entry.source, f"distance_constraint.site[{i}].source"),
            _select_tokens(atom_array, atom_to_token_idx, entry.site, f"distance_constraint.site[{i}].site"),
            entry.max_distance,
        )
        for i, entry in enumerate(resolved.site)
    ]
    return build_distance_constraint_tensor(n_token, pair_constraints=pair_specs, site_constraints=site_specs)
