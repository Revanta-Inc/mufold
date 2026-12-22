from dataclasses import dataclass, field

import numpy as np

from mufold import AtomArray

__all__ = [
    "BinderDesign",
    "Condition",
    "Gap",
    "Motif",
    "MotifScaffolding",
    "Place",
    "Range",
    "Span",
    "sample_layout",
]


@dataclass(frozen=True, slots=True)
class Range:
    """An inclusive length range. ``Range(n, n)`` pins a length exactly."""

    minimum: int
    maximum: int

    def __post_init__(self) -> None:
        if self.minimum < 0 or self.maximum < self.minimum:
            raise ValueError(f"invalid range {self.minimum}-{self.maximum}")


@dataclass(frozen=True, slots=True)
class Span:
    """A contiguous run of residues in a structure, by chain and residue id."""

    chain: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"span {self.chain} {self.start}-{self.end} is empty")


@dataclass(frozen=True, slots=True)
class Motif:
    structure: AtomArray
    spans: tuple[Span, ...]

    def __post_init__(self) -> None:
        if not self.spans:
            raise ValueError("a motif needs at least one span")


@dataclass(frozen=True, slots=True)
class Gap:
    """Generated residues. The length is sampled from the range per sample."""

    length: Range


@dataclass(frozen=True, slots=True)
class Place:
    motif: int
    span: int = 0


@dataclass(frozen=True, slots=True)
class MotifScaffolding:
    """Scaffold new residues around fixed motif spans, in the given order."""

    motifs: tuple[Motif, ...]
    layout: tuple[Gap | Place, ...]
    total_length: Range | None = None

    def __post_init__(self) -> None:
        for item in self.layout:
            if isinstance(item, Place):
                if not 0 <= item.motif < len(self.motifs):
                    raise ValueError(f"layout references motif {item.motif}, which does not exist")
                if not 0 <= item.span < len(self.motifs[item.motif].spans):
                    raise ValueError(f"motif {item.motif} has no span {item.span}")
        if not any(isinstance(item, Place) for item in self.layout):
            raise ValueError("layout places no motif; use an unconditional run instead")

    @property
    def fixed_length(self) -> int:
        return sum(
            span.end - span.start + 1
            for item in self.layout
            if isinstance(item, Place)
            for span in [self.motifs[item.motif].spans[item.span]]
        )


@dataclass(frozen=True, slots=True)
class BinderDesign:
    target: AtomArray
    binder_length: Range
    interface: tuple[Span, ...] = field(default_factory=tuple)
    target_chain: str | None = None

    def contacts(self) -> frozenset[tuple[str, int]]:
        """The interface as ``(chain, residue id)`` pairs."""
        return frozenset((span.chain, res_id) for span in self.interface for res_id in range(span.start, span.end + 1))


type Condition = MotifScaffolding | BinderDesign


def sample_layout(condition: MotifScaffolding, rng: np.random.RandomState | np.random.Generator) -> list[int | Place]:
    """Resolve each `Gap` to a concrete length."""
    gaps = [item for item in condition.layout if isinstance(item, Gap)]
    minima = [gap.length.minimum for gap in gaps]
    maxima = [gap.length.maximum for gap in gaps]
    if condition.total_length is None:
        remaining_min, remaining_max = sum(minima), sum(maxima)
    else:
        remaining_min = condition.total_length.minimum - condition.fixed_length
        remaining_max = condition.total_length.maximum - condition.fixed_length
        if remaining_max < 0:
            raise ValueError("total_length is shorter than the motifs it must contain")

    resolved: list[int | Place] = []
    index = 0
    for item in condition.layout:
        if isinstance(item, Place):
            resolved.append(item)
            continue
        low = max(minima[index], remaining_min - sum(maxima[index + 1 :]))
        high = min(maxima[index], remaining_max - sum(minima[index + 1 :]))
        if high < low:
            raise ValueError("gap ranges cannot satisfy total_length")
        length = int(
            rng.integers(low, high + 1) if isinstance(rng, np.random.Generator) else rng.randint(low, high + 1)
        )
        resolved.append(length)
        remaining_min = max(0, remaining_min - length)
        remaining_max -= length
        index += 1
    if remaining_min > 0:
        raise ValueError(f"a layout without gaps cannot reach total_length {condition.total_length}")
    return resolved
